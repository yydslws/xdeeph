"""Process-local GitHub HTTPS tunnel when the default address is unreachable.

Git still connects to github.com and verifies its TLS certificate. No DNS,
global proxy, credential or TLS settings are changed.
"""
from contextlib import contextmanager
import select
import socket
import socketserver
import ssl
import threading


def github_address(fallbacks):
    """Prefer ordinary DNS; use only certificate-verified fallback addresses."""
    for address in ('github.com', *fallbacks):
        try:
            with socket.create_connection((address, 443), timeout=4) as stream:
                with ssl.create_default_context().wrap_socket(stream, server_hostname='github.com'):
                    return None if address == 'github.com' else address
        except OSError:
            continue
    raise RuntimeError('No reachable, TLS-verified GitHub address')


@contextmanager
def github_proxy(address):
    class Tunnel(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(10)
            header = b''
            while b'\r\n\r\n' not in header:
                data = self.request.recv(4096)
                if not data or len(header) + len(data) > 16384:
                    return
                header += data
            if header.split(b'\r\n', 1)[0] != b'CONNECT github.com:443 HTTP/1.1':
                self.request.sendall(b'HTTP/1.1 403 Forbidden\r\n\r\n')
                return
            try:
                with socket.create_connection((address, 443), timeout=10) as upstream:
                    self.request.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
                    while True:
                        # Git may spend minutes packing on shared storage before sending.
                        ready, _, _ = select.select([self.request, upstream], [], [], 600)
                        if not ready:
                            return
                        for source in ready:
                            data = source.recv(65536)
                            if not data:
                                return
                            destination = upstream if source is self.request else self.request
                            destination.sendall(data)
            except OSError:
                return

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True

    with Server(('127.0.0.1', 0), Tunnel) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_address[1]}'
        finally:
            server.shutdown()
            thread.join()
