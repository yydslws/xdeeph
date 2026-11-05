#!/usr/bin/python3
"""Upload project code, documents and small scientific results to GitHub."""
import argparse
import collections
import datetime
import fcntl
import fnmatch
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import shlex
import stat
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
_asset_spec = importlib.util.spec_from_file_location('project_assets', BASE / 'assets.py')
_assets = importlib.util.module_from_spec(_asset_spec)
_asset_spec.loader.exec_module(_assets)
GH = Path('/share/lws/software/github-cli/gh_2.102.0_linux_amd64/bin/gh')
SECRETS = [
    re.compile(rb'gh[pousr]_[A-Za-z0-9_]{20,}'),
    re.compile(rb'github_pat_[A-Za-z0-9_]{30,}'),
    re.compile(rb'AKIA[A-Z0-9]{16}'),
    re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    re.compile(rb'https?://[^\s/:]+:[^\s/@]+@'),
    re.compile(rb'''(?i)["']?(?:password|passwd|api_key|access_token|secret_key)["']?\s*[:=]\s*["'][A-Za-z0-9_+/=.-]{16,}["']'''),
]


def refresh_job_status(workspace):
    """Refresh control/jobs before a snapshot, without coupling sync to Slurm."""
    updater = Path(workspace) / 'projects/xdeeph/code/run_management/update_job_status.py'
    if not updater.is_file():
        raise RuntimeError(f'job status updater not found: {updater}')
    spec = importlib.util.spec_from_file_location('xdeeph_job_status', updater)
    if spec is None or spec.loader is None:
        raise RuntimeError('unable to load job status updater')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.update_snapshot(Path(workspace) / 'projects/xdeeph')


def numeric_payload(value):
    if isinstance(value, list):
        if len(value) > 64 and all(isinstance(item, (int, float)) for item in value):
            return True
        return any(numeric_payload(item) for item in value)
    if isinstance(value, dict):
        return any(numeric_payload(item) for item in value.values())
    return False


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic(path, data, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.new')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(temporary, mode)
    os.replace(temporary, path)


def save_json(path, value):
    atomic(path, (json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + '\n').encode())


def stop_process(process):
    # Give Git a chance to remove its own lock before forcing termination.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()


def run(args, cwd=None, accepted=(0,), timeout=120):
    label = Path(str(args[0])).name
    if len(args) > 1:
        label += ' ' + str(args[3] if args[1] == '-C' else args[1])
    process = subprocess.Popen([str(x) for x in args], cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        stop_process(process)
        raise RuntimeError(f'{label} timed out') from error
    except BaseException:
        # SIGTERM raises in main(); reap detached children before releasing sync.lock.
        stop_process(process)
        raise
    result = subprocess.CompletedProcess(args, process.returncode, stdout, stderr)
    if result.returncode not in accepted:
        # Command output can contain credentials; persist only the executable and exit code.
        raise RuntimeError(f'{label} failed (exit {result.returncode})')
    return result


class Sync:
    def __init__(self, base=BASE, settings=None):
        self.base = Path(base)
        self.settings = settings or json.loads((self.base / 'settings.json').read_text())
        self.workspace = Path(self.settings['workspace'])
        self.repo = self.base / self.settings.get('mirror_directory', 'repository')
        self.excluded = []
        self.counts = collections.Counter()

    def phase(self, name):
        save_json(self.base / 'current-operation.json', {'time': stamp(), 'operation': name})
        print(json.dumps({'time': stamp(), 'phase': name}), flush=True)

    def note(self, relative, reason):
        self.counts[reason] += 1
        self.excluded.append({'path': str(relative), 'reason': reason})

    def denied(self, name, directory=False):
        return (name in self.settings['excluded_directories']
                or any(name.startswith(x) for x in self.settings['excluded_name_prefixes'])
                or directory and any(name.startswith(x) for x in self.settings.get('excluded_directory_prefixes', []))
                or any(name.endswith(x) for x in self.settings['protected_suffixes']))

    def project_prefix(self):
        return self.settings.get('project_relative_root', 'projects/xdeeph')

    def project_figure(self, path):
        relative = path.relative_to(self.workspace).as_posix()
        return (relative.startswith(self.project_prefix() + '/')
                and path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.pdf'})

    def per_run_result(self, path):
        relative = path.relative_to(self.workspace)
        prefix = Path(self.project_prefix()) / 'results'
        return (relative.is_relative_to(prefix)
                and len(relative.relative_to(prefix).parts) >= 4
                and relative.relative_to(prefix).parts[0] != 'summaries')

    def result_text(self, path):
        server_data_names = {'weights', 'params', 'parameters', 'states', 'checkpoint',
                             'optimizer-state', 'training-state', 'hamiltonian',
                             'predictions', 'prediction', 'graph'}
        stem = path.stem.lower().replace('_', '-')
        return (path.suffix.lower() in {'.csv', '.tsv', '.json', '.md', '.txt', '.rst'}
                and not any(stem == name or stem.startswith(name + '-')
                            for name in server_data_names))

    def report_tables(self, candidates):
        """Keep directly named tables alongside readable reports, at any depth."""
        if not self.settings.get('readable_scope', {}).get('preserve_report_tables'):
            return set()
        tables = set()
        for path in candidates:
            if path.suffix.lower() != '.md' or path.is_symlink() or not path.is_file():
                continue
            if any(parent.is_symlink() for parent in path.parents if parent != self.workspace):
                continue
            try:
                text = self.read_stable(path)[0].decode('utf-8')
            except (ValueError, OSError):
                continue  # Normal scan below still applies the safety checks.
            # Covers Markdown links, inline-code filenames and plain table paths.
            for token in re.findall(r'(?<![\w])(?:/)?[\w.\-/]+\.(?:csv|tsv|json)\b', text):
                target = Path(token) if token.startswith('/') else path.parent / token
                target = Path(os.path.abspath(target))
                if (target.is_relative_to(self.workspace) and target.is_file()
                        and not target.is_symlink()
                        and not any(p.is_symlink() for p in target.parents if p != self.workspace)):
                    tables.add(target)
        return tables.intersection(candidates)

    def scope_exclusion(self, path, report_tables):
        policy = self.settings.get('readable_scope')
        if not policy:
            return None
        relative = path.relative_to(self.workspace).as_posix()
        # This is a scope filter, never an override of security/data checks.
        if path.suffix.lower() == '.md' or self.project_figure(path) or path in report_tables:
            return None
        if relative in self.settings['exact_files'] or relative in self.settings['aliases']:
            return None
        project = Path(self.project_prefix())
        rel = path.relative_to(self.workspace)
        if not rel.is_relative_to(project):
            return None
        parts = rel.relative_to(project).parts
        if any(parts[:len(Path(root).parts)] == Path(root).parts
               for root in policy.get('preserved_roots', [])):
            return None
        if any(fnmatch.fnmatchcase(path.name.lower(), pattern)
               for pattern in policy.get('bookkeeping_filename_globs', [])):
            return 'bookkeeping-file'
        if parts[0] == 'experiments' and len(parts) > 2:
            depth = len(parts[2:-1])
            if depth > policy['experiment_max_subdirectory_depth']:
                return 'experiment-detail-depth'
        if any(name in policy.get('detail_directory_names', [])
               or any(name.startswith(prefix) for prefix in policy.get('detail_directory_prefixes', []))
               for name in parts[:-1]):
            return 'per-task-detail-directory'
        return None

    def generate_assets(self):
        project = self.workspace / self.project_prefix()
        if not project.is_dir() or project.is_symlink():
            return
        path = project / 'control/server-files/index.json'
        # Large-file size metadata does not need a full research-tree walk on
        # every code/result upload. Scientific result files are scanned below.
        interval = self.settings.get('asset_inventory_interval_seconds', 0)
        if interval and path.is_file() and time.time() - path.stat().st_mtime < interval:
            return
        data = (json.dumps(_assets.asset_inventory(project, SECRETS), indent=2,
                           sort_keys=True, ensure_ascii=True) + '\n').encode()
        if not path.is_file() or path.read_bytes() != data:
            atomic(path, data, 0o644)
        elif interval:
            path.touch()

    def candidates(self):
        for root in self.settings['recursive_roots']:
            source = self.workspace / root
            if not source.is_dir() or source.is_symlink():
                self.note(root, 'missing-or-symlink-root')
                continue
            def onerror(error):
                raise RuntimeError('Cannot enumerate allowlisted source directory') from error
            for directory, children, files in os.walk(source, followlinks=False, onerror=onerror):
                relative_directory = Path(directory).relative_to(self.workspace).as_posix()
                if relative_directory in self.settings.get('asset_metadata_roots', []):
                    for name in sorted(children):
                        path = Path(directory) / name
                        if path.is_symlink() and not self.denied(name, directory=True):
                            yield path
                    children[:] = []
                    files = [name for name in files if name == 'README.md']
                if relative_directory == self.project_prefix() + '/results':
                    files = [name for name in files if name == 'README.md'
                             or self.project_figure(Path(directory) / name)]
                keep = []
                for name in sorted(children):
                    path = Path(directory) / name
                    job_status_directory = path == self.workspace / self.project_prefix() / 'control/jobs'
                    # Historical benchmark outputs use models/<run>/ for scalar results.
                    result_models = name == 'models' and self.per_run_result(path / '_result')
                    if (self.denied(name, directory=True) and not result_models and not job_status_directory) or path.relative_to(self.workspace).as_posix() in self.settings.get('excluded_paths', []):
                        self.note(path.relative_to(self.workspace), 'protected-or-generated-directory')
                    elif path.is_symlink():
                        yield path
                    else:
                        keep.append(name)
                children[:] = keep
                for name in sorted(files):
                    yield Path(directory) / name
        for root in self.settings['direct_roots']:
            source = self.workspace / root
            if source.is_dir() and not source.is_symlink():
                for path in sorted(source.iterdir()):
                    if not path.is_dir() or path.is_symlink():
                        yield path
        for name in self.settings['exact_files'] + self.settings['aliases']:
            yield self.workspace / name

    def read_stable(self, path):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError('not-regular-file')
            if before.st_size > self.settings['max_file_bytes']:
                raise ValueError('oversize')
            data = stream.read(self.settings['max_file_bytes'] + 1)
            after = os.fstat(stream.fileno())
        current = path.lstat()
        identity = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if identity(before) != identity(after) or identity(after) != identity(current):
            raise ValueError('unstable')
        if len(data) > self.settings['max_file_bytes']:
            raise ValueError('oversize')
        figure = self.project_figure(path)
        binary_figure = figure and path.suffix.lower() != '.svg'
        if binary_figure:
            signatures = {'.png': (b'\x89PNG\r\n\x1a\n',),
                          '.jpg': (b'\xff\xd8\xff',), '.jpeg': (b'\xff\xd8\xff',),
                          '.gif': (b'GIF87a', b'GIF89a'), '.pdf': (b'%PDF-',),
                          '.webp': (b'RIFF',)}
            if (not data.startswith(signatures[path.suffix.lower()])
                    or path.suffix.lower() == '.webp' and data[8:12] != b'WEBP'):
                raise ValueError('invalid-figure')
        if b'\x00' in data and not binary_figure:
            raise ValueError('binary')
        if not binary_figure:
            try:
                data.decode('utf-8')
            except UnicodeDecodeError as error:
                raise ValueError('non-utf8') from error
        if any(pattern.search(data) for pattern in SECRETS):
            raise ValueError('possible-secret')
        if path.suffix.lower() == '.json':
            try:
                value = json.loads(data)
            except (ValueError, UnicodeError) as error:
                raise ValueError('invalid-json') from error
            if numeric_payload(value):
                raise ValueError('possible-parameter-array')
        return data, bool(before.st_mode & 0o111)

    def scan(self):
        self.generate_assets()
        self.excluded, self.counts = [], collections.Counter()
        payloads, links = {}, {}
        candidates = list(dict.fromkeys(self.candidates()))
        report_tables = self.report_tables(candidates)
        for path in candidates:
            relative = path.relative_to(self.workspace).as_posix()
            if self.denied(path.name) and relative not in self.settings['aliases']:
                self.note(relative, 'excluded-name')
                continue
            reason = self.scope_exclusion(path, report_tables)
            if reason:
                self.note(relative, reason)
                continue
            if not path.exists() and not path.is_symlink():
                self.note(relative, 'missing')
                continue
            # Reject symlink ancestors and paths redirected outside the source tree.
            if any(parent.is_symlink() for parent in path.parents if parent != self.workspace):
                self.note(relative, 'symlink-ancestor')
                continue
            if path.is_symlink():
                target = os.readlink(path)
                if any(pattern.search(target.encode()) for pattern in SECRETS):
                    self.note(relative, 'possible-secret-in-link')
                else:
                    links[relative] = target
                continue
            result_relative = path.relative_to(self.workspace).as_posix()
            if (result_relative.startswith(self.project_prefix() + '/results/')
                    and not result_relative.startswith(self.project_prefix() + '/results/summaries/')
                    and result_relative != self.project_prefix() + '/results/README.md'):
                if not self.project_figure(path) and not (self.per_run_result(path) and self.result_text(path)):
                    self.note(relative, 'not-small-scientific-result')
                    continue
            if (path.suffix.lower() not in self.settings['text_extensions']
                    and path.name not in self.settings['text_names'] and not self.project_figure(path)):
                self.note(relative, 'not-allowlisted-text')
                continue
            try:
                payloads[relative] = self.read_stable(path)
            except ValueError as error:
                reason = str(error)
                self.note(relative, reason)
                if reason == 'unstable':
                    raise RuntimeError('Source is changing; retry next cycle') from error
            except OSError as error:
                raise RuntimeError('Source read failed; retry next cycle') from error
        save_json(self.base / 'exclusions.json', {'time': stamp(), 'counts': self.counts,
                                                'entries': self.excluded})
        manifest = {'files': {name: {'sha256': hashlib.sha256(data).hexdigest(), 'executable': executable}
                              for name, (data, executable) in sorted(payloads.items())},
                    'symlinks': dict(sorted(links.items()))}
        return payloads, manifest

    def git(self, *args, accepted=(0,)):
        save_json(self.base / 'current-operation.json', {'time': stamp(), 'operation': 'git ' + args[0]})
        # Push includes local pack-objects reads on shared storage, even through -c proxy.
        timeout = 600 if args[0] in {'add', 'commit', 'push'} or 'push' in args else 120
        return run(['git', '-C', self.repo, *args], accepted=accepted, timeout=timeout).stdout.strip()

    def init(self):
        self.repo.mkdir(parents=True, exist_ok=True)
        if not (self.repo / '.git').exists():
            run(['git', 'init', '-b', 'main', self.repo])
        # Avoid rewriting the shared-filesystem config ten times every cycle.
        current = collections.defaultdict(list)
        for entry in self.git('config', '--null', '--list').split('\0'):
            if '\n' in entry:
                key, value = entry.split('\n', 1)
                current[key.lower()].append(value)
        desired = {'user.name': 'Workspace Sync', 'user.email': self.settings['email'],
                   'core.hooksPath': '/dev/null', 'gc.auto': '0',
                   'http.version': 'HTTP/1.1', 'http.sslVersion': 'tlsv1.2',
                   'http.lowSpeedLimit': '1', 'http.lowSpeedTime': '30'}
        for key, value in desired.items():
            if current[key.lower()] != [value]:
                self.git('config', '--replace-all', key, value)
        helpers = ['', f'!{GH} auth git-credential']
        if current['credential.helper'] != helpers:
            self.git('config', '--replace-all', 'credential.helper', helpers[0])
            self.git('config', '--add', 'credential.helper', helpers[1])

    def snapshot(self, payloads, manifest):
        previous_path = self.repo / 'SYNC_MANIFEST.json'
        previous = json.loads(previous_path.read_text()) if previous_path.exists() else {'files': {}}
        removals = sorted(set(previous['files']) - set(payloads))
        save_json(self.base / 'snapshot-removals.json', {
            'time': stamp(), 'paths': [str(self.repo / name) for name in removals],
            'scope': 'previously managed text copies inside the dedicated repository only',
            'source_files_modified': False})
        for name in removals:
            path = self.safe_destination(name)
            if path.exists() or path.is_symlink():
                if not path.is_file() or path.is_symlink():
                    raise RuntimeError('Unexpected mirror object; manual review required')
                path.unlink()
        for name, (data, executable) in payloads.items():
            path = self.safe_destination(name)
            if not path.exists() or path.read_bytes() != data:
                atomic(path, data, 0o755 if executable else 0o644)
            elif stat.S_IMODE(path.stat().st_mode) != (0o755 if executable else 0o644):
                path.chmod(0o755 if executable else 0o644)
        save_json(previous_path, manifest)
        atomic(self.repo / 'README.md', (
            '# xDeepH\n\n'
            'Read [HANDOFF](projects/xdeeph/HANDOFF.md) and '
            '[experiments/INDEX](projects/xdeeph/experiments/INDEX.md) first for current status and conclusions.\n'
            '[Project README](projects/xdeeph/README.md); [AGENTS](projects/xdeeph/AGENTS.md).\n'
            'Formal method: [Fourier smoothness — primary](projects/xdeeph/methods/fourier_smoothness/CURRENT.md); '
            '[DTR — secondary quality indicator](projects/xdeeph/methods/directional_smoothness/CURRENT.md).\n'
            '[current summaries](projects/xdeeph/results/summaries/README.md).\n'
            '[Model index](projects/xdeeph/control/mappings/models.json); '
            '[server file index](projects/xdeeph/control/server-files/index.json).\n'
            '[Per-run results](projects/xdeeph/results/README.md); '
            '[summary results](projects/xdeeph/results/summaries/README.md); '
            '[experiment conclusions and lifecycle](projects/xdeeph/experiments/INDEX.md).\n\n'
            'Source: /share/lws. One-way snapshots every five minutes when files change.\n'
            'Workspace-relative paths are retained. Original development Git history is not imported.\n'
            'SYNC_MANIFEST.json records file hashes and link targets; links are not followed.\n'
            'Readable reports, figures, summary tables and source entry points are uploaded from their existing paths; '
            'per-structure/task/chunk bookkeeping stays on the server. '
            'Weights, training states, datasets, Hamiltonian containers, large prediction arrays, logs, environments, '
            'caches, temporary files and credentials remain local.\n'
            'This repository is not a complete model or dataset backup.\n'
            'Make edits on the server; independent remote commits pause automatic uploads.\n'
        ).encode(), 0o644)
        save_json(self.repo / 'SYNC_SCOPE.json', self.settings)
        self.git('add', '--all')
        changed = run(['git', '-C', self.repo, 'diff', '--cached', '--quiet'], accepted=(0, 1)).returncode
        if changed:
            self.git('commit', '-m', 'Workspace snapshot ' + stamp())
        return self.git('rev-parse', 'HEAD')

    def safe_destination(self, name):
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or '.git' in relative.parts:
            raise RuntimeError('Invalid managed path')
        path = self.repo / relative
        if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
            raise RuntimeError('Unexpected mirror symlink')
        return path

    def gh_json(self, endpoint):
        return json.loads(run([GH, 'api', endpoint]).stdout)

    def push(self):
        fallbacks = self.settings.get('github_fallback_addresses', [])
        if not fallbacks:
            return self.git('push', 'origin', 'HEAD:refs/heads/main')
        spec = importlib.util.spec_from_file_location('github_transport', BASE / 'github_transport.py')
        transport = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(transport)
        address = transport.github_address(fallbacks)
        if address is None:
            try:
                return self.git('push', 'origin', 'HEAD:refs/heads/main')
            except RuntimeError:
                # A TLS probe can succeed while the subsequent Git connection fails.
                pass
        addresses = list(dict.fromkeys(([address] if address else []) + fallbacks))
        for address in addresses:
            try:
                with transport.github_proxy(address) as proxy:
                    return self.git('-c', f'http.https://github.com/.proxy={proxy}',
                                    'push', 'origin', 'HEAD:refs/heads/main')
            except RuntimeError as error:
                last_error = error
        raise last_error

    def connect(self):
        owner = self.gh_json('user')['login']
        name = self.settings['repository_name']
        result = run([GH, 'api', f'repos/{owner}/{name}'], accepted=(0, 1))
        if result.returncode:
            if 'HTTP 404' not in result.stderr:
                raise RuntimeError('Unable to check target repository')
            run([GH, 'repo', 'create', f'{owner}/{name}', '--private',
                 '--description', 'Private snapshots of /share/lws code, configuration and documentation'])
        info = self.gh_json(f'repos/{owner}/{name}')
        if info['owner']['login'] != owner or not info['private']:
            raise RuntimeError('Target must be an owned private repository')
        remote = f'https://github.com/{owner}/{name}.git'
        branches = self.gh_json(f'repos/{owner}/{name}/branches?per_page=100')
        if branches:
            raise RuntimeError('Existing repository is not empty; stopped without modifying it')
        self.init()
        existing = self.git('remote', 'get-url', 'origin', accepted=(0, 2))
        if existing and existing != remote:
            raise RuntimeError('Unexpected existing remote')
        if not existing:
            self.git('remote', 'add', 'origin', remote)
        save_json(self.base / 'connection.json', {'owner': owner, 'repository': name,
                  'url': info['html_url'], 'private': True})
        return info['html_url']

    def sync(self, local=False):
        started = time.monotonic()
        if not local:
            previous_path = self.base / 'status.json'
            previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
            previous.pop('error', None)
            save_json(previous_path, {**previous, 'state': 'running', 'time': stamp()})
        # Fail before the expensive source scan; never assume an existing lock is stale.
        if (self.repo / '.git/index.lock').exists():
            raise RuntimeError('Mirror .git/index.lock exists; upload paused. Stop synchronization '
                               'and verify no Git process is using the mirror before archiving the lock.')
        self.phase('refresh job status')
        try:
            refresh_job_status(self.workspace)
        except Exception as error:
            # Job status is useful metadata, but it must never block a project snapshot.
            print(f'Job status refresh skipped: {type(error).__name__}: {error}', file=sys.stderr)
        self.phase('scan source files and server inventory')
        payloads, manifest = self.scan()
        self.phase('initialize mirror')
        self.init()
        remote_head = None
        if not local:
            self.phase('check remote repository')
            connection = json.loads((self.base / 'connection.json').read_text())
            info = self.gh_json(f"repos/{connection['owner']}/{connection['repository']}")
            if info['private'] != connection.get('private', True) or info['owner']['login'] != connection['owner']:
                raise RuntimeError('Repository ownership or visibility changed; upload paused')
            branches = self.gh_json(f"repos/{connection['owner']}/{connection['repository']}/branches?per_page=100")
            # Other branches belong to independent work and are never pushed.
            remote_head = next((branch['commit']['sha'] for branch in branches
                                if branch['name'] == 'main'), None)
            remote_state_path = self.base / 'remote-state.json'
            remote_state = json.loads(remote_state_path.read_text()) if remote_state_path.exists() else {}
            if not remote_head and remote_state.get('commit'):
                raise RuntimeError('Previously uploaded remote branch disappeared; upload paused')
            if remote_head:
                expected_head = remote_state.get('commit')
                if expected_head and remote_head != expected_head and remote_head != self.git('rev-parse', 'HEAD'):
                    raise RuntimeError('Independent remote changes; upload paused')
                result = run(['git', '-C', self.repo, 'merge-base', '--is-ancestor',
                              remote_head, 'HEAD'], accepted=(0, 1, 128))
                if result.returncode:
                    raise RuntimeError('Independent remote changes; upload paused')
        self.phase('write mirror snapshot')
        commit = self.snapshot(payloads, manifest)
        if not local:
            if remote_head != commit:
                self.phase('upload snapshot')
                self.push()
            self.phase('verify remote commit')
            remote = self.gh_json(f"repos/{connection['owner']}/{connection['repository']}/git/ref/heads/main")['object']['sha']
            if remote != commit:
                raise RuntimeError('Remote verification failed')
            save_json(self.base / 'remote-state.json', {'commit': commit, 'time': stamp()})
        state = {'state': 'local-ready' if local else 'synced', 'time': stamp(),
                 'commit': commit, 'files': len(payloads), 'excluded': self.counts,
                 'last_success': stamp() if not local else None,
                 'duration_seconds': round(time.monotonic() - started, 1)}
        save_json(self.base / 'status.json', state)
        return state


def environment(base):
    for name in ['auth', 'cache', 'logs', 'tmp']:
        (base / name).mkdir(parents=True, exist_ok=True)
    (base / 'auth').chmod(0o700)
    os.environ.update({'GH_CONFIG_DIR': str(base / 'auth'), 'GH_PROMPT_DISABLED': '1',
                       'TMPDIR': str(base / 'tmp'), 'TMP': str(base / 'tmp'), 'TEMP': str(base / 'tmp'),
                       'XDG_CACHE_HOME': str(base / 'cache'), 'MPLCONFIGDIR': str(base / 'cache/matplotlib'),
                       'JAX_COMPILATION_CACHE_DIR': str(base / 'cache/jax'),
                       'PYTHONPYCACHEPREFIX': str(base / 'cache/pycache'), 'GIT_TERMINAL_PROMPT': '0',
                       'GODEBUG': 'tlsmlkem=0,http2client=0',
                       'PATH': str(GH.parent) + ':/usr/local/bin:/usr/bin:/bin'})
    for path in (base / 'auth').iterdir():
        if path.is_file():
            path.chmod(0o600)


def cron(base, enable):
    marker = '# xdeeph-workspace-github-sync'
    old = run(['crontab', '-l'], accepted=(0, 1))
    if old.returncode and 'no crontab' not in old.stderr:
        raise RuntimeError('Cannot read existing crontab')
    save_json(base / ('cron-before-' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S') + '.json'),
              {'time': stamp(), 'text': old.stdout})
    lines = [line for line in old.stdout.splitlines() if marker not in line]
    if enable:
        command = f'/usr/bin/python3 -B {shlex.quote(str(base / "sync.py"))} run'
        lines.append(f'*/5 * * * * {command} >> {shlex.quote(str(base / "logs/cron.log"))} 2>&1 {marker}')
    schedule = '\n'.join(lines) + ('\n' if lines else '')
    atomic(base / 'crontab.txt', schedule.encode())
    run(['crontab', base / 'crontab.txt'])
    if run(['crontab', '-l']).stdout != schedule:
        raise RuntimeError('Crontab verification failed')
    save_json(base / 'scheduler.json', {'backend': 'cron', 'enabled': enable, 'interval_minutes': 5, 'time': stamp()})


def systemd_scheduler(base, enable):
    if enable:
        linger = run(['loginctl', 'show-user', str(os.getuid()), '-p', 'Linger', '--value']).stdout.strip()
        if linger != 'yes':
            raise RuntimeError('Enable user linger before enabling persistent synchronization')
        run(['systemctl', '--user', 'daemon-reload'])
        run(['systemctl', '--user', 'enable', '--now', 'xdeeph-github-sync.timer'])
        run(['systemctl', '--user', 'is-active', '--quiet', 'xdeeph-github-sync.timer'])
    else:
        run(['systemctl', '--user', 'disable', '--now', 'xdeeph-github-sync.timer'])
    save_json(base / 'scheduler.json', {'backend': 'systemd-user', 'enabled': enable,
                                      'interval_minutes': 5, 'persistent': True, 'time': stamp()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['login', 'scan', 'prepare', 'connect', 'run', 'status', 'enable', 'enable-systemd', 'disable'])
    args = parser.parse_args()
    environment(BASE)
    if args.command == 'status':
        for name in ['connection.json', 'scheduler.json', 'status.json']:
            print(name + ': ' + ((BASE / name).read_text() if (BASE / name).exists() else 'not configured'))
        return 0
    with (BASE / 'sync.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another sync is running; skipped')
            return 0
        task = Sync()
        def terminated(signum, frame):
            raise RuntimeError('Synchronization interrupted by service stop or timeout')
        if args.command == 'run':
            signal.signal(signal.SIGTERM, terminated)
        try:
            if args.command == 'login':
                authenticated = subprocess.run([str(GH), 'auth', 'login', '--hostname', 'github.com',
                                                '--git-protocol', 'https', '--web', '--skip-ssh-key'],
                                               timeout=1200)
                if authenticated.returncode:
                    raise RuntimeError('GitHub browser authentication failed')
                environment(BASE)
                if (BASE / 'connection.json').exists():
                    connection = json.loads((BASE / 'connection.json').read_text())
                    if task.gh_json('user')['login'] != connection['owner']:
                        raise RuntimeError('Authenticated account changed; review required')
                else:
                    print(task.connect())
                print(json.dumps(task.sync()))
                cron(BASE, True)
                print('Automatic sync enabled: every five minutes')
            elif args.command == 'scan':
                payloads, manifest = task.scan()
                save_json(BASE / 'inventory.json', manifest)
                print(json.dumps({'files': len(payloads), 'excluded': task.counts}))
            elif args.command == 'prepare':
                print(json.dumps(task.sync(local=True)))
            elif args.command == 'connect':
                print(task.connect())
            elif args.command == 'run':
                print(json.dumps(task.sync()))
            elif args.command in ['enable', 'enable-systemd']:
                if not (BASE / 'connection.json').exists():
                    raise RuntimeError('Complete GitHub connection before enabling uploads')
                if (BASE / 'remote-state.json').exists():
                    connection = json.loads((BASE / 'connection.json').read_text())
                    info = task.gh_json(f"repos/{connection['owner']}/{connection['repository']}")
                    if info['private'] != connection.get('private', True) or info['owner']['login'] != connection['owner']:
                        raise RuntimeError('Repository ownership or visibility changed; upload paused')
                else:
                    task.sync()
                if args.command == 'enable-systemd':
                    systemd_scheduler(BASE, True)
                else:
                    cron(BASE, True)
                print('Automatic sync enabled: every five minutes')
            elif args.command == 'disable':
                scheduler_path = BASE / 'scheduler.json'
                scheduler = json.loads(scheduler_path.read_text()) if scheduler_path.exists() else {}
                if scheduler.get('backend') == 'systemd-user':
                    systemd_scheduler(BASE, False)
                else:
                    cron(BASE, False)
                print('Automatic sync disabled')
        except Exception as error:
            previous = json.loads((BASE / 'status.json').read_text()) if (BASE / 'status.json').exists() else {}
            state = {**previous, 'state': 'error', 'time': stamp(),
                     'error': str(error) if isinstance(error, RuntimeError) else type(error).__name__}
            save_json(BASE / 'status.json', state)
            print(json.dumps(state))
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
