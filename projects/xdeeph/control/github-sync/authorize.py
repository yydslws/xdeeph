#!/usr/bin/python3
"""Official GitHub device OAuth with a TLS 1.2 network workaround."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.parse

import sync

# Matches cli/cli v2.102.0 internal/authflow/flow.go (the GitHub CLI OAuth app).
CLIENT_ID = '178c6fc778ccc68e1d6a'


def request(endpoint, fields):
    result = subprocess.run(
        ['curl', '--http1.1', '--tls-max', '1.2', '-fsS', '--connect-timeout', '10',
         '--max-time', '30', '-H', 'Accept: application/json', '--data-binary', '@-',
         'https://github.com' + endpoint],
        input=urllib.parse.urlencode(fields), text=True, capture_output=True, timeout=40)
    if result.returncode:
        raise RuntimeError('GitHub OAuth network request failed')
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['start', 'authenticate', 'finish'])
    args = parser.parse_args()
    sync.environment(sync.BASE)
    device_file = sync.BASE / 'auth/device-flow-tls12.json'
    metadata_file = sync.BASE / 'auth/device-expiry.json'
    if args.command == 'start':
        data = request('/login/device/code', {'client_id': CLIENT_ID, 'scope': 'repo read:org gist'})
        if 'device_code' not in data:
            raise RuntimeError('GitHub did not issue a device code')
        sync.save_json(device_file, data)
        sync.save_json(metadata_file, {'expires_at': time.time() + data['expires_in']})
        print(json.dumps({key: data[key] for key in ['user_code', 'verification_uri', 'expires_in']}))
        return 0
    device_file.chmod(0o600)
    data = json.loads(device_file.read_text())
    if metadata_file.exists():
        expires_at = json.loads(metadata_file.read_text())['expires_at']
    else:
        expires_at = device_file.stat().st_mtime + data['expires_in']
    interval = data.get('interval', 5)
    print('Waiting for authorization on the official GitHub device page', flush=True)
    while time.time() < expires_at:
        try:
            token = request('/login/oauth/access_token', {
                'client_id': CLIENT_ID, 'device_code': data['device_code'],
                'grant_type': 'urn:ietf:params:oauth:grant-type:device_code'})
        except RuntimeError:
            time.sleep(interval)
            continue
        if 'access_token' in token:
            scopes = set(token.get('scope', '').replace(',', ' ').split())
            if 'repo' not in scopes:
                raise RuntimeError('GitHub did not grant the required private repository permission')
            result = subprocess.run([str(sync.GH), 'auth', 'login', '--hostname', 'github.com',
                                     '--git-protocol', 'https', '--with-token'],
                                    input=token['access_token'] + '\n', text=True,
                                    capture_output=True, timeout=120)
            if result.returncode:
                raise RuntimeError('GitHub CLI could not retain the authorized credentials')
            sync.environment(sync.BASE)
            print('GitHub account authorized and credentials retained', flush=True)
            if args.command == 'authenticate':
                return 0
            print('Creating the private repository', flush=True)
            sync.run(['/usr/bin/python3', '-B', sync.BASE / 'sync.py', 'connect'])
            result = sync.run(['/usr/bin/python3', '-B', sync.BASE / 'sync.py', 'enable'])
            print(result.stdout, end='', flush=True)
            print(json.dumps(sync.Sync().gh_json('user')['login']), flush=True)
            return 0
        error = token.get('error')
        if error == 'slow_down':
            interval += 5
        elif error != 'authorization_pending':
            raise RuntimeError('GitHub device authorization ended: ' + str(error))
        time.sleep(interval)
    raise RuntimeError('GitHub device authorization expired; request a new code')


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print(str(error) if isinstance(error, RuntimeError) else type(error).__name__, file=sys.stderr)
        sys.exit(1)
