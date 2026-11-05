import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('workspace_sync', BASE / 'sync.py')
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)
auth_spec = importlib.util.spec_from_file_location('device_authorize', BASE / 'authorize.py')
authorize = importlib.util.module_from_spec(auth_spec)
auth_spec.loader.exec_module(authorize)


class SyncTests(unittest.TestCase):
    def test_readable_scope_keeps_reports_figures_and_linked_tables(self):
        self.settings.update(recursive_roots=['projects/xdeeph'])
        project = self.source / 'projects/xdeeph'
        files = {
            'experiments/example/report.md': '[result](metrics/model-a/chunk/table.csv)\n',
            'experiments/example/control/summary.json': '{"MAE": 0.1}',
            'experiments/example/control/evaluate.py': 'print(1)\n',
            'experiments/example/metrics/model-a/chunk/table.csv': 'model,MAE\nx,0.1\n',
            'experiments/example/metrics/model-a/chunk/other.csv': 'detail\n',
            'experiments/example/tasks/001/notes.md': 'readable notes\n',
            'experiments/example/tasks/001/plot.svg': '<svg xmlns="http://www.w3.org/2000/svg"></svg>',
            'experiments/example/control/receipt.json': '{"done": true}',
            'experiments/example/control/source-sha256-before.json': '{"hash": "old"}',
            'control/check/001/result.json': '{"detail": true}',
            'code/tasks/receipt.json': '{"fixture": true}',
            'control/mappings/progress.json': '{"entry": true}',
        }
        for name, data in files.items():
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data)
        payloads, _ = self.task.scan()
        excluded = {'experiments/example/metrics/model-a/chunk/other.csv',
                    'experiments/example/control/receipt.json',
                    'experiments/example/control/source-sha256-before.json',
                    'control/check/001/result.json'}
        for name in files:
            if name in excluded:
                self.assertNotIn('projects/xdeeph/' + name, payloads)
            else:
                self.assertIn('projects/xdeeph/' + name, payloads)
        self.assertTrue((project / 'experiments/example/control/receipt.json').exists())

    def test_report_links_cannot_bypass_protected_directories(self):
        self.settings.update(recursive_roots=['projects/xdeeph'])
        project = self.source / 'projects/xdeeph'
        (project / 'params').mkdir(parents=True)
        (project / 'README.md').write_text('[not a summary](params/progress.json)\n')
        (project / 'params/progress.json').write_text('{"private": true}')
        payloads, _ = self.task.scan()
        self.assertNotIn('projects/xdeeph/params/progress.json', payloads)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=BASE / 'tmp', prefix='test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'source'
        self.code = self.source / 'code'
        self.code.mkdir(parents=True)
        self.base = self.root / 'control'
        self.base.mkdir()
        self.settings = json.loads((BASE / 'settings.json').read_text())
        self.settings.update(workspace=str(self.source), recursive_roots=['code'],
                             direct_roots=[], exact_files=[], aliases=[], excluded_paths=[],
                             github_fallback_addresses=[])
        self.task = service.Sync(self.base, self.settings)

    def file(self, name, data):
        path = self.code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def remote(self):
        bare = self.root / 'remote.git'
        service.run(['git', 'init', '--bare', bare])
        self.task.init()
        self.task.git('remote', 'add', 'origin', str(bare))
        service.save_json(self.base / 'connection.json', {'owner': 'fixture', 'repository': 'xdeeph'})
        def gh_json(endpoint):
            if '/branches?' in endpoint:
                refs = self.task.git('ls-remote', '--heads', 'origin')
                return [{'name': line.split()[1].removeprefix('refs/heads/'),
                         'commit': {'sha': line.split()[0]}} for line in refs.splitlines()]
            if '/git/ref/' in endpoint:
                return {'object': {'sha': self.task.git('ls-remote', 'origin', 'refs/heads/main').split()[0]}}
            return {'private': True, 'owner': {'login': 'fixture'}}
        self.task.gh_json = gh_json
        return bare

    def test_filters_and_symlinks_never_read_weights(self):
        self.file('script.py', b'print(1)\n')
        weight = self.file('params/model.pytree/epoch_1/payload', b'protected-checkpoint')
        self.file('outputs/train.toml', b'training evidence')
        self.file('data.npz', b'raw-data')
        self.file('secret.py', b'token="' + b'ghp_' + b'a' * 36 + b'"\n')
        self.file('binary.py', b'\x00binary')
        self.file('tensor.json', json.dumps({'payload': list(range(100))}).encode())
        self.file('large.md', b'a' * (self.settings['max_file_bytes'] + 1))
        (self.code / 'weight-link').symlink_to(weight)
        (self.code / 'directory-link').symlink_to(weight.parent, target_is_directory=True)
        payloads, manifest = self.task.scan()
        self.assertEqual(set(payloads), {'code/script.py'})
        self.assertEqual(set(manifest['symlinks']), {'code/weight-link', 'code/directory-link'})
        self.assertEqual(weight.read_bytes(), b'protected-checkpoint')
        self.assertTrue((self.code / 'outputs/train.toml').exists())
        self.assertEqual(self.task.counts['possible-secret'], 1)
        self.assertEqual(self.task.counts['possible-parameter-array'], 1)

    def test_existing_mirror_configuration_is_not_rewritten(self):
        self.task.init()
        with patch.object(self.task, 'git', wraps=self.task.git) as calls:
            self.task.init()
        self.assertEqual([call.args for call in calls.call_args_list],
                         [('config', '--null', '--list')])

    def test_existing_index_lock_stops_before_scan_and_is_preserved(self):
        self.task.init()
        lock = self.task.repo / '.git/index.lock'
        lock.write_bytes(b'preserve existing lock')
        with patch.object(self.task, 'scan') as scan:
            with self.assertRaisesRegex(RuntimeError, 'index.lock exists'):
                self.task.sync(local=True)
        scan.assert_not_called()
        self.assertEqual(lock.read_bytes(), b'preserve existing lock')

    def test_interrupted_command_reaps_process_group(self):
        process = Mock(pid=987654)
        process.communicate.side_effect = [RuntimeError('service stop'), ('', '')]
        with patch.object(service.subprocess, 'Popen', return_value=process), \
                patch.object(service.os, 'killpg') as kill:
            with self.assertRaisesRegex(RuntimeError, 'service stop'):
                service.run(['git', 'status'])
        kill.assert_called_once_with(process.pid, service.signal.SIGTERM)
        self.assertEqual(process.communicate.call_count, 2)

    def test_unresponsive_child_is_killed_and_reaped(self):
        process = Mock(pid=987654)
        process.communicate.side_effect = [service.subprocess.TimeoutExpired('git', 5), ('', '')]
        with patch.object(service.os, 'killpg') as kill:
            service.stop_process(process)
        self.assertEqual([call.args for call in kill.call_args_list],
                         [(process.pid, service.signal.SIGTERM), (process.pid, service.signal.SIGKILL)])
        self.assertEqual(process.communicate.call_count, 2)

    def test_large_local_git_operations_get_longer_timeout(self):
        with patch.object(service, 'run', return_value=Mock(stdout='')) as run:
            self.task.git('add', '--all')
            self.assertEqual(run.call_args.kwargs['timeout'], 600)
            self.task.git('commit', '-m', 'fixture')
            self.assertEqual(run.call_args.kwargs['timeout'], 600)
            self.task.git('push')
            self.assertEqual(run.call_args.kwargs['timeout'], 600)
            self.task.git('-c', 'http.proxy=http://localhost:1234', 'push')
            self.assertEqual(run.call_args.kwargs['timeout'], 600)
            self.task.git('rev-parse', 'HEAD')
            self.assertEqual(run.call_args.kwargs['timeout'], 120)

    def test_known_dependency_trees_are_excluded_without_hiding_results(self):
        self.settings['recursive_roots'] = ['projects/xdeeph']
        self.settings['excluded_paths'] = json.loads((BASE / 'settings.json').read_text())['excluded_paths']
        for name in ['control/xlafix-20261005/dependency.py',
                     'experiments/dtr-physics-20261011-v1/control/deps/dependency.py',
                     'experiments/dtr-physics-20261011-v1/report.md']:
            path = self.source / 'projects/xdeeph' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('test content\n')
        payloads, _ = self.task.scan()
        self.assertNotIn('projects/xdeeph/control/xlafix-20261005/dependency.py', payloads)
        self.assertNotIn('projects/xdeeph/experiments/dtr-physics-20261011-v1/control/deps/dependency.py', payloads)
        self.assertIn('projects/xdeeph/experiments/dtr-physics-20261011-v1/report.md', payloads)

    def test_recent_inventory_does_not_skip_new_scientific_results(self):
        project = self.source / 'projects/xdeeph'
        inventory = project / 'control/server-files/index.json'
        inventory.parent.mkdir(parents=True)
        inventory.write_text('{}\n')
        result = project / 'results/CrI3/se-taylor-v1/run/results.csv'
        result.parent.mkdir(parents=True)
        result.write_text('metric,value\nMAE,0.001\n')
        self.settings['recursive_roots'] = ['projects/xdeeph']
        with patch.object(service._assets, 'asset_inventory', side_effect=AssertionError('unexpected tree walk')):
            payloads, _ = self.task.scan()
        self.assertIn('projects/xdeeph/results/CrI3/se-taylor-v1/run/results.csv', payloads)

    def test_complete_project_view_discovers_nested_docs_without_payloads(self):
        project = self.source / 'projects/xdeeph'
        self.settings.update(recursive_roots=['projects/xdeeph'])
        required = ['README.md', 'AGENTS.md', 'HANDOFF.md',
                    'methods/directional_smoothness/CURRENT.md',
                    'experiments/active/nested/scientific-plan.md',
                    'code/evaluation/smoothness/inputs.py',
                    'new-subsystem/README.md', 'results/summaries/README.md',
                    'datasets/README.md', 'runs/README.md', 'checkpoints/README.md',
                    'control/jobs/README.md', 'control/jobs/current.csv',
                    'control/jobs/current.md']
        for name in required:
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('public metadata\n')
        registry = project / 'control/mappings/models.json'
        registry.parent.mkdir(parents=True)
        registry.write_text('{"models": {}, "aliases": {}}\n')
        protected = ['datasets/raw.csv', 'checkpoints/CrI3/run/model/train.toml',
                     'runs/CrI3/run/outputs/log.txt', 'tmp/source.py',
                     'results/CrI3/se-taylor-v1/run/predictions.npz',
                     'results/completed_models_summary.csv',
                     'control/github-sync/auth/hosts.yml',
                     'control/github-sync/repository/README.md']
        for name in protected:
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('server-only\n')
        payloads, _ = self.task.scan()
        for name in required + ['control/mappings/models.json', 'control/server-files/index.json']:
            self.assertIn('projects/xdeeph/' + name, payloads)
        for name in protected:
            self.assertNotIn('projects/xdeeph/' + name, payloads)
        mapped = json.loads(payloads['projects/xdeeph/control/server-files/index.json'][0])
        self.assertTrue(any(r['relative_path'] == 'results/CrI3/se-taylor-v1/run' for r in mapped['assets']))
        inventory = project / 'control/server-files/index.json'
        modified = inventory.stat().st_mtime_ns
        self.task.scan()
        self.assertEqual(inventory.stat().st_mtime_ns, modified)

    def test_small_figures_only_under_summaries(self):
        prefix = 'projects/xdeeph/results/summaries'
        self.settings.update(recursive_roots=['projects/xdeeph'])
        for name, data in [('figure.png', b'\x89PNG\r\n\x1a\n\x00image'),
                           ('figure.pdf', b'%PDF-1.4\n\x00figure'),
                           ('figure.svg', b'<svg></svg>'), ('invalid.png', b'not an image')]:
            path = self.source / prefix / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        payloads, _ = self.task.scan()
        self.assertEqual(set(payloads) - {'projects/xdeeph/control/server-files/index.json'},
                         {prefix + '/figure.' + suffix for suffix in ('png', 'pdf', 'svg')})
        self.assertEqual(self.task.counts['invalid-figure'], 1)

    def test_project_images_include_experiments_and_per_run_results(self):
        self.settings.update(recursive_roots=['projects/xdeeph'])
        images = {'results/overview.svg': b'<svg></svg>',
                  'results/analysis/overview.svg': b'<svg></svg>',
                  'experiments/active/plot.png': b'\x89PNG\r\n\x1a\n\x00image',
                  'control/analysis/photo.jpg': b'\xff\xd8\xff\x00image',
                  'methods/diagram.gif': b'GIF89a\x00image',
                  'code/assets/diagram.webp': b'RIFF1234WEBP\x00image',
                  'results/CrI3/method/run/plot.pdf': b'%PDF-1.4\n\x00figure',
                  'results/CrI3/method/run/plot.svg': b'<svg></svg>'}
        excluded = {'tmp/plot.png': images['experiments/active/plot.png'],
                    'checkpoints/plot.png': images['experiments/active/plot.png'],
                    'experiments/active/inputs/plot.png': images['experiments/active/plot.png'],
                    'experiments/active/invalid.jpg': b'not an image',
                    'experiments/active/invalid.webp': b'RIFF1234FAKE\x00image',
                    'experiments/active/large.png': b'\x89PNG\r\n\x1a\n' + b'x' * self.settings['max_file_bytes']}
        for name, data in {**images, **excluded}.items():
            path = self.source / 'projects/xdeeph' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        payloads, _ = self.task.scan()
        for name in images:
            self.assertIn('projects/xdeeph/' + name, payloads)
        for name in excluded:
            self.assertNotIn('projects/xdeeph/' + name, payloads)
        self.assertEqual(self.task.counts['invalid-figure'], 2)

    def test_snapshot_add_modify_delete_and_noop_preserves_source_git(self):
        service.run(['git', 'init', '-b', 'main', self.code])
        script = self.file('script.py', b'print(1)\n')
        service.run(['git', '-C', self.code, 'add', 'script.py'])
        index_before = (self.code / '.git/index').read_bytes()
        first = self.task.sync(local=True)['commit']
        self.assertEqual(first, self.task.sync(local=True)['commit'])
        self.assertEqual((self.code / '.git/index').read_bytes(), index_before)
        script.write_bytes(b'print(2)\n')
        second = self.task.sync(local=True)['commit']
        self.assertNotEqual(first, second)
        self.assertEqual(script.read_bytes(), b'print(2)\n')
        script.unlink()
        self.task.sync(local=True)
        self.assertFalse((self.task.repo / 'code/script.py').exists())
        self.assertEqual(self.task.git('show', first + ':code/script.py'), 'print(1)')

    def test_job_status_refresh_failure_does_not_block_snapshot(self):
        self.file('script.py', b'print(1)\n')
        with patch.object(service, 'refresh_job_status', side_effect=RuntimeError('slurm unavailable')):
            state = self.task.sync(local=True)
        self.assertEqual(state['state'], 'local-ready')
        self.assertTrue((self.task.repo / 'code/script.py').is_file())

    def test_push_tries_remaining_fallback_addresses(self):
        self.settings['github_fallback_addresses'] = ['first', 'second']
        transport = type('Transport', (), {})()
        transport.github_address = lambda addresses: None
        @contextlib.contextmanager
        def proxy(address):
            yield 'http://' + address
        transport.github_proxy = proxy
        spec = type('Spec', (), {'loader': type('Loader', (), {'exec_module': lambda self, module: None})()})()
        def git(*args):
            if args[0] == 'push' or 'http://first' in args[1]:
                raise RuntimeError('connection failed')
            return 'uploaded'
        with patch.object(service.importlib.util, 'spec_from_file_location', return_value=spec), \
             patch.object(service.importlib.util, 'module_from_spec', return_value=transport), \
             patch.object(self.task, 'git', side_effect=git) as calls:
            self.assertEqual(self.task.push(), 'uploaded')
        self.assertEqual(calls.call_count, 3)
        self.assertIn('http://second', calls.call_args.args[1])

    def test_network_failure_keeps_commit_for_retry(self):
        self.remote()
        self.file('script.py', b'print(1)\n')
        original = self.task.git
        def fail_push(*args, **kwargs):
            if args[0] == 'push':
                raise RuntimeError('simulated network failure')
            return original(*args, **kwargs)
        with patch.object(self.task, 'git', side_effect=fail_push):
            with self.assertRaisesRegex(RuntimeError, 'network failure'):
                self.task.sync()
        retained = self.task.git('rev-parse', 'HEAD')
        self.assertEqual(retained, self.task.sync()['commit'])
        self.assertEqual(self.task.git('ls-remote', 'origin', 'refs/heads/main').split()[0], retained)

    def test_unchanged_snapshot_does_not_push(self):
        self.remote()
        self.file('script.py', b'print(1)\n')
        self.task.sync()
        original = self.task.git
        with patch.object(self.task, 'git', wraps=original) as git:
            self.task.sync()
        self.assertFalse(any(call.args and call.args[0] == 'push' for call in git.call_args_list))

    def test_remote_edits_and_visibility_change_pause(self):
        bare = self.remote()
        script = self.file('script.py', b'print(1)\n')
        first = self.task.sync()['commit']
        other = self.root / 'other'
        service.run(['git', 'clone', '-b', 'main', bare, other])
        service.run(['git', '-C', other, 'config', 'user.email', 'fixture@example.test'])
        service.run(['git', '-C', other, 'config', 'user.name', 'Fixture'])
        (other / 'remote-edit.md').write_text('independent remote change\n')
        service.run(['git', '-C', other, 'add', '.'])
        service.run(['git', '-C', other, 'commit', '-m', 'Remote edit'])
        service.run(['git', '-C', other, 'push'])
        script.write_bytes(b'print(2)\n')
        with self.assertRaisesRegex(RuntimeError, 'Independent remote changes'):
            self.task.sync()
        self.assertEqual(self.task.git('rev-parse', 'HEAD'), first)
        self.assertEqual(script.read_bytes(), b'print(2)\n')
        self.task.gh_json = lambda endpoint: {'private': False, 'owner': {'login': 'fixture'}}
        with self.assertRaisesRegex(RuntimeError, 'visibility changed'):
            self.task.sync()

    def test_explicit_public_connection_syncs_and_rejects_unexpected_changes(self):
        self.remote()
        service.save_json(self.base / 'connection.json',
                          {'owner': 'fixture', 'repository': 'xdeeph', 'private': False})
        original = self.task.gh_json
        def public_info(endpoint):
            info = original(endpoint)
            if isinstance(info, dict) and 'private' in info:
                return {**info, 'private': False}
            return info
        self.task.gh_json = public_info
        self.file('script.py', b'print(1)\n')
        result = self.task.sync()
        self.assertEqual(result['state'], 'synced')
        self.assertEqual(self.task.git('ls-remote', 'origin', 'refs/heads/main').split()[0], result['commit'])
        self.task.gh_json = original
        with self.assertRaisesRegex(RuntimeError, 'visibility changed'):
            self.task.sync()
        self.task.gh_json = lambda endpoint: {'private': False, 'owner': {'login': 'other'}}
        with self.assertRaisesRegex(RuntimeError, 'ownership'):
            self.task.sync()

    def test_other_remote_branches_do_not_block_or_get_modified(self):
        bare = self.remote()
        script = self.file('script.py', b'print(1)\n')
        first = self.task.sync()['commit']
        branch = 'refs/heads/claude/project-thread-fixture'
        service.run(['git', '--git-dir', bare, 'update-ref', branch, first])
        script.write_bytes(b'print(2)\n')
        second = self.task.sync()['commit']
        self.assertNotEqual(first, second)
        self.assertEqual(self.task.git('ls-remote', 'origin', branch).split()[0], first)
        self.assertEqual(self.task.git('ls-remote', 'origin', 'refs/heads/main').split()[0], second)
        service.run(['git', '--git-dir', bare, 'update-ref', 'refs/heads/main', first])
        with self.assertRaisesRegex(RuntimeError, 'Independent remote changes'):
            self.task.sync()
        service.run(['git', '--git-dir', bare, 'update-ref', '-d', 'refs/heads/main'])
        with self.assertRaisesRegex(RuntimeError, 'disappeared'):
            self.task.sync()

    def test_missing_remote_branch_pauses(self):
        self.remote()
        self.file('script.py', b'print(1)\n')
        self.task.sync()
        service.run(['git', '--git-dir', self.root / 'remote.git', 'update-ref', '-d', 'refs/heads/main'])
        with self.assertRaisesRegex(RuntimeError, 'disappeared'):
            self.task.sync()

    def test_remote_rollback_pauses(self):
        self.remote()
        script = self.file('script.py', b'print(1)\n')
        first = self.task.sync()['commit']
        script.write_bytes(b'print(2)\n')
        self.task.sync()
        service.run(['git', '--git-dir', self.root / 'remote.git', 'update-ref', 'refs/heads/main', first])
        with self.assertRaisesRegex(RuntimeError, 'Independent remote changes'):
            self.task.sync()

    def test_locked_cycle_skips(self):
        service.environment(self.base)
        with (self.base / 'sync.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(service, 'BASE', self.base), patch('sys.argv', ['sync.py', 'run']):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(service.main(), 0)
                self.assertIn('skipped', output.getvalue())

    def test_cron_preserves_other_entries_and_disable_removes_only_own(self):
        current = ['13 * * * * /usr/bin/true # another-service\n']
        def fake_run(args, **kwargs):
            if args == ['crontab', '-l']:
                return subprocess.CompletedProcess(args, 0, current[0], '')
            current[0] = Path(args[1]).read_text()
            return subprocess.CompletedProcess(args, 0, '', '')
        with patch.object(service, 'run', side_effect=fake_run):
            service.cron(self.base, True)
            self.assertIn('another-service', current[0])
            self.assertEqual(current[0].count('*/5'), 1)
            service.cron(self.base, True)
            self.assertEqual(current[0].count('*/5'), 1)
            service.cron(self.base, False)
            self.assertEqual(current[0], '13 * * * * /usr/bin/true # another-service\n')

    def test_permissions_and_unsafe_destinations(self):
        service.environment(self.base)
        self.assertEqual((self.base / 'auth').stat().st_mode & 0o777, 0o700)
        self.task.init()
        (self.task.repo / 'redirect').symlink_to(self.source, target_is_directory=True)
        for name in ['../source/file.md', '.git/config', 'redirect/file.md']:
            with self.assertRaises(RuntimeError):
                self.task.safe_destination(name)

    def test_systemd_requires_linger_and_manages_only_own_timer(self):
        calls = []
        def fake_run(args, **kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(args, 0, 'yes\n' if args[0] == 'loginctl' else '', '')
        with patch.object(service, 'run', side_effect=fake_run):
            service.systemd_scheduler(self.base, True)
            state = json.loads((self.base / 'scheduler.json').read_text())
            self.assertTrue(state['persistent'])
            self.assertEqual(state['backend'], 'systemd-user')
            self.assertIn(['systemctl', '--user', 'enable', '--now', 'xdeeph-github-sync.timer'], calls)
            service.systemd_scheduler(self.base, False)
            self.assertIn(['systemctl', '--user', 'disable', '--now', 'xdeeph-github-sync.timer'], calls)
        with patch.object(service, 'run', return_value=subprocess.CompletedProcess([], 0, 'no\n', '')):
            with self.assertRaisesRegex(RuntimeError, 'Enable user linger'):
                service.systemd_scheduler(self.base, True)

    def test_current_summaries_replace_historical_result_table_allowance(self):
        settings = json.loads((BASE / 'settings.json').read_text())
        settings['workspace'] = str(self.source)
        result = self.source / 'projects/xdeeph/results'
        result.mkdir(parents=True)
        (result / 'completed_models_summary.csv').write_text('model_id,validation_mae\nfixture,0.1\n')
        (result / 'unreviewed.json').write_text('{"data": "leave local"}')
        summaries = result / 'summaries'
        summaries.mkdir()
        (summaries / 'runs.csv').write_text('model_id,validation_mae\nfixture,0.1\n')
        payloads, _ = service.Sync(self.base, settings).scan()
        result_paths = {name for name in payloads if name.startswith('projects/xdeeph/results/')}
        self.assertEqual(result_paths, {'projects/xdeeph/results/summaries/runs.csv'})

    def test_per_run_scientific_results_include_details_and_keep_weights_local(self):
        self.settings.update(recursive_roots=['projects/xdeeph'])
        project = self.source / 'projects/xdeeph'
        included = [
            'results/CrI3/se-taylor-v1/run/results.csv',
            'results/CrI3/se-taylor-v1/run/metrics-detail.csv',
            'results/CrI3/se-taylor-v1/run/manifest.json',
            'results/NiBr2/directional-response-v1/run/response-curves.csv',
            'results/NiBr2/directional-response-v1/run/report.md',
            'results/NiBr2/directional-response-v1/run/notes.txt',
            'results/NiBr2/benchmark/comparison/models/run/response_curves.json',
            'results/summaries/basis-size-comparison/NiBr2.csv',
        ]
        for name in included:
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"curves": [{"angle_deg": 0, "amplitude": 0}]}'
                            if name.endswith('.json') else 'scientific results\n')
        excluded = [
            'results/CrI3/se-taylor-v1/run/params/model.pytree/epoch_1/data',
            'results/CrI3/se-taylor-v1/run/states/state.json',
            'results/CrI3/se-taylor-v1/run/model/variables.json',
            'results/CrI3/se-taylor-v1/run/inputs/graph.json',
            'results/CrI3/se-taylor-v1/run/prediction.npz',
            'results/CrI3/se-taylor-v1/run/Hamiltonian.h5',
            'results/CrI3/se-taylor-v1/run/data.npy',
            'results/CrI3/se-taylor-v1/run/logs/training.txt',
            'results/CrI3/se-taylor-v1/run/tmp/result.csv',
            'results/CrI3/se-taylor-v1/run/submit.sh',
            'results/CrI3/se-taylor-v1/run/graph/metadata.json',
            'results/CrI3/se-taylor-v1/run/weights.json',
            'results/CrI3/se-taylor-v1/run/params.csv',
            'results/CrI3/se-taylor-v1/run/hamiltonian.json',
            'results/CrI3/se-taylor-v1/run/oversize.csv',
        ]
        for name in excluded:
            path = project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'params': [1, 2, 3]}) if name.endswith('weights.json')
                            else 'x' * (self.settings['max_file_bytes'] + 1) if name.endswith('oversize.csv')
                            else 'server only\n')
        payloads, _ = self.task.scan()
        for name in included:
            self.assertIn('projects/xdeeph/' + name, payloads)
        for name in excluded:
            self.assertNotIn('projects/xdeeph/' + name, payloads)

    def test_device_auth_uses_official_client_and_keeps_token_off_output(self):
        service.environment(self.base)
        service.save_json(self.base / 'auth/device-flow-tls12.json', {
            'device_code': 'fixture-device', 'expires_in': 899, 'interval': 1})
        secret = 'fixture-token-not-for-output'
        responses = [{'error': 'authorization_pending'},
                     {'access_token': secret, 'scope': 'repo,read:org,gist'}]
        with patch.object(authorize.sync, 'BASE', self.base), patch('sys.argv', ['authorize.py', 'authenticate']):
            with patch.object(authorize, 'request', side_effect=responses) as request:
                with patch.object(authorize.time, 'sleep'), patch.object(authorize.subprocess, 'run') as run:
                    run.return_value = subprocess.CompletedProcess([], 0, '', '')
                    with contextlib.redirect_stdout(io.StringIO()) as output:
                        self.assertEqual(authorize.main(), 0)
                    self.assertNotIn(secret, output.getvalue())
                    self.assertEqual(run.call_args.kwargs['input'], secret + '\n')
                    self.assertEqual(request.call_args.args[1]['client_id'], '178c6fc778ccc68e1d6a')

    def test_device_auth_requires_repo_scope_before_saving_credentials(self):
        service.environment(self.base)
        service.save_json(self.base / 'auth/device-flow-tls12.json', {
            'device_code': 'fixture-device', 'expires_in': 899, 'interval': 1})
        with patch.object(authorize.sync, 'BASE', self.base), patch('sys.argv', ['authorize.py', 'authenticate']):
            with patch.object(authorize, 'request', return_value={'access_token': 'fixture-token', 'scope': ''}):
                with patch.object(authorize.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError, 'required private repository permission'):
                        authorize.main()
                    run.assert_not_called()


if __name__ == '__main__':
    (BASE / 'tmp').mkdir(exist_ok=True)
    unittest.main()
