#!/usr/bin/python3
"""Inspect every upload candidate and persist a content-hashed review inventory."""
import collections
import csv
import io
import json
from pathlib import Path

import sync

sync.environment(sync.BASE)
task = sync.Sync()
files, manifest = task.scan()
review = []
issues = []


for name, (data, executable) in sorted(files.items()):
    text = None if Path(name).suffix.lower() in {'.png', '.pdf'} else data.decode('utf-8')
    entry = {'path': name, 'size': len(data), **manifest['files'][name]}
    if Path(name).suffix == '.json':
        value = json.loads(text)
        entry['json_shape'] = sorted(value.keys()) if isinstance(value, dict) else type(value).__name__
        if sync.numeric_payload(value):
            issues.append({'path': name, 'reason': 'large-numeric-array-requires-review'})
    elif Path(name).suffix in {'.csv', '.tsv'}:
        rows = list(csv.reader(io.StringIO(text), delimiter='\t' if name.endswith('.tsv') else ','))
        entry['columns'] = rows[0] if rows else []
        entry['rows'] = max(0, len(rows) - 1)
    if (name.startswith('projects/xdeeph/results/')
            and not name.startswith('projects/xdeeph/results/summaries/')
            and name != 'projects/xdeeph/results/README.md'
            and not (task.per_run_result(task.workspace / name) and task.result_text(task.workspace / name))):
        issues.append({'path': name, 'reason': 'unapproved-result-path'})
    review.append(entry)
report = {'time': sync.stamp(), 'files': len(files), 'bytes': sum(len(data) for data, _ in files.values()),
          'types': dict(collections.Counter(Path(name).suffix for name in files)),
          'issues': issues, 'entries': review, 'excluded': task.counts,
          'result_scope': 'Per-run CSV/JSON/TXT/MD results and summary tables/figures; weights and large arrays stay on the server',
          'original_broad_mirror_preserved_locally': True,
          'uploaded_history': 'Existing repository-reviewed history retained'}
sync.save_json(sync.BASE / 'upload-review.json', report)
print(json.dumps({key: value for key, value in report.items() if key != 'entries'}, indent=2))
raise SystemExit(bool(issues))
