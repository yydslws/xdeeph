"""Verify that GitHub serves representative per-run files at the synced commit."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "control/github-sync"))
import sync


if __name__ == "__main__":
    sync.environment(sync.BASE)
    task = sync.Sync()
    connection = json.loads((sync.BASE / "connection.json").read_text())
    status = json.loads((sync.BASE / "status.json").read_text())
    repository = connection["owner"] + "/" + connection["repository"]
    commit = status["commit"]
    remote_commit = task.gh_json("repos/" + repository + "/git/ref/heads/main")["object"]["sha"]
    if status["state"] != "synced" or remote_commit != commit:
        raise SystemExit("The remote commit does not match the synced snapshot")
    files = [
        "results/CrI3/se-taylor-v1/capacity-scan-gaussian-n96/results.csv",
        "results/CrI3/se-taylor-v1/capacity-scan-gaussian-n96/metrics-detail.csv",
        "results/NiBr2/se-taylor-v1/capacity-scan-gaussian-n96/results.csv",
        "results/NiBr2/se-taylor-v1/capacity-scan-gaussian-n96/metrics-detail.csv",
        "results/NiBr2/directional-metric-benchmark-capacity-scan-20260930/capacity-scan/models/capacity-scan-gaussian-n96/response_curves.json",
        "results/summaries/basis-size-comparison/CrI3.csv",
        "experiments/basis-size-comparison-20260929/results.md",
        "control/mappings/models.json",
        "control/server-files/index.json",
    ]
    checked = []
    for name in files:
        path = "projects/xdeeph/" + name
        info = task.gh_json("repos/" + repository + "/contents/" + path + "?ref=" + commit)
        if info["type"] != "file" or info["size"] > task.settings["max_file_bytes"]:
            raise SystemExit("Unexpected uploaded file: " + path)
        checked.append({"path": path, "size": info["size"], "url": info["html_url"]})
    manifest = json.loads((task.repo / "SYNC_MANIFEST.json").read_text())
    per_run = [name for name in manifest["files"] if task.per_run_result(task.workspace / name)]
    report = {"repository": repository, "commit": commit, "remote_commit_matches": True,
              "per_run_files": len(per_run), "checked_files": checked,
              "file_counts_by_material": {material: sum("/results/" + material + "/" in name
                                                    for name in per_run) for material in ("CrI3", "NiBr2")}}
    (ROOT / "control/naming/github-check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
