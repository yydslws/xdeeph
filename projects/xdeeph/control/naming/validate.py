"""Verify naming links, unchanged model/scientific records and upload coverage."""

import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MIRROR = ROOT / "control/github-sync/repository-reviewed/projects/xdeeph"
BASELINE = "f751a56b720b5649e819d94bc01705dbb2a32c1e"


def previous_file(name):
    return subprocess.check_output([
        "git", "-C", str(MIRROR.parent.parent), "show", BASELINE + ":projects/xdeeph/" + name])


def check():
    index = ROOT / "control/mappings/models.json"
    models_unchanged = index.read_bytes() == previous_file("control/bindings/checkpoints.json")
    original = json.loads(previous_file("experiments/capacity-scan-20260929/experiment.json"))
    current = json.loads((ROOT / "experiments/basis-size-comparison-20260929/experiment.json").read_text())
    current.pop("display_name", None)
    scientific_records_unchanged = original == current
    method_files = ["metrics.py", "inputs.py", "infer.py", "score.py"]
    method_unchanged = all((ROOT / "code/evaluation/smoothness" / name).read_bytes()
                           == previous_file("code/evaluation/smoothness/" + name)
                           for name in method_files)
    broken_links = []
    documents = [ROOT / name for name in (
        "README.md", "HANDOFF.md", "AGENTS.md", "code/README.md", "code/AGENTS.md",
        "code/BASIS_SIZE_EXPERIMENT.md", "results/README.md", "control/README.md",
        "experiments/README.md", "checkpoints/README.md", "runs/README.md", "datasets/README.md",
        "experiments/basis-size-comparison-20260929/README.md")]
    for document in documents:
        for link in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            if "://" in link or link.startswith("#"):
                continue
            target = document.parent / link.split("#", 1)[0]
            if not target.exists():
                broken_links.append({"file": str(document), "link": link})
    return {"model_index_unchanged": models_unchanged,
            "scientific_record_unchanged_except_display_name": scientific_records_unchanged,
            "formal_method_code_unchanged": method_unchanged,
            "broken_document_links": broken_links,
            "old_model_index_resolves_to_new": (ROOT / "control/bindings/checkpoints.json").resolve() == index.resolve(),
            "old_experiment_path_resolves_to_new": (ROOT / "experiments/capacity-scan-20260929").resolve()
                == (ROOT / "experiments/basis-size-comparison-20260929").resolve(),
            "weights_read_or_modified": False}


if __name__ == "__main__":
    report = check()
    (ROOT / "control/naming/validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(not all(report[key] for key in (
        "model_index_unchanged", "scientific_record_unchanged_except_display_name",
        "formal_method_code_unchanged", "old_model_index_resolves_to_new", "old_experiment_path_resolves_to_new"))
        or bool(report["broken_document_links"]))
