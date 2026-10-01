"""Apply the reviewed, text-only naming changes for Basis Size Comparison."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code"
FILE_NAMES = {
    "training/submit_capacity_scan.py": "training/submit_basis_size_training.py",
    "training/submit_capacity_scan_long.py": "training/submit_basis_size_long_training.py",
    "evaluation/prepare_capacity_evaluation.py": "evaluation/prepare_basis_size_evaluation.py",
    "evaluation/submit_capacity_smoothness.py": "evaluation/submit_basis_size_smoothness.py",
    "evaluation/submit_capacity_benchmark_scores.py": "evaluation/submit_basis_size_benchmark.py",
    "evaluation/capacity_metrics.py": "evaluation/basis_size_metrics.py",
    "evaluation/capacity_infer_runtime.py": "evaluation/basis_size_infer.py",
    "analysis/analyze_capacity_pareto.py": "analysis/analyze_accuracy_smoothness_tradeoff.py",
    "analysis/sync_capacity_benchmark.py": "analysis/build_basis_size_summary.py",
    "lifecycle/experiment_lifecycle.py": "run_management/experiment_manager.py",
    "BASIS_CAPACITY_WORKFLOW.md": "BASIS_SIZE_EXPERIMENT.md",
}
PATH_NAMES = {
    "control/bindings/checkpoints.json": "control/mappings/models.json",
    "bindings/checkpoints.json": "mappings/models.json",
    "control/bindings/": "control/mappings/",
    '"bindings/': '"mappings/',
    '"bindings"': '"mappings"',
    "control/assets/inventory.json": "control/server-files/index.json",
    "control/reconcile/": "control/status-sync/",
    '"reconcile/experiments"': '"status-sync/experiments"',
    '"reconcile" /': '"status-sync" /',
    "results/summaries/capacity-scan": "results/summaries/basis-size-comparison",
    "experiments/capacity-scan-20260929/": "experiments/basis-size-comparison-20260929/",
}
SYMBOL_NAMES = {
    "CAPACITY_EXPERIMENT_TYPE": "BASIS_SIZE_EXPERIMENT_TYPE",
    "CAPACITY_HYPOTHESIS": "BASIS_SIZE_HYPOTHESIS",
    "CAPACITY_MANIFEST_RELATIVE": "BASIS_SIZE_RUN_PLAN_RELATIVE",
    "CAPACITY_GRID": "BASIS_SIZE_GRID",
    "ensure_capacity_experiment": "ensure_basis_size_experiment",
    "capacity_manifest_path": "basis_size_run_plan_path",
    "load_capacity_candidates": "load_basis_size_candidates",
    "_capacity_run_state": "_basis_size_run_state",
    "capacity_reuse": "basis_size_reuse",
    "capacity_storage_preflight": "check_storage",
    "capacity_plan": "plan_basis_size_training",
    "attach_capacity_formal_results": "attach_basis_size_results",
    "capacity_report_records": "basis_size_report_records",
    "dispatch_capacity": "submit_basis_size_training",
    "write_capacity_summary": "write_basis_size_summary",
    "capacity_figures": "basis_size_figures",
}


def wrapper(destination):
    module = destination.removesuffix(".py").replace("/", ".")
    return (f'"""Historical entrypoint; use {destination}."""\n'
            "import importlib\nimport runpy\nimport sys\nfrom pathlib import Path\n\n"
            'sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common").is_dir())))\n'
            'if __name__ == "__main__":\n'
            f'    runpy.run_module("{module}", run_name="__main__")\n'
            'else:\n'
            f'    sys.modules[__name__] = importlib.import_module("{module}")\n')


def main():
    if (ROOT / "control/naming/changes.json").exists():
        raise SystemExit("This naming update has already been applied.")
    report = {"file_renames": FILE_NAMES, "directory_renames": {},
              "weights_moved": False, "run_ids_changed": False,
              "old_entrypoints": "thin forwarding modules for submitted jobs and historical scripts"}
    moves = {
        "control/bindings": "control/mappings",
        "control/assets": "control/server-files",
        "control/reconcile": "control/status-sync",
        "experiments/capacity-scan-20260929": "experiments/basis-size-comparison-20260929",
        "results/summaries/capacity-scan": "results/summaries/basis-size-comparison",
    }
    for old, new in moves.items():
        source, target = ROOT / old, ROOT / new
        if not target.exists():
            source.rename(target)
            source.symlink_to(target.relative_to(source.parent), target_is_directory=True)
        report["directory_renames"][old] = new
    for directory, old, new in (("control/mappings", "checkpoints.json", "models.json"),
                                 ("control/server-files", "inventory.json", "index.json")):
        source, target = ROOT / directory / old, ROOT / directory / new
        if not target.exists():
            source.rename(target)
            source.symlink_to(new)
    for old, new in FILE_NAMES.items():
        source, target = CODE / old, CODE / new
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
        if old.endswith(".py"):
            source.write_text(wrapper(new))
    (CODE / "run_management/__init__.py").touch()
    replacements = {}
    for old, new in FILE_NAMES.items():
        replacements[old] = new
        if old.endswith(".py"):
            replacements[old[:-3].replace("/", ".")] = new[:-3].replace("/", ".")
            replacements[Path(old).name] = Path(new).name
    replacements.update(PATH_NAMES)
    wrapper_paths = {CODE / name for name in FILE_NAMES if name.endswith(".py")}
    paths = [path for directory in ("training", "evaluation", "analysis", "run_management", "common", "tests")
             for path in (CODE / directory).rglob("*.py")]
    paths += [ROOT / "control/github-sync" / name for name in
              ("sync.py", "assets.py", "test_assets.py", "test_sync.py", "verify.py")]
    for path in paths:
        if path in wrapper_paths or path.is_symlink():
            continue
        original = path.read_text()
        updated = original
        for old, new in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
            updated = updated.replace(old, new)
        for old, new in SYMBOL_NAMES.items():
            updated = re.sub(r"\b" + old + r"\b", new, updated)
        if updated != original:
            path.write_text(updated)
    alias_path = ROOT / "control/mappings/experiment-id-aliases.json"
    aliases = json.loads(alias_path.read_text())
    aliases.update({name: "basis-size-comparison-20260929" for name in
                   ("capacity-scan-20260929", "cri3-capacity-scan-20260929", "nibr2-capacity-scan-20260929")})
    alias_path.write_text(json.dumps(aliases, indent=2) + "\n")
    (ROOT / "control/naming/changes.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
