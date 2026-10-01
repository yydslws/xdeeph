"""Check existing basis size summaries against individual formal measurements."""

import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from evaluation.basis_size_metrics import finite, formal_summary


def check():
    checked, issues, missing = [], [], []
    for material in ("CrI3", "NiBr2"):
        summary = ROOT / "results/summaries/basis-size-comparison" / (material + ".json")
        for row in json.loads(summary.read_text())["rows"]:
            if row["experiment_type"] != "basis_capacity_scan":
                continue
            identity = {"material": material, "run_id": row["run_id"]}
            value = finite(row.get("directional_taylor_residual_mean"))
            if value is None:
                missing.append(identity)
                continue
            result_path = Path(row["result_path"])
            formal = formal_summary(result_path.parent, row["run_id"])
            detail_path = result_path.with_name("metrics-detail.csv")
            with detail_path.open(newline="") as handle:
                details = [r for r in csv.DictReader(handle)
                           if r["model_id"] == row["run_id"]
                           and r["partition"] == "full_canonical"
                           and r["direction"] in {"tangent_1", "tangent_2"}]
            entry = {**identity, "summary_mean": value, "per_run_mean": formal.get("mean"),
                     "detail_rows": len(details), "result_path": str(result_path),
                     "detail_path": str(detail_path)}
            if len(details) == 8 and all(finite(r["se"]) is not None for r in details):
                entry["recomputed_mean"] = mean(float(r["se"]) for r in details)
            else:
                issues.append({**identity, "reason": "incomplete tangent detail coverage"})
            for key, measurement in (("per_run_mean", formal.get("mean")),
                                     ("recomputed_mean", entry.get("recomputed_mean"))):
                if measurement is None or not math.isclose(value, measurement, rel_tol=1e-8, abs_tol=1e-12):
                    issues.append({**identity, "reason": key + " differs from summary", **entry})
            for stat in ("median", "p90", "worst"):
                reported = finite(row.get("directional_taylor_residual_" + stat))
                actual = formal.get(stat)
                if reported is None or actual is None or not math.isclose(reported, actual, rel_tol=1e-8, abs_tol=1e-12):
                    issues.append({**identity, "reason": stat + " differs from per-run measurements"})
            checked.append(entry)
    return {"checked": checked, "missing": missing, "issues": issues,
            "measurement_files_modified": False,
            "comparison_tolerance": "1e-8 relative / 1e-12 absolute for serialized CSV precision"}


if __name__ == "__main__":
    report = check()
    path = ROOT / "control/naming/result-check.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checked": len(report["checked"]), "missing": len(report["missing"]),
                      "issues": report["issues"], "report": str(path)}, indent=2))
    raise SystemExit(bool(report["issues"]))
