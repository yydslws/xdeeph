#!/share/lws/environments/deeph/bin/python
"""CPU-only, read-only calibration of existing se-taylor-v1 observations.

The null is independent circular complex Gaussian noise with equal variance
per selected matrix entry. It is a diagnostic model, not a measured noise law.
"""
from __future__ import annotations

import sys
from pathlib import Path
if not __package__:
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "common").is_dir())))

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import shlex
import socket
import tomllib
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone

import numpy as np

from common.paths import checkpoint_binding, input_path, project_root
from evaluation.smoothness.inputs import digest
from evaluation.smoothness.metrics import EPSILON, frobenius, taylor_residual
from evaluation.smoothness.score import masked, npy, partitions, unpack

PROTOCOL = "a0-noise-baseline-v1"
DIRECTIONS = ("tangent_1", "tangent_2")
MATCH_RTOL = 1e-6
ENV_KEYS = ("XLA_FLAGS", "JAX_ENABLE_X64", "JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES",
            "XLA_PYTHON_CLIENT_PREALLOCATE", "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "JAX_COMPILATION_CACHE_DIR", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "SLURM_JOB_ID", "SLURM_JOB_NODELIST")


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class Sources:
    """Record every scientific input consumed and verify it remains unchanged."""
    def __init__(self):
        self.hashes: dict[str, str] = {}

    def add(self, path: Path) -> Path:
        path = path.absolute()
        if str(path) not in self.hashes:
            self.hashes[str(path)] = sha256(path)
        return path

    def json(self, path: Path):
        return json.loads(self.add(path).read_text())

    def csv(self, path: Path):
        with self.add(path).open(newline="") as handle:
            return list(csv.DictReader(handle))

    def verify(self):
        for name, expected in self.hashes.items():
            if sha256(Path(name)) != expected:
                raise RuntimeError(f"Scientific source changed during analysis: {name}")


def projection(steps: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    steps = np.asarray(steps, dtype=np.float64)
    if steps.shape != (6,) or not np.all(np.isfinite(steps)) or np.any(steps == 0):
        raise ValueError("Expected six finite nonzero signed steps")
    design = np.column_stack((steps, steps**2, steps**3))
    u, singular, _ = np.linalg.svd(design, full_matrices=False)
    if np.count_nonzero(singular > singular[0] * max(design.shape) * np.finfo(float).eps) != 3:
        raise ValueError("Rank-deficient cubic design")
    p = np.eye(6) - u @ u.T
    p = (p + p.T) / 2
    ones = np.ones(6)
    factor = float(np.trace(p) + ones @ p @ ones)
    covariance = p @ (np.eye(6) + np.ones((6, 6))) @ p
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = eigenvalues[eigenvalues > 1e-10]
    if len(eigenvalues) != 3 or not np.isclose(eigenvalues.sum(), factor, rtol=1e-12):
        raise RuntimeError("Invalid residual covariance")
    return p, factor, eigenvalues


def monte_carlo(steps, entries: int, repeats: int, seed: int) -> np.ndarray:
    """Exact distribution of R/sigma for the independent isotropic complex null.

    For each temporal covariance eigenvalue, summing N independent circular
    complex entries gives chi-square(2N)/(2N). Center noise contributes 11^T.
    """
    if entries <= 0 or repeats <= 0 or seed < 0:
        raise ValueError("entries/repeats must be positive and seed nonnegative")
    _, _, eigenvalues = projection(steps)
    rng = np.random.default_rng(seed)
    energy = rng.chisquare(2 * entries, size=(repeats, 3)) / (2 * entries)
    return np.sqrt(energy @ eigenvalues)


def repeat_sigma(values: np.ndarray) -> float:
    if values.shape[0] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("Require three finite repeats")
    values = values.astype(np.complex128 if np.iscomplexobj(values) else np.float64)
    return float(np.sqrt(np.sum(np.var(values, axis=0, ddof=1), dtype=np.float64)))


def norms_match(measured, replayed) -> bool:
    return all(math.isfinite(float(b)) and math.isclose(float(a), float(b), rel_tol=MATCH_RTOL, abs_tol=0)
               for a, b in zip(measured, replayed)) and len(measured) == len(replayed)


def estimate_sigma(zero_noise: float, values=None, measured=None, replayed=None, identity_ok=False):
    if not math.isfinite(zero_noise) or zero_noise < 0:
        raise ValueError("Invalid zero-repeat norm")
    if values is not None and identity_ok and norms_match(measured, replayed):
        return repeat_sigma(values), "triplicate_sample_variance", "matched"
    reason = "raw_missing" if values is None else "identity_unverified" if not identity_ok else "raw_norm_mismatch"
    return zero_noise / np.sqrt(2), "max_difference_proxy", reason


def classification(ratio: float | None) -> str:
    if ratio is None:
        return "undefined_zero_baseline"
    return "compatible_with_noise_baseline" if ratio < 1.5 else "exceeds_noise_baseline" if ratio > 3 else "intermediate"


def signed_records(manifest, sid, direction):
    levels = manifest.get("tangent_angles_deg") or manifest["step_multipliers"]
    records = {(float(r["step_multiplier"]), int(r["sign"])): (i, r)
               for i, r in enumerate(manifest["profiles"]["perturbations"]["records"])
               if str(r["source_id"]) == sid and r["direction"] == direction}
    if len(records) != 6:
        raise ValueError(f"Incomplete signed records: {sid}/{direction}")
    ordered = [records[float(level), sign] for level in levels for sign in (-1, 1)]
    return ordered, np.array([r["sign"] * float(r["absolute_step"]) for _, r in ordered])


class Graphs:
    def __init__(self, sources):
        self.sources = sources
        self.cache = OrderedDict()

    def path(self, manifest, profile, context=None):
        original = Path(manifest["profiles"][profile]["graph_path"])
        # Relocated evaluations retain local graphs and immutable manifests.
        local = context / "inputs" / profile / "graph" / original.name if context else None
        return local if local and local.is_file() else input_path(original)

    def geometry(self, manifest, profile, index, context=None):
        path = self.path(manifest, profile, context)
        key = (str(path), index)
        if key not in self.cache:
            with zipfile.ZipFile(self.sources.add(path)) as archive:
                fields = ("edge_index", "edge_attr", "edge_key", "shape_mask", "mask")
                arrays = tuple(npy(archive, f"{index}:{f}.npy") for f in fields)
                record = manifest["profiles"][profile]["records"][index]
                if digest(npy(archive, f"{index}:magmom.npy")) != record["magmom_sha256"]:
                    raise ValueError(f"Magnetic input hash mismatch: {path}/{index}")
                sid = str(record["source_id"])
                structure = next(s for s in manifest["structures"] if str(s["structure_id"]) == sid)
                for field, value in zip(fields, arrays):
                    if digest(value) != structure["invariant_hashes"][field]:
                        raise ValueError(f"Geometry hash mismatch: {path}/{index}/{field}")
            self.cache[key] = arrays
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]


def checkpoint_identity(root, model, binding, config, metadata=None):
    """Allow registered paths or an explicitly attested historical runtime copy."""
    epoch = config.get("model", {}).get("load_model_epoch")
    if epoch != binding["checkpoint_epoch"]:
        return False, "checkpoint_epoch_mismatch"
    attested = (metadata is not None
                and metadata.get("checkpoint_sha256") == binding["checkpoint_sha256"]
                and metadata.get("checkpoint_identity") == f'{model["material"]}/{binding["model_id"]}'
                and metadata.get("protocol") == "se-taylor-v1")
    if metadata is not None and not attested:
        return False, "checkpoint_metadata_mismatch"
    checkpoint = Path(config.get("model", {}).get("model_dir", ""))
    allowed = {Path(binding["model_path"]).resolve(),
               (root/"checkpoints"/model["material"]/model["run_id"]/"model").resolve()}
    allowed.update(Path(p).resolve() for p in binding.get("aliases", []))
    if checkpoint.resolve() in allowed:
        return True, "registered_checkpoint_path_and_epoch"
    runtime = root/"tmp/runtime-models"/model["material"]/f'{binding["model_id"]}-model'
    if checkpoint == runtime and attested:
        return True, "saved_checkpoint_identity_hash_and_epoch_attest_runtime_copy"
    return False, "checkpoint_path_unverified"


def candidate_sessions(root, model, binding, mappings, sources):
    """Never mix files across inference sessions or select by mtime."""
    roots = {Path(model["result_path"]).parent}
    for key, value in mappings.get("models", {}).items():
        if key.split("#")[-1] == f'{model["material"]}/{binding["model_id"]}':
            roots.add(Path(value))
    files = set()
    for folder in roots:
        if folder.is_dir():
            files.update(folder.rglob("hamiltonian_pred.h5"))
    sessions, rejected = {}, []
    for path in sorted(files):
        context = next((p for p in path.parents if (p / "manifest.json").is_file()), None)
        session = next((p for p in path.parents if (p / "infer.toml").is_file()), None)
        if context is None or session is None:
            rejected.append({"file": str(path), "reason": "missing_manifest_or_infer_config"})
            continue
        config_path = session / "infer.toml"
        config = tomllib.loads(sources.add(config_path).read_text())
        metadata_path = context / "canonical-metadata.json"
        metadata = sources.json(metadata_path) if metadata_path.is_file() else None
        identity_ok, evidence = checkpoint_identity(root, model, binding, config, metadata)
        if not identity_ok:
            rejected.append({"file": str(path), "reason": evidence})
            continue
        profile = "zero" if "__zero-" in path.parent.name else "perturbations"
        key = (str(context), profile, str(session))
        item = sessions.setdefault(key, {"context": context, "profile": profile,
                                        "session": session, "config": config, "files": {},
                                        "checkpoint_identity_evidence": evidence})
        state = path.parent.name
        if state in item["files"] and item["files"][state] != path:
            raise ValueError(f"Ambiguous prediction within a session: {session}/{state}")
        item["files"][state] = path
    return list(sessions.values()), rejected


def historical_provenance(folder, sources):
    """Inherit literal saved settings; never infer a historical environment."""
    result = {"inference_performed": False, "float_type": "unknown", "checkpoint_epoch": "unknown",
              "XLA_FLAGS": "unknown", "environment": {}, "node": "unknown", "job_ids": [],
              "settings_sources": [], "environment_status": "saved_scripts_are_not_runtime_attestation"}
    configs = sorted(folder.rglob("infer.toml")) + sorted((folder / "jobs").rglob("config*.toml"))
    settings = []
    for path in configs:
        c = tomllib.loads(sources.add(path).read_text())
        settings.append({"path": str(path), "float_type": c.get("system", {}).get("float_type", "unknown"),
                         "checkpoint_epoch": c.get("model", {}).get("load_model_epoch", "unknown")})
    for field in ("float_type", "checkpoint_epoch"):
        values = sorted({str(c[field]) for c in settings})
        result[field] = values[0] if len(values) == 1 else values if values else "unknown"
    result["settings_sources"] = settings
    script_settings = []
    for path in sorted((folder / "jobs").rglob("*.sh")):
        lines = sources.add(path).read_text().splitlines()
        retained = [line for line in lines if any(k in line for k in ENV_KEYS) or line.startswith("#SBATCH --nodelist")]
        if retained:
            script_settings.append({"path": str(path), "literal_lines": retained})
    result["saved_script_settings"] = script_settings
    for path in sorted((folder / "jobs").rglob("*.submission.json")):
        value = sources.json(path)
        result["job_ids"].append({"path": str(path), "job_id": value.get("job_id", "unknown")})
    return result


def validate_candidate_manifest(formal, candidate, sid):
    if candidate.get("material") != formal["material"] or candidate.get("metric_version") != "se-taylor-v1":
        raise ValueError("Candidate protocol/material mismatch")
    a = next(s for s in formal["structures"] if str(s["structure_id"]) == sid)
    b = next(s for s in candidate["structures"] if str(s["structure_id"]) == sid)
    if a["invariant_hashes"] != b["invariant_hashes"] or a["target_magnetic_atom"] != b["target_magnetic_atom"]:
        raise ValueError("Candidate structural input mismatch")
    fields = ("state_id", "magmom_sha256", "absolute_step", "direction", "sign", "target_index")
    for profile in ("zero", "perturbations"):
        selected = lambda m: {r["state_id"]: tuple(r.get(f) for f in fields)
                              for r in m["profiles"][profile]["records"] if str(r["source_id"]) == sid}
        if selected(formal) != selected(candidate):
            raise ValueError("Candidate magnetic input/step mismatch")


def replay_structure(manifest, sid, point_rows, sessions, graphs, sources):
    audits, matches = [], []
    contexts = sorted({str(s["context"]) for s in sessions})
    for context_name in contexts:
        context = Path(context_name)
        zero_sessions = [s for s in sessions if s["context"] == context and s["profile"] == "zero"]
        perturb_sessions = [s for s in sessions if s["context"] == context and s["profile"] == "perturbations"]
        candidate = sources.json(context / "manifest.json")
        for zero, perturb in itertools.product(zero_sessions, perturb_sessions):
            audit = {"structure_id": sid, "context": str(context), "zero_session": str(zero["session"]),
                     "perturbation_session": str(perturb["session"]),
                     "checkpoint_identity_evidence": [zero["checkpoint_identity_evidence"], perturb["checkpoint_identity_evidence"]]}
            try:
                validate_candidate_manifest(manifest, candidate, sid)
                zrecords = [(i, r) for i, r in enumerate(candidate["profiles"]["zero"]["records"])
                            if str(r["source_id"]) == sid]
                if len(zrecords) != 3:
                    raise ValueError("Incomplete zero input records")
                zrecords.sort(key=lambda x: x[1]["name"])
                zi = zrecords[0][0]
                ei, ea, ek, sm, mask = graphs.geometry(candidate, "zero", zi, context)
                edges = partitions(ei, ea, ek)["full_canonical"]
                valid = sm & mask
                def load(item, record):
                    path = item["files"][record["state_id"]]
                    return masked(unpack(sources.add(path), sm, ek), valid, edges)
                zvalues = []
                for index, record in zrecords:
                    geometry = graphs.geometry(candidate, "zero", index, context)
                    if not all(np.array_equal(a, b) for a, b in zip((ei, ea, ek, sm, mask), geometry)):
                        raise ValueError("Zero geometries differ")
                    zvalues.append(load(zero, record))
                zvalues = np.stack(zvalues)
                noise = max(frobenius(v - zvalues[0]) for v in zvalues[1:])
                matched = True
                errors = {}
                for row in point_rows:
                    records, steps = signed_records(candidate, sid, row["direction"])
                    values = []
                    for index, record in records:
                        geometry = graphs.geometry(candidate, "perturbations", index, context)
                        if not all(np.array_equal(a, b) for a, b in zip((ei, ea, ek, sm, mask), geometry)):
                            raise ValueError("Zero/perturbed geometries differ")
                        values.append(load(perturb, record))
                    _, residual, response = taylor_residual(zvalues[0], np.stack(values), steps)
                    measured = tuple(float(row[f]) for f in ("residual_norm", "response_norm", "zero_noise_norm"))
                    replayed = (residual, response, noise)
                    matched &= norms_match(measured, replayed)
                    errors[row["direction"]] = {"replayed_R": residual, "replayed_S": response,
                                                "replayed_zero_noise_norm": noise,
                                                "relative_errors": [abs(a-b)/a if a else abs(b) for a,b in zip(measured,replayed)]}
                audit.update(status="matched" if matched else "raw_norm_mismatch", replay=errors,
                             sigma_triplicate_candidate=repeat_sigma(zvalues))
                if matched:
                    matches.append((repeat_sigma(zvalues), audit))
            except (OSError, ValueError, KeyError, StopIteration, RuntimeError, zipfile.BadZipFile) as exc:
                audit.update(status="unusable_raw", reason=str(exc))
            audits.append(audit)
    if len(matches) > 1:
        # Three-repeat estimates can differ even if rounded norms agree.
        return None, "ambiguous_matching_sessions", audits
    if matches:
        return matches[0][0], "matched", audits
    reason = "raw_missing" if not sessions else "raw_norm_mismatch" if any(a["status"] == "raw_norm_mismatch" for a in audits) else "raw_unusable_or_incomplete"
    return None, reason, audits


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(points):
    rows = []
    for key in sorted({(p["material"], p["run_id"]) for p in points}):
        group = [p for p in points if (p["material"], p["run_id"]) == key]
        first = group[0]
        ratios = [p["R_over_R_noise"] for p in group if p["R_over_R_noise"] is not None]
        rows.append({**{k: first[k] for k in ("protocol_id", "material", "stage", "basis", "run_id")},
                     "points": len(group), "median_R_over_R_noise": float(np.median(ratios)) if ratios else None,
                     "count_lt_1_5": sum(r < 1.5 for r in ratios),
                     "count_1_5_to_3": sum(1.5 <= r <= 3 for r in ratios), "count_gt_3": sum(r > 3 for r in ratios),
                     "undefined_count": len(group)-len(ratios),
                     "triplicate_points": sum(p["estimate_mode"] == "triplicate_sample_variance" for p in group),
                     "proxy_points": sum(p["estimate_mode"] == "max_difference_proxy" for p in group)})
    return rows


def make_plots(out, points, mc_cache):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for material in sorted({p["material"] for p in points}):
        selected = [p for p in points if p["material"] == material and p["R_noise"] > 0 and p["R_measured"] > 0]
        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        for mode, marker, color in (("max_difference_proxy", "o", "#3974a8"), ("triplicate_sample_variance", "s", "#bd6b32")):
            for stage, filled in (("short", True), ("long", False)):
                group = [p for p in selected if p["estimate_mode"] == mode and p["stage"] == stage]
                if group:
                    ax.scatter([p["R_noise"] for p in group], [p["R_measured"] for p in group], marker=marker,
                               facecolors=color if filled else "none", edgecolors=color, alpha=.8,
                               label=f'{stage}: {"difference proxy" if mode == "max_difference_proxy" else "triplicate variance"}')
        if selected:
            limits = [min(min(p["R_noise"], p["R_measured"]) for p in selected)*.8,
                      max(max(p["R_noise"], p["R_measured"]) for p in selected)*1.2]
            for scale, style in ((1, "-"), (1.5, "--"), (3, ":")):
                ax.plot(limits, [scale*v for v in limits], style, color="gray", label=f'R = {scale:g} R_noise')
            ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
        ax.set(title=f'{material}: measured residual vs. noise RMS baseline', xlabel="R_noise (eV)", ylabel="R_measured (eV)")
        ax.legend(fontsize=8); fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(out / f'{material}_residual_vs_noise.{extension}', dpi=180)
        plt.close(fig)
        # The actual dimension makes the conditional null extremely narrow;
        # zoom its normalized fluctuations instead of hiding them in one bin.
        keys = sorted({p["mc_case_id"] for p in selected})
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for key in keys:
            case = mc_cache[key]
            normalized = case["samples"] / np.sqrt(case["projection_factor"])
            axes[0].hist((normalized-1)*1000, bins=45, density=True, histtype="step", alpha=.8)
        axes[0].set(title="Independent isotropic complex Gaussian null", xlabel="1000 × (R_MC / R_noise − 1)", ylabel="Density")
        axes[1].hist([p["R_over_R_noise"] for p in selected], bins=20, color="#3974a8", alpha=.8)
        for x in (1,1.5,3): axes[1].axvline(x, color="gray", linestyle="--")
        axes[1].set(title=f'{material}: observed ratios', xlabel="R_measured / R_noise", ylabel="Direction points")
        fig.suptitle("Null intervals are conditional simulations, not empirical confidence intervals", fontsize=10)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(out / f'{material}_monte_carlo_distribution.{extension}', dpi=180)
        plt.close(fig)


def report_text(models, points, pilot):
    lines = ["# A0 纯噪声基线校准" + ("（试点）" if pilot else ""), "",
             "协议：`a0-noise-baseline-v1`。每个方向点使用正式 se-taylor-v1 的 R、S、零重复差值。", "",
             "| 材料 | 配置 | 预算 | R/R_noise 中位数 | <1.5 | 1.5–3 | >3 | 三重复/近似点数 |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for m in models:
        med = f'{m["median_R_over_R_noise"]:.4f}' if m["median_R_over_R_noise"] is not None else "未定义"
        lines.append(f'| {m["material"]} | {m["basis"]} | {m["stage"]} | {med} | {m["count_lt_1_5"]} | {m["count_1_5_to_3"]} | {m["count_gt_3"]} | {m["triplicate_points"]}/{m["proxy_points"]} |')
    lines += ["", "一句话结论：" + "；".join(
        f'{material} 的 {sum(p["diagnosis"] == "compatible_with_noise_baseline" for p in points if p["material"] == material)}/{sum(p["material"] == material for p in points)} 个方向点与当前噪声基线相容、{sum(p["diagnosis"] == "exceeds_noise_baseline" for p in points if p["material"] == material)} 点超出三倍基线'
        for material in sorted({p["material"] for p in points})) + "，这些结果不足以单独确认噪声来源或真实物理信号。", "",
        "## 方法与局限", "",
        "- R_noise 是 √E[R²]，不是 E[R]。中心点噪声进入六个差值，已计入 1ᵀP1。",
        "- 从实际 signed absolute_step 构造三次拟合；NiBr2 使用旋转弦长。",
        "- 原始预测只有 checkpoint、输入及 R/S/零重复范数全部匹配（相对误差≤10⁻⁶）才使用三重复样本方差；历史预测不匹配时使用正式差值近似。详见 raw_prediction_audit.json。",
        "- 近似 σ=最大零重复差值/√2；最大值选择会在独立同分布模型下使噪声尺度偏大、比值偏小。这是带偏差的诊断基线，不是保守统计界限。",
        "- 三重复不足以验证噪声独立性、方差齐性或高维元素协方差，也不足以精确估计噪声方差。",
        f'- 本次实际采用三重复估计 {sum(p["estimate_mode"] == "triplicate_sample_variance" for p in points)} 点、正式最大差值近似 {sum(p["estimate_mode"] == "max_difference_proxy" for p in points)} 点；阈值结论必须结合估计方式解释。',
        "- Monte Carlo 假设每个 canonical 有效矩阵元素为独立、等方差、圆对称复高斯噪声；不额外施加 Hermitian 块内相关。其窄分布仅反映该假设，不代表真实推理噪声的置信区间。",
        "- <1.5、1.5–3、>3 分别标记与基线相容、中间区间、超出基线，均不是显著性检验；不据此更改 DTR 排名或 Pareto。",
        "- 每模型仅四结构×两方向，两个方向共享中心与噪声估计，不能视为独立统计重复。材料分开汇报。",
        "- 不训练、不做模型推理、不修改既有正式结果；完成 A0 后停止。", ""]
    return "\n".join(lines)


def run(args):
    root = project_root()
    sources, graphs = Sources(), None
    graphs = Graphs(sources)
    summary_root = root / "results/summaries/basis-size-comparison"
    models = []
    for material in ("CrI3", "NiBr2"):
        models += sources.csv(summary_root / f'{material}.csv')
    if len(models) != 24 or len({(m["material"],m["run_id"]) for m in models}) != 24:
        raise ValueError("Expected exactly 24 official model identities")
    mechanism = sources.csv(summary_root / "short_long_mechanism_directions.csv")
    mechanism_index = {}
    for row in mechanism:
        for stage in ("short", "long"):
            key = (row["material"],row[f'{stage}_run_id'],row["structure_id"],row["direction"])
            if key in mechanism_index: raise ValueError(f'Duplicate mechanism point: {key}')
            mechanism_index[key] = (row,stage)
    if len(mechanism_index) != 192:
        raise ValueError("Expected 192 mechanism observations")
    sources.add(root / "HANDOFF.md")
    sources.add(root / "AGENTS.md")
    sources.add(root / "code/evaluation/smoothness/metrics.py")
    sources.add(root / "code/evaluation/smoothness/score.py")
    sources.add(root / "code/tests/smoothness/test_noise_baseline.py")
    sources.add(Path(__file__))
    mappings = sources.json(root / "control/mappings/evaluation-paths.json")
    sources.add(root / "control/mappings/input-paths.json")
    sources.add(root / "control/mappings/models.json")
    if args.pilot:
        args.material, args.model, args.structure = "CrI3", "capacity-scan-gaussian-n96", "20_7"
    selected = [m for m in models if (not args.material or m["material"] == args.material)
                and (not args.model or m["run_id"] == args.model)]
    if not selected: raise ValueError("Model filter selected nothing")
    filtered = bool(args.material or args.model or args.structure)
    label = args.output_tag or ("pilot" if args.pilot else "subset" if filtered else "")
    out = root / "results/summaries/a0-noise-baseline"
    experiment = root / "experiments/a0-noise-baseline"
    if label:
        out, experiment = out / label, experiment / label
    destinations = [out, experiment]
    for m in selected:
        folder = root / "results" / m["material"] / PROTOCOL / m["run_id"]
        destinations.append(folder / label if label else folder)
    for folder in destinations:
        existing = [p for p in folder.iterdir() if label or p.name not in ("pilot", "subset")] if folder.exists() else []
        if existing:
            raise FileExistsError(f"Refusing to overwrite existing analysis: {folder}")
    points, audits, model_provenance, mc_cache = [], [], [], {}
    for model in selected:
        material, run_id = model["material"], model["run_id"]
        folder = Path(model["result_path"]).parent
        result = sources.csv(folder / "results.csv")
        if len(result) != 1 or result[0]["model_id"] != run_id or result[0]["status"] != "done" or result[0]["metric_version"] != "se-taylor-v1":
            raise ValueError(f"Not a completed formal result: {material}/{run_id}")
        if sources.hashes[str((folder / "results.csv").absolute())] != model["result_sha256"]:
            raise ValueError(f"Formal result hash mismatch: {material}/{run_id}")
        manifest = sources.json(Path(model["manifest_path"]))
        if manifest["material"] != material or manifest["metric_version"] != "se-taylor-v1" or manifest["metric"]["epsilon"] != EPSILON:
            raise ValueError("Formal manifest identity mismatch")
        details = [r for r in sources.csv(folder / "metrics-detail.csv") if r["model_id"] == run_id
                   and r["partition"] == "full_canonical" and r["direction"] in DIRECTIONS]
        expected = {(str(s["structure_id"]),d) for s in manifest["structures"] for d in DIRECTIONS}
        if len(details) != 8 or len(expected) != 8 or {(r["structure_id"],r["direction"]) for r in details} != expected:
            raise ValueError("Incomplete or duplicate formal directional points")
        for row in details:
            for key in ("residual_norm", "response_norm", "zero_noise_norm", "se"):
                if not math.isfinite(float(row[key])) or float(row[key]) < 0:
                    raise ValueError(f"Invalid formal norm: {key}")
            joined, stage = mechanism_index[material,run_id,row["structure_id"],row["direction"]]
            for detail, mech in (("residual_norm","R"),("response_norm","S"),("zero_noise_norm","zero_noise"),("se","dtr")):
                if not math.isclose(float(row[detail]),float(joined[f'{stage}_{mech}']),rel_tol=2e-9,abs_tol=0):
                    raise ValueError("Formal/mechanism disagreement")
            if not math.isclose(float(row["se"]),float(row["residual_norm"])/(float(row["response_norm"])+EPSILON),rel_tol=2e-9):
                raise ValueError("Formal pointwise DTR disagreement")
        if not math.isclose(float(result[0]["se_tangent"]),np.mean([float(r["se"]) for r in details]),rel_tol=2e-9):
            raise ValueError("Formal mean DTR disagreement")
        binding = checkpoint_binding(material,run_id)
        sessions, rejected = candidate_sessions(root, model, binding, mappings, sources)
        audits.extend({"material":material,"run_id":run_id,**a} for a in rejected)
        model_provenance.append({"material":material,"run_id":run_id,"checkpoint":binding,
                                 "historical_inference":historical_provenance(folder,sources)})
        count_before = len(points)
        for sid in sorted({r["structure_id"] for r in details}):
            if args.structure and sid != args.structure: continue
            group = sorted([r for r in details if r["structure_id"] == sid],key=lambda r:r["direction"])
            sigma_direct, status, raw_audits = replay_structure(manifest,sid,group,sessions,graphs,sources)
            if not sessions and rejected:
                status = "raw_identity_unverified"
            audits.extend({"material":material,"run_id":run_id,**a} for a in raw_audits)
            zero_index = next(i for i,r in enumerate(manifest["profiles"]["zero"]["records"]) if str(r["source_id"]) == sid)
            ei,ea,ek,sm,mask = graphs.geometry(manifest,"zero",zero_index)
            edges = partitions(ei,ea,ek)["full_canonical"]
            entries = int(np.count_nonzero((sm&mask)[edges]))
            for row in group:
                _,steps = signed_records(manifest,sid,row["direction"])
                _,factor,_ = projection(steps)
                sigma = sigma_direct if sigma_direct is not None else estimate_sigma(float(row["zero_noise_norm"]))[0]
                mode = "triplicate_sample_variance" if sigma_direct is not None else "max_difference_proxy"
                case_id = hashlib.sha256(steps.tobytes()+str(entries).encode()).hexdigest()[:16]
                if case_id not in mc_cache:
                    child_seed = int.from_bytes(hashlib.sha256(f'{args.seed}:{case_id}'.encode()).digest()[:8],"little")
                    samples = monte_carlo(steps,entries,args.repeats,child_seed)
                    error = abs(float(np.mean(samples**2))-factor)
                    standard_error = float(np.std(samples**2,ddof=1)/np.sqrt(args.repeats))
                    if error > max(6*standard_error, factor*1e-8):
                        raise RuntimeError("Monte Carlo second moment verification failed")
                    mc_cache[case_id] = {"samples":samples,"projection_factor":factor,"steps":steps.tolist(),
                                         "entries":entries,"child_seed":child_seed,"second_moment_error":error,
                                         "second_moment_standard_error":standard_error}
                simulated = mc_cache[case_id]["samples"]*sigma
                baseline = sigma*np.sqrt(factor)
                measured = float(row["residual_norm"])
                ratio = measured/baseline if baseline > 0 else None
                points.append({"protocol_id":PROTOCOL,"material":material,"stage":model["stage"],
                               "basis":model["basis_type"][0].upper()+model["absolute_basis_num"],"run_id":run_id,
                               "structure_id":sid,"direction":row["direction"],"partition":"full_canonical",
                               "R_measured":measured,"S_measured":float(row["response_norm"]),"DTR_measured":float(row["se"]),
                               "zero_noise_norm":float(row["zero_noise_norm"]),"sigma":float(sigma),
                               "estimate_mode":mode,"raw_status":status,"projection_factor":factor,
                               "signed_absolute_steps":json.dumps(steps.tolist()),"complex_entries":entries,
                               "R_noise":float(baseline),"R_over_R_noise":ratio,"diagnosis":classification(ratio),
                               "mc_case_id":case_id,"mc_repeats":args.repeats,"mc_mean_R":float(np.mean(simulated)),
                               "mc_rms_R":float(np.sqrt(np.mean(simulated**2))),
                               "mc_q025_R":float(np.quantile(simulated,.025)),"mc_q50_R":float(np.quantile(simulated,.5)),
                               "mc_q975_R":float(np.quantile(simulated,.975)),
                               "formal_detail_path":str(folder/"metrics-detail.csv")})
        if len(points) == count_before:
            raise ValueError(f"Structure filter selected nothing for {material}/{run_id}")
        print(json.dumps({"material":material,"run_id":run_id,"analyzed_points":len(points)-count_before,
                          "raw_sessions":len(sessions)},ensure_ascii=False),flush=True)
    summaries = summary_rows(points)
    unique = {(p["material"],p["run_id"],p["structure_id"],p["direction"]) for p in points}
    if len(unique) != len(points) or (not filtered and (len(points)!=192 or len(summaries)!=24 or any(s["points"]!=8 for s in summaries))):
        raise RuntimeError("Analysis coverage verification failed")
    sources.verify()
    out.mkdir(parents=True,exist_ok=True)
    experiment.mkdir(parents=True,exist_ok=True)
    write_csv(out/"points.csv",points)
    write_csv(out/"models.csv",summaries)
    write_json(out/"raw_prediction_audit.json",audits)
    for case_id,case in mc_cache.items():
        rows = [{"trial":i,"R_over_sigma":float(value)} for i,value in enumerate(case["samples"])]
        write_csv(out/"monte_carlo"/f'{case_id}.csv',rows)
    analysis_meta = {"protocol_id":PROTOCOL,"source_protocol":"se-taylor-v1","seed":args.seed,"repeats":args.repeats,
                     "completed_utc":datetime.now(timezone.utc).isoformat(),"execution":"CPU NumPy; no model inference",
                     "node":socket.gethostname(),"job_id":os.getenv("SLURM_JOB_ID","not_a_slurm_job"),
                     "analysis_float_type":"float64 / complex128; raw metric replay preserves stored dtype",
                     "analysis_environment":{k:os.getenv(k,"unset") for k in ENV_KEYS},
                     "python":sys.version,"numpy":np.__version__,"platform":platform.platform(),
                     "command":sys.argv,"models":model_provenance,"source_sha256":sources.hashes,
                     "monte_carlo_cases":{k:{a:b for a,b in v.items() if a!="samples"} for k,v in mc_cache.items()},
                     "coverage":{"models":len(summaries),"unique_points":len(unique),"filtered":filtered},
                     "source_integrity":"all consumed inputs rehashed and unchanged before output"}
    write_json(out/"provenance.json",analysis_meta)
    for model in selected:
        group = [p for p in points if p["material"]==model["material"] and p["run_id"]==model["run_id"]]
        folder = root/"results"/model["material"]/PROTOCOL/model["run_id"]
        if label: folder /= label
        write_csv(folder/"points.csv",group)
        write_csv(folder/"results.csv",[s for s in summaries if s["material"]==model["material"] and s["run_id"]==model["run_id"]])
        write_json(folder/"provenance.json",{"protocol_id":PROTOCOL,"summary_provenance":str(out/"provenance.json"),
                                            "summary_provenance_sha256":sha256(out/"provenance.json"),
                                            "formal_detail_sha256":sources.hashes[group[0]["formal_detail_path"]]})
    make_plots(out,points,mc_cache)
    report = report_text(summaries,points,args.pilot)
    for path in (out/"results.md",experiment/"results.md"):
        with path.open("x") as handle: handle.write(report)
    readme = "\n".join(["# A0 noise baseline", "", "Purpose: calibrate existing DTR against a conditional independent Gaussian noise baseline.",
                         f'Protocol: `{PROTOCOL}`; source: `se-taylor-v1`; seed={args.seed}; repetitions={args.repeats}.',
                         "No training, model inference, data cleanup, or changes to existing results.",
                         "First validate CrI3 G96 short / 20_7, then run all 24 models automatically after checks pass.",
                         "", "Commands (project root):", "```bash",
                         "/share/lws/environments/deeph/bin/python code/tests/smoothness/test_noise_baseline.py",
                         "/share/lws/environments/deeph/bin/python code/evaluation/smoothness/noise_baseline.py --pilot",
                         "/share/lws/environments/deeph/bin/python code/evaluation/smoothness/noise_baseline.py",
                         "```", "", "Outputs are exclusive-create; reruns refuse to overwrite existing artifacts.",
                         "Use --material, --model, --structure for a filtered analysis (written under subset/).",
                         "Use --output-tag NAME for a separate revision; previously generated artifacts remain preserved.",
                         "Actual invocation: `" + shlex.join([sys.executable, *sys.argv]) + "`.",
                         "Raw predictions are evaluated within coherent inference sessions, never selected by file mtime.",
                         "Monte Carlo uses the exact weighted chi-square representation of projected isotropic complex noise.",
                         "Intervals are conditional null distributions, not empirical confidence intervals.",
                         "", "Models:", *[f'- {m["material"]}/{m["run_id"]}' for m in selected], ""])
    with (experiment/"README.md").open("x") as handle: handle.write(readme)
    sources.verify()
    write_json(out/"acceptance.json",{"status":"passed","models":len(summaries),"unique_points":len(unique),
                                      "formal_sources_unchanged":True,"raw_match_rtol":MATCH_RTOL,
                                      "monte_carlo_second_moments_checked":True,"next_task_started":False})
    print(json.dumps({"status":"passed","models":len(summaries),"points":len(points),"output":str(out)},ensure_ascii=False),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material",choices=("CrI3","NiBr2"))
    parser.add_argument("--model",help="Exact official run_id")
    parser.add_argument("--structure",help="Exact structure_id")
    parser.add_argument("--pilot",action="store_true",help="CrI3 G96 short / 20_7; writes separate pilot artifacts")
    parser.add_argument("--output-tag",help="Write a separate named revision without overwriting previous artifacts")
    parser.add_argument("--repeats",type=int,default=10000)
    parser.add_argument("--seed",type=int,default=20261008)
    args = parser.parse_args()
    if args.repeats < 100 or args.seed < 0: parser.error("Require repeats >=100 and seed >=0")
    if args.output_tag and (not args.output_tag.replace("-", "").replace("_", "").isalnum() or args.output_tag in ("pilot", "subset")):
        parser.error("output-tag must be an alphanumeric revision name (hyphen/underscore allowed), excluding pilot/subset")
    run(args)


if __name__ == "__main__":
    main()
