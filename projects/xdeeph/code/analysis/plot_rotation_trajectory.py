#!/share/lws/environments/deeph/bin/python
"""Plot a multi-element onsite spin-mixing response over one magnetic rotation."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
if not __package__:
    _sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "common").is_dir())))


import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


PROJECT = Path("/share/lws/projects/xdeeph")
ROOT = PROJECT / "results/CrI3/evaluations-v3/magnetic-onsite-circle-model-comparison"
MANIFEST = PROJECT / "results/CrI3/evaluations-v3/magnetic-onsite-circle/manifest.json"
MODELS = {"Gaussian-c6": "basis-gaussian-n576", "Bessel-c4": "basis-bessel-n384"}
MAE = {"Gaussian-c6": 8.205951e-05, "Bessel-c4": 8.321677e-05}
SE_TANGENT = {"Gaussian-c6": 2.998990640e-03, "Bessel-c4": 2.135454605e-03}
ANGLE_MARKS = (0, 90, 180, 270)
TAYLOR_OFFSETS = np.arange(-3, 4, dtype=int)
TAYLOR_DEGREE = 3
ANGLE_STEP_DEG = 5.0
FONT_CANDIDATES = (ROOT / "Hiragino Sans GB.ttc", Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"))


def load_font() -> FontProperties | None:
    for path in FONT_CANDIDATES:
        if path.is_file():
            fontManager.addfont(str(path))
            return FontProperties(fname=str(path))
    return None


def load_manifest() -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    angles = [int(record["angle_deg"]) for record in manifest["records"]]
    if angles != list(range(0, 361, 5)):
        raise RuntimeError("Expected a 0..360 degree, 5 degree circle protocol")
    if manifest["source_structure_id"] != "32_6" or manifest["target_index"] != 0:
        raise RuntimeError("Unexpected structure or target atom in circle manifest")
    return manifest


def hamiltonian_block(path: Path, target: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        pairs = handle["atom_pairs"][:]
        selected = np.flatnonzero((pairs[:, :3] == 0).all(axis=1) & (pairs[:, 3] == target) & (pairs[:, 4] == target))
        if len(selected) != 1:
            raise RuntimeError(f"Expected one target onsite edge in {path}, found {selected.tolist()}")
        edge = int(selected[0])
        start = int(handle["chunk_boundaries"][edge])
        end = int(handle["chunk_boundaries"][edge + 1])
        shape = tuple(int(value) for value in handle["chunk_shapes"][edge])
        block = np.asarray(handle["entries"][start:end]).reshape(shape)
    if block.shape != (28, 28):
        raise RuntimeError(f"Expected a 28x28 onsite block in {path}, found {block.shape}")
    return block


def load_blocks(manifest: dict, model_id: str) -> tuple[np.ndarray, np.ndarray]:
    root = ROOT / model_id / "outputs"
    paths = {path.parent.name: path for path in root.rglob("hamiltonian_pred.h5")}
    expected = {record["state_id"] for record in manifest["records"]}
    if set(paths) != expected:
        raise RuntimeError(f"{model_id}: expected {len(expected)} outputs, found {len(paths)}")
    records = manifest["records"]
    blocks = np.stack([hamiltonian_block(paths[record["state_id"]], manifest["target_index"]) for record in records])
    return np.asarray([record["angle_deg"] for record in records], dtype=float), blocks[:, :14, 14:]


def features(blocks: np.ndarray) -> np.ndarray:
    return np.column_stack((blocks.real.reshape(len(blocks), -1), blocks.imag.reshape(len(blocks), -1)))


def joint_pca(data: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    train = np.concatenate([values[:72] for values in data.values()], axis=0)
    mean = train.mean(axis=0)
    _, singular, vt = np.linalg.svd(train - mean, full_matrices=False)
    components = vt[:2]
    projected = {name: (values - mean) @ components.T for name, values in data.items()}
    explained = (singular[:2] ** 2) / np.sum(singular**2)
    return projected, explained


def _taylor_design() -> np.ndarray:
    delta_deg = TAYLOR_OFFSETS.astype(float) * ANGLE_STEP_DEG
    return np.vander(delta_deg, TAYLOR_DEGREE + 1, increasing=True)


def taylor_residual(values: np.ndarray) -> np.ndarray:
    """Periodic local cubic Taylor residual for vector or complex-scalar data."""
    base = np.asarray(values[:72])
    design = _taylor_design()
    residuals = np.empty(72, dtype=float)
    for center in range(72):
        indices = (center + TAYLOR_OFFSETS) % 72
        local = base[indices]
        coefficients = np.linalg.lstsq(design, local, rcond=None)[0]
        fitted = design @ coefficients
        fit_rms = np.sqrt(np.mean(np.abs(local - fitted) ** 2))
        response_rms = np.sqrt(np.mean(np.abs(local - base[center]) ** 2))
        residuals[center] = fit_rms / (response_rms + 1e-12)
    return residuals


def element_taylor_residual(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    median = np.empty((14, 14), dtype=float)
    maximum = np.empty((14, 14), dtype=float)
    peaks = np.empty((14, 14), dtype=int)
    for row in range(14):
        for col in range(14):
            scores = taylor_residual(blocks[:, row, col])
            median[row, col] = np.median(scores)
            maximum[row, col] = np.max(scores)
            peaks[row, col] = int(np.argmax(scores) * ANGLE_STEP_DEG)
    return median, maximum, peaks


def line_collection(points: np.ndarray, angles: np.ndarray, cmap, norm) -> LineCollection:
    segments = np.stack((points[:-1], points[1:]), axis=1)
    collection = LineCollection(segments, cmap=cmap, norm=norm, linewidth=2.4, capstyle="round")
    collection.set_array(angles[:-1])
    return collection


def write_csv(path: Path, projected: dict[str, np.ndarray], residuals: dict[str, np.ndarray], angles: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "angle_deg", "pca1", "pca2", "taylor_residual"])
        for model, values in projected.items():
            for angle, point, score in zip(angles[:72], values[:72], residuals[model]):
                writer.writerow([model, int(angle), f"{point[0]:.10e}", f"{point[1]:.10e}", f"{score:.10e}"])


def write_element_csv(path: Path, matrices: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "row", "col", "median_residual", "max_residual", "peak_angle_deg"])
        for model, (median, maximum, peaks) in matrices.items():
            for row in range(14):
                for col in range(14):
                    writer.writerow([model, row, col, f"{median[row, col]:.10e}", f"{maximum[row, col]:.10e}", int(peaks[row, col])])


def comparison_metrics(
    residuals: dict[str, np.ndarray], matrices: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    gaussian = residuals["Gaussian-c6"]
    bessel = residuals["Bessel-c4"]
    delta_log10 = np.log10((gaussian + 1e-12) / (bessel + 1e-12))
    gaussian_map = matrices["Gaussian-c6"][0]
    bessel_map = matrices["Bessel-c4"][0]
    difference = (gaussian_map - bessel_map) / (gaussian_map + bessel_map + 1e-12)
    order = np.argsort(np.abs(difference).ravel())[-5:][::-1]
    top_elements = [tuple(int(value) for value in np.unravel_index(index, difference.shape)) for index in order]
    return delta_log10, difference, top_elements


def write_comparison_csv(path: Path, angles: np.ndarray, residuals: dict[str, np.ndarray], delta_log10: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["angle_deg", "gaussian_taylor_residual", "bessel_taylor_residual", "delta_log10_residual"])
        for angle, gaussian, bessel, delta in zip(angles[:72], residuals["Gaussian-c6"], residuals["Bessel-c4"], delta_log10):
            writer.writerow([int(angle), f"{gaussian:.10e}", f"{bessel:.10e}", f"{delta:.10e}"])


def write_matrix_difference_csv(
    path: Path, matrices: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], difference: np.ndarray, top_elements: list[tuple[int, int]]
) -> None:
    top_set = set(top_elements)
    gaussian_map = matrices["Gaussian-c6"][0]
    bessel_map = matrices["Bessel-c4"][0]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "col", "gaussian_median_residual", "bessel_median_residual", "symmetric_difference", "is_top5"])
        for row in range(14):
            for col in range(14):
                writer.writerow([row, col, f"{gaussian_map[row, col]:.10e}", f"{bessel_map[row, col]:.10e}",
                                 f"{difference[row, col]:.10e}", (row, col) in top_set])


def draw(output: Path) -> dict:
    manifest = load_manifest()
    angles = np.asarray([record["angle_deg"] for record in manifest["records"]], dtype=float)
    blocks, vectors = {}, {}
    for label, model_id in MODELS.items():
        model_angles, model_blocks = load_blocks(manifest, model_id)
        if not np.array_equal(model_angles, angles):
            raise RuntimeError(f"Angle protocol mismatch for {label}")
        blocks[label] = model_blocks
        vectors[label] = features(model_blocks)
    projected, explained = joint_pca(vectors)
    residuals = {label: taylor_residual(values) for label, values in vectors.items()}
    matrices = {label: element_taylor_residual(values) for label, values in blocks.items()}
    delta_log10, matrix_difference, top_elements = comparison_metrics(residuals, matrices)

    font = load_font()
    if font:
        plt.rcParams["font.family"] = font.get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig = plt.figure(figsize=(12.6, 8.0))
    ax_pca = fig.add_axes([0.08, 0.46, 0.47, 0.31])
    ax_delta = fig.add_axes([0.08, 0.10, 0.47, 0.24])
    ax_matrix = fig.add_axes([0.66, 0.20, 0.23, 0.46])
    pca_cbar_ax = fig.add_axes([0.585, 0.50, 0.018, 0.20])
    matrix_cbar_ax = fig.add_axes([0.92, 0.20, 0.018, 0.46])
    cmap, norm = plt.get_cmap("twilight"), plt.Normalize(0, 360)
    model_colors = {"Gaussian-c6": "#0072B2", "Bessel-c4": "#D55E00"}
    marker_map = {"Gaussian-c6": "o", "Bessel-c4": "s"}

    for label in MODELS:
        points = projected[label]
        ax_pca.add_collection(line_collection(points, angles, cmap, norm))
        for angle in ANGLE_MARKS:
            idx = int(np.flatnonzero(angles == angle)[0])
            ax_pca.scatter(points[idx, 0], points[idx, 1], s=54, marker=marker_map[label], facecolor=model_colors[label], edgecolor="white", linewidth=0.8, zorder=4)
            ax_pca.annotate(f"{angle}°", (points[idx, 0], points[idx, 1]), xytext=(4, 4), textcoords="offset points", fontsize=8, color=model_colors[label])
    all_points = np.concatenate([values[:72] for values in projected.values()])
    margin = 0.08 * max(np.ptp(all_points[:, 0]), np.ptp(all_points[:, 1]))
    ax_pca.set_xlim(all_points[:, 0].min() - margin, all_points[:, 0].max() + margin)
    ax_pca.set_ylim(all_points[:, 1].min() - margin, all_points[:, 1].max() + margin)
    ax_pca.set_xlabel("主成分 1")
    ax_pca.set_ylabel("主成分 2")
    ax_pca.set_title("整体响应轨迹：两种 basis 均连续闭合")
    ax_pca.grid(alpha=0.18, linewidth=0.7)
    ax_pca.set_aspect("equal", adjustable="box")
    fig.legend(handles=[Line2D([], [], color=model_colors["Gaussian-c6"], marker="o", linestyle="None", label="Gaussian-c6"),
                        Line2D([], [], color=model_colors["Bessel-c4"], marker="s", linestyle="None", label="Bessel-c4")],
               loc="upper center", bbox_to_anchor=(0.31, 0.855), frameon=False, fontsize=8, ncol=2)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=pca_cbar_ax)
    colorbar.set_label("旋转角度（度）")
    ax_pca.text(0.01, 0.02, f"联合 PCA；前两主成分解释方差 {explained.sum() * 100:.1f}%", transform=ax_pca.transAxes, fontsize=8.5,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"})

    ax_delta.plot(angles[:72], delta_log10, color="#3A3A3A", linewidth=2.4, zorder=3)
    ax_delta.axhline(0, color="0.35", linewidth=1.2, linestyle="--", zorder=1)
    ax_delta.fill_between(angles[:72], 0, delta_log10, where=delta_log10 > 0, color="#D55E00", alpha=0.20, interpolate=True)
    ax_delta.fill_between(angles[:72], 0, delta_log10, where=delta_log10 < 0, color="#0072B2", alpha=0.20, interpolate=True)
    peak = int(np.argmax(np.abs(delta_log10)))
    peak_color = "#D55E00" if delta_log10[peak] > 0 else "#0072B2"
    ax_delta.scatter(angles[peak], delta_log10[peak], s=52, color=peak_color, edgecolor="white", linewidth=0.8, zorder=4)
    ax_delta.annotate(f"最大差异 {angles[peak]:.0f}°", (angles[peak], delta_log10[peak]), xytext=(5, 7),
                      textcoords="offset points", fontsize=8, color=peak_color)
    limit = float(np.max(np.abs(delta_log10)) * 1.28)
    ax_delta.set_ylim(-limit, limit)
    ax_delta.set_xlabel("旋转角度（度）")
    ax_delta.set_ylabel(r"$\log_{10}(R_G/R_B)$")
    ax_delta.set_title("Gaussian 与 Bessel 的局部平滑性差异")
    ax_delta.set_xlim(0, 355)
    ax_delta.grid(alpha=0.18, linewidth=0.7)
    ax_delta.text(0.02, 0.95, "正值：Bessel 残差更小\n负值：Gaussian 残差更小", transform=ax_delta.transAxes,
                  va="top", fontsize=8.5, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})

    matrix_limit = float(np.max(np.abs(matrix_difference)))
    im = ax_matrix.imshow(matrix_difference.T, origin="lower", cmap="RdBu_r", vmin=-matrix_limit, vmax=matrix_limit, aspect="equal")
    ax_matrix.set_title("不同轨道对上的 smoothness 差异")
    ax_matrix.set_xlabel("↑轨道索引")
    ax_matrix.set_ylabel("↓轨道索引")
    ax_matrix.set_xticks(range(14)); ax_matrix.set_yticks(range(14))
    ax_matrix.set_xticklabels(range(14), fontsize=7); ax_matrix.set_yticklabels(range(14), fontsize=7)
    for row, col in top_elements:
        ax_matrix.add_patch(Rectangle((row - 0.5, col - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.5))
    matrix_cbar = fig.colorbar(im, cax=matrix_cbar_ax, label=r"$(R_G-R_B)/(R_G+R_B)$")
    matrix_cbar.ax.text(0.5, 1.02, "Bessel 更平滑", transform=matrix_cbar.ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="#B2182B")
    matrix_cbar.ax.text(0.5, -0.08, "Gaussian 更平滑", transform=matrix_cbar.ax.transAxes, ha="center", va="top", fontsize=7.5, color="#2166AC")

    fig.suptitle("CrI3：Gaussian 与 Bessel 的磁矩旋转响应比较", fontsize=15, y=0.965)
    fig.text(0.5, 0.922, "结构 32_6｜目标原子 Cr(0)｜onsite 自旋混合块 $H_{\\uparrow\\downarrow} \\in \\mathbb{C}^{14\\times14}$｜固定 $|m|$｜72 个角度（每步 5°）", ha="center", fontsize=10)
    fig.text(0.5, 0.885, r"Gaussian-c6: MAE $8.206\times10^{-5}$, $SE_{\rm tangent}=2.999\times10^{-3}$ ｜ Bessel-c4: MAE $8.322\times10^{-5}$, $SE_{\rm tangent}=2.135\times10^{-3}$", ha="center", fontsize=9.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight"); fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight"); fig.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    write_csv(output.with_name(output.stem + "-data.csv"), projected, residuals, angles)
    write_element_csv(output.with_name(output.stem + "-matrix-residual.csv"), matrices)
    write_comparison_csv(output.with_name(output.stem + "-comparison.csv"), angles, residuals, delta_log10)
    write_matrix_difference_csv(output.with_name(output.stem + "-matrix-difference.csv"), matrices, matrix_difference, top_elements)
    notes = {
        "models": {label: {"model_dir": model_id, "mae": MAE[label], "se_tangent": SE_TANGENT[label]} for label, model_id in MODELS.items()},
        "protocol": {"material": "CrI3", "structure_id": "32_6", "target_atom": "Cr(0)", "angles_deg": list(range(0, 360, 5)), "closure_point": 360},
        "block": "onsite spin-mixing H_updown = rows 0:14, columns 14:28 of the 28x28 onsite block",
        "pca": {"input": "all 14x14 complex entries, concatenated real then imaginary parts", "features": 392, "explained_variance_pc1_pc2": explained.tolist(), "explained_variance_sum": float(explained.sum())},
        "taylor_residual": {"degree": TAYLOR_DEGREE, "window_points": int(len(TAYLOR_OFFSETS)), "window_offsets": TAYLOR_OFFSETS.tolist(), "window_degrees": [-15, 15], "periodic_boundary": True, "normalization": "sqrt(mean ||v-v_fit||^2) / (sqrt(mean ||v-v(theta0)||^2) + 1e-12)", "periodic_unique_points": 72},
        "element_residual": {"aggregation": "median over center angles", "matrix_shape": [14, 14], "csv": output.stem + "-matrix-residual.csv"},
        "comparison": {
            "angle_difference": {"formula": "log10((R_G + 1e-12) / (R_B + 1e-12))", "positive_means": "Bessel local residual is smaller", "positive_angle_count": int(np.count_nonzero(delta_log10 > 0)), "csv": output.stem + "-comparison.csv"},
            "matrix_difference": {"formula": "(R_G - R_B) / (R_G + R_B + 1e-12)", "positive_means": "Bessel matrix-element residual is smaller", "negative_means": "Gaussian matrix-element residual is smaller", "csv": output.stem + "-matrix-difference.csv"},
            "top_absolute_matrix_differences": [{"row": row, "col": col, "value": float(matrix_difference[row, col])} for row, col in top_elements],
        },
        "max_local_residual": {label: {"value": float(residuals[label].max()), "angle_deg": int(np.argmax(residuals[label]) * 5)} for label in MODELS},
        "closure_and_hermitian": {model_id: json.loads((ROOT / "comparison-results.json").read_text(encoding="utf-8"))["models"][{"basis-gaussian-n576": "basis-gaussian-c6", "basis-bessel-n384": "basis-bessel-c4"}[model_id]] for model_id in MODELS.values()},
    }
    output.with_name(output.stem + "-metadata.json").write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "rotation_trajectory_gaussian_vs_bessel.png")
    args = parser.parse_args()
    notes = draw(args.output)
    note_path = args.output.with_name("rotation_trajectory_notes.md")
    comparison = notes["comparison"]
    top = ", ".join(f"({item['row']}, {item['col']}): {item['value']:+.3f}" for item in comparison["top_absolute_matrix_differences"])
    positive_count = comparison["angle_difference"]["positive_angle_count"]
    note_path.write_text(f'''# Gaussian 与 Bessel 的磁矩旋转响应比较\n\n'''
        f'''- **模型**：Gaussian-c6（MAE `{MAE["Gaussian-c6"]:.6e}`，`SE_tangent` `{SE_TANGENT["Gaussian-c6"]:.6e}`）；Bessel-c4（MAE `{MAE["Bessel-c4"]:.6e}`，`SE_tangent` `{SE_TANGENT["Bessel-c4"]:.6e}`）。\n'''
        f'''- **结构与原子**：CrI3 `32_6`，目标磁性原子 Cr(0)，使用 onsite 自旋混合块 `H_updown`。\n'''
        f'''- **矩阵信息**：完整 14×14 复数 block；PCA 输入为全部元素的实部和虚部，共 392 维。\n'''
        f'''- **联合 PCA**：两个模型和全部角度共同拟合同一个 PCA 基底；轨迹使用 0° 到 355° 的 72 个唯一点，360° 作为闭合性检查点。前两主成分的近 100% 解释方差说明响应近似落在二维流形，不是 smoothness 证据。\n'''
        f'''- **局部 Taylor 残差**：每个中心角度使用 ±15° 的 7 点周期窗口，拟合三阶 Taylor 多项式；`R = sqrt(mean ||v-v_fit||²) / (sqrt(mean ||v-v(theta0)||²) + 1e-12)`。\n'''
        f'''- **角度差异**：`ΔR = log10((R_G + 1e-12)/(R_B + 1e-12))`；正值代表 Bessel residual 更小。本组数据中正值角度为 `{positive_count}/72`。\n'''
        f'''- **轨道差异**：每个矩阵元使用 median residual 的对称差值 `D = (R_G-R_B)/(R_G+R_B+1e-12)`；正值代表 Bessel 更平滑，负值代表 Gaussian 更平滑。绝对差异最大的 5 个元素为：`{top}`。\n\n'''
        f'''Taylor residual 只表示局部响应不能被三阶平滑模型解释的程度，不等同于曲率，也不直接代表预测误差或统计显著性。\n''', encoding="utf-8")
    print(args.output)
    print(note_path)


if __name__ == "__main__":
    main()
