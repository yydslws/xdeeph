#!/usr/bin/env python3
"""Read existing onsite predictions and create a joint, unscaled PCA display."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import basis_onsite_rotation as source

OUT = source.PROJECT / 'results/summaries/basis-size-comparison/onsite-rotation-multielement'
K = 12


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source.protect()
    manifest = source.source_manifest()
    angles = np.array([r['angle_deg'] for r in manifest['records']])
    blocks, prediction_hashes = [], {}
    for model in source.MODELS.values():
        paths = source.predictions(model, manifest)
        blocks.append(np.stack([source.rotation.hamiltonian_block(paths[r['state_id']], 0)[:14, 14:]
                                for r in manifest['records']]).astype(np.complex128))
        prediction_hashes.update({str(p): source.file_sha256(p) for p in paths.values()})
    data = np.stack(blocks)
    assert data.shape == (2, 73, 14, 14) and np.isfinite(data).all()
    unique = data[:, :72]
    amplitudes = np.sqrt(np.mean(np.abs(unique - unique.mean(axis=1, keepdims=True))**2, axis=1))
    closures = np.abs(data[:, -1] - data[:, 0])
    delta = data - data[:, :1]
    difference = np.sqrt(np.mean(np.abs(delta[0, :72] - delta[1, :72])**2, axis=0))
    # Selection-only diagnostics. These are never used as a new smoothness score.
    second = np.roll(unique, -1, axis=1) - 2*unique + np.roll(unique, 1, axis=1)
    roughness = np.sqrt(np.mean(np.abs(second)**2, axis=1)) / (amplitudes + 1e-30)
    jump = np.max(np.abs(np.roll(unique, -1, axis=1) - unique), axis=1) / (amplitudes + 1e-30)
    spectrum = np.fft.fft(unique - unique.mean(axis=1, keepdims=True), axis=1)
    frequencies = np.abs(np.fft.fftfreq(72)*72)
    power = np.abs(spectrum)**2
    high_fraction = power[:, frequencies >= 12].sum(axis=1) / (power.sum(axis=1) + 1e-30)
    amplitude_floor = .001 * float(amplitudes.max())
    eligible = ((amplitudes.min(axis=0) >= amplitude_floor) &
                np.all(closures <= np.maximum(1e-6, 1e-4*amplitudes), axis=0) &
                np.all(roughness < .1, axis=0) & np.all(jump < .5, axis=0) &
                np.all(high_fraction < .01, axis=0))
    chosen, excluded_redundant = [], []
    for flat in np.argsort(difference.ravel(), kind='stable')[::-1]:
        row, col = (int(v) for v in np.unravel_index(flat, (14, 14)))
        if not eligible[row, col]:
            continue
        if (col, row) in chosen:
            a = delta[:, :72, row, col].ravel()
            b = delta[:, :72, col, row].ravel()
            corr = abs(np.vdot(a, b)) / (np.linalg.norm(a)*np.linalg.norm(b))
            if corr > .995:
                excluded_redundant.append((row, col))
                continue
        chosen.append((row, col))
        if len(chosen) == K:
            break
    assert len(chosen) == K, 'Too few eligible elements; inspect diagnostics before changing selection'
    selected = set(chosen)
    rows = []
    for row in range(14):
        for col in range(14):
            rows.append({'row': row, 'col': col, 'amp_gaussian': amplitudes[0, row, col],
                         'amp_bessel': amplitudes[1, row, col], 'closure_gaussian': closures[0, row, col],
                         'closure_bessel': closures[1, row, col], 'model_difference': difference[row, col],
                         'selected_flag': (row, col) in selected, 'eligible_flag': bool(eligible[row, col]),
                         'roughness_gaussian': roughness[0, row, col], 'roughness_bessel': roughness[1, row, col],
                         'high_frequency_fraction_gaussian': high_fraction[0, row, col],
                         'high_frequency_fraction_bessel': high_fraction[1, row, col],
                         'selection_rank': chosen.index((row, col))+1 if (row, col) in selected else ''})
    write_csv(OUT / 'selected_elements.csv', rows)
    features = []
    for model in range(2):
        z = np.column_stack([delta[model, :, row, col] for row, col in chosen])
        features.append(np.concatenate((z.real, z.imag), axis=1))
    # Fit shared PCA to 144 unique-angle samples, so the repeated endpoint is not overweighted.
    fit = np.concatenate([f[:72] for f in features], axis=0)
    center = fit.mean(axis=0)
    _, singular, vt = np.linalg.svd(fit - center, full_matrices=False)
    components = vt[:2].copy()
    for i in range(2):
        if components[i, np.argmax(np.abs(components[i]))] < 0:
            components[i] *= -1
    explained = singular[:2]**2 / np.sum(singular**2)
    # Shared origin translation puts both zero-angle baselines at (0,0); scales are untouched.
    projected = [f @ components.T for f in features]
    combined = np.concatenate([f[:72] for f in features])
    feature_cov = np.cov(combined, rowvar=False, ddof=1)
    contributions = []
    eigenvalues = singular[:2]**2 / (len(fit)-1)
    for i, (row, col) in enumerate(chosen):
        indices = [i, i+K]
        loading = np.sum(components[:, indices]**2, axis=1)
        # Signed additive attribution of projected variance (correlations are retained).
        attribution = np.array([sum(components[p, j]*(feature_cov @ components[p])[j] for j in indices)
                                for p in range(2)])
        contributions.append({'row': row, 'col': col, 'pc1_loading_share': loading[0],
                              'pc2_loading_share': loading[1],
                              'two_pc_variance_share': float(attribution.sum()/eigenvalues.sum())})
    contributions.sort(key=lambda r: r['two_pc_variance_share'], reverse=True)
    for i, row in enumerate(contributions):
        row['rank'] = i+1
    write_csv(OUT / 'element_contributions.csv', contributions)
    trajectory_rows = []
    for model, coords in zip(source.MODELS.values(), projected):
        for angle, point in zip(angles, coords):
            trajectory_rows.append({'model': model, 'angle_deg': int(angle), 'pc1': point[0], 'pc2': point[1]})
    write_csv(OUT / 'joint_trajectory.csv', trajectory_rows)
    diagnostics = {'selected_elements': chosen, 'K': K, 'eligible_count': int(eligible.sum()),
                   'amplitude_definition': 'RMS complex deviation from angular mean over 72 unique angles',
                   'model_difference_definition': 'RMS complex difference of individually baseline-subtracted responses',
                   'amplitude_floor': amplitude_floor, 'amplitude_floor_fraction_of_largest_response': .001,
                   'closure_limit': 'max(1e-6, 1e-4*element amplitude), both models',
                   'continuity_limits': {'second_difference_over_amplitude': .1, 'max_step_over_amplitude': .5,
                                         'high_frequency_energy_fraction': .01, 'high_frequency_min_harmonic': 12},
                   'selection_order': 'descending absolute baseline-subtracted model difference; skip redundant transpose pairs',
                   'PCA': {'fit_samples': 144, 'features': 2*K, 'per_model_baseline': '0 degrees',
                           'normalization': 'none', 'mean': center.tolist(), 'components': components.tolist(),
                           'explained_variance': explained.tolist(), 'display_origin': 'shared projection of zero baseline'},
                   'max_two_pc_model_separation': float(np.max(np.linalg.norm(projected[0]-projected[1], axis=1))),
                   'diagnostic_limit': 'continuity/high-frequency checks do not establish a numerical noise floor',
                   'source': str(source.OUT), 'prediction_hashes': prediction_hashes,
                   'contribution_definition': 'sum v_j*(Cov*v)_j across real/imag channels and first two PCs, divided by their total variance'}
    source.save_json(OUT / 'diagnostics.json', diagnostics)
    draw(projected, angles, explained)
    gap = diagnostics['max_two_pc_model_separation']
    notes = f'''# 多矩阵元联合旋转轨迹

单个 onsite 元素只展示一个通道，可能漏掉其他通道中的基底差异。这里读取已有两个正式 long 模型的各 73 个预测文件，从 Cr(0) 的 28×28 onsite block 提取 H_updown = block[0:14,14:28]，扫描全部 196 个复元素。没有训练或重新 inference。

选择 {K} 个元素：{', '.join(f'({r},{c})' for r,c in chosen)}。索引为 spin-mixing 子块内的零基 row/col；完整 block 列索引需加 14。selected_elements.csv 保存全部 196 个候选，selected_flag 标出入选元素。

展示筛选先要求两个模型的角度响应幅度均不低于最大响应的 0.1%（本次 {amplitude_floor:.6e}，预测文件原单位），再检查闭合、相邻角度连续性及高频成分。通过筛选的 {int(eligible.sum())} 个候选按扣除各自 0° 基线后的两模型差异排序；转置元素的复响应相关性超过 0.995 时不重复选入。阈值和候选诊断均用于挑选展示通道，不是新 smoothness 指标。连续性检查不能证明无数值噪声，也没有把相位跳变当成不连续：近零复数的相位本就可能突变。

amp_gaussian/bessel 是前 72 个唯一角度样本相对角度均值的复数 RMS 幅度；closure 是 |H(360°)−H(0°)|；model_difference 是各自扣除 0° 基线后响应差的 RMS。筛选偏向差异较大的通道，所以本图不是全矩阵差异的无偏汇总。

每个角度将 {K} 个元素的实部和虚部拼接为 {2*K} 维实向量，先减去各模型自己的 0° 基线，再合并 144 个唯一角度样本拟合共同 PCA。没有单元素或单模型归一化；0°/360° 两点都保留在绘图和坐标 CSV 中，360° 未人为强制闭合。两轴用同一共同投影，平移使两个 0° 点位于原点，保留原始幅度尺度。

读图：蓝色实线为高斯 160，橙色虚线为贝塞尔 12；渐变与色条标示角度，箭头和四分之一圈标记显示旋转方向。两条曲线的形状和距离表示选中元素在共同二维投影中的响应关系。前两方向分别解释 {explained[0]:.3%}、{explained[1]:.3%} 方差，合计 {explained.sum():.4%}。最大投影分离为 {gap:.6e}（原预测单位）；若主图中仍近乎重合，应如实解读为共同主响应接近，而非强行放大成显著差异。剩余方向中的差异可能在二维图中不明显。

element_contributions.csv 给出每元素在两个主方向的载荷占比和联合投影方差的贡献排序；diagnostics.json 保存基线/PCA/筛选参数与源文件 hash。joint_trajectory.csv 保留 146 个二维坐标。

本图只用于可视化，不计算或替代正式 se-taylor-v1 DTR，不可由轨迹更圆或更重合推断模型整体 smoothness 更好。正式指标、原预测、checkpoint、训练图、旧 manifest 和 HANDOFF 均未修改。
'''
    (OUT / 'README.md').write_text(notes)
    source.protect()
    assert all(source.file_sha256(Path(p)) == h for p, h in prediction_hashes.items())
    print(json.dumps({'K': K, 'selected': chosen, 'explained_variance': explained.tolist(),
                      'max_projected_separation': gap, 'output': str(OUT)}, ensure_ascii=False))


def draw(projected, angles, explained):
    font = source.rotation.load_font()
    assert font is not None, 'Chinese font unavailable'
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'font.size': 12, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(13.6, 7.65))
    fig.subplots_adjust(left=.1, right=.75, bottom=.22, top=.82)
    cmaps = [LinearSegmentedColormap.from_list('gaussian_angle', ['#b2d5f1', '#317db0', '#05395c']),
             LinearSegmentedColormap.from_list('bessel_angle', ['#fbd1a0', '#de7b21', '#843008'])]
    styles = ['solid', (0, (5, 4))]
    names = ['高斯 160', '贝塞尔 12']
    colors = ['#1479b8', '#d47720']
    norm = Normalize(0, 360)
    for model, (xy, cmap, style) in enumerate(zip(projected, cmaps, styles)):
        if model == 1:
            # Draw an angle-colored dashed path without restarting dash phase at every segment.
            dense_t = np.linspace(0, 72, 721)
            dense = np.column_stack([np.interp(dense_t, np.arange(73), xy[:, k]) for k in range(2)])
            seg = np.stack([dense[:-1], dense[1:]], axis=1)
            mask = (np.arange(720) % 12) < 6
            lc = LineCollection(seg[mask], cmap=cmap, norm=norm, linewidth=2.5)
            lc.set_array((dense_t[:-1]*5)[mask])
        else:
            lc = LineCollection(np.stack([xy[:-1], xy[1:]], axis=1), cmap=cmap, norm=norm, linewidth=4)
            lc.set_array(angles[:-1])
        ax.add_collection(lc)
        for degree in (90, 180, 270):
            index = degree//5
            marker = 'o' if model == 0 else 's'
            ax.scatter(*xy[index], c=[cmap(norm(degree))], s=42, marker=marker, zorder=4)
            offset = (8, 10) if model == 0 else (8, -19)
            ax.annotate(f'{degree}°', xy[index], xytext=offset, textcoords='offset points',
                        color=colors[model], fontsize=10)
        index = (45 if model == 0 else 225)//5
        ax.annotate('', xy=xy[index+2], xytext=xy[index-2],
                    arrowprops={'arrowstyle': '-|>', 'color': cmap(norm(index*5)),
                                'lw': 2, 'mutation_scale': 18}, zorder=5)
    ax.scatter(0, 0, s=150, marker='*', color='#222222', edgecolor='white', linewidth=.7, zorder=6)
    ax.annotate('0° 共同起点', (0, 0), xytext=(12, 16), textcoords='offset points', fontsize=12,
                bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .85})
    ax.autoscale_view()
    ax.margins(.14)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel('联合响应第一主方向', labelpad=12)
    ax.set_ylabel('联合响应第二主方向', labelpad=12)
    ax.grid(alpha=.16)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.1, .935, '磁矩旋转下的多矩阵元联合响应', fontsize=24, weight='bold')
    fig.text(.1, .875, '相同旋转输入 · 扣除各自零度基线 · 共同投影保留幅度', fontsize=13, color='#53606b')
    fig.legend(handles=[Line2D([], [], color=colors[i], lw=3, ls=styles[i], label=names[i]) for i in range(2)],
               loc='upper left', bbox_to_anchor=(.77, .82), frameon=False, fontsize=14)
    fig.text(.79, .44, f'结构：32_6\n目标：铬原子 0\n子块：位点内自旋混合\n矩阵元数量：{K}\n角度：0°—360°\n步长：5°',
             linespacing=1.8, fontsize=12,
             bbox={'boxstyle': 'round,pad=.8', 'facecolor': '#f4f6f8', 'edgecolor': 'none'})
    fig.text(.79, .20, f'前两方向解释方差\n{explained.sum():.4%}\n\n实线与虚线区分模型\n渐变与箭头表示角度',
             fontsize=11, color='#53606b', linespacing=1.6)
    for i, cmap in enumerate(cmaps):
        cax = fig.add_axes([.16 + .3*i, .061, .22, .018])
        colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal',
                               ticks=[0, 90, 180, 270, 360])
        colorbar.ax.set_xticklabels(['0°', '90°', '180°', '270°', '360°'])
        colorbar.ax.tick_params(labelsize=9, length=0)
        colorbar.set_label(f'{names[i]}：旋转角度', fontsize=10, labelpad=4)
        colorbar.outline.set_visible(False)
    fig.text(.79, .075, '仅作联合响应可视化\n不替代正式方向残差评价', color='#66717b', fontsize=10, linespacing=1.6)
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'figure_main.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
