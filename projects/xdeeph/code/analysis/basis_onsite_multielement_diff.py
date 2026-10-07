#!/usr/bin/env python3
"""Visualize differences using retained predictions, elements and PCA coordinates."""
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import basis_onsite_rotation as source

PREVIOUS = source.PROJECT / 'results/summaries/basis-size-comparison/onsite-rotation-multielement'
OUT = source.PROJECT / 'results/summaries/basis-size-comparison/onsite-rotation-multielement-diff'


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source.protect()
    protected = {str(p): source.file_sha256(p) for p in PREVIOUS.iterdir() if p.is_file()}
    diagnostics = json.loads((PREVIOUS / 'diagnostics.json').read_text())
    selected = [tuple(pair) for pair in diagnostics['selected_elements']]
    assert len(selected) == 12
    selected_csv = {(int(r['row']), int(r['col'])) for r in read_csv(PREVIOUS / 'selected_elements.csv')
                    if r['selected_flag'] == 'True'}
    assert set(selected) == selected_csv
    manifest = source.source_manifest()
    angles = np.array([r['angle_deg'] for r in manifest['records']])
    assert np.array_equal(angles, np.arange(0, 361, 5))
    elements, coords = [], []
    previous_coordinates = read_csv(PREVIOUS / 'joint_trajectory.csv')
    for model in source.MODELS.values():
        paths = source.predictions(model, manifest)
        protected.update({str(p): source.file_sha256(p) for p in paths.values()})
        blocks = np.stack([source.rotation.hamiltonian_block(paths[r['state_id']], 0)[:14, 14:]
                           for r in manifest['records']]).astype(np.complex128)
        elements.append(np.column_stack([blocks[:, row, col] for row, col in selected]))
        rows = [r for r in previous_coordinates if r['model'] == model]
        assert [int(r['angle_deg']) for r in rows] == angles.tolist()
        coords.append(np.array([[float(r['pc1']), float(r['pc2'])] for r in rows]))
    elements = np.stack(elements)  # model × angle × selected element
    assert elements.shape == (2, 73, 12) and np.isfinite(elements).all()
    response = elements - elements[:, :1]
    vectors = np.concatenate((response.real, response.imag), axis=2)
    difference = np.linalg.norm(vectors[1] - vectors[0], axis=1)
    raw_complex_difference = elements[1] - elements[0]
    raw_difference = np.abs(raw_complex_difference)
    baseline_element_difference = np.abs(response[1] - response[0])
    assert np.allclose(difference**2, np.sum(baseline_element_difference**2, axis=1), atol=1e-18)
    components = np.array(diagnostics['PCA']['components'])
    for model in range(2):
        assert np.allclose(vectors[model] @ components.T, coords[model], rtol=1e-10, atol=1e-12)
    angle_rows = [{'angle_deg': int(a), 'baseline_subtracted_difference_norm': float(difference[i]),
                   'raw_difference_norm': float(np.linalg.norm(raw_complex_difference[i])),
                   'gaussian_response_norm': float(np.linalg.norm(vectors[0, i])),
                   'bessel_response_norm': float(np.linalg.norm(vectors[1, i]))}
                  for i, a in enumerate(angles)]
    write_csv(OUT / 'angle_difference.csv', angle_rows)
    element_rows = [{'row': row, 'col': col, 'angle_deg': int(a),
                     'abs_difference': float(raw_difference[i, k]),
                     'real_difference': float(raw_complex_difference[i, k].real),
                     'imag_difference': float(raw_complex_difference[i, k].imag),
                     'baseline_subtracted_abs_difference': float(baseline_element_difference[i, k])}
                    for k, (row, col) in enumerate(selected) for i, a in enumerate(angles)]
    write_csv(OUT / 'element_difference_heatmap.csv', element_rows)
    peak = int(np.argmax(difference[:72]))
    heat_peak = np.unravel_index(np.argmax(raw_difference[:72]), (72, 12))
    raw_energy = np.sum(raw_difference[:72]**2, axis=0)
    raw_order = np.argsort(raw_energy)[::-1]
    response_energy = np.sum(baseline_element_difference[:72]**2, axis=0)
    response_order = np.argsort(response_energy)[::-1]
    summary = {'selected_elements': selected, 'PCA_reused_without_refit': True,
               'PCA_explained_variance': diagnostics['PCA']['explained_variance'],
               'angle_peak': int(angles[peak]), 'baseline_difference_peak': float(difference[peak]),
               'baseline_difference_at_360': float(difference[-1]),
               'heatmap_peak': {'angle_deg': int(angles[heat_peak[0]]), 'element': selected[heat_peak[1]],
                                'abs_difference': float(raw_difference[heat_peak])},
               'raw_element_squared_difference_shares': [
                   {'element': selected[i], 'share': float(raw_energy[i]/raw_energy.sum())} for i in raw_order],
               'baseline_element_squared_difference_shares': [
                   {'element': selected[i], 'share': float(response_energy[i]/response_energy.sum())} for i in response_order],
               'angle_difference_definition': 'L2 norm of baseline-subtracted Bessel minus Gaussian 24D response',
               'heatmap_definition': 'absolute complex Bessel minus Gaussian element, without baseline subtraction',
               'units': 'original prediction units; plots show values multiplied by 1000',
               'source_hashes': protected}
    source.save_json(OUT / 'diagnostics.json', summary)
    draw(coords, angles, difference, raw_difference, selected, summary)
    raw_top = ', '.join(f"{selected[i]}（{raw_energy[i]/raw_energy.sum():.1%}）" for i in raw_order[:3])
    response_top = ', '.join(f"{selected[i]}（{response_energy[i]/response_energy.sum():.1%}）" for i in response_order[:3])
    notes = f'''# 多矩阵元旋转响应差异图

原联合 PCA 主轨迹的前两方向解释约 99.9998% 方差，但主导旋转响应很大，两模型的小差异在同一绝对尺度上不明显。因此这里保留原主轨迹，同时直接画角度差异和元素差异，不重选元素、不重拟合 PCA、不归一化单模型。

复用已有 CrI3 32_6、Cr(0)、73 个角度的两个正式 long 模型预测及原来的 12 个元素。子块是完整 onsite block[0:14,14:28]；图中 (i,j) 是子块零基索引，完整 block 位置为 (i,j+14)。

- A：直接复用已有联合 PCA 坐标。蓝色实线为高斯 160，橙色虚线为贝塞尔 12；每 30° 标记、箭头表示旋转方向，0° 是共同起点。
- B：先分别减去模型自己的 0° 元素基线，将 12 个实部和 12 个虚部拼成 24 维向量，计算 ‖v_贝塞尔(θ)−v_高斯(θ)‖₂。峰值在 {int(angles[peak])}°，原单位值为 {difference[peak]:.6e}。0° 差异按构造为零；360° 使用实际输出，未强制清零。
- C：每个角度直接取 |H_贝塞尔(i,j,θ)−H_高斯(i,j,θ)|，保留模型间的静态偏置。共享线性色标，没有逐行归一化。最亮位置为元素 {selected[heat_peak[1]]}、{int(angles[heat_peak[0]])}°，原单位值 {raw_difference[heat_peak]:.6e}。

B 和 C 的基线处理不同：B 比较“旋转引起的变化”，C 比较“该角度的原始元素值”。因此 C 在 0° 有差异而 B 为零是预期行为。图中 B/C 使用 ×10⁻³ 标度，CSV 保留未缩放数值。angle_difference.csv 额外保存原始向量差异范数用于核对；element_difference_heatmap.csv 额外保存扣除基线后的逐元素差异。

在前 72 个唯一角度上，按原始元素平方差求和，贡献最大的三项为 {raw_top}；按扣除基线后的元素平方差求和，前三项为 {response_top}。这是图内差异定位的描述性分解，细项在 diagnostics.json；不是新的正式评价指标，也不代表全 196 元素的无偏差异分布（原筛选偏向差异较大的通道）。

这张图帮助定位两模型响应差异，不能直接解释正式 DTR 谁更好。正式 se-taylor-v1 衡量 4 个结构 × 2 个局部切向方向上完整 Hamiltonian 的三阶 Taylor 拟合残差；本图仅覆盖一个结构的 12 个 onsite 元素及整圈旋转，不计算 Taylor residual，也不替代正式指标。连续差异同样可能来自幅度或相位偏差，不能据此宣称非线性或数值噪声来源。

没有训练或重新 inference。原联合图、筛选表、PCA、预测、正式 summary/DTR、checkpoint 和 HANDOFF 均未修改；源文件 hash 已检查。
'''
    (OUT / 'README.md').write_text(notes)
    source.protect()
    assert all(source.file_sha256(Path(path)) == h for path, h in protected.items())
    print(json.dumps({'peak_angle': int(angles[peak]), 'peak_difference': float(difference[peak]),
                      'raw_top_elements': [selected[i] for i in raw_order[:3]],
                      'heatmap_peak': summary['heatmap_peak'], 'output': str(OUT)}, ensure_ascii=False))


def draw(coords, angles, difference, heat, selected, diagnostics):
    font = source.rotation.load_font()
    assert font is not None
    plt.rcParams.update({'font.family': font.get_name(), 'axes.unicode_minus': False,
                         'font.size': 11, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 2, left=.065, right=.91, bottom=.13, top=.80,
                           width_ratios=[1, 1.15], height_ratios=[.82, 1.18], wspace=.32, hspace=.47)
    a = fig.add_subplot(grid[:, 0])
    b = fig.add_subplot(grid[0, 1])
    c = fig.add_subplot(grid[1, 1])
    colors = ['#1676aa', '#dc7927']
    names = ['高斯 160', '贝塞尔 12']
    for i, xy in enumerate(coords):
        a.plot(xy[:, 0], xy[:, 1], color=colors[i], lw=2.6 if i == 0 else 2,
               ls='-' if i == 0 else '--', label=names[i])
        indices = np.arange(0, 72, 6)
        a.scatter(xy[indices, 0], xy[indices, 1], s=22, marker='o' if i == 0 else 's',
                  facecolors='white' if i == 0 else colors[i], edgecolors=colors[i], zorder=3)
        for degree in (90, 180, 270):
            index = degree//5
            if i == 0:
                a.annotate(f'{degree}°', xy[index], xytext=(7, 8), textcoords='offset points', fontsize=10)
        index = 9 if i == 0 else 45
        a.annotate('', xy[index+2], xytext=xy[index-2],
                   arrowprops={'arrowstyle': '-|>', 'color': colors[i], 'lw': 2, 'mutation_scale': 17})
    a.scatter(0, 0, marker='*', s=130, color='#222222', zorder=5)
    a.annotate('0° 起点', (0, 0), xytext=(7, -24), textcoords='offset points', fontsize=11)
    a.set_aspect('equal', adjustable='datalim')
    a.margins(.17)
    a.set_xlabel('联合响应第一主方向', labelpad=10)
    a.set_ylabel('联合响应第二主方向', labelpad=10)
    a.set_title('A  主导旋转响应几乎重合', loc='left', fontsize=15, pad=15)
    a.legend(loc='upper left', frameon=False, fontsize=12)
    a.text(.02, .03, f"复用共同投影 · 前两方向解释 {sum(diagnostics['PCA_explained_variance']):.4%}",
           transform=a.transAxes, fontsize=10, color='#5c6974')
    b.plot(angles, difference*1000, color='#7256a5', lw=2.5)
    b.fill_between(angles, 0, difference*1000, color='#7256a5', alpha=.12)
    peak = int(np.argmax(difference[:72]))
    b.scatter(angles[peak], difference[peak]*1000, color='#7256a5', s=38, zorder=3)
    b.annotate(f"峰值 {int(angles[peak])}°", (angles[peak], difference[peak]*1000),
               xytext=(8, 9), textcoords='offset points', fontsize=10, color='#7256a5')
    b.set_title('B  旋转响应差异集中在哪些角度', loc='left', fontsize=15, pad=16)
    b.set_xlabel('磁矩旋转角度（度）')
    b.set_ylabel(r'差异向量范数（×$10^{-3}$）')
    b.set_xlim(0, 360)
    b.set_xticks([0, 90, 180, 270, 360])
    b.set_ylim(0, difference.max()*1000*1.23)
    b.text(.98, .07, '两模型分别扣除 0° 基线', transform=b.transAxes,
           ha='right', fontsize=10, color='#5c6974')
    image = c.imshow(heat.T*1000, origin='upper', interpolation='nearest', aspect='auto',
                     extent=[-2.5, 362.5, len(selected)-.5, -.5], vmin=0, cmap='magma')
    c.set_title('C  原始元素差异：角度 × 通道', loc='left', fontsize=15, pad=15)
    c.set_xlabel('磁矩旋转角度（度）')
    c.set_ylabel('自旋混合子块元素 (i,j)')
    c.set_xticks([0, 90, 180, 270, 360])
    c.set_yticks(np.arange(len(selected)), [f'({row},{col})' for row, col in selected])
    box = c.get_position()
    colorbar_axes = fig.add_axes([box.x1+.012, box.y0, .012, box.height])
    colorbar = fig.colorbar(image, cax=colorbar_axes)
    colorbar.set_label(r'复数元素差值的模（×$10^{-3}$）', labelpad=10)
    colorbar.ax.tick_params(labelsize=9)
    for axis in (a, b):
        axis.grid(alpha=.15)
        axis.spines[['top', 'right']].set_visible(False)
    fig.text(.065, .938, '主轨迹相近，差异发生在哪里？', fontsize=25, weight='bold')
    fig.text(.065, .872, 'CrI3 · 结构 32_6 · 铬原子 0 · 12 个位点内自旋混合元素 · 73 个角度',
             fontsize=14, color='#55636d')
    fig.text(.065, .028, 'B：扣除基线的响应差异    C：保留基线的原始差异    数值均使用原预测单位；仅作可视化，不替代正式方向残差评价。',
             fontsize=10, color='#5c6974')
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'figure_diff_main.{extension}', dpi=220, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
