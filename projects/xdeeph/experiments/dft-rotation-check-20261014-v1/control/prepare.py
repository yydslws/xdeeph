"""CPU, single-process preparation; all output is confined to this experiment."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', JAX_ENABLE_X64='1',
                  PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
import sys, json, csv, hashlib, zipfile, importlib.util, subprocess
from pathlib import Path
import numpy as np

R = Path('/share/lws/projects/xdeeph')
E = Path(__file__).resolve().parent.parent
OLD = R/'experiments/smoothness-figure-20261013-v1/control/workflow.py'
NEW = R/'experiments/smoothness-hopping-bands-20261014-v1/control/workflow.py'
DEFINITION = OLD.parent/'scan-definition.json'
d = json.loads(DEFINITION.read_text())['NiBr2']
angles = list(range(0, 360, 30))

def save(name, data):
    (E/name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()

protected = [Path(d['source_graph']), Path(d['split']), DEFINITION, OLD, NEW,
             NEW.parent/'scan.sbatch', NEW.parent/'onsite-reference.json',
             R/'code/evaluation/directional_benchmark_inputs.py',
             Path('/small_file/home/deeph/xDeepH/NiBr2/train_nibr2.toml'),
             Path('/small_file/home/deeph/xDeepH/NiBr2/train_nibr2_best3.toml')]
start = {str(p): sha(p) for p in protected}
save('preservation-check.json', dict(start=start, end=None, unchanged=None,
                                    openmx_template=None, template_reason='Not found'))
print('Initial SHA256 recorded', flush=True)

# Same importlib mechanism as the hopping/bands workflow, without importing
# that workflow's unrelated energy/reservation setup or calling any Task class.
spec = importlib.util.spec_from_file_location('original_scan', OLD)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
# The old module sets OMP_NUM_THREADS=4 on import; reset before any computation.
os.environ['OMP_NUM_THREADS'] = '1'
old.st.BASE = E
old.st.CACHE = E/'tmp/unused-cache'

with zipfile.ZipFile(d['source_graph']) as z:
    idx = d['source_graph_index']
    base = old.npy(z, f'{idx}:magmom.npy').astype(np.float64)
    species = old.npy(z, f'{idx}:x.npy')
    sid = str(old.npy(z, f'{idx}:structure_id.npy').item())
    metadata_names = [n for n in z.namelist() if n.startswith('__info__:')]
assert sid == d['structure_id'] == '111' and species[0] == 28
split = json.loads(Path(d['split']).read_text())
membership = [key for key, values in split.items() if '111' in map(str, values)]
assert membership == ['validate']
assert np.array_equal(base, np.array(d['base_magmom']))

def csvout(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

(E/'magmom').mkdir(exist_ok=False)
(E/'tmp').mkdir(exist_ok=False)
moments, directions, temporary_graphs = [], [], []
for angle in angles:
    scratch = E/'tmp'/f'angle-{angle:03d}'
    graph, records = old.graph_build('NiBr2', [('direction', angle, angle)], scratch)
    with zipfile.ZipFile(graph) as z:
        m = old.npy(z, '0:magmom.npy')
    moments.append(m)
    cart = old.to_cartesian(m)
    rows = [dict(atom_0based=i, element_Z=int(species[i]), magnetic_flag=float(v[0]),
                 magnitude_muB=float(v[1]), polar_theta_deg=float(v[2]), azimuth_phi_deg=float(v[3]),
                 mx_muB=float(cart[i,0]), my_muB=float(cart[i,1]), mz_muB=float(cart[i,2]))
            for i,v in enumerate(m)]
    csvout(E/'magmom'/f'angle-{angle:03d}.csv', rows)
    directions.append(dict(angle_deg=angle, mx_muB=float(cart[0,0]), my_muB=float(cart[0,1]),
                           mz_muB=float(cart[0,2]), magnitude_muB=float(m[0,1]),
                           polar_theta_deg=float(m[0,2]), azimuth_phi_deg=float(m[0,3])))
    assert graph.resolve().is_relative_to((E/'tmp').resolve())
    temporary_graphs.append(dict(path=str(graph), bytes=graph.stat().st_size, deleted=True))
    graph.unlink()  # Only the file returned by this invocation of graph_build.
    parent = graph.parent
    while parent != E/'tmp':
        parent.rmdir()  # Empty directories created by this invocation only.
        parent = parent.parent
    print(f'angle {angle:03d} read back; own temporary graph removed', flush=True)
csvout(E/'directions.csv', directions)
moments = np.array(moments)
vectors = np.array([old.to_cartesian(m)[0] for m in moments])
units = vectors/np.linalg.norm(vectors, axis=1)[:,None]
adjacent = np.rad2deg(np.arccos(np.clip(np.sum(units*np.roll(units,-1,axis=0),axis=1),-1,1)))
zero_diff = float(np.max(np.abs(moments[0]-base)))
other_diff = float(np.max(np.abs(moments[:,1:]-base[None,1:])))
magnitude_diff = float(np.max(np.abs(moments[:,:,1]-base[None,:,1])))
norm_diff = float(max(np.max(np.abs(np.linalg.norm(old.to_cartesian(m),axis=1)-base[:,1])) for m in moments))
flag_diff = float(np.max(np.abs(moments[:,:,0]-base[None,:,0])))
checks = dict(
    source_structure_id=sid, source_graph_index=idx, split_membership=membership,
    coordinate_convention=dict(frame='Cartesian xyz', polar='theta from +z, degrees',
        azimuth='phi from +x towards +y, degrees; modulo 360; generated nonzero points use atan2 [-180,180]',
        formula='(mx,my,mz)=m*(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta))',
        lattice_role='lattice a selects great-circle tangent only; spherical angles are not lattice-relative'),
    zero_matches_original=dict(max_abs_difference=zero_diff, tolerance=1e-12, passed=zero_diff<=1e-12),
    only_atom0_direction_changes=dict(other_atoms_max_abs_difference=other_diff,
        magnitude_column_max_abs_difference=magnitude_diff, cartesian_norm_max_abs_difference_muB=norm_diff,
        magnetic_flag_max_abs_difference=flag_diff,
        passed=other_diff==0 and magnitude_diff==0 and flag_diff==0 and norm_diff<=1e-12),
    adjacent_angles=dict(includes_wrap_330_to_0=True, angles_deg=adjacent.tolist(),
        max_error_deg=float(np.max(abs(adjacent-30))), tolerance_deg=1e-9,
        passed=bool(np.max(abs(adjacent-30))<=1e-9)),
    openmx_input_spin_angle_comparison=dict(status='skipped', reason='Original OpenMX input not found; convention agreement with input cannot be confirmed'),
    temporary_graphs=temporary_graphs)
checks['all_three_passed'] = all(checks[k]['passed'] for k in ['zero_matches_original','only_atom0_direction_changes','adjacent_angles'])
save('checks.json', checks)
assert checks['all_three_passed']

queries = [
    'find /data/home/deeph/work/xDeepH/NiBr2 -maxdepth 3 -print',
    'find -L /data/home/deeph/work/xDeepH/NiBr2 -maxdepth 3 -type f',
    'find /small_file/home/deeph/xDeepH/NiBr2 -maxdepth 3 -print',
    'ls -ld /home/deeph/work/Wangzx/NiBr2 /data/home/deeph/work/Wangzx/NiBr2 /small_file/home/deeph/work/Wangzx/NiBr2',
    'command -v openmx', 'module avail 2>&1']
inventory = ['# NiBr2 structure 111 source inventory',
    '只读、限定 NiBr2 路径搜索；未遍历整个 /data。先检查 maxdepth 3 目录，再跟随 graph 软链接核对文件。',
    f'训练图（scan-definition.json 指定）：`{d["source_graph"]}`；真实路径 `{Path(d["source_graph"]).resolve()}`。',
    f'结构 ID=111，graph index={idx}，27 原子（9 Ni + 18 Br）；split `{d["split"]}` 中属于 `validate`，不属于 train/test。',
    '文件列表及查询原始输出：']
for cmd in queries:
    p = subprocess.run(['bash','-lc',cmd], cwd=R, capture_output=True, text=True)
    inventory.append(f'\n命令：`{cmd}`；exit={p.returncode}\n```text\n{p.stdout}{p.stderr}```')
inventory += ['\n## 来源证据与缺失项',
    '可访问的真实 NiBr2 目录仅有 graph/NiBr2-mag.train-HSwithM.memory.npz、train_nibr2.toml、train_nibr2_best3.toml。',
    '两份配置原文注明数据为 `/home/deeph/work/Wangzx/NiBr2/dft`（500 结构，DeepH-pack 格式，已含 MAGCAR）；data.inputs_dir 为 `/home/deeph/work/Wangzx/NiBr2`。graph_type="HSwithM"、dataset_name="NiBr2-mag"、storage_type="memory"。这是配置中的来源记录，尚无建图日志证明具体命令。',
    '上述历史路径及 /data、/small_file 的对应 Wangzx/NiBr2 路径均不存在。未找到结构 111 的 OpenMX Atoms.SpeciesAndCoordinates 输入、.scfout、.out/.std、hamiltonians.h5、overlaps.h5、MAGCAR 或原始预处理目录。未找到原始 OpenMX→DeepH 预处理配置/日志；不能据训练图反推 DFT 设置。',
    '当前 shell：command -v openmx 无结果（exit 1）；module avail 无 openmx。因此当前环境未发现可用 OpenMX，路径/版本无法确认；没有运行任何 OpenMX 程序。',
    'NPZ metadata entries:\n```text\n'+'\n'.join(metadata_names)+'\n```']
(E/'source-inventory.md').write_text('\n\n'.join(inventory)+'\n')

bandroot = NEW.parent.parent
curves = sorted(bandroot.glob('NiBr2-*-energy-curve.csv'))
assert len(curves) == 4
refs = json.loads((NEW.parent/'onsite-reference.json').read_text())
selected_refs = {model:{str(a): paths[str(a)] for a in angles}
                 for model, paths in refs.items() if model.startswith('NiBr2-')}
assert len(selected_refs) == 4
references = []
for model, paths in selected_refs.items():
    for angle, path in paths.items():
        references.append(dict(model=model, angle_deg=int(angle), onsite_path=path,
                               exists=Path(path).is_file()))
csvout(E/'model-onsite-references.csv', references)
curve_lines = []
for path in curves:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    have = {int(row['angle_deg']) for row in rows}
    assert set(angles) <= have
    curve_lines.append(f'- `{path}`：{len(rows)} 行，12 个选定角度均存在。')
report = f'''# DFT rotation preparation: NiBr2 111 / atom 0

在当前 shell 使用 `/share/lws/environments/deeph-xlafix/bin/python`（scan.sbatch 指定），CPU 单进程、数值线程数 1；未提交 Slurm 作业、未运行 DFT、未修改 HANDOFF。所有新文件仅写本实验目录。

原始输入未找到，故跳过任务三：没有生成 OpenMX 输入，也没有执行模板 diff；0 度输入的复现条件尚不能核验。原始泛函、基组、截断能、k 点、U、自旋轨道耦合、磁矩约束的原文值均未知，不能填写或从模型配置推断。原始输入自旋/轨道角度及约束开关也无法核验。详情见 source-inventory.md。

结构 111 属于验证集。三项检查全部通过，详见 checks.json。磁矩四列保持训练图语义：magnetic flag、magnitude μB、polar theta degrees、azimuth phi degrees；magmom/ 的 CSV 另加 0-based 原子号、元素 Z 和笛卡尔 mx/my/mz。磁性标记为 0 的 Br 仍保留原有非零磁矩，不归零。

磁矩角度定义在笛卡尔 xyz：极角从 +z 测量，方位角在 xy 平面从 +x 朝 +y 测量。不是相对晶格的球坐标。晶格 a 轴仅用于定义垂直于原始方向 u 的切向 t；旋转为 m(α)=|m|[u cosα+t sinα]。directions.csv 的 angle_deg 是路径参数 α，不是磁矩极角。0 度保持原图的方位角表示，其余点由原代码 atan2 给出；相差 360 度的方位角等价。

## 现有模型结果

以下逐度 CSV 已覆盖 0,30,...,330 度，按 angle_deg 取行：

{chr(10).join(curve_lines)}

这里 band_energy_eV 是同一 4×4×1 的 16 个分数 k 点 (i/4,j/4,0)，占据价带 109–288（180 态）的本征能量和再对 k 求平均；不是 DFT 自洽总能量。所有占据带 1–288 的和是另一指标，不可混用。centered_band_energy_microeV 使用原来的 360 点均值；以后 12 点比较应明确并统一去均值规则。

Onsite 原存档由 `{NEW.parent/'onsite-reference.json'}` 索引。本实验 model-onsite-references.csv 明确列出 4 个 NiBr2 模型 × 12 个角度的绝对路径及存在性（均为 smoothness-figure/tasks/ 下 `111__direction-XXX.npz`）。NPZ 的 onsite 是原子 0 的完整自旋块，unit 字段写 meV；但 hopping/bands workflow 将其与标为 eV 的块直接比较、没有乘除 1000。这存在单位标记不一致，后续需核实原始输出单位及转换记录，不能仅凭该字段自动缩放。原文件只读。

## DFT 后续格式与比较（本次仅说明）

已找到的来源配置只说明原始数据采用 DeepH-pack、含 MAGCAR，训练图类型为 HSwithM；没有找到 OpenMX→DeepH 的原始预处理配置或命令。因此无法给出经过来源核验的转换命令，后续首先需要补回结构 111 原始输入和预处理记录；不得直接套用默认泛函、基组、轨道顺序或单位。

未来需保留每个角度的 .scfout 和自洽输出，用经核实的同一预处理流程输出 hamiltonians.h5、overlaps.h5 及几何/元素/轨道元数据、MAGCAR，然后转换为与现有 HSwithM 图一致的 Hamiltonian/overlap block 表示。逐块匹配 edge_key=(Rx,Ry,Rz,i,j)、同一原子顺序、晶格/位置、Ni [0,0,0,1,1,2] 与 Br [0,0,0,1,1,2,2] 的轨道顺序（每原子空间轨道数 14/19）；不可只按文件枚举顺序比较。需要核实 i,j 的 0-based/1-based 转换、球谐基变换、全局自旋基、复数共轭及能量单位。这些要求来自现有图/解码代码，不构成已找到的历史预处理流程。

模型矩阵的比较格式可使用现有预测 HDF5 布局 atom_pairs、chunk_boundaries、chunk_shapes、entries（complex128, eV），或按同一 edge_key 的等价复数块。自旋块按 (spin_i,orbital_i,spin_j,orbital_j) 解释；原子 0 onsite 为 28×28。逐矩阵元同时区分 shape_mask（物理元素）与训练 mask，不丢弃自旋非对角块。重算 0 度须先对原始图标签和 S 作复现验证，再比较模型。

逐能带使用同一 H(R)、S(R)、Bloch 相位及全局自旋/轨道约定，在上述 16 个 k 点求广义本征问题 H(k)c=εS(k)c。现有代码参考 `{R/'code/evaluation/physical_consistency.py'}` 与 `{R/'control/energy-validation-20261009-v1/analyze_energy.py'}`（geometry/eigens），输出每角度的 eigenvalues[16,936]、k_fractional、angle_deg、单位 eV；按同一升序带号比较，明确是否作统一能量参考平移。复用训练图的 S 与使用每角度 DFT S 是不同协议，必须明确选择；不应未经检查混用。能量曲线按 hopping/bands workflow 的 ev[:,108:288].sum(1).mean() 计算。DFT 总能量不能直接与该曲线相减。

本次 graph_build 临时图逐点写到本实验 tmp/，读回 magmom 后仅删除此次生成文件及其空父目录。开始/结束 SHA256 见 preservation-check.json。
'''
(E/'report.md').write_text(report)
end = {str(p): sha(p) for p in protected}
assert start == end
save('preservation-check.json', dict(start=start, end=end, unchanged=True,
    openmx_template=None, template_reason='Not found', algorithm='SHA256'))
save('completion.json', dict(done=True, date='2026-10-14', preparation_only=True,
    python=sys.executable, execution='current shell CPU single process', slurm_submitted=False,
    dft_run=False, handoff_updated=False, angles=angles, magmom_csv_count=12,
    all_three_checks_passed=True, preservation_unchanged=True, temporary_graphs_remaining=0,
    source_input_found=False, openmx_inputs_generated=0, input_diff_check='skipped: no template',
    split='validate', openmx_availability='not found in current PATH/module avail',
    onsite_reference_files_present=all(row['exists'] for row in references),
    limitations=['Original DFT input/output and preprocessing configuration/log unavailable',
                 'OpenMX input/graph spin convention comparison skipped']))
print(json.dumps(dict(checks_passed=True, preservation_unchanged=True,
    max_adjacent_error_deg=checks['adjacent_angles']['max_error_deg'],
    final_bytes=sum(p.stat().st_size for p in E.rglob('*') if p.is_file())), indent=2))
