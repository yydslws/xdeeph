from pathlib import Path
import json,csv,hashlib,shutil
import numpy as np
E=Path(__file__).resolve().parent.parent;C=E/'control';R=E.parents[1]
load=lambda p:json.loads(Path(p).read_text())
def out(p,s):
 with Path(p).open('x') as f:f.write(s)
def save(p,v):out(p,json.dumps(v,ensure_ascii=False,indent=2))
models=load(C/'models.json');tasks=load(C/'tasks.json');defs=load(C/'scan-definition.json');pairs=load(C/'matched-models.json');mechanism=load(C/'magnitude-mechanism-v3.json');stats=list(csv.DictReader((C/'magnitude-cliff-statistics-v3.csv').open()));selections=load(C/'figure-selections-v3.json')
lines=['# 磁矩大小“跳崖”核对 v3','','结论：这是这批模型真实给出的范围外响应，不是扫描时误改了方向、其他原子或原子位置。它不是材料真实的几十 eV 能级跳变：范围外没有 DFT 对照。曲线很陡不等于数学上不连续；现有离散扫描不能证明存在真正的断点。','','## 输入和复推证据','','52 个模型 × 121 个大小点的保存磁矩全部重新读回，与原图逐值比较：只改了目标原子的第 2 列（大小），磁性标志、方向、其他原子完全相同。对主图八个模型分别记录中心附近两个点（59、61）、训练边缘两个点（20、100）、外侧平台两个点（0、120），见 magnitude-input-readback-v3.json。','','又用 CrI3-G160-short-seed42 和 NiBr2-G160-short 各复推 8 个点，均为 CPU、4 核、16G，无 GPU 请求。按原 graph_build 脚本在节点本地重建输入，逐字段读回：x、pos、lattice、edge_index、edge_attr、edge_key、label、mask 等所有物理字段保持不变，NiBr2 overlap 也保持不变。每个模型的六个中心/边缘/平台复推与旧 onsite 完全相同（最大误差 0 eV）；原始大小的 magnitude 点与 direct 点也完全相同（最大误差 0 eV，要求 ≤1e-10）。证据为各材料 cliff-input-v3.npz、cliff-reinfer-v3.npz/json、reinference-consistency-v3.json。','','作业 21872、21873 开跑前登记了 6 GiB 节点本地空间：使用旧 pilot 实测峰值 382402630 字节，按 8 点比例放大，保守计入 4 GiB 运行开销后再乘 1.5。空间不足的轮询为 90 秒。实际峰值 CrI3 443334144 字节、NiBr2 392692587 字节。此次本地证据保留并登记占用，没有删除旧文件；原有训练/排队作业没有修改。','','## 磁矩怎么进入模型','','训练 HwithM / HSwithM NPZ 的 x 中没有序号 250：CrI3 全部 980 个图、NiBr2 全部 500 个图都为零。参考结构分别有 8 个 Cr、9 个 Ni 磁性原子；不存在可以量距离的 250 节点。因此“虚拟原子到磁性原子的距离等于磁矩大小”没有图数据证据，不能用这套解释去画距离分布。配置 variables.json 确实把 250 列在 elements 中，但仅凭这个列表不能判断其保留用途。当前磁矩嵌入接口直接接收 magmom，产生方向球谐函数和大小基函数；MagneticTail 接收已有的 edge_index/edge_vec。扫描中边数和边属性不变，未发现随大小增减邻居边的证据。','','只读调用当前安装包公开的 SO3MagneticEmbedding，读取其子对象属性并检验输出，得到：','','`z = (|m| − μ) / σ`','','`g_k = exp[−(z − c_k)^2 / (2 w^2)]`','','大小使用 16 个 Gaussian，c_k 从 −3.5 到 +3.5 均匀排列，间距 0.4666667，w=0.9333333。这 16 个大小 Gaussian 与主干空间距离的 G160/B16/B20 是两套基函数，主干用 Bessel 的模型大小嵌入仍是 Gaussian。调用输出与标准化 Gaussian 计算最大误差小于 1e-12。大小直接进入独立磁性尾部，不需要借助物理原子距离。完整接口、属性、输出及中心见 magnitude-mechanism-v3.json、各材料 magnitude-embedding-v3.npz、magnitude-basis-centers-v3.csv。没有修改或解密 DeepH 源文件。','']
for mat,e in mechanism.items():
 q=e['training_quantiles_muB'];mu=e['model_magmom_mean'];sd=e['model_magmom_std'];lines.extend([f'{mat}：训练磁矩 {e["train_samples"]} 个，最小/1%/中位数/99%/最大 = '+ '/'.join(f'{q[str(k)]:.9f}' for k in [0,.01,.5,.99,1])+' μB。',f'模型使用 μ={mu:.12g} μB、σ={sd:.12g} μB；16 个中心在物理大小上覆盖 {mu-3.5*sd:.9f}–{mu+3.5*sd:.9f} μB。逐训练磁矩分布在 training-magnitude-distribution-v3.csv，不冒充虚拟节点距离。',''])
lines+=['**原因解释（推测）**：训练数据只覆盖大小标准化后的很窄一段。外推几个百分点对 NiBr2 就是几十个标准差，16 个大小基函数全部接近零，网络进入几乎没有大小特征的输入区域，于是输出同一外侧平台。这解释与实测嵌入衰减、两侧平台一致，且图的边没有改变；但尚未做网络中间层或反事实消融，不能把几十 eV 的增益归因到某一具体权重或层。','','## 整个 onsite 是否稳定','','稳定的口径很严格：`max_ij |H_ij(m) − H_ij(训练范围中点)| ≤ 0.001 eV`，比较复数元素的模，不是取块平均。中心是原 121 点扫描的第 60 点。下表给出围绕中心连续通过的**采样区间**；一个点表示当前网格只有这个点通过，不表示连续函数仅在一个点稳定。真实阈值边界没有细化复推，位于通过端点和相邻失败点之间，详细相邻点及全部 52 模型统计见 magnitude-cliff-statistics-v3.csv。','','| 材料/主图模型 | ≤1 meV 的采样区间（μB） | 训练范围内最大块元素变化（meV） | 高侧平台 >1 meV 元素占比 | 高侧最大变化（eV） | 对角元占变化平方和 |','|---|---|---:|---:|---:|---:|']
for mat in defs:
 for mid in pairs[mat]['short']+pairs[mat]['long']:
  r=next(r for r in stats if r['model']==mid and r['side']=='high');a=float(r['stable_sampled_min_muB']);b=float(r['stable_sampled_max_muB']);interval=f'{a:.9f}–{b:.9f}' if a!=b else f'{a:.9f}（仅中心点）';lines.append(f'| {mid} | {interval} | {float(r["max_training_change_meV"]):.3f} | {float(r["changed_fraction"])*100:.2f}% | {float(r["max_change_meV"])/1000:.3f} | {float(r["diagonal_squared_change_fraction"])*100:.3f}% |')
for mat,d in defs.items():
 rr=[r for r in stats if r['material']==mat];lines.extend(['',f'{mat} 训练范围为 {d["training_min_muB"]:.9f}–{d["training_max_muB"]:.9f} μB；主图没有任何一个模型的整个训练区间都满足 1 meV 稳定条件。全部模型两侧平台相对中心，变化 >1 meV 的元素占比为 {min(float(r["changed_fraction"]) for r in rr)*100:.2f}%–{max(float(r["changed_fraction"]) for r in rr)*100:.2f}%；最大变化 {max(float(r["max_change_meV"]) for r in rr)/1000:.3f} eV；对角元至少占变化平方和 {min(float(r["diagonal_squared_change_fraction"]) for r in rr)*100:.3f}%。'])
lines+=['','大白话：不是只有一个 s 元素出问题；很多非对角元也超过了 1 meV，但几十 eV 的大幅变化几乎全是对角能级移动。训练范围内“看起来平”不等于真的在 1 meV 内稳定。尤其短训练模型，训练边缘相对中心也能差几 eV，原图大纵轴把这部分压扁了。','','## 新图','','每种材料输出 main-v3、magnitude-v3、element-heatmap-supplement-v3 的 PNG（300 dpi）和 PDF；完整图注为 figure-notes-v3.md。']
out(C/'magnitude-cliff-check-v3.md','\n'.join(lines)+'\n')
notes=['# 图注 v3','','本轮只看被转动原子自己的 onsite 块。主要结论仍是：预测误差小，不自动保证响应的高阶变化小；高阶谐波也可能属于光滑响应，不能一概叫毛刺。这些 onsite 图不替代全哈密顿量或远处跃迁项的结论。原生单位 eV，作图转为 meV，验证 MAE 可换成 μeV。','','主图只保留 (a)、(b)、(c)。CrI3 为主图，NiBr2 用同一版式。','','(a) 保持 v2 选择和减均值方式。所选元素是自旋翻转项（↑↓），磁矩转动时它的复数值本来就应该在复平面上画圆；四个模型的圆在本图分辨率上完全重合。这里的重合是可视描述，不是逐位完全相同的声明。CrI3 两轴分别是 p1(m=−1)↑↓ 同一元素的实部、虚部。**NiBr2 沿用 v2：横轴为 d1(m=1)↑↓ 的实部，纵轴为 d1(m=1)↑↑ 的实部，是两个响应的正交投影，不应误称为该自旋翻转元的复平面图。**圆点是 0°，箭头是转动方向。','','(b) 横轴 1–40 阶；对每个矩阵元实/虚部分量的 360 个点做离散傅里叶变换。1–179 阶幅度为 2|F_n|/360，180 阶按 Nyquist 处理。按每模型总变化 RMS 取前一半分量，画幅度中位数和 25%–75% 带。图例在图外下方，同色水平点线表示各模型“验证误差”，已换成 meV。灰带按汇报标为“双精度数值底”：它仍是 120–180 阶合并四分位带的经验估计，不是对理论机器精度的独立标定。曲线上标的 n 是从该阶到 180 阶的幅度中位数都不高于各自高频带上四分位值的最小阶，避免偶然一阶落到底。','','(c) 行、列按 s、p、d 合并同一 l 的全部径向函数；每个列轨道格再分 ↑↑、↓↓、↑↓。先对每个复数矩阵元算“第 9 阶及以上变化 RMS ÷ 全部非零阶变化 RMS”，实/虚功率相加、Nyquist 权重正确，然后在每个轨道/自旋块里取中位数。不是先取块范数再相除。零变化元排除；四模型共用一个对数色标。↑↓只用 ↑ 行、↓ 列，不混入 ↓↑。原来的 28×28 逐元素热图单独输出为补充图。','','大小扫描单独成图，题为“训练集磁矩大小几乎不变，范围外为外推”。三列分别为四模型共同最大变化的复数矩阵元、一个 d 轨道对角元、(a) 使用的自旋翻转元；所有曲线减去各自训练范围中点的值，纵轴是“相对范围中心的变化（meV）”。非对角元同时画实部和较淡的虚部。浅色底为训练范围，不再画四次多项式拟合残差。**大小直接标准化后送入独立的 16 个 Gaussian 磁矩大小基函数，而不是通过虚拟节点距离输入。**中心参考不是原始磁矩大小，两者用于不同核对。','','范围外“跳崖”已用两材料各一个模型的 CPU 复推核验，中心、边缘、平台六点与旧值误差为 0；原始大小点与直接推理误差为 0。训练范围外没有 DFT 对照；基函数衰减与平台之间的机制解释仍标为推测。严格按整个块最大偏差 ≤1 meV 衡量，稳定采样区间远窄于训练范围；完整结果在 control/magnitude-cliff-check-v3.md。','','CrI3 主图 G160 与 B16 的 short/long 各自 basis 相同。NiBr2 主图 short 为 B20、long 为 B16，按验证 MAE 匹配；不能将这个 Bessel 对比解释为固定 basis 的纯训练长度效应。v2 的全模型、逐种子频谱汇总及固定 basis 比值仍使用原 CSV。','']
for mat in defs:
 notes+=['',f'{mat} 训练范围：{defs[mat]["training_min_muB"]:.9f}–{defs[mat]["training_max_muB"]:.9f} μB；数值底阶数：'+ '；'.join(f'{mid}: n={n}' for mid,n in selections[mat]['floor_crossings'].items())+'。']
 outnames=[f'{mat}-{name}-v3.{ext}' for name in ['main','magnitude','element-heatmap-supplement'] for ext in ['png','pdf']]
 notes+=['输出：'+ '、'.join(outnames)+'。']
out(E/'figure-notes-v3.md','\n'.join(notes)+'\n')
# Explicitly copy automatic Slurm logs to versioned filenames; no scheduler job modifications.
for mat,j in [('CrI3','21872'),('NiBr2','21873')]:
 for ext in ['out','err']:
  source=Path(f'/share/lws/slurm/cliff-{mat}-v3-{j}.{ext}');target=C/f'{mat}-cliff-{ext}-v3.log';assert not target.exists();shutil.copyfile(source,target)
from PIL import Image
figures=[]
for mat in defs:
 for name in ['main','magnitude','element-heatmap-supplement']:
  png=E/f'{mat}-{name}-v3.png';pdf=E/f'{mat}-{name}-v3.pdf';im=Image.open(png);dpi=im.info['dpi'];assert all(abs(x-300)<.01 for x in dpi);assert pdf.read_bytes().startswith(b'%PDF')
  figures.append(dict(png=str(png),pdf=str(pdf),png_size=list(im.size),dpi=list(dpi)))
save(C/'figure-validation-v3.json',figures)
# Verify every pre-existing experiment file and HANDOFF against the initial digest.
old=load(C/'preservation-start-v3.json');changed=[]
for path,h in old.items():
 p=Path(path);actual=hashlib.sha256(p.read_bytes()).hexdigest()
 if actual!=h:changed.append(path)
assert not changed,changed
save(E/'preservation-check-v3.json',dict(unchanged=True,files=len(old),changed=changed,handoff_unchanged=True,model_sources_verified_in_reinference=True,existing_jobs_not_modified=True))
save(E/'completion-v3.json',dict(done=True,models_magnitude_audited=52,reinferred_models=2,points_per_model=8,figures=figures,raw_unit='eV',stable_interval_definition='max complex element change <=1 meV; contiguous sampled component around training midpoint, no claim of exact continuous boundary',preservation_passed=True))
print('COMPLETE v3',len(old),'old files unchanged',flush=True)
