"""Publish scalar summaries of the authorized scan; no inference imports."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import csv
import hashlib
import json
import shutil
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
E=Path(__file__).resolve().parents[1]
O=E/'supplementary/magnitude264-scan'
os.environ['MPLCONFIGDIR']=str(E/'supplementary/matplotlib-cache')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    models=['NiBr2-G96-long','NiBr2-B20-long'];completed=[];pending=[];hashes={}
    for model in models:
        root=O/model
        comp=root/'completion.json'
        if not comp.exists() or not json.loads(comp.read_text()).get('done'):
            pending.append(model);continue
        p=root/'statistics.json';raw=p.read_bytes();hashes[str(p)]=hashlib.sha256(raw).hexdigest();d=json.loads(raw)
        assert len(d['rows'])==22 and sum(r['kind']=='grid' for r in d['rows'])==21
        assert abs(d['original_control_energy_difference_eV'])<=1e-8
        assert json.loads((root/'protection/sha256-after.json').read_text())['all_unchanged']
        assert json.loads((root/'run/receipt.json').read_text())['scratch_deleted']
        csvrows=[]
        for r in d['rows']:
            row={k:v for k,v in r.items() if k!='all_Ni_d_scalars_eV'}
            for atom,v in r['all_Ni_d_scalars_eV'].items():row['Ni'+atom+'_d_scalar_eV']=v
            csvrows.append(row)
        with (root/'scan.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
        completed.append(d)
    if completed:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,len(completed),figsize=(6*len(completed),8),squeeze=False,layout='constrained')
        for j,d in enumerate(completed):
            grid=[r for r in d['rows'] if r['kind']=='grid'];original=d['rows'][0]
            x=[r['magnitude_muB'] for r in grid]
            axes[0,j].plot(x,[r['target_Ni_d_scalar_eV'] for r in grid],'o-',label='Target Ni d scalar',ms=4)
            axes[0,j].plot(x,[r['mean_Ni_d_scalar_eV'] for r in grid],'s--',label='Mean over 9 Ni',ms=3)
            axes[0,j].scatter([original['magnitude_muB']],[original['target_Ni_d_scalar_eV']],marker='*',s=130,c='red',label='Original 264')
            axes[1,j].plot(x,[r['pair_107_to_264_relax_eV'] for r in grid],'o-',label='E_band(264) - E_frozen(107->264)',ms=4)
            axes[1,j].axhline(d['DFT_original_pair_relax_eV'],color='green',ls='--',label='Original DFT relaxation')
            axes[1,j].scatter([original['magnitude_muB']],[original['pair_107_to_264_relax_eV']],marker='*',s=130,c='red',label='Original 264')
            axes[0,j].set_title(d['model'])
            axes[0,j].set_ylabel('Onsite spin-independent Ni d scalar (eV)')
            axes[1,j].set_ylabel('Band energy with fixed offset (eV)')
            for ax in axes[:,j]:
                ax.axvline(d['training_lower_muB'],color='black',ls=':',label='Training minimum')
                ax.set_xlabel('Atom 5 magnitude (mu_B)');ax.grid(alpha=.2);ax.legend(fontsize=8)
                ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        fig.savefig(O/'magnitude264-curves.png',dpi=180);fig.savefig(O/'magnitude264-curves.pdf');plt.close(fig)
        # Explicit absolute full-band curve, besides the fixed-offset energy in the main figure.
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for d in completed:
            grid=[r for r in d['rows'] if r['kind']=='grid'];x=[r['magnitude_muB'] for r in grid]
            axes[0].plot(x,[r['band_energy_eV'] for r in grid],'o-',ms=3,label=d['model'])
            axes[1].plot(x,[r['energy_minus_original_eV'] for r in grid],'o-',ms=3,label=d['model'])
        for ax in axes:
            ax.axvline(completed[0]['training_lower_muB'],color='black',ls=':');ax.grid(alpha=.2);ax.legend(fontsize=8)
            ax.set_xlabel('Atom 5 magnitude (mu_B)');ax.ticklabel_format(axis='x',style='plain',useOffset=False)
        axes[0].set_ylabel('Absolute occupied band energy (eV)');axes[1].set_ylabel('Band energy - original 264 (eV)')
        fig.savefig(O/'magnitude264-band-energy.png',dpi=180);fig.savefig(O/'magnitude264-band-energy.pdf');plt.close(fig)
    text='\n\n### 追加诊断：264单原子磁矩大小干预扫描\n\n'
    text+='本次依用户新授权实际重新推理、重新计算模型能带；范围是原配对的G96-long与B20-long两个模型，每模型21点加1个原值复现控制。事后amendment见control/predeclared.md，不改变原预设判读，不修改原500对数据、DFT或运行作业。CPU/fp64/complex128/bs=1，所有磁矩输入为float64，固定方向、磁性标志、几何、S及其它大小；逐点实际序列化输入已读回核对。\n\n'
    text+='只改变264第5号Ni（0起始）的大小；训练下界1.3788100481033325 μB，21点区间[1.3768100481033325,1.3808100481033325]，步长0.0002 μB。目标Ni d标量采用d=9:14的h0对Sdd投影，另存全部9个Ni标量。能量为8×8×1、288电子全占据带求和；全部原始H仅节点本地保存，统计和来源哈希通过后清理本次scratch，路径/大小/SHA256保留于各run/receipt.json。\n\n'
    text+='| 模型 | 原值控制ΔE(eV) | 原relax(eV) | 截断到下界的relax(eV) | 原DFT relax(eV) | 截断/DFT | 截断−DFT(eV) | 是否回到同量级 |\n|---|---|---|---|---|---|---|---|\n'
    for d in completed:
        vals=[d['original_control_energy_difference_eV'],d['original_pair_relax_eV'],d['clipped_pair_relax_eV'],d['DFT_original_pair_relax_eV'],d['clipped_to_DFT_ratio'],d['clipped_minus_DFT_eV']]
        text+='| '+' | '.join([d['model'],*[f'{v:.9g}' for v in vals],'是（0.5–2倍）' if d['same_order_as_original_DFT'] else '否'])+' |\n'
    for model in pending:text+='| '+model+' | 尚未完成 | NA | NA | 3.60467794 | NA | NA | 待定 |\n'
    for d in completed:
        grid=[r for r in d['rows'] if r['kind']=='grid'];clipped=grid[10];original=d['rows'][0]
        maxjump=max(abs(grid[i+1]['band_energy_eV']-grid[i]['band_energy_eV']) for i in range(20))
        text+='\n'+d['model']+'：截断使完整能带能量变化 '+f'{clipped["energy_minus_original_eV"]:.9g}'+' eV，目标Ni d标量变化 '+f'{clipped["target_scalar_minus_original_eV"]:.9g}'+' eV；扫描能量范围 '+f'{min(r["band_energy_eV"] for r in grid):.9g} 至 {max(r["band_energy_eV"] for r in grid):.9g}'+' eV，最大相邻步长能量变化 '+f'{maxjump:.9g}'+' eV；最小真实全局带隙 '+f'{min(r["full_global_gap_eV"] for r in d["rows"]):.9g}'+' eV。\n'
    if len(completed)==2:
        removed=[1-abs(d['clipped_minus_DFT_eV'])/abs(d['original_pair_relax_eV']-d['DFT_original_pair_relax_eV']) for d in completed]
        text+='\n**结果判读：两个模型截断后均回到原DFT relax的同一量级（分别为 '+', '.join(f"{d['clipped_to_DFT_ratio']:.3f}倍" for d in completed)+'）。** 仅增加该Ni大小0.000570058823 μB，便消除了相对原DFT异常差的 '+', '.join(f'{100*v:.2f}%' for v in removed)+'；因此，在这两个模型和该构型上，这个单一大小输入干预足以消除绝大部分能量异常。目标Ni d标量和其余Ni均值随之改变，不能把全胞能量变化全归于目标原子局部块。经验训练下界不是模型已知的开关；21点曲线只描述急剧而有限的响应，不证明边界处存在数学不连续，也不外推到其它构型。\n'
    if completed:
        text+='\n![264磁矩大小扫描：Ni d标量及固定能量偏移后的能带曲线]('+str(O/'magnitude264-curves.png')+')\n\n'
        text+='![264绝对能带能量及相对原值变化]('+str(O/'magnitude264-band-energy.png')+')\n\n'
    text+='107→264冻结场保持107的场幅，仅转到264的方向；本次方向不变，故冻结H及能量严格不变，截断后的relax用新完整264能量减原已保存冻结能量。**对照DFT的3.60468 eV仍对应原始264大小；没有修改大小后的DFT。** 干预回落只能支持模型在此输入对该大小敏感，不能把干预输入宣称为DFT验证态；21点也不能证明真正不连续。逐点能量、全局带隙、9个Ni标量及所有控制检查见各模型scan.csv/statistics.json。\n'
    (O/'report-section.md').write_text(text)
    for p,h in hashes.items():assert sha(Path(p))==h
    now=datetime.now(timezone(timedelta(hours=8))).isoformat()
    save(O/'summary-input-hashes.json',dict(time=now,all_unchanged=True,files=hashes))
    added=sum(p.stat().st_size for p in (E/'supplementary').rglob('*') if p.is_file())+sum((E/'control'/n).stat().st_size for n in ['magnitude264_scan.py','magnitude264_scan.sbatch','magnitude264_report.py'])+1024**2
    assert added<2*2**30
    save(O/'completion.json',dict(checked_at=now,done=not pending,models_completed=[d['model'] for d in completed],pending=pending,
        inference_authorized=True,new_DFT=False,training=False,cpu=True,float_type='fp64',batch_size=1,
        report=str(O/'report-section.md'),share_added_upper_bound_bytes=added,share_limit_bytes=2*2**30,share_free_bytes=shutil.disk_usage('/share').free))
    print('magnitude264 report:',len(completed),'complete;',pending,'pending',flush=True)


if __name__=='__main__':main()
