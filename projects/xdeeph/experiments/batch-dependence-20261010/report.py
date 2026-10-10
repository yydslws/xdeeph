from pathlib import Path
import json,csv
OUT=Path(__file__).resolve().parent
def read(name):return json.loads((OUT/name).read_text())
def rows(name):return list(csv.DictReader((OUT/name).open()))
def table(headers,data):return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in data]
def main():
    t1=rows('T1.csv');t2=rows('T2.csv');t3=rows('T3.csv');t4=rows('T4.csv');t5=read('T5-complete.json');t6=read('T6-complete.json')
    first=t5['first_difference'];fit=read('T5-first-scale-fit.json')
    lines=['# Batch dependence, 2026-10-10','',
    'A = CrI3 capacity-scan-gaussian-n160-long, best epoch 338, training/validation bs=1; B = historical CrI3 batch-4, best epoch 293, training/validation bs=4.',
    '', 'T1/T2/T4 and captured T5 forwards use N3/fp64 on GPU; statistics use CPU. Distinct structure_id values are used for all replicas. No training steps are executed. Original checkpoints, results and HANDOFF are read-only. Hash checks and runtime evidence are retained in acceptance.json.',
    '', 'MAE is mean absolute complex error over valid spinful matrix entries in native H units, with no unit conversion. Relative differences use the Frobenius norm over the same valid entries; H(1) is the denominator. T3 uses all valid directed blocks, including Hermitian partners, and compares delta power with single-structure H power. Modified magnetic inputs retain DFT labels only as provenance; no DFT accuracy claim is made for those hypothetical magnetic states.',
    '', '## T1: copy count','']
    lines+=table(['Model','n','DFT MAE','relative H(n)-H(1)','max replica relative difference'],[[r['model'],r['n'],f"{float(r['DFT_MAE']):.9e}",f"{float(r['relative_difference']):.9e}",f"{float(r['duplicate_max_relative_difference']):.3e}"] for r in t1])
    lines+=['','![MAE vs n]('+str(OUT/'T1-mae.png')+')','','## T2: companion and order','']
    lines+=table(['Model','combination','84_4 position (0-based)','relative to single','relative to [84_4,84_4]','relative to [84_4,32_6]'],[[r['model'],r['combination'],r['target_position'],f"{float(r['relative_to_single']):.9e}",f"{float(r['relative_to_duplicate']):.9e}",f"{float(r['relative_to_pair32']):.9e}"] for r in t2])
    lines+=['','Actual sampler order and any controlled reversal are recorded in T2-order-audit.json.','','## T3: delta distribution','']
    lines+=table(['Partition','Part','delta power share','H(1) power share'],[[r['dimension'],r['part'],f"{100*float(r['delta_fraction']):.6f}%",f"{100*float(r['H_fraction']):.6f}%"] for r in t3])
    lines+=['','Each partition family independently sums to 100%; different families overlap and must not be added together. Orbital labels l_i-l_j include all radial shells and spin blocks.','','## T4: magnetic inputs','']
    lines+=table(['Input','relative bs2-bs1','absolute delta norm','H(1) norm'],[[r['magnetic_input'],f"{float(r['relative_batch_difference']):.9e}",f"{float(r['delta_norm']):.9e}",f"{float(r['H1_norm']):.9e}"] for r in t4])
    lines+=['','Zero mode sets magnitude and angles to zero while retaining the atomic magnetic flags. Parallel-z mode retains each magnitude and flag and sets theta=phi=0. All other physical input fields are unchanged.','','## T5: module capture','',t5['capture_api'],'',f"First relative difference >1e-10: `{first['path']}` (TRLayerNorm; {first['relative_difference']:.9e}).",'','Full forward completion order, including all submodules, is in T5-forward-order.csv; all tensor leaves and alignment decisions are in T5-leaves.csv. There are 760 call completions and 2371 tensor leaves, with no unmatched tensors. Node, hopping and full-edge tensors are aligned using the actual global structure assignments and edge sorting. After Hermitian symmetrization and masking valid entries, captured final predictions agree with the standard saved predictions to <3e-16 relative. Only installed public Python interfaces were used; no encrypted source was decrypted or decompiled.', '',f"At the first differing norm, the fitted scalar is {fit['best_scalar_real']:.14f}, compared with 1/sqrt(2) = {fit['reference_1_over_sqrt2']:.14f}; relative residual after fitting is {fit['relative_residual_after_scaling']:.9e}. This supports a batch-wide normalization problem, but does not establish the exact reduction formula without inspecting source.",'']
    significant=[r for r in t5['forward_modules'] if r['relative_difference']>1e-10 and (r['path'].endswith('/nn_edge_update/norm') or r['path'].endswith('/nn_edge_update') or r['path'].endswith('/lin_edge') or r['path']=='nn_main_net' or len(r['path'].split('/'))==1)]
    lines+=table(['Completion sequence','Module','relative difference','absolute delta norm'],[[r['sequence'],r['path'] or '(root model)',f"{r['relative_difference']:.9e}",f"{r['delta_norm']:.9e}"] for r in significant])
    lines+=['','Absolute differences grow through later edge updates and projection, while relative differences are not monotonic because feature widths and reference norms change. The onsite magnetic branch remains at roundoff; the final symmetrized valid Hamiltonian differs by 2.64536%.','','## T6: continued initialization','',t6.get('method',''),'']
    lines+=table(['Setting','Source value','Requested value','Effective value','Classification'],[[r['key'],r['source'],r['requested'],r['effective'],r['classification']] for r in t6['rows']])
    lines+=['','T6 performs initialization and batch inspection only, with no model forward or optimizer update. The float_type test requests fp64; the other isolated configuration tests retain B\'s fp32 source setting. This does not introduce any fp32 inference.','',t6.get('compatibility',''),'','## T1-T6 summary','']
    lines+=table(['Task','Result'],[[k,v] for k,v in read('summary.json').items()])
    lines+=['',read('conclusion.json')['sentence'],'']
    (OUT/'results.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
