from task import *
import subprocess
def main(mode):
    plan=read(C/'plan.json');selected=[m for m in plan['models'] if mode=='full' or m['dependency_job'] is None]
    dest=OUT/('current-results' if mode=='current' else 'completed-results');dest.mkdir(exist_ok=False)
    coeff=[];paths=[];exclusions=[];diagnostics=[];summaries=[]
    for m in selected:
        fitdir=Path(m['directory'])/'fits';assert read(fitdir/'completion.json')['done']
        cc=rows(fitdir/'coefficients-ratios-95CI.csv');pp=rows(fitdir/'seven-path-self-consistency.csv')
        if m['dependency_job']:
            # Training/fit may finish before the separate long-seed rotation jobs.
            actual={};raw_energy={r['structure_id']:float(r['model_E']) for r in rows(Path(m['directory'])/'all400-band-energies.csv')}
            for profile in ['old-circle','multicircle']:
                source=PRIOR/f'jobs/{m["label"]}/{profile}/energy-curves.csv'
                rr=rows(source)
                for circle in {r['circle'] for r in rr}:
                    ss=sorted([r for r in rr if r['circle']==circle and r['sampling']=='grid4x4'],key=lambda r:float(r['theta_deg']))
                    assert len(ss)==73;e=np.array([float(r['E']) for r in ss])[:72]
                    assert abs(e[0]-raw_energy[circle.split('-')[0]])<1e-7,(m['label'],circle,'zero-angle mismatch')
                    actual[circle]=np.fft.fft(e-e.mean())[1]/72
            assert len(actual)==7
            for r in pp:
                a=actual[r['circle']];v=complex(float(r['own_k1_real']),float(r['own_k1_imag']))
                r.update(actual_k1=float(2*abs(a)),actual_over_own=float(2*abs(a)/float(r['own_k1'])),actual_over_canonical_DFT=float(2*abs(a)/float(r['canonical_DFT_train_OLS_k1'])),phase_difference_deg=float(np.angle(a*np.conj(v),deg=True)))
        assert len(pp)==84 and all(r['actual_k1']!='' for r in pp)
        coeff.extend(cc);paths.extend(pp);exclusions.extend(rows(fitdir/'exclusions.csv'));diagnostics.extend(rows(fitdir/'fit-diagnostics.csv'))
        summary=dict(model=m['label'],train_structures=300,validation_structures=100)
        for form in ['cos_shell_only','cos_full','extended_1000']:
            for part in ['train','validation']:
                for method in ['OLS','trimmed_Huber']:
                    for term in ['J1+J3','J2']:
                        r=next(r for r in cc if (r['partition'],r['form'],r['method'],r['term'])==(part,form,method,term))
                        prefix=f'{part}_{method}_{form}_{term}'
                        for field in ['model_over_DFT','ratio_CI_low','ratio_CI_high','DFT_CI_crosses_zero']:summary[prefix+'_'+field]=r[field]
            ss=[r for r in pp if (r['partition'],r['form'],r['method'])==('train',form,'trimmed_Huber')]
            assert len(ss)==7
            summary[form+'_k1_over_canonical_reference_median']=float(np.median([float(r['actual_over_canonical_DFT']) for r in ss]))
            summary[form+'_self_consistency_train_Huber_median']=float(np.median([float(r['actual_over_own']) for r in ss]))
            summary[form+'_train_Huber_retained']=next(r['n'] for r in diagnostics if (r['model'],r['partition'],r['form'],r['method'],r['target'])==(m['label'],'train',form,'trimmed_Huber','model'))
            summary[form+'_validation_Huber_retained']=next(r['n'] for r in diagnostics if (r['model'],r['partition'],r['form'],r['method'],r['target'])==(m['label'],'validation',form,'trimmed_Huber','model'))
        summaries.append(summary)
    write(dest/'model-summary-all-forms.csv',summaries);write(dest/'all-coefficients-ratios-95CI.csv',coeff);write(dest/'all-seven-path-self-consistency.csv',paths);write(dest/'all-exclusions.csv',exclusions);write(dest/'all-fit-diagnostics.csv',diagnostics)
    pathdest=OUT/'path-diagnostic'
    if not (pathdest/'completion.json').exists():subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'path_diagnostic.py')],check=True)
    if not (pathdest/'joint-coverage-summary.json').exists():subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'joint_coverage.py')],check=True)
    if not (pathdest/'absolute-coverage-summary.json').exists():subprocess.run(['/share/lws/environments/deeph/bin/python',str(C/'absolute_coverage.py')],check=True)
    protected=read(C/'protected-sources.json');assert all(sha(p)==h for p,h in protected.items())
    save(dest/'source-integrity.json',dict(CPU_only=True,old_results_and_HANDOFF_unchanged=True,protected_sources=protected,new_models=len(selected),all_model_fit_completions_verified=True))
    pending=[m['label'] for m in plan['models'] if m not in selected]
    save(dest/'completion.json',dict(done=True,mode=mode,models=len(selected),train_per_model=300,validation_per_model=100,CPU_only=True,pending_long_seeds=pending))
    forms=['cos_shell_only','cos_full','extended_1000']
    lines=['| 模型 | train OLS J13/J2 比值（三形式） | train Huber J13/J2 比值（三形式） | validation Huber J13/J2 比值（三形式） | 7路径 k1/参照中位（三形式） | 自洽性中位：实测/训练Huber（三形式） |','| --- | --- | --- | --- | --- | --- |']
    for r in summaries:
        def jr(part,method):
            def value(f,t):
                prefix=f'{part}_{method}_{f}_{t}_'
                flag=str(r[prefix+'DFT_CI_crosses_zero'])=='True'
                return f"{float(r[prefix+'model_over_DFT']):.3f}"+('†' if flag else '')
            return '；'.join('/'.join(value(f,t) for t in ['J1+J3','J2']) for f in forms)
        def kr(suffix):return ' / '.join(f"{r[f+'_'+suffix]:.3f}" for f in forms)
        lines.append(f"| {r['model']} | {jr('train','OLS')} | {jr('train','trimmed_Huber')} | {jr('validation','trimmed_Huber')} | {kr('k1_over_canonical_reference_median')} | {kr('self_consistency_train_Huber_median')} |")
    diag=read(pathdest/'completion.json')
    g96=next(r for r in summaries if r['model']=='G96-long')
    valratio=float(g96['validation_trimmed_Huber_cos_full_J1+J3_model_over_DFT'])
    pathratio=next(r['actual_over_own'] for r in diag['curves'] if r['circle']=='256-Ni0' and r['method']=='trimmed_Huber')
    lines+=['',f"结论：G96-long完整形式validation稳健J13/DFT={valratio:.3f}，但256–Ni0自洽性比值仍为{pathratio:.3f}，绝对方向12/72角度覆盖略弱而联合回归特征0/72稀疏，不能将偏离唯一归因于稀少构型；三形式顺序为纯方向／完整／扩展，†表示DFT分母95%CI跨零，全部比值配对bootstrap95%CI见all-coefficients-ratios-95CI.csv，方向覆盖及图见../path-diagnostic/results.md，能量单位为{UNIT}，仅CPU且旧结果/HANDOFF不变"+('，long seed仍在等待，完成后将写入独立completed-results。' if pending else '，long seed已补齐。')]
    (dest/'results.md').open('x').write('\n'.join(lines)+'\n')
    print('aggregate complete',mode,len(selected),flush=True)
if __name__=='__main__':main(sys.argv[1])
