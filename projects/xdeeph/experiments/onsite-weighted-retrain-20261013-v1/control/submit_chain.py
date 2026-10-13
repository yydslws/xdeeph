from lib import *
import subprocess
pilot=load(E/'control/pilot-comparison.json');assert pilot['pilot_agrees']
assert .45<=pilot['supervised_weighted_fraction16']<=.60
record=load(E/'control/submission.json');assert 'evaluation' not in record
train=record['train']['job_id'];pilotjob=int((E/'control/pilot-gate-jobid.txt').read_text().split(';')[0]);record['pilot'].update(reduction_job_id=20560,gate_job_id=pilotjob,inference_job_status='inference succeeded; reduction failed on shared ZIP handle',reduction_retry='independent ZIP reader per process, original new scratch reused',J_ratio=pilot['J_ratio'],agrees=True)
def submit(key,script,dependencies,array=None):
 dep='afterok:'+':'.join(map(str,dependencies));args=['sbatch','--parsable','--job-name=onsite-weight-'+key,'--dependency='+dep]
 if array is not None:args+=['--array='+array]
 args+=[str(E/'control'/script)]
 tested=subprocess.run([args[0],'--test-only',*args[2:]],text=True,capture_output=True);(E/f'control/{key}-test-only.log').write_text(tested.stdout+tested.stderr);assert tested.returncode==0
 out=subprocess.check_output(args,text=True).strip();job=int(out.split(';')[0]);record[key]=dict(job_id=job,dependency=dep,array=array,CPU_only=True,node='Slurm allocation, no fixed CPU node',concurrency_cap=None)
 save(E/'control/submission.json',record);return job
plan=submit('plan','plan.sbatch',[train,pilotjob])
evaluation=submit('evaluation','evaluate.sbatch',[plan],'0-10')
baseline=submit('baseline','baseline.sbatch',[train,pilotjob],f'0-{len(load(E/"control/baselines.json"))-1}')
summary=submit('summary','summary.sbatch',[evaluation,baseline])
record['evaluation_status']='submitted with afterok; no array throttle or %N';record['predicted_weighted_checkpoints']=11;record['all_periodic_and_best_retained']=True;save(E/'control/submission.json',record)
weight=load(E/'control/weight.json');weight.update(supervised_abs_error_sum=pilot['loss_mask_sums']['supervised_abs_error_sum'],supervised_target_fraction=pilot['supervised_target_fraction'],supervised_ideal_w=pilot['supervised_ideal_w'],supervised_weighted_fraction=pilot['supervised_weighted_fraction16']);save(E/'control/weight.json',weight)
text=f'''原G96 long seed42 best，300个训练结构，Ni d完整10×10和Br两套p完整12×12（包括自旋/径向交叉）统一用复数绝对值误差。\n\nNi d误差和={weight['Ni_d_abs_error_sum']:.12f}；Br p误差和={weight['Br_p_abs_error_sum']:.12f}。全物理矩阵误差和={weight['total_physical_abs_error_sum']:.12f}，两块占{weight['target_fraction']:.8%}，w=(1-f)/f={weight['ideal_w']:.8f}。\n\npilot补核对真实监督mask：总误差和={weight['supervised_abs_error_sum']:.12f}，两块占{weight['supervised_target_fraction']:.8%}，理想w={weight['supervised_ideal_w']:.8f}。取w=16，受监督口径加权后占{weight['supervised_weighted_fraction']:.8%}，全物理口径占{weight['weighted_fraction']:.8%}。\n\n16是接近理想值的简单数，且complex64乘2的幂精确；相比14或15，不必更改label dtype来满足1e-12校验。w在[3,30]内。best按加权验证loss选；物理评价先对同一完整子块除16。\n'''
(E/'control/weight-calculation.md').write_text(text)
print(json.dumps(record,indent=2,ensure_ascii=False))
