import sys,json,subprocess,datetime
from pathlib import Path
E=Path(__file__).resolve().parent

def load(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
def sb(name,args):
 return subprocess.check_output(['sbatch','--parsable','--export=ALL,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp','--job-name=cri3-degrees-'+name,'--output='+str(E/(name+'-%A_%a.out')),'--error='+str(E/(name+'-%A_%a.err')),*args],text=True).strip().split(';')[0]

def main():
 pilot_job=load(E/'gpu-pilot-submission.json')['job_id']
 if (E/'gpu-pilot-check.json').exists():assert load(E/'gpu-pilot-check.json')['passed']
 assert not (E/'gpu-full-submission.json').exists()
 space=load(E/'gpu-space-estimate.json');assert max(space['local_peak_bytes'],space['share_total_upper_bytes'])<=20*2**30
 print('PRE-SUBMISSION SPACE:',json.dumps(space),flush=True)
 old=load(E/'full-submission.json');ids=[j['job_id'] for j in old['jobs']]+[old['report_job']]
 # Only this experiment's pending CPU tasks are withdrawn; running tasks finish normally.
 snapshot=subprocess.check_output(['squeue','-h','-o','%i|%j|%T|%R','-j',','.join(ids)],text=True)
 save(E/'cpu-to-gpu-migration.json',dict(old_job_ids=ids,before=snapshot,action='cancel only PENDING tasks belonging to this experiment; running CPU tasks finish; all CPU outputs retained; GPU panel remeasures every model for uniform device',authorized_by='user: 改成用节点10的gpu'))
 subprocess.run(['scancel','--state=PENDING',*ids],check=True)
 mainjob=sb('gpu-main',['--array=0-35','--dependency=afterok:'+pilot_job,str(E/'gpu-job.sh'),'model'])
 bridge=sb('gpu-bridge',['--array=0-3','--dependency=afterany:'+mainjob,str(E/'gpu-job.sh'),'bridge'])
 # All selected structures are measured on GPU for an internally uniform panel. CPU runs remain audit results.
 dep='afterany:'+mainjob+':'+bridge+':'+':'.join(j['job_id'] for j in old['jobs'] if j['group']=='degrees')
 report=sb('gpu-report',['--partition=gpu','--nodelist=qdd10nb24a10g1','--cpus-per-task=1','--mem=4G','--time=02:00:00','--dependency='+dep,'--wrap=PYTHONDONTWRITEBYTECODE=1 /share/lws/environments/deeph/bin/python -B '+str(E/'summarize.py')])
 save(E/'execution-mode.json',dict(mode='GPU',node='qdd10nb24a10g1',main_root='gpu-jobs',CPU_results_retained=True,GPU_pilot_check='gpu-pilot-check.json',GPU_pilot_job=pilot_job))
 save(E/'gpu-full-submission.json',dict(pilot_job=pilot_job,main_job=mainjob,bridge_job=bridge,report_job=report,models=36,main_structure_tasks=720,bridge_structure_tasks=40,concurrency=None,GPU_per_task=1,node='qdd10nb24a10g1',space_estimate=space))
 p=E/'results.md';p.write_text('5–20 度下 long/short 倍数尚未测完；小角度来源和Gaussian排序尚不能下结论。\n\n用户已改为节点10 GPU。CPU旧协议pilot逐项精确一致；GPU pilot正在执行；主GPU数组以pilot成功为依赖，数值对照完成后见gpu-pilot-check.json，GPU并不承诺逐bit一致。全部保持N3 fp64、bs1、float64磁矩、complex128输出、stats-only。\n\n节点10主GPU数组作业 '+mainjob+'，桥接 '+bridge+'，汇总 '+report+'。每个GPU作业按模型连续测20个结构，复用作业内本地CUDA编译缓存；不设数组并发上限，Slurm按可用GPU/CPU/内存调度。本轮原CPU排队任务已撤回，运行中的CPU任务正常结束；全部CPU结果保留作审计。NiBr2 19000及其评估链未改动。\n\nGPU统一面板将重测720个模型×结构组合，避免混合CPU/GPU舍入误差。单任务空间估算16.90GiB，/share全轮保留上限1GiB。完成后自动生成汇总、曲线和最终保护SHA256核对。\n')
 print('GPU MIGRATION COMPLETE',mainjob,bridge,report,flush=True)
if __name__=='__main__':main()
