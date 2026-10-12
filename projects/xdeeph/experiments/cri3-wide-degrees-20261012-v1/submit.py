import sys,subprocess,json,datetime
from pathlib import Path
E=Path(__file__).resolve().parent

def submit(args):
 r=subprocess.check_output(['sbatch','--parsable',*args],text=True).strip();return r.split(';')[0]
def save(name,obj):(E/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def common(name):return ['--export=ALL,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp','--job-name=cri3-degrees-'+name,'--output='+str(E/(name+'-%A_%a.out')),'--error='+str(E/(name+'-%A_%a.err'))]
def main(mode):
 space=json.loads((E/'space-estimate.json').read_text());assert max(space['local_peak_bytes'],space['share_total_upper_bytes'])<=20*2**30
 print('PRE-SUBMISSION SPACE ESTIMATE',json.dumps(space),flush=True)
 if mode=='pilot':
  assert json.loads((E/'preservation-check.json').read_text())['start']
  jid=submit(common('pilot')+['--nodelist=qdd10nb24a03g1',str(E/'job.sh'),'pilot']);record=dict(job_id=jid,CPU_only=True,GPU_requested=0,concurrency=1,space_estimate=space);save('pilot-submission-'+jid+'.json',record);save('pilot-submission.json',record);print(jid,flush=True)
 else:
  assert json.loads((E/'pilot-check.json').read_text())['exact_equal']
  assert not (E/'full-submission.json').exists();jobs=[]
  for shard,node in enumerate(['qdd10nb24a03g1','qdd10nb24a04g1']):
   jid=submit(common('full-'+str(shard))+['--nodelist='+node,'--array=0-359%1',str(E/'job.sh'),'degrees',str(shard)]);jobs.append(dict(job_id=jid,group='degrees',shard=shard,node=node,tasks=360,concurrency=1));save('full-submission.json',dict(jobs=jobs,CPU_only=True,GPU_requested=0,total_main_tasks=720,space_estimate=space))
  for shard,node in enumerate(['qdd10nb24a03g1','qdd10nb24a04g1']):
   count=len(range(shard,40,2));dep=jobs[shard]['job_id'];jid=submit(common('bridge-'+str(shard))+['--nodelist='+node,'--array=0-'+str(count-1)+'%1','--dependency=afterany:'+dep,str(E/'job.sh'),'bridge',str(shard)]);jobs.append(dict(job_id=jid,group='bridge',shard=shard,node=node,tasks=count,concurrency=1));save('full-submission.json',dict(jobs=jobs,CPU_only=True,GPU_requested=0,total_main_tasks=720,total_bridge_tasks=40,space_estimate=space))
  dep='afterany:'+':'.join(j['job_id'] for j in jobs);jid=submit(common('report')+['--nodelist=qdd10nb24a03g1','--cpus-per-task=1','--mem=4G','--time=02:00:00','--dependency='+dep,'--wrap=PYTHONDONTWRITEBYTECODE=1 /share/lws/environments/deeph/bin/python -B '+str(E/'summarize.py')]);save('full-submission.json',dict(jobs=jobs,report_job=jid,CPU_only=True,GPU_requested=0,total_main_tasks=720,total_bridge_tasks=40,space_estimate=space));print('FULL SUBMITTED',jid,flush=True)
  lines=['5–20 度下 long 比 short 毛多少倍：尚未测完，暂时不能回答。之前的几百倍是否主要来自小角度、Gaussian 更光滑的结论是否还在：都要等720个主任务完成。','', '旧协议 pilot：DTR、R、S、零点噪声、SNR、可靠标记逐项完全一致。角度版 pilot 正常，回执完整；两次成功推理的节点本地临时目录都已删除。','', '已提交720个主任务、20个1/2/5度桥接任务、20个旧协议桥接重测。只申请CPU，每个节点同时一个任务；已有训练和评估链未改动。主任务作业号：'+', '.join(j['job_id'] for j in jobs if j['group']=='degrees')+'；桥接作业号：'+', '.join(j['job_id'] for j in jobs if j['group']=='bridge')+'；自动汇总作业号：'+jid+'。','', f"空间保守估算：节点本地单任务 {space['local_peak_bytes']/2**30:.2f} GiB，/share整轮保留上限 {space['share_total_upper_bytes']/2**30:.2f} GiB。原始图和Hamiltonian仅在节点本地临时目录；成功打分后删除。",'', '全量完成后，依赖作业自动生成各basis的新旧比值及区间、Gaussian/Bessel对照、排序、R/S/SNR、桥接曲线和最终SHA256复核，并替换本文件。当前不是科学结论。']
  (E/'results.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main(sys.argv[1])
