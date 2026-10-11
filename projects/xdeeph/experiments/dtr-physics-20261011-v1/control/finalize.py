import json,csv,hashlib
from pathlib import Path
R=Path('/share/lws/projects/xdeeph');D=R/'experiments/dtr-physics-20261011-v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
 return h.hexdigest()
p=D/'preservation-check.json';h=json.loads(p.read_text());assert h['all_unchanged']
s=json.loads((R/'experiments/seed-ensemble-20261011-v1/preservation-check.json').read_text())['before']
# Input graphs/manifests were snapshotted in task2 preparation before task1 analysis.
added={k:v for k,v in s.items() if (k.endswith('.npz') and ('/datasets/' in k or '/inputs/' in k)) or k.endswith('/manifest.json') or k.endswith('/first-order-inputs.json')}
h['shared_start_snapshot_source']=str(R/'experiments/seed-ensemble-20261011-v1/preservation-check.json');h['shared_start_snapshot_note']='Read-only graph and manifest SHA256 captured before task1 calculation by preparation of the simultaneously authorized task2.'
for k,v in added.items():h['before'].setdefault(k,v);h['after'][k]=sha(Path(k))
h['all_unchanged']=h['before']==h['after'];assert h['all_unchanged'];p.write_text(json.dumps(h,indent=2)+'\n')
rows=list(csv.DictReader((D/'correlations.csv').open()));j='J13_mechanism_train300_Huber_all_direction_only_valence109_288';main=[q for q in rows if q['J_definition']==j and q['y'].startswith('error__')]
lines=['目前没有证据证明 stage 内 DTR 明显反映 J13 物理误差，也不能按预设标准直接宣布毛刺无害：DTR 的分层相关很弱，但 MAE 对物理误差并没有稳定为正。不同J定义给出的相关方向也不同，不能混着下结论。','训练300结构mechanism口径：']
for q in main:
 if q['scope']=='all':continue
 ci=f"[{float(q['CI95_low']):.3f}, {float(q['CI95_high']):.3f}]" if q['CI95_low'] else '无法估计（仅一条独立轨迹）'
 lines.append(f"{q['scope']}，{'DTR' if q['x'].startswith('DTR') else 'MAE'} 对物理误差：rho={float(q['rho']):.3f}，95%区间 {ci}。")
excluded=list(csv.DictReader((D/'excluded.csv').open()));missing=[q['model'] for q in excluded if '-short-' in q['model']]
lines += ['未完成20结构wide的short周期点：'+', '.join(missing)+'。这些点已有J，仍不能用旧DTR补齐。','44个纳入点由12个正式模型、22个long seed best/周期点、2个short seed best和8个已完成short周期点组成。short seed44尚无完整周期wide，只有best；不把未完成点称为已有全套指标。','因此主结论是：当前数据不支持用wide DTR替代本轮J13误差指标；“long新增毛刺是否随机、平均后是否不伤J”要等任务二实测。']
text=(D/'results.md').read_text();out=[];prev=False
for para in text.split('\n\n'):
 table=para.startswith('|');out.append(('\n' if table and prev else '\n\n')+para);prev=table
(D/'results.md').write_text('\n\n'.join(lines)+''.join(out)+'\n')
print('\n'.join(lines),flush=True)
