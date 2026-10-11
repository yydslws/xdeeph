"""Use the existing storage-slim wide entry with GPU inference, statistics only."""
from pathlib import Path
import os,json,importlib.util,copy
R=Path('/share/lws/projects/xdeeph');B=Path(__file__).resolve().parent

def run_wide(inference,cleanup,x,py,tag):
 saved=os.environ.copy()
 spec=importlib.util.spec_from_file_location('existing_wide_slim',R/'control/storage-slim-20261011/wide-slim.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 os.environ.clear();os.environ.update(saved)
 protocol='se' if x['material']=='CrI3' else 'basis'
 tasks=R/'results/summaries'/('se-taylor-wide-v1/tasks.json' if protocol=='se' else 'basis-seeds-followup-20261010-v1/NiBr2/tasks.json')
 entries=json.loads(tasks.read_text());index=next(i for i,e in enumerate(entries) if e['model']==x['id'] and e['structure_id']==x['wide']['structure_id'])
 original_read=module.read
 def read(p):
  return copy.deepcopy(x['wide_info']) if str(p)==x['wide']['manifest'] else original_read(p)
 module.read=read
 class StatsTask:
  def __init__(self,task_id,destination):
   self.dest=Path(destination);self.dest.mkdir(parents=True,exist_ok=False);self.hashes={};self.receipt={'task_id':task_id,'stats_only':True,'original_entry':str(R/'control/storage-slim-20261011/wide-slim.py')}
  def __enter__(self):return self
  def __exit__(self,*args):return False
  def model(self,source,epoch,mode,**kwargs):
   assert str(source)==x['model'] and epoch==x['epoch'],(source,epoch,x)
   return source
  def infer(self,cfg,graph):
   self.directory,files=inference(tag+'-native-wide-'+x['id'],cfg,Path(graph),py=py)
   self.scratch=self.directory
   return files
  def compact(self,*args,**kwargs):self.receipt['compact']='omitted: user requested statistics only'
  def audit(self,*args,**kwargs):self.receipt['audit']='raw outputs not persisted: user requested statistics only'
  def finish(self):
   from hashlib import sha256
   for p,h in self.hashes.items():
    digest=sha256(Path(p).read_bytes()).hexdigest();assert digest==h,p
   self.receipt.update(status='complete',source_hashes=self.hashes)
   (self.dest/'receipt.json').write_text(json.dumps(self.receipt,indent=2)+'\n');cleanup(self.directory)
 module.Task=StatsTask
 dest=B/'wide-statistics'/tag/x['id']
 if dest.exists():
  i=2
  while dest.with_name(dest.name+f'-attempt{i}').exists():i+=1
  dest=dest.with_name(dest.name+f'-attempt{i}')
 module.run(protocol,x['material'],index,dest=dest)
 import csv
 rows=list(csv.DictReader((dest/'direction-residuals.csv').open()))
 assert rows
 return sum(float(r['residual']) for r in rows)/len(rows),rows
