import json, re, shutil, subprocess, time, hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent/"runtime-deps"))
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
ROOT=Path('/share/lws/projects/xdeeph')
OLD=ROOT/'control/fp64-x64in-followup-20261009/training-prepared'
OUT=ROOT/'control/energy-validation-20261009-v1'
NEW=OUT/'second-batch'

def cache_test(i):
    from jax._src.lru_cache import LRUCache
    c=LRUCache(str(OUT/'cache-concurrency-test'),max_size=1024**3)
    payload=b'lock-verified'*100000
    for k in range(6):
        c.put(f'shared-{k}',payload)
        assert c.get(f'shared-{k}')==payload
    return i

def main():
    NEW.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as p: assert sorted(p.map(cache_test,range(8)))==list(range(8))
    plan=json.loads((OLD/'plan.json').read_text())
    selected=[j for j in plan['jobs'] if j.get('batch')==2]
    assert len(selected)==8
    seeds=[]
    for group in ('CrI3-G128','CrI3-G160','NiBr2-G96'):
        cache=NEW/'shared-jax-cache'/group; cache.mkdir(parents=True)
        count=0
        if group.startswith('CrI3'):
            for stage in ('short','long'):
                source=OLD/(group+'-'+stage+'-seed43')/'jax-cache'
                for f in source.glob('*-cache'):
                    dest=cache/f.name
                    if not dest.exists():
                        shutil.copy2(f,dest)
                        (cache/(f.name.removesuffix('-cache')+'-atime')).write_bytes(time.time_ns().to_bytes(8,'little'))
                        count+=1
        seeds.append({'group':group,'copied_entries':count})
    receipt={'cache_lock':'JAX bounded LRU FileLock on reads and writes; 1 TiB ceiling (no practical eviction)','concurrent_cache_test':'8 processes, same six keys, exact payload checks passed','cache_seeding':seeds,'jobs':[]}
    shutil.copy2(OLD/'train_guard.py',NEW/'train_guard.py')
    for j in selected:
        source=Path(j['config']).parent; dest=NEW/j['name']; dest.mkdir()
        for name in ('preparation.json','dataset_split.json'):
            shutil.copy2(source/name,dest/name)
        config=(source/'config.toml').read_text().replace(str(source),str(dest))
        assert 'device = "gpu*1"' in config
        (dest/'config.toml').write_text(config)
        group=j['name'].split('-short-')[0].split('-long-')[0]
        script=(source/'submit.sh').read_text().replace(str(source),str(dest)).replace(str(OLD/'train_guard.py'),str(NEW/'train_guard.py'))
        script=script.replace('#SBATCH --nodelist=qdd10nb24a10g1','#SBATCH --nodelist=qdd10nb24a03g1')
        script=re.sub(r'export JAX_COMPILATION_CACHE_DIR=.*',f'export JAX_COMPILATION_CACHE_DIR={NEW}/shared-jax-cache/{group}',script)
        script=script.replace('export PYTHONPATH="',f'export PYTHONPATH="{OUT}/runtime-deps:')
        script=script.replace('export JAX_ENABLE_COMPILATION_CACHE=true','export JAX_ENABLE_COMPILATION_CACHE=true\nexport JAX_COMPILATION_CACHE_MAX_SIZE=1099511627776\nexport JAX_LOG_COMPILES=1')
        (dest/'submit.sh').write_text(script)
        check=subprocess.run(['sbatch','--test-only',str(dest/'submit.sh')],capture_output=True,text=True)
        (dest/'test-only.log').write_text(check.stdout+check.stderr);assert check.returncode==0
    for j in selected:
        dest=NEW/j['name']
        job=subprocess.check_output(['sbatch','--parsable',str(dest/'submit.sh')],text=True).strip()
        now=datetime.now(ZoneInfo('Asia/Shanghai'))
        receipt['jobs'].append({'name':j['name'],'job_id':job,'dependency':None,'device':'gpu*1','submitted_at':now.isoformat(),'estimated_finish_no_new_compile':(now+timedelta(hours=j['estimated_gpu_hours'])).isoformat(),'estimated_finish_with_compile_allowance':(now+timedelta(hours=j['estimated_gpu_hours_with_20pct_and_1h_compile'])).isoformat(),'script':str(dest/'submit.sh')})
        (OUT/'second-batch-submission.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(j['name'],job,flush=True)
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
