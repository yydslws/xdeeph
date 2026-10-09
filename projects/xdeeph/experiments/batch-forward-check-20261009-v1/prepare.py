from pathlib import Path
import sys, json, zipfile, hashlib, tomllib, subprocess
ROOT = Path('/share/lws/projects/xdeeph')
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'code'))
from evaluation.fp64_noise_validation import merge_graph
from evaluation.smoothness.infer import config_text
from common.paths import file_sha256

def main():
    assert not (OUT/'manifest.json').exists()
    old = json.loads((ROOT/'experiments/fp64-noise-validation/manifest.json').read_text())['models'][0]
    source = Path(old['jobs'][1]['profile']['graph_path'])
    records = old['jobs'][1]['profile']['records']
    profiles = {}
    for name, indices in [('mixed', [0,1,0,1]), ('duplicate', [0,0])]:
        dataset = 'CrI3-forward-check-'+name
        graph = OUT/'inputs'/name/'graph'/f'{dataset}.infer-HwithM.memory.npz'
        rows = [dict(records[i], state_id=records[i]['source_id']+f'__copy-{j}', source_index=i) for j,i in enumerate(indices)]
        merge_graph(graph, [(source, list(zip(indices, rows)))])
        with zipfile.ZipFile(source) as z, zipfile.ZipFile(graph) as generated:
            for j,i in enumerate(indices):
                for key in z.namelist():
                    if key.startswith(f'{i}:') and key != f'{i}:structure_id.npy':
                        assert z.read(key) == generated.read(f'{j}:'+key.split(':',1)[1])
        profiles[name] = dict(graph=str(graph), dataset=dataset, records=rows, sha256=file_sha256(graph))
    jobs=[]
    for run, profile, sizes in [('batch-4','mixed',(1,2,4)), ('capacity-scan-gaussian-n160-long','duplicate',(2,))]:
        model=ROOT/'checkpoints/CrI3'/run/'model'
        split=json.loads((model.parent/'dataset_split.json').read_text())
        assert all(r['source_id'] in split['validate'] for r in profiles[profile]['records'])
        for precision in ('fp32','fp64'):
            for size in sizes:
                name=f'{run}-{precision}-b{size}'
                directory=OUT/'jobs'/name
                directory.mkdir(parents=True)
                text=config_text('CrI3',run,profile,directory/'outputs',model, inputs_dir=Path(profiles[profile]['graph']).parent.parent,dataset=profiles[profile]['dataset'])
                text=text.replace('float_type = "fp32"',f'float_type = "{precision}"').replace('batch_size = 1',f'batch_size = {size}')
                config=directory/'config.toml';config.write_text(text)
                jobs.append(dict(name=name,run_id=run,profile=profile,precision=precision,batch_size=size,config=str(config),directory=str(directory)))
    protected={str(source):file_sha256(source)}
    evidence={}
    for run in ('batch-4','capacity-scan-gaussian-n160-long'):
        base=ROOT/'checkpoints/CrI3'/run
        for path in base.rglob('*'):
            if path.is_file(): protected[str(path)]=file_sha256(path)
        evidence[run]={'config':str(base/'model/train.toml'),'dataloader':tomllib.loads((base/'model/train.toml').read_text())['data']['dataloader'], 'log':str(base/'deepx.log'),'dataloader_log_lines':[line for line in (base/'deepx.log').read_text().splitlines() if '[dataloader]' in line]}
    manifest=dict(profiles=profiles,jobs=jobs,protected_sha256=protected,training_evidence=evidence,source_graph=str(source))
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({'jobs':len(jobs),'protected_files':len(protected),'out':str(OUT)}))
if __name__=='__main__': main()
