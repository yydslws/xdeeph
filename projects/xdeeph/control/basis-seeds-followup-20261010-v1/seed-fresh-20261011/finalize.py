import hashlib,json,re
from pathlib import Path
P=Path(__file__).resolve().parent
for record in json.loads((P/'effective-training-submission.json').read_text()):
    dest=Path(record['directory'])
    meta=json.loads((dest/'preparation.json').read_text())
    outputs=list((dest/'outputs').glob('*/dataset_split.json'))
    assert len(outputs)==1, record['name']
    output=outputs[0].parent
    assert json.loads(outputs[0].read_text())==json.loads(Path(meta['source_split']).read_text())
    log=(output/'deepx.log').read_text()
    assert f"Epoch {record['expected_final_epoch']} |" in log, record['name']
    assert 'Use-Best-Epoch' in log, record['name']
    epochs=list((output/'model/params/best.pytree').glob('epoch_*'))
    assert epochs and all((e/'_CHECKPOINT_METADATA').exists() for e in epochs)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in meta['protected_hashes'].items())
    receipt=dest/'completion.json'
    if receipt.exists():
        data=json.loads(receipt.read_text());assert data['done'] and data['output']==str(output)
    else:
        receipt.write_text(json.dumps(dict(done=True,output=str(output),source_data_unchanged=True,seed=meta['seed'],resume_epoch=0,verified_by=str(P/'finalize.py')),indent=2)+'\n')
    print('VERIFIED',record['name'],flush=True)
