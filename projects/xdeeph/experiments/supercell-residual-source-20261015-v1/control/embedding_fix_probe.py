import os,sys,json,subprocess,shutil,importlib.util,time
from pathlib import Path
import numpy as np,tomli_w
R=Path('/share/lws/projects/xdeeph');E=R/'experiments/supercell-residual-source-20261015-v1';C=E/'control';S=Path(json.loads((C/'scratch.json').read_text())['path']);D=S/'embedding-fix-probe';D.mkdir(exist_ok=True)
os.environ.update(CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8',TMPDIR=str(S),XDG_CACHE_HOME=str(S/'cache'),MPLCONFIGDIR=str(S/'mpl'))
old=S/'NiBr2-G160-long-6x3';(D/'inputs').mkdir();(D/'inputs/graph').symlink_to(old/'inputs/graph',target_is_directory=True);(D/'inputs/.jax_jit_cache').symlink_to(S/'validation-jax-cache',target_is_directory=True)
import tomllib
cfg=tomllib.loads((old/'config.toml').read_text());cfg['data'].update(inputs_dir=str(D/'inputs'),outputs_dir=str(D/'outputs'));(D/'config.toml').write_text(tomli_w.dumps(cfg));(D/'options.json').write_text(json.dumps(dict(capture=str(D/'capture'),capture_enabled=True,norms_only=True,corrected=True,fix_embedding=True)))
t0=time.time()
with (C/'embedding-fix-probe.log').open('w') as f:subprocess.run([sys.executable,'-B',str(C/'runner.py'),str(D/'config.toml'),str(D/'runtime.json'),str(D/'options.json')],env={**os.environ,'PYTHONPATH':str(R/'control/energy-validation-20261009-v1/runtime-deps')+':'+str(R/'code')},stdout=f,stderr=subprocess.STDOUT,check=True)
spec=importlib.util.spec_from_file_location('prior',E.parent/'supercell-size-test-20261015-v1/control/workflow.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
refdir=S/'NiBr2-G160-long-3x3';ref=w.read_blocks(next((refdir/'inputs/graph').glob('*.npz')),0,next((refdir/'outputs').rglob('hamiltonian_pred.h5')))[0];graph=next((D/'inputs/graph').glob('*.npz'));pred=next((D/'outputs').rglob('hamiltonian_pred.h5'));blocks,keys,label,valid,herm=w.read_blocks(graph,0,pred);refs=np.load(old/'edge-refs.npy');result=dict(elapsed_seconds=time.time()-t0,relative=w.relative(blocks,ref,refs),**w.hstats(blocks,keys,label,valid));(C/'embedding-fix-probe.json').write_text(json.dumps(result,indent=2));print(result)
