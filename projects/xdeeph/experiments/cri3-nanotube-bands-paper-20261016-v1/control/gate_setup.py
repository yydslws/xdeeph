from pathlib import Path
import ast
R=Path('/share/lws/projects/xdeeph');C=Path(__file__).parent
# Copy the audited public interception runner; no old workflow initialization.
s=(R/'experiments/bs4-model-fix-check-20261016-v1/control/infer_runner.py').read_text()
s=s.replace("elif mode in ['c1','duplicate'] :target=4*qr+opt['reference'][path][sector]['Qpad_ref']", "elif mode=='supercell':target=qr/(jnp.sum(real)/opt['reference_nononsite_edges'])+opt['reference'][path][sector]['Qpad_ref']")
(C/'infer_runner.py').write_text(s)
(C/'reservation.py').write_text((R/'experiments/bs4-model-fix-check-20261016-v1/control/reservation.py').read_text())
