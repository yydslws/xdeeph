"""Small local linear-algebra feasibility calculation; no DFT or model inference."""
from pathlib import Path
import csv, json, math, hashlib, subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
S = 1.3833400011062622
SEED = 20261017
RNG = np.random.default_rng(SEED)
NSIM = 20000
shells = [np.array(x) for x in (
    [(1, 0), (0, 1), (1, -1), (-1, 0), (0, -1), (-1, 1)],
    [(1, 1), (2, -1), (1, -2), (-1, -1), (-2, 1), (-1, 2)],
    [(2, 0), (0, 2), (2, -2), (-2, 0), (0, -2), (-2, 2)],
)]
matrices = {'sqrt3xsqrt3': [[1, 1], [-1, 2]], '2x2': [[2, 0], [0, 2]],
            '3x3': [[3, 0], [0, 3]], '4x3': [[4, 0], [0, 3]],
            '4x4': [[4, 0], [0, 4]], '6x3': [[6, 0], [0, 3]],
            '5x5': [[5, 0], [0, 5]]}
models = list(csv.DictReader((PROJECT / 'experiments/nibr2-spiral-energy-20261016-v1/fit.csv').open()))
summary, estimates = [], []
for name, matrix in matrices.items():
    T = np.array(matrix, dtype=int)
    det = round(np.linalg.det(T))
    inv = np.linalg.inv(T)
    def key(x):
        # Integer coordinates on the quotient Z^2 / row(T).
        return tuple((np.rint(np.asarray(x) @ inv * det).astype(int) % det).tolist())
    reps = {}
    for i in range(-det, det + 1):
        for j in range(-det, det + 1): reps.setdefault(key([i, j]), np.array([i, j]))
    points = list(reps.values()); ids = {key(p): i for i,p in enumerate(points)}
    assert len(points) == det
    neighbors = [np.array([[ids[key(p + d)] for d in shell] for p in points]) for shell in shells]
    u = RNG.normal(size=(NSIM, det, 3)); u /= np.linalg.norm(u, axis=-1, keepdims=True)
    # Exactly the old directed-shell E/N = -S^2 sum_shell J mean_i sum_delta cos.
    X = np.stack([-S*S*np.einsum('bik,bijk->bij', u, u[:, adj, :]).sum((1,2))/det for adj in neighbors],axis=1)
    C = np.cov(X, rowvar=False, ddof=0)
    eig = np.linalg.eigvalsh(C)
    rank = int(np.linalg.matrix_rank(C,tol=1e-10))
    overlap = len(set(map(tuple,neighbors[0][0:1].T)) & set(map(tuple,neighbors[2][0:1].T)))
    row = dict(supercell=name, matrix=matrix,Ni=det,atoms=3*det,rank=rank,
               covariance=C.tolist(),covariance_eigenvalues=eig.tolist(),
               shell1_shell3_unique_destination_overlap=overlap,
               shell1_unique_destinations=len(set(neighbors[0][0].tolist())),
               shell3_unique_destinations=len(set(neighbors[2][0].tolist())))
    if rank == 3:
        Cinv=np.linalg.inv(C);row['design_condition']=float(np.sqrt(eig[-1]/eig[0]))
        row['sd_J_times_sqrt_n_over_sigma']=np.sqrt(np.diag(Cinv)).tolist()
        for m in models:
            j=np.abs([float(m[f'J{k}_meV_per_muB2']) for k in (1,2,3)])
            for sigma in (.1,1.,5.,20.):
                n_each=np.ceil((1.96*sigma*np.sqrt(np.diag(Cinv))/(.1*j))**2).astype(int)
                estimates.append(dict(supercell=name,model=m['model'],sigma_meV_per_Ni=sigma,
                    n_J1=int(n_each[0]),n_J3=int(n_each[2]),
                    n_both=max(5,int(n_each[0]),int(n_each[2]))))
    summary.append(row)
    np.savez_compressed(ROOT / f'control/design-{name}-32.npz',X=X[:32],unit_moments=u[:32],supercell=T)
(ROOT/'design-summary.json').write_text(json.dumps(dict(seed=SEED,samples_per_cell=NSIM,S_muB=S,
       convention='directed 6-vector shells; e=-S^2*J*mean_i(sum_delta(cos)); free intercept and J2 nuisance',cells=summary),indent=2))
with (ROOT/'sample-size-sensitivity.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=estimates[0].keys());w.writeheader();w.writerows(estimates)
print(json.dumps(summary,indent=2))
