"""CPU-only uncertainty analysis of retained x64-input directional scores."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', JAX_PLATFORMS='cpu', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
import csv, hashlib, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.stats import nct, t

ROOT = Path('/share/lws/projects/xdeeph')
OUT = ROOT / 'results/CrI3/dtr-seed-variance-20261010-v1'
B = 2000
RNG_SEED = 20261010

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_csv(p, rows):
    with p.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

def seed_count(sigma):
    # Two independent, equal-size seed groups; two-sided alpha=.05, power=.8.
    # Plug-in common log-SD estimated from only three seeds, not a guarantee.
    for n in range(3, 10001):
        df = 2*n-2
        critical = t.ppf(.975, df)
        nc = math.log(2)/(sigma*math.sqrt(2/n))
        power = nct.sf(critical, df, nc) + nct.cdf(-critical, df, nc)
        if power >= .8:
            return n, float(power)
    return None, None

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    source_hashes = {str(ROOT/'HANDOFF.md'): digest(ROOT/'HANDOFF.md')}
    reference = ROOT/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1/completed-results/CrI3-all-available-seeds-DTR.csv'
    source_hashes[str(reference)] = digest(reference)
    refs = {r['model']: r for r in csv.DictReader(reference.open())}
    rng = np.random.default_rng(RNG_SEED)
    # Shared resampling indices preserve the fact that seeds saw identical directions.
    idx = rng.integers(0, 8, (B, 8))
    cluster_idx = rng.integers(0, 4, (B, 4))
    rows, pairs, configs, residuals, draws = [], [], [], [], {}
    for basis, stage in itertools.product(['G128', 'G160'], ['short', 'long']):
        values, cis, keys = [], [], None
        for seed in [42, 43, 44]:
            model = f'CrI3-{basis}-{stage}-seed{seed}'
            if seed == 42:
                run = ('retrain-20261002-basis-gaussian-default128' if basis == 'G128' else 'capacity-scan-gaussian-n160') + ('-long' if stage == 'long' else '')
                p = ROOT/'results/CrI3/se-taylor-v1-fp64-x64in'/run/'metrics-detail.csv'
            else:
                p = ROOT/'results/NiBr2/reference-bootstrap-multicurve-20261009-v1/jobs'/model/'DTR/metrics-detail.csv'
            source_hashes[str(p)] = digest(p)
            rr = sorted([r for r in csv.DictReader(p.open()) if r['partition'] == 'full_canonical' and r['direction'] in ['tangent_1','tangent_2']], key=lambda r: (r['structure_id'], r['direction']))
            assert len(rr) == 8 and all(r['reliable'].lower() == 'true' for r in rr)
            kk = [(r['structure_id'], r['direction']) for r in rr]
            assert keys is None or kk == keys
            keys = kk
            x = np.array([float(r['se']) for r in rr])
            assert np.all(np.isfinite(x)) and np.all(x > 0)
            mean = float(x.mean())
            assert np.isclose(mean, float(refs[model]['DTR']), rtol=1e-12)
            boot = np.log(x[idx].mean(1))
            cluster = np.log(x.reshape(4,2)[cluster_idx].mean((1,2)))
            lo_log, hi_log = np.quantile(boot, [.025,.975])
            lo, hi = np.exp([lo_log,hi_log])
            clo, chi = np.exp(np.quantile(cluster,[.025,.975]))
            values.append(x); cis.append((lo,hi))
            draws[model] = boot
            rows.append(dict(model=model,basis=basis,stage=stage,seed=seed,directions=8,DTR=mean,log10_DTR=math.log10(mean),CI95_low=float(lo),CI95_high=float(hi),log10_CI95_low=float(lo_log/math.log(10)),log10_CI95_high=float(hi_log/math.log(10)),CI_width_factor=float(hi/lo),cluster_CI95_low=float(clo),cluster_CI95_high=float(chi),cluster_width_factor=float(chi/clo),bootstrap_log_variance=float(np.var(boot,ddof=1)),source=str(p)))
            residuals.extend(dict(model=model,structure_id=r['structure_id'],direction=r['direction'],residual=float(r['se'])) for r in rr)
        means = np.array([v.mean() for v in values])
        logmeans = np.log(means)
        boots = np.stack([draws[f'CrI3-{basis}-{stage}-seed{s}'] for s in [42,43,44]],axis=1)
        observed = float(np.var(logmeans,ddof=1))
        cov = np.cov(boots,rowvar=False)
        projector = np.eye(3) - np.ones((3,3))/3
        sampling_in_seed_contrasts = float(np.trace(projector@cov)/2)
        corrected = max(0., observed-sampling_in_seed_contrasts)
        overlap_count = 0
        for a,b in itertools.combinations(range(3),2):
            overlap = max(cis[a][0],cis[b][0]) <= min(cis[a][1],cis[b][1])
            overlap_count += overlap
            ratio_boot = boots[:,a]-boots[:,b]
            rlo,rhi = np.exp(np.quantile(ratio_boot,[.025,.975]))
            cluster_a = np.log(values[a].reshape(4,2)[cluster_idx].mean((1,2)))
            cluster_b = np.log(values[b].reshape(4,2)[cluster_idx].mean((1,2)))
            crlo,crhi = np.exp(np.quantile(cluster_a-cluster_b,[.025,.975]))
            pairs.append(dict(basis=basis,stage=stage,seed_a=[42,43,44][a],seed_b=[42,43,44][b],DTR_ratio=float(means[a]/means[b]),marginal_CI_overlap=bool(overlap),paired_ratio_CI95_low=float(rlo),paired_ratio_CI95_high=float(rhi),paired_ratio_excludes_one=bool(rlo>1 or rhi<1),cluster_paired_CI95_low=float(crlo),cluster_paired_CI95_high=float(crhi),cluster_paired_excludes_one=bool(crlo>1 or crhi<1)))
        n,power = seed_count(math.sqrt(observed))
        configs.append(dict(basis=basis,stage=stage,seed_count=3,geometric_mean_DTR=float(np.exp(logmeans.mean())),min_DTR=float(means.min()),max_DTR=float(means.max()),seed_max_min_factor=float(means.max()/means.min()),marginal_overlapping_pairs=overlap_count,total_pairs=3,observed_between_seed_log_variance=observed,mean_single_model_sampling_log_variance=float(np.trace(cov)/3),sampling_variance_in_seed_contrasts=sampling_in_seed_contrasts,corrected_between_seed_log_variance=corrected,corrected_model_fraction=corrected/observed,log_SD_between_seeds=math.sqrt(observed),seeds_per_independent_group_for_2x=n,estimated_power=power))
    write_csv(OUT/'model-bootstrap.csv',rows)
    write_csv(OUT/'paired-seed-comparisons.csv',pairs)
    write_csv(OUT/'configuration-summary.csv',configs)
    write_csv(OUT/'source-direction-residuals.csv',residuals)
    np.savez_compressed(OUT/'bootstrap-log-draws.npz',**draws,direction_indices=idx,cluster_indices=cluster_idx)
    definition = dict(CPU_only=True,bootstrap_replicates=B,random_seed=RNG_SEED,metric='unchanged arithmetic mean of eight positive full-canonical tangent residuals',CI='percentiles of natural log of bootstrap arithmetic mean; reported also after exponentiation',main_resampling='eight directions with replacement, shared across seeds',sensitivity='four structures resampled as clusters, retaining both tangent directions',variance_decomposition='sample variance across three log DTR means; subtract trace(P Cov_boot P)/(3-1), floor model remainder at zero; descriptive conditional plug-in, not an identified causal variance component',power='two independent groups, equal log variance, two-sided alpha=.05, power=.80, noncentral Student t; n per group, common SD estimated from three seeds',limits='marginal interval overlap is not evidence of equality or proof that sampling dominates; four selected structures are not a random population sample; paired resampling preserves shared directions',source_hashes=source_hashes)
    assert all(digest(p)==h for p,h in source_hashes.items())
    (OUT/'analysis-definition.json').write_text(json.dumps(definition,indent=2)+'\n')
    print(json.dumps(dict(models=rows,configs=configs,pairs=pairs),indent=2))

if __name__=='__main__': main()
