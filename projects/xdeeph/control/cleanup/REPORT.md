# Structure Finalization: 2026-10-02

The structure-finalization stage is complete after final mirror verification and
remote synchronization. Research resumes with the capacity-accuracy-smoothness
question; the hypothesis remains open and comparisons remain material/budget scoped.

## Project View

```text
xdeeph/
  README.md  AGENTS.md  HANDOFF.md  .ignore
  methods/  experiments/
  code/{training,evaluation,lifecycle,analysis,common,tests,compat,legacy}/
  control/{runs,bindings,evaluations,locks,lifecycle,reconcile,github-sync,assets,cleanup,restructure}/
  results/{<material>/<protocol>/<run_id>,summaries}/
  checkpoints/  runs/  datasets/  configs/  tmp/
  legacy/  slurm_logs -> historical/external assets
```

Current entrypoints are listed in ../../code/README.md and ../../HANDOFF.md.
code/CrI3 and code/NiBr2 retain asset aliases and historical indexes required by
lifecycle migration. Historical root reports and runtime configuration remain
explicitly historical. Existing control/evaluations stays in place.

## Source And Evidence

Removed 369 explicitly enumerated obsolete source files: 40 root wrappers,
122 implementation-snapshot files, 122 before/code source copies, duplicate
smoothness/controller/test trees, se-pilot and three pseudo-current legacy
forwarders. Removed 68 enumerated reproducible bytecode files. No model,
dataset, scientific raw result or scientific experiment record was deleted.

Retained 234 non-source evidence files byte-for-byte and two log alias objects
under control/restructure/historical-source-metadata. legacy/control now resolves
to retained historical configuration/log/result evidence; no weight target moved.
code/control and implementation-snapshots no longer exist. Exact paths,
replacement/caller checks and outcomes: structure-20261002.json.

Source recovery uses code/.git refs/archive/structure-20261002, commit
7d47e263555d3e7e0afd455c49d6d39308a198a9, with each recovery path in the journal.
The existing HEAD and real index were not changed; no copied implementation
backup tree was created. Service-owned local Git mirrors stay excluded from
default code search and recursive sync.

No code-level wrappers need retention in code/compat. The historical
all-trained-evaluation bundle retains its evaluate_all.py forwarding script
because its frozen experiment path remains usable; it has no independent logic.

## Mirror And Boundaries

The existing private GitHub repository keeps projects/xdeeph relative paths.
Its root README points to the full project reading chain. Sync scans the complete
project for public documentation, science definitions, current implementation,
configuration, machine metadata, checkpoint registry and results/summaries,
including bounded generated PNG/PDF/SVG figures. New nested metadata needs no
new local allowlist. Current inputs.py is included.

Weights, params/states, datasets, graphs, raw large arrays/inference outputs and
logs have generated metadata only in control/assets/inventory.json. Symlinks are
not traversed; unknown sizes/statuses remain unknown. Credentials/auth/tokens/
private keys, caches, tmp and environment internals are excluded. The map is not
a second registry or backup. Checkpoint registry remains unchanged: 96 verified
canonical identities and 10 unavailable originals.

New experiments contain scientific definitions/plans/manifests/interpretation;
new execution state belongs in control. Existing historical evaluation bundles
are retained and labeled. results/summaries is the only current summary root;
old lifecycle/campaign tables and completed_models_summary.csv are historical.
Current summary writers reject destinations outside results/summaries.

## Verification And Remaining Exceptions

Current suite: 138 passed. Sync/inventory suite: 18 passed. See test-results.json
and durable suite logs. Registry bytes, frozen definitions, current science
source hashes and retained payload size/mtime inventories are unchanged; this
is structural preservation verification, not a new full weight-hash/load audit.
Active tasks continued without cancellation, new training or script rewriting.

project-view-verification.json records the mirror-only reading-chain, file scope,
Python syntax, checkpoint status, asset coverage and unfamiliar-AI answers.
github-sync/verification.json and status.json record mirror integrity and the
verified remote commit; the original five-minute timer is restored after push.

Remaining structural exceptions are protected material/index aliases, existing
historical scientific/execution bundles and service-owned Git working copies.
Formal, auxiliary benchmark and plotting Taylor helpers remain separately named
by responsibility in code/README; scientific calculations were not refactored.
No further project-wide restructure is proposed.
