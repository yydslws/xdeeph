# Runtime And Submission Rules

Read /share/lws/AGENTS.md, project AGENTS.md and HANDOFF.md before operating.
HANDOFF and experiments describe current work. The formal method is
methods/directional_smoothness/CURRENT.md.

## Server And Paths

The runtime server is papp (ssh papp-gpu-bz). Local mirrors are for review.
Use /share/lws/projects/xdeeph rather than historical path aliases.
Python: /share/lws/environments/deeph/bin/python.
DeepH: /share/lws/environments/deeph/bin/deeph (deepx 1.3.2, Python 3.12.12).
Never use DeepH-pack-v2 for v3 checkpoints or fall back to /home runtimes.

Current code folders: training, evaluation, run_management, analysis, common, tests.
Old capacity-named scripts and lifecycle/experiment_lifecycle.py only forward;
compat holds other forwards and legacy describes retired code. Do not duplicate code.
New training outputs: runs/<material>/<run_id>/outputs.
Official saved models: checkpoints/<material>/<run_id>/model.
Model IDs and availability: control/mappings/models.json.
Historical runs-v3, runs and retries stay protected in place.

Experiment settings and conclusions: experiments/.
Run records: control/runs/. Submissions, job status updates, mappings and locks: control/.
Per-run results: results/<material>/<evaluation-method>/<run_id>/.
Summary results: results/summaries/.
~/workdir/xDeepH and /share/lws/xDeepH are old links, not current experiment records.
code/CrI3 and code/NiBr2 link to historical research files.

## Slurm And Storage

- Request --partition=gpu, --nodelist=qdd10nb24a10g1 and normally --gres=gpu:1.
  These are project requirements, not restrictions on the whole cluster.
- Logs: /share/lws/slurm/%x-%j.out and %x-%j.err. No GPU inference on login nodes.
- Work, outputs, checkpoints, caches and temporary files stay under /share/lws.
  Set TMPDIR/TMP/TEMP to project tmp. Set XDG_CACHE_HOME, MPLCONFIGDIR,
  JAX_COMPILATION_CACHE_DIR and PYTHONPYCACHEPREFIX to separate directories
  beneath tmp. Never change HOME. No project working files under /tmp or /home.
- Check actual work/output/temp/log filesystems. Root filesystem fullness alone
  must not block a /share task; keep actual scheduler errors.
- Inspect the submission script and DeepH dry-run, then sbatch --test-only before
  submission. Check partition, node, GPU and every output path.
- Before submitting, compare material, basis size, backbone, seed, optimizer,
  network settings and budget with existing completed or running/queued runs.
  Reuse existing work. Retry only recorded failed/cancelled or explicitly new runs.
- Queue absence is not failure when accounting is unavailable. Keep submission
  history and completed stages. Moving files does not authorize new training.

## Basis Sizes And Research Files

Use absolute Gaussian/Bessel basis_num and IDs such as basis-gaussian-n96.
No new c2/c3/c4/c6 aliases. Historical IDs remain unchanged.
Gaussian 0 means effective 128; display 128 and compare it as equal to explicit 128.
Gaussian and Bessel size grids need not match.

Weights, incomplete checkpoints, states, config, variables, splits, logs, history,
model lists and unique inputs/results are persistent user data. Directory name,
extension or storage pressure does not authorize deletion.
Moving a model requires independent copy, full file/hash and identity checks,
successful loading, then reference updates. Preserve originals. Never edit saved
weights/configuration in place; use independent working copies.
Follow the project cleanup rules for separately authorized cleanup.

## Read-Only Checks And Tests

Use squeue -u lws, sacct -u lws, scontrol show job -o <JOBID> and the recorded
Slurm logs. Check the recorded training site and model index. Do not substitute
another model for an unavailable original.

From code, with temporary files/caches below project tmp:
python -B -m unittest discover -s tests -t .

Recover retired code/tests from Git history rather than copied implementation folders.
