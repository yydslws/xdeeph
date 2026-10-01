# Runtime And Submission Rules

Read /share/lws/AGENTS.md, project AGENTS.md and HANDOFF.md before operating.
HANDOFF and experiments identify current work; methods/directional_smoothness/CURRENT.md
identifies the formal method. This file is stable runtime policy, not a progress log.

## Server And Paths

- Runtime truth is papp, accessible with ssh papp-gpu-bz. Local review mirrors
  are not runtime authorities. Prefer /share/lws/projects/xdeeph paths to aliases.
- Python: /share/lws/environments/deeph/bin/python; DeepH:
  /share/lws/environments/deeph/bin/deeph (deepx 1.3.2, Python 3.12.12).
  Never use DeepH-pack-v2 for v3 checkpoints or fall back to /home runtimes.
- Code responsibilities: training, evaluation, lifecycle, analysis, common.
  Unified current tests: tests. compat contains forwarding wrappers only;
  legacy contains historical documentation only, with recovery through Git.
- New training sites: runs/<material>/<run_id>/outputs; existing runs-v3, runs
  and retries stay protected in place. Retained models: checkpoints, with
  identities in control/bindings/checkpoints.json. Evaluation uses those bindings.
- Scientific definitions: experiments. Machine run state: control/runs; locks,
  reconcile and bindings: control. Raw results: results/<material>/<protocol>/<run_id>/.
  Generated summaries: results/summaries. Interpretation: experiment/results.md.
- ~/workdir/xDeepH and /share/lws/xDeepH are compatibility aliases. They do not
  establish current pipeline or model identity. code/CrI3 and code/NiBr2 are
  historical asset/index compatibility paths, not current implementations.

## Slurm And Storage

- Explicitly request --partition=gpu, --nodelist=qdd10nb24a10g1 and normally
  --gres=gpu:1. These are project policy, not a restriction on the whole cluster.
- Logs: /share/lws/slurm/%x-%j.out and %x-%j.err. No GPU inference on login nodes.
- Work, outputs, checkpoints, caches and temp files stay under /share/lws.
  Set TMPDIR/TMP/TEMP to project tmp; set XDG_CACHE_HOME, MPLCONFIGDIR,
  JAX_COMPILATION_CACHE_DIR and PYTHONPYCACHEPREFIX to independent directories
  beneath tmp. Never change HOME. No /tmp or /home project working files.
- Check actual work/output/temp/log filesystems. Root-partition fullness alone
  must not veto a /share task; retain actual scheduler errors.
- Inspect generated script and DeepH dry-run, then sbatch --test-only before
  submission. Check partition, node, GPU and all output paths.
- Before submitting, compare material, basis/effective size, backbone, seed,
  optimizer, network settings and budget with active/completed runs. Reuse
  existing work. Retry only documented failed/cancelled or explicitly new runs.
- Queue absence is not failure when accounting is unavailable. Keep submission
  history and completed stages. Do not infer new-run authorization from migration.

## Basis And Asset Protection

- Use absolute Gaussian/Bessel basis_num and IDs such as basis-gaussian-n96.
  Never introduce current c2/c3/c4/c6 aliases. Existing historical IDs stay facts.
- Gaussian 0 is the default sentinel for effective 128: display 128 and treat
  explicit 128 as identical for duplicate checks. Family size grids need not match.
- Weights, incomplete checkpoints, states, config, variables, split, logs,
  provenance, registries and unique inputs/results are persistent user data.
  Disk space, parent directory or extension does not authorize deleting them.
- Promotion: independent copy, full hashes/identity and load check, then execution
  reference update. Preserve originals. No in-place edits of retained models or
  configuration; runtime adaptation is an independent working copy.
- Follow the project's cleanup gate for separately authorized cleanup. This
  restructure never deletes training, checkpoint or original research evidence.

## Useful Read-Only Commands

Use squeue -u lws, sacct -u lws, scontrol show job -o <JOBID>, and read the exact
recorded Slurm stdout/stderr. Check the recorded run/site and canonical registry;
do not search for another model to replace an unavailable identity.

## Current Test Command

From code, with caches/temp configured under project tmp:
python -B -m unittest discover -s tests -t .
Retired implementations and tests are recoverable through Git history; do not
create copied source archives or implementation snapshots.
