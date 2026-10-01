# CrI3 Short Retraining

Seven new runs explicitly requested on 2026-10-01 after the original short-rerun checkpoints were deleted. Training configs reuse the original generator and wide-blocks-5 backbone, seed 42, batch size 1, warmup 1000, and decay 44000. The preserved data split has the same SHA-256 as all seven frozen original records.

All new weights and training evidence remain under runs/CrI3/runs-v3/retrain-20261001-basis-*/outputs. This campaign only holds manifests and submission records. The old frozen plan and checkpoint identities are preserved. These runs are new models and are not substitutes for the old checkpoint hashes.

Each run has config.toml, submit.sh, and provenance.json. Slurm uses the gpu partition, qdd10nb24a10g1, one GPU, four CPUs, 48 GiB RAM, and a 50-hour limit. All caches and temporary files use the project's tmp directory; Slurm logs use /share/lws/slurm.
