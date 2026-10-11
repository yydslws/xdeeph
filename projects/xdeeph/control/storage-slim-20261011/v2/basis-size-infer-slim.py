# Submit through v2/submit.py (whole-experiment estimate and 20 GiB gate).
# Default: --storage-mode stats-only. Compact: --storage-mode compact
# --storage-models MODEL_ID [MODEL_ID ...] --storage-structures SID [SID ...].
# Audit: --storage-mode audit --storage-models ONE_MODEL --storage-structures ONE_SID.
# Options follow positional arguments. No automatic per-model audit is kept.
"""Future manifest-aware CLI; original entry and old job plans stay read-only."""
import runpy
from pathlib import Path
if __name__=="__main__":runpy.run_path(str(Path(__file__).resolve().parent/"formal-infer-slim.py"),run_name="__main__")
