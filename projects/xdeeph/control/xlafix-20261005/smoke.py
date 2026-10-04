import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
name = sys.argv[1]
assert name in ("B32", "G128")
verification = json.loads((root / "verification.json").read_text())
assert verification["versions_unchanged"] and verification.get("gpu_devices")
assert (root / "wheel-installation.json").is_file()
test_dir = root / ("smoke-" + name)
config = test_dir / "config.toml"
before_hash = hashlib.sha256(config.read_bytes()).hexdigest()
outputs = test_dir / "outputs"
before_logs = set(outputs.glob("*/deepx.log"))
loss_re = re.compile(r"Train-Loss\s+([^\s|]+)\s*\|\s*Val-Loss\s+([^\s|]+)")
env = os.environ.copy()
env.pop("XLA_FLAGS", None)
env["PYTHONDONTWRITEBYTECODE"] = "1"
env["PYTHONUNBUFFERED"] = "1"
env["MPLBACKEND"] = "Agg"
stdout_path, stderr_path = test_dir / "stdout.log", test_dir / "stderr.log"

def read(path):
    try:
        return path.read_text(errors="replace")
    except FileNotFoundError:
        return ""

with stdout_path.open("x") as out, stderr_path.open("x") as err:
    process = subprocess.Popen(
        [sys.executable, "/share/lws/environments/deeph-xlafix/bin/deeph", "train", str(config)],
        cwd=test_dir, env=env, stdout=out, stderr=err, start_new_session=True,
    )
    outcome = None
    loss_line = None
    logs = set()

    def stop(*_):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    def interrupted(signum, _):
        stop()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        while outcome is None:
            logs = set(outputs.glob("*/deepx.log")) - before_logs
            texts = [read(stderr_path), read(stdout_path)] + [read(p) for p in sorted(logs)]
            if any("Algorithm index is out of range" in text for text in texts):
                outcome = "algorithm_index_out_of_range"
            else:
                for text in texts:
                    for line in text.splitlines():
                        match = loss_re.search(line)
                        if match:
                            try:
                                normal = all(math.isfinite(float(v)) for v in match.groups())
                            except ValueError:
                                normal = False
                            outcome = "first_normal_loss" if normal else "invalid_loss"
                            loss_line = line
                            break
                    if outcome:
                        break
            if outcome is None and process.poll() is not None:
                outcome = "unexpected_process_exit"
            if outcome is None:
                time.sleep(0.1)
    finally:
        stop()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

stderr = read(stderr_path)
start = stderr.rfind("Traceback (most recent call last):")
trace = stderr[start:] if start >= 0 else stderr
result = {
    "test": name, "job_id": os.environ.get("SLURM_JOB_ID"),
    "outcome": outcome, "first_normal_loss": outcome == "first_normal_loss",
    "loss_line": loss_line, "traceback_last_30_lines": trace.splitlines()[-30:],
    "deepx_logs": [str(p) for p in sorted(logs)], "child_returncode": process.returncode,
    "config_sha256_before": before_hash,
    "config_sha256_after": hashlib.sha256(config.read_bytes()).hexdigest(),
    "XLA_FLAGS": env.get("XLA_FLAGS"),
}
(test_dir / "result.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
raise SystemExit(0 if result["first_normal_loss"] else 1)
