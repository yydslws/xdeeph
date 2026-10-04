import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
from email.parser import BytesParser
import zipfile

root = Path(__file__).resolve().parent
assert sys.prefix == "/share/lws/environments/deeph-xlafix"
wheels = sorted((root / "wheels").glob("*.whl"))
assert len(wheels) == 3, "Require exactly three completed wheels"
expected = {"jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt"}
records = {}
for wheel in wheels:
    with zipfile.ZipFile(wheel) as z:
        meta_path, = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")]
        meta = BytesParser().parsebytes(z.read(meta_path))
        name = meta["Name"].replace("_", "-")
        assert name in expected and name not in records
        assert meta["Version"] == "0.11.0", (name, meta["Version"])
    records[name] = {"version": meta["Version"], "wheel": str(wheel),
                     "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}
assert set(records) == expected
subprocess.run(["/share/bin/uv", "pip", "install", "--python", sys.executable,
                "--no-deps", "--reinstall", *map(str, wheels)], check=True)
before = json.loads((root / "original-packages.json").read_text())
after = {d.metadata["Name"]: d.version for d in metadata.distributions()}
assert after == {n: v["version"] for n, v in before.items()}
(root / "wheel-installation.json").write_text(json.dumps(records, indent=2))
print(json.dumps(records, indent=2), flush=True)
