import importlib
import importlib.metadata as metadata
import json
from pathlib import Path
import traceback

root = Path(__file__).resolve().parent
report = {"packages": {}, "imports": {}}
for name in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "deepx-pack", "flax"):
    dist = metadata.distribution(name)
    files = [str(dist.locate_file(f)) for f in dist.files or ()
             if str(f).endswith(("/__init__.py", ".so"))]
    report["packages"][name] = {
        "version": dist.version, "path": str(dist.locate_file("")),
        "module_files": files[:3],
    }
    print(name, json.dumps(report["packages"][name]), flush=True)
for name in ("jax", "deeph", "deepx"):
    try:
        mod = importlib.import_module(name)
        report["imports"][name] = {"success": True, "path": mod.__file__}
    except Exception:
        report["imports"][name] = {"success": False, "traceback": traceback.format_exc()}
    print("import", name, json.dumps(report["imports"][name]), flush=True)
try:
    import jax
    report["gpu_devices"] = [str(d) for d in jax.devices("gpu")]
    print("GPU devices:", report["gpu_devices"], flush=True)
except Exception:
    report["gpu_error"] = traceback.format_exc()
    print(report["gpu_error"], flush=True)
before = json.loads((root / "original-packages.json").read_text())
after = {d.metadata["Name"]: {"version": d.version, "path": str(d.locate_file(""))}
         for d in metadata.distributions()}
report["versions_unchanged"] = (
    {n: v["version"] for n, v in before.items()} ==
    {n: v["version"] for n, v in after.items()}
)
(root / "installed-packages.json").write_text(json.dumps(after, indent=2, sort_keys=True))
(root / "verification.json").write_text(json.dumps(report, indent=2))
assert report["versions_unchanged"], "Python package versions changed"
assert report["imports"]["jax"]["success"]
assert report["imports"]["deepx"]["success"]
assert report.get("gpu_devices"), "JAX did not recognize a GPU"
