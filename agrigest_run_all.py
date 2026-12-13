"""One-command offline reproduction from cached data."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import time
try:
    import resource
except ImportError:
    resource = None

ROOT = Path(__file__).resolve().parent

def main():
    start = time.perf_counter()
    for script in ["agrigest_data_preparation.py", "agrigest_eda.py", "agrigest_knn_train.py",
                   "agrigest_knn_predict.py", "agrigest_verify_results.py"]:
        print("Running", script, flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, check=True)
    dependencies = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "joblib", "threadpoolctl"]
    environment = {"python": sys.version, "platform": platform.platform(), "seed": 7,
        "packages": {p: metadata.version(p) for p in dependencies},
        "runtime_seconds": time.perf_counter()-start,
        "peak_child_rss_mib": (resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss /
            (1024**2 if sys.platform == "darwin" else 1024)) if resource else None,
        "cache_sha256": hashlib.sha256((ROOT / "data" / "agrigest_benin_1998_smote.csv").read_bytes()).hexdigest(),
        "reference_inputs_not_used_as_output_fallback": True}
    (ROOT / "outputs" / "agrigest_environment.json").write_text(json.dumps(environment, indent=2))
    print("Reproduction complete. New outputs are in outputs/.")

if __name__ == "__main__":
    main()
