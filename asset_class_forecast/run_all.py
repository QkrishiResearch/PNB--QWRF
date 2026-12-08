"""
One-command reproducible runner for Issue #72 (Asset-Class Model Deliverable).

Usage:
    python asset_class_forecast/run_all.py           # full pipeline (verify -> FE v2 -> train -> deliverables -> tests)
    python asset_class_forecast/run_all.py --quick   # verify datasets -> deliverables -> tests (uses saved models)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ASSET_DIR = Path(__file__).resolve().parent


def _run(step_name: str, cmd: list[str]) -> None:
    print(f"\n=== [{step_name}] {' '.join(cmd)} ===")
    res = subprocess.run(cmd, cwd=ASSET_DIR.parent)
    if res.returncode != 0:
        raise SystemExit(f"[FAIL] {step_name} exited with code {res.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Issue #72 asset-class pipeline from one command.")
    parser.add_argument("--quick", action="store_true", help="Skip FE/training and verify saved deliverables + tests.")
    args = parser.parse_args()

    py = sys.executable
    _run("Verify v6 dataset", [py, str(ASSET_DIR / "v6_dataset" / "verify_v6.py")])
    _run("Verify v7 dataset", [py, str(ASSET_DIR / "v7_dataset" / "verify_v7.py")])
    if not args.quick:
        v7 = ASSET_DIR / "v7_dataset" / "results"
        _run("Feature engineering v1 (v7 data)", [
            py, str(ASSET_DIR / "feature_engineering_v1" / "fe_v6.py"),
            "--train", str(v7 / "synthetic_training_v7_train.csv"),
            "--test", str(v7 / "synthetic_training_v7_test.csv"),
            "--out", str(ASSET_DIR / "feature_engineering_v1"),
        ])
        _run("Feature engineering v2 (v7 data)", [py, str(ASSET_DIR / "feature_engineering_v2" / "fe_v6_v2.py")])
        _run("Train 5-class & 3-class benchmarks", [py, str(ASSET_DIR / "train1" / "train_benchmark.py")])
    _run("Generate p_g, confusion matrices & calibration", [py, str(ASSET_DIR / "train1" / "generate_issue72_deliverables.py")])
    _run("Write benchmark report from results", [py, str(ASSET_DIR / "train1" / "write_benchmark_report.py")])
    _run("Run Issue #72 unit tests", [py, "-m", "unittest", "discover", "-s", str(ASSET_DIR / "train1" / "tests"), "-v"])
    print("\n[OK] All Issue #72 pipeline steps and tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
