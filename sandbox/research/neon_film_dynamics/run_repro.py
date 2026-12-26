"""Single-command deterministic reproduction of the Neon Film Dynamics pilot.

Usage:
  python run_repro.py --out outputs_repro
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run_step(cmd):
    print("\n>>>", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        raise SystemExit(f"Step failed with exit code {rc}: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"))
    ap.add_argument("--out", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--seeds", default="11,22,33")
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    if not args.skip_data:
        run_step([py, os.path.join(HERE, "build_dataset.py"), "--split", "smoke", "--out", os.path.join(args.data, "smoke")])
        run_step([py, os.path.join(HERE, "build_dataset.py"), "--split", "all", "--out", args.data])
    run_step([py, os.path.join(HERE, "test_contract.py"), "--smoke", os.path.join(args.data, "smoke"), "--full-data", args.data])
    run_step([py, "-u", os.path.join(HERE, "train_and_eval.py"), "--data", args.data, "--out", args.out, "--epochs", str(args.epochs), "--seeds", args.seeds])
    run_step([py, os.path.join(HERE, "make_visuals.py"), "--data", args.data, "--out", args.out])
    if not args.skip_video:
        run_step([py, "-u", os.path.join(HERE, "video_check.py"), "--data", args.data, "--out", args.out, "--n", "12"])
    run_step([py, os.path.join(HERE, "summarize_results.py")])


if __name__ == "__main__":
    main()
