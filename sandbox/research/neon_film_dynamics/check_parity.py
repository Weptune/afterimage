"""Step 1 diagnostic: check MuJoCo timestep parity and throughput on fresh seeds (50000..50015).
Does not touch any reserved seed ranges (0..999, 2001..2060, 2101..2160, 9001..9060).
"""
import importlib.util, math, os, sys, time
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SETUP_PATH = os.path.join(REPO, "sandbox", "benchmark", "course", "setup.py")

spec = importlib.util.spec_from_file_location("course_setup", SETUP_PATH)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)

def test_parity():
    seeds = list(range(50000, 50012))
    dts = [1 / 38400, 1 / 19200, 1 / 9600, 1 / 4800]
    ref_paths = {}
    times = {dt: 0.0 for dt in dts}
    max_errs = {dt: [] for dt in dts[1:]}
    mean_errs = {dt: [] for dt in dts[1:]}

    for s in seeds:
        c = setup.course(s)
        L = math.dist(c["planks"][0]["a"], c["planks"][0]["b"])
        up = 0.85 * L
        for dt in dts:
            t0 = time.perf_counter()
            traj = setup.run(c, up, seconds=4.2, dt=dt, every=1 / 480)
            times[dt] += time.perf_counter() - t0
            if dt == dts[0]:
                ref_paths[s] = traj
            else:
                ref = ref_paths[s]
                n = min(len(ref), len(traj))
                err = np.hypot(ref[:n, 1] - traj[:n, 1], ref[:n, 2] - traj[:n, 2])
                max_errs[dt].append(float(err.max() * 1000.0))
                mean_errs[dt].append(float(err.mean() * 1000.0))

    print(f"Parity check on {len(seeds)} courses (1 traj each, 4.2s horizon):")
    print(f"  dt=1/38400 (ref): {times[dts[0]]:.2f}s total ({times[dts[0]]/len(seeds):.3f}s/traj)")
    for dt in dts[1:]:
        mx = np.array(max_errs[dt])
        mn = np.array(mean_errs[dt])
        print(
            f"  dt=1/{round(1/dt):5d}: {times[dt]:.2f}s ({times[dt]/len(seeds):.3f}s/traj) | "
            f"mean_err med={np.median(mn):.4f}mm max={mn.max():.4f}mm | "
            f"peak_err med={np.median(mx):.4f}mm p95={np.percentile(mx,95):.4f}mm max={mx.max():.4f}mm"
        )

if __name__ == "__main__":
    test_parity()
