# Timestep sensitivity in Afterimage

[Replay audit](accuracy.json) · [CPU timings](latency.json) · [GPU checks](scale-current.json) · [Original panel](README.md)

The editor and user-import runner use the revised solver. The historical v1 benchmark retains the original solver, discrete scoring rule and answer hashes. No fitting, checkpoint updates or learned ranking were involved.

## What changed

1. **Sliding friction.** In a controlled test a 1 kg solid ball slides from 2.5 m/s on a level plane. With effective friction 0.24, gravity 9.81 m/s² and no damping, its expected speed at 0.2 s is 2.029 m/s. Once rolling, conservation of angular momentum about the contact point gives 5/7 of its initial speed, or 1.786 m/s. The original speeds at 0.5 s ranged from 1.781 to 2.256 m/s as the step rate changed. That error moves the cue before it strikes anything else.
2. **Solver settings.** In [the isolated tests](../../physics.test.mjs), removing the 1 mm penetration tolerance alone reduced 480 Hz sliding-speed error at 0.2 s from 0.382 to 0.048 m/s. Switching from eight small steps with one internal iteration each to two with four each reduced it to 0.011 m/s. This second adjustment alone caused restitution errors of up to 0.179 on a sweep of equal-mass head-on impacts. Reducing predictive contact distance from 2 mm to 0.1 mm brought that error below 0.001 across the sweep. The shared [solver configuration](../../src/physics.js) keeps CCD enabled.
3. **Contact detection.** The old benchmark checked for geometric overlap once every 1/120 s even during finer integration. The new import runner listens for Rapier collision starts at each physics step, as the editor does. For the **same revised trajectories**, the original overlap rule disagreed across rates on 241/443 plans, versus 21/443 with events. These are simulator contacts within a small prediction tolerance. A near-graze can register without significant momentum transfer. Delivery scoring continues to use only the final position.
4. **Verification.** Under a selected future, choose **Check timestep sensitivity**. A separate local worker repeats the launch at 240 and 480 Hz. It compares each goal condition, the sequence of first contacts with the actor, the set moving at least 5 cm, the maximum launch path difference at 30 Hz and the largest final position shift across moving bodies. The button runs only on request. The editor still applies the 120 Hz launch. Ordinary replay verification checks repeatability at the same rate. Neither check validates the simulation against the real world.

## Fixed-input results

The [audit](accuracy.mjs) keeps the mesh, initial motion, impulses, physical command times, 1.2 s horizon and goal volumes fixed. It uses 120 original motion starts and 34 alternate environments, with each shared start counted once. It evaluates all 443 original winning interception plans and eight preassigned command indices per start as a control, including misses. The latter groups can overlap. Distances below compare final positions at 120 and 480 Hz.

| Metric | Historical | Revised |
|---|---:|---:|
| Target median, 443 plans | 20.64 cm | 1.66 cm |
| Target 90th percentile | 42.33 cm | 9.04 cm |
| Target worst case | 75.74 cm | 59.23 cm |
| Target drift above 10 cm | 371/443 | 42/443 |
| Median on four held-out worlds, 173 plans | 20.00 cm | 1.87 cm |
| Held-out 90th percentile | 41.45 cm | 16.40 cm |
| Median on 31 original deliveries | 32.75 cm | 2.09 cm |
| Control cue median, 1,232 plans | 11.17 cm | 0.51 cm |
| Control target median, 1,232 plans | 2.74 cm | 1.12 cm |

**Limits.** The remaining outliers concentrate in the hall and valley (24 and 8 of 42). The 480 Hz trajectory is a convergence comparison. Finer integration alone does not establish accuracy. The tradeoff in the gravity-only drop test is 1.02 cm vertical error after half a second at 120 Hz, up from 0.26 cm. The 12-block stack's maximum positional error after three seconds fell from 1.86 to 0.76 cm.

**Feasibility changed.** The old delivery destinations were derived from endpoints under the old dynamics. Of 31 historical command sequences, nine used to pass at every rate and three still pass at every rate under revised physics. Re-enumerating all 127 original plans per start finds four reachable goals under the new solver. All four have a common solution across rates. 142/154 interception starts have at least one common solution. These counts are ceilings on this action menu. They do not establish that an autonomous planner finds the answers or that the original two-stage requirements still hold. Keep all original goals in the report. Revalidate future targets and compare a wider action menu before using any generated labels for training.

## Cost on the laptop

Rapier runs in CPU WebAssembly. The [timing harness](latency.mjs) holds the import in memory and interleaves seven warm runs per configuration on one Ryzen 5 6600H thread. Each run evaluates all 127 full 1.2 s plans on one development start per world. Times exclude initial import, rendering and worker creation.

| Median batch time | Historical 120 Hz | Revised 120 Hz | Revised 480 Hz |
|---|---:|---:|---:|
| Lounge | 262 ms | 229 ms | 770 ms |
| Terraces | 240 ms | 202 ms | 649 ms |
| Valley | 287 ms | 259 ms | 844 ms |

On a separate two-second bank shot, the warm 120 Hz replay took 5.1 ms. The optional pair of finer simulations added 26.4 ms before UI and worker overhead. Timing varies by hardware and scene.

The optional RTX 3050 Laptop CUDA audit tests only the bounding-box search on 2,032 queries from the revised trajectories. The grouped method matched every candidate ID from the exhaustive scan in all four workloads up to 325,632 triangles. The GPU code remains separate from the browser's solver. PyTorch allocation excludes graphics and driver memory.

The starter cascade uses thinner dominoes at 0.59 m spacing and lighter 0.07 kg targets to keep the indirect transfer working. The bank planner tries the quicker of its first two launch speeds first. Existing saves retain their contents, but simulated outcomes can change under the new solver.

## Reproduce

Use the [v1 setup](README.md#reproduce) once to populate the locked local cache. Run from `sandbox`. Results go to `test-output/unfamiliar/`.

```powershell
npm.cmd test
npm.cmd run check:unfamiliar
npm.cmd run check:accuracy
node pilot/unfamiliar/sweeps.mjs --current
..\.venv\Scripts\python.exe -B pilot/unfamiliar/scale.py --current
```

The final two commands are optional. The Python step requires CUDA PyTorch and NumPy.

