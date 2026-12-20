# Ball launch pilot

The [multi-stage benchmark](STAGES.md) checks contact chains, moving-world pairs and a second decision after the scene changes. [Compare recorded attempts](stage-review.html).

The [scene-aware search experiment](SCENE.md) compares the original rankings with the same methods given priority launches derived from scene geometry.

The [harder benchmark](ROUTES.md) adds 384 solvable layouts with indirect collisions, bank shots and obstructed paths, plus three playable examples.

The [adaptive search benchmark](ADAPTIVE.md) compares the frozen network, geometry and their combination on 512 new layouts, including editor timing on a 48-layout subset.

The [frozen comparison audit](FROZEN_AUDIT.md) follows the original result through ranking, launch selection and refinement on additional layouts. It includes the measured effects of spacing and speed preferences.

Can learned proposal ranking reduce the number of full physics simulations needed to find a valid shot? The task is to hit a fixed target without touching a fixed barrier over two seconds. A layout counts as solved if at least one changed launch satisfies both conditions in Rapier. The budget includes one original launch.

## Results

| Initial candidate strategy | Physics runs per layout | Standard layouts solved | Taller walls and narrower targets solved |
|---|---:|---:|---:|
| Existing guided planner | 32 | 95/96 | 78/96 |
| Existing guided planner | 16 | 63/96 | 16/96 |
| Analytic geometry ranking | 16 | 95/96 | 90/96 |
| Neural ranking | 16 | 95/96 | 87/96 |

The network matched the 32-run planner on the same 95 standard worlds with half the physics calls. Geometry tied on total solves and was slightly ahead on the harder set. On that set four worlds were solved only by geometry and one only by neural ranking in their paired comparison. This small pilot gives no clear evidence for a learned advantage over geometry. It measures solve rate under a physics budget. Preselection costs additional CPU time. Neither a latency improvement in the browser nor generalization to arbitrary imported scenes follows from these counts.

All methods use identical launch bounds and the same two refinement rounds. The 16-run rankers score 127 inexpensive candidate velocities from a larger initial proposal set, retain seven diverse velocities plus the original, and use eight further physics calls to refine. Geometry uses proximity of the free-flight parabola to the target box, penalizing earlier intersection with the barrier box. The learned score multiplies predicted target contact by one minus predicted barrier contact. Both subtract a small speed penalty. The guided planner directly simulates its bounded first-round proposals. Changing that budget changes the number of ballistic samples available in its first round.

## Model

The proposal model is a 7,962-parameter feed-forward network with 32 input features, two 64-unit ReLU layers and 26 outputs. Its inputs describe the ball, gravity, velocity, two boxes and approximate ballistic clearances in a target-aligned frame. It outputs two contact logits and eight 3D positions sampled at the nearest 30 Hz frames to quarter-second intervals. The contact outputs rank candidates. The trajectory output is an auxiliary prediction and a visible diagnostic. It does not drive physics or establish goal success.

Training used 160 procedural layouts and validation used 32 more with 48 launches per layout. Seeds run from 10000 to 10191. The loss combines binary cross entropy for the contacts with 0.2 times standardized trajectory mean squared error. The lowest validation loss occurred at epoch 14 of 70. Validation mean 3D position error was 1.59 m across time and 2.68 m at two seconds. The model omits the rest of the scene, including extra ramps, obstacles, moving objects and mesh cavities. The deployed geometry approximation may differ considerably from actual colliders. Broader tests would need to vary scene families and compare against strong non-neural ranking methods.

The standard test uses seeds 80000–80095. The exploratory stress test uses 90000–90095 and changes wall and target dimensions and heights. Neither split participates in training. All tests share a procedural family with one ball, one target, one wall and the floor.

## Reproduce

From the sandbox directory with Node 22.12+ and dependencies installed, evaluate the bundled weights.

```powershell
node pilot/benchmark.mjs
node pilot/benchmark.mjs --hard
```

The reports in `test-output/benchmark.json` and `test-output/benchmark-hard.json` include results by seed. The optional training sequence below replaces `src/shot-model.json` and rebuilds the offline HTML. It requires PyTorch. The pilot used PyTorch 2.6.0 with CUDA 12.4 on an RTX 3050 Laptop GPU. Numerical results can vary by device.

```powershell
node pilot/collect.mjs
node pilot/features.mjs
..\.venv\Scripts\python.exe pilot/train.py
npm run build
```

