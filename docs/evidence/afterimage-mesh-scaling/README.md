# Afterimage · How far can the RTX 3050 scale?

[Interactive comparison](compare.html) · [Summary CSV](summary.csv) · [Matched numerical check](paired.json) · [Architecture](../afterimage-mesh-rollout/README.md)

**Target 5M and 20M for interactive experiments.** The 20M model was the largest to finish 128 two-body futures within 33 ms at p95 in both sweeps. At 16 moving bodies the 5M model handled 128 plans within 70 ms at p95 on City. Even 100M can preview a small two-body scene within 100 ms at p95. All timings are inference only. The weights are random and give no evidence of physical accuracy.

The two passes cover **378 configurations and 5,640 timed calls** on the RTX 3050 Laptop. All completed without an out-of-memory failure. We use 33 ms as a frame reference and 100 ms as an interactive response target. The application would still need time to render, rank and verify outcomes.

## Ten imports, two moving bodies

All numbers are milliseconds. Each pair is median / p95. Both passes include transfers of starting states, actions and terminal states.

| Parameters | Width | 128 original | 128 precast | 3,553 original | 3,553 precast |
|---:|---:|---:|---:|---:|---:|
| 301,288 | 96 | 4.4 / 5.6 | 5.4 / 20.4 | 78.8 / 79.1 | 102.0 / 102.6 |
| 1,117,288 | 192 | 7.4 / 7.6 | 5.2 / 5.5 | 147.7 / 148.7 | 109.0 / 112.2 |
| 5,028,328 | 416 | 12.3 / 12.8 | 12.1 / 27.3 | 280.7 / 293.9 | 281.5 / 281.9 |
| 19,746,408 | 832 | 30.0 / 32.3 | 17.9 / 18.1 | 642.0 / 645.2 | 451.1 / 456.9 |
| 51,164,776 | 1344 | 59.6 / 59.7 | 39.0 / 42.6 | 1,230.5 / 1,231.0 | 1,004.6 / 1,057.6 |
| 100,631,784 | 1888 | 79.6 / 88.6 | 71.2 / 75.4 | 1,611.1 / 1,869.5 | 1,888.3 / 1,895.9 |

Only the original 301K run kept the full menu below 100 ms at p95. That result did not hold in the later sustained-load pass. Smaller previews are the safer choice when a user is dragging an object or editing a command. The 100M precast preview met 100 ms on 199/200 calls, but its median setup was 1.97 seconds. Reuse the session.

## City with moving objects

The table gives p95 milliseconds for precast weights. The last column is the highest allocated setup peak across all precast cases for each size, in MiB.

| Model | 8 bodies × 128 plans | 16 × 128 | 32 × 128 | 32 × 32 | 64 × 32 | Setup peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 301K | 13.9 | 27.0 | 64.9 | 18.5 | 47.1 | 325 |
| 1.12M | 14.9 | 33.2 | 84.9 | 22.4 | 64.5 | 326 |
| 5.03M | 34.5 | 69.5 | 182.4 | 48.5 | 134.0 | 361 |
| 19.75M | 60.1 | 124.7 | 315.7 | 84.7 | 236.2 | 711 |
| 51.16M | 142.5 | 304.1 | 698.9 | 183.9 | 492.3 | 1,167 |
| 100.63M | 244.9 | 511.3 | 1,165.1 | 304.8 | 784.9 | 1,683 |

The 19.75M model took 18.0 ms median on City and 18.3 ms on the 923,250-triangle tiled version with two balls and 128 plans. Increasing to 32 moving bodies raised the original City's median to 314.5 ms. Reducing to 32 plans brought it back to 83.5 ms. Dense pair interactions and attention remain the main scaling concern. Large tiled static territory is a different workload from densely interacting bodies.

**Paired timing check.** On City with two bodies and 128 plans, alternating original and precast sessions lowered median time by 7.7%, 8.7%, 12.9%, 17.9%, 21.4% and 26.6% in ascending size order. For the largest model this was 97.05 to 71.23 ms. All three output tensors matched exactly on the four checked starts per size. The laptop reached 87 °C during the long sweep, with observed GPU clocks varying from around 1.2 to 1.9 GHz under load. The slower full-menu results for some precast sizes and outliers in the short runs caution against attributing every difference between separate passes to weight storage.

## Method

We reused the [shared mesh model](../../../afterimage_wm/mesh_rollout.py) with two attention blocks, 32 channels per head, a 4× feed-forward expansion and a fixed 16-channel geometry field. Only the hidden width changes. The number of heads follows the width. Geometry pitch is 12.5 cm, and eight 150 ms steps cover 1.2 s. Frozen random initialization uses seed 37 for each size. No training, optimizer, checkpoint or goal labels are involved.

Each mode and width uses the same hashed collision data, four starts per world and 3,553 impulse sequences. The [sweep](../../../afterimage_wm/profile_mesh_scaling.py) uses ten real imports with 138–63,720 input triangles. Extra stress cases subdivide City twice or tile it 4 × 4 and 5 × 5, up to 923,250 triangles. The two active balls stay in the original region. Only City gets additional bodies, using the same translated copies as the prior component profile. Commands still act on the first ball.

* **Original** uses FP32 weight storage with FP16 autocast. **Precast** stores the linear layers in FP16 ahead of inference. The two modes keep FP32 state and use the same graph structure and autocast. Precast runs also release the eager validation's unused allocator blocks before timing. The [paired check](../../../afterimage_wm/check_mesh_scaling.py) isolates the weight change using copies of identical weights, with alternating order on the same four starts.
* **Previews** use the same evenly spaced indices across the menu at each size. Each configuration has 20 calls cycling over four starts. The pooled 128-plan result uses 200 calls. The **full menu** has 40 calls per size and mode, one per start, each using seven batches of 512. The last batch discards its unused rows. Results for the full menu on a single world have only four samples.
* **Latency** is synchronized wall time from CPU state and pinned commands through CUDA Graph execution and terminal states back on CPU. Each case first checks the graph's trajectories, pair and static logits against eager execution. Every timed terminal tensor must be finite and have the expected shape. The median pools individual measurements, and p95 is the nearest rank. Scene import, planning, scoring, exact replay and rendering are excluded.
* **Setup** includes mesh transfer, geometry encoding, warmups and graph capture after model creation and CUDA initialization. It is paid again for different scene geometry or graph shapes. CUDA Graph replay reuses memory allocated at capture. The raw `predict_mib` alone understates the footprint. `setup_mib` is the PyTorch allocated peak during setup. `reserved_mib` covers the allocator pool during prediction, which can include cached or virtual allocations beyond physical VRAM. Neither is a direct measurement of resident GPU memory or training requirements.
* The machine is a 4 GB RTX 3050 Laptop running PyTorch 2.6.0+cu124. Clocks and temperature varied under load. The two sweeps ran separately, in reversed width orders. Use [paired results](paired.json) for the direct comparison on City. Treat close cutoffs as uncertain and leave room for the rest of the application.

## Reproduce

Prepare the [pinned inputs](../afterimage-mesh-rollout/README.md#reproduce-the-panel) if missing. From the repository root, run sequentially with the GPU otherwise free.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_mesh_scaling --widths 96 1888 416 1344 192 832
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_mesh_scaling --packed --widths 832 192 1344 416 1888 96
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_mesh_scaling
.\.venv\Scripts\python.exe -B -m afterimage_wm.summarize_mesh_scaling
```

The raw files are named `width-<width>.json` and `width-<width>-packed.json`. The [summarizer](../../../afterimage_wm/summarize_mesh_scaling.py) checks the input fingerprint, architecture, case inventory, geometry coverage, timing counts and medians. Open the generated HTML locally. It has no server or network dependencies.

