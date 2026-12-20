# 3D world model · preflight evidence

[Architecture decision](../../AFTERIMAGE_WORLD_MODEL.md) · [Raw forward measurements](preflight.json) · [Bank audit](world-model-audit.json) · [Fresh moving cases](world-model-motion.json)

**No training, optimizer, backward pass, checkpoint change or production planner change.** The network runs with random weights. The accuracy measurements below use existing planners and a deterministic control. They say nothing about the accuracy of the untrained network.

## 1. Can a perfect ranking of our existing actions solve the task?

We simulated all 127 original initial proposals in each of the 448 single-launch [multi-stage cases](../../../sandbox/pilot/STAGES.md). There were 56,896 candidate executions, plus separate route checks on ordinary successes. The per-layout ceiling counts cases with at least one candidate passing both checks. Scene-specific extra proposals and later refinements are outside this pool. The ceiling only applies to reordering these 127 actions.

| 64 layouts each | Ordinary success available | Strict solution available | Strict successful actions out of 8,128 |
|---|---:|---:|---:|
| Bank before transfer | 14 | 12 | 12 |
| Transfer before bank | 64 | 64 | 1,791 |
| Opening before transfer | 60 | 0 | 0 |
| Moving shutters | 64 | 64 | 1,010 |
| Moving relay | 62 | 62 | 483 |
| Moving target | 63 | 63 | 452 |
| Free fall | 59 | 59 | 337 |
| **Total** | **386** | **324** | **4,085** |

Every case has an independently verified [feasible action](../../../sandbox/pilot/stage-certificates.json). The opening task requires expansion into new actions even with perfect scoring. The transfer-before-bank task instead has many valid candidates. A planner must distinguish the correct order from a shortcut.

## 2. How much is the missing velocity worth?

In the original moving-world set we ranked the same proposals by minimum cue-to-relay center distance during linear free flight. Using relay velocity changed the ordering in all 96 matched pairs and put a solution in the first seven in 178/192 worlds. Assuming a static relay put one in 1/192. The ranking explicitly receives which object must be struck first from the goal. It does not predict the subsequent transfer, contact dynamics or final goal.

We then ran the fixed rule on 192 **fresh** cases, indices 600–663 per moving family. These are 96 paired layouts from the same generators. They were excluded from the original candidate audit. Both members have identical poses, target velocity and gravity. Only the relay's lateral direction changes. No labels, witnesses or physics feedback enter the initial ranking. Both original methods have zero special scene proposals here, checked by assertion. The same 16-future limit includes the reference, seven ranked shots and up to eight refinements. Each success must replay identically. No new timing comparison is claimed.

| Ranking | First alternative | Within first seven | Within full cap | Both members solved / 96 | Mean futures |
|---|---:|---:|---:|---:|---:|
| Scene-aware geometry | 19 | 32 | 119 | 38 | 11.20 |
| Frozen hybrid | 29 | 50 | 129 | 37 | 10.21 |
| Closest approach, ignore relay velocity | 0 | 4 | 100 | 27 | 13.24 |
| Closest approach, use relay velocity | 111 | 175 | **188** | **92** | **3.76** |

| Within full cap, 64 cases each | Geometry | Frozen hybrid | Static closest | Moving closest |
|---|---:|---:|---:|---:|
| Crossing relay | 47 | 48 | 48 | 64 |
| Moving target | 35 | 38 | 26 | 62 |
| Free fall | 37 | 43 | 26 | 62 |

All successful velocities failed on the reversed-motion counterpart. The last two task families exercise underlying routines with moving targets that the editor currently rejects. There is no evidence here about arbitrary mesh imports, new laws or games. The next final evaluation needs new, sealed generators. This panel is now development data.

## 3. Can we run the proposed network locally?

We exported 512 live Rapier states, including the two-action layouts at reset. On one scene per family we also changed angular and linear velocity in the running physics engine and confirmed that the exporter saw the change. The network accepts only physical fields and action tensors. Its contact logits changed in 96/96 velocity pairs at matched query actions. Random weights suffice for this wiring test. It is possible for every logit to change and every decision to be wrong.

CPU checks also covered body permutations, horizontal translations, independent branch evaluation, fixed-body locks, quaternion normalization, symmetric contact logits, action sensitivity, rejection of extra top-level labels, a fast crossing between sample times, and free fall with learned corrections zeroed. The prototype does not guarantee yaw equivariance, energy conservation, contact accuracy or calibrated uncertainty.

### GPU measurements

RTX 3050 Laptop GPU, 4 GB, PyTorch 2.6.0+cu124. Warm, synchronized FP16 autocast with FP32 physical state. Each branch covers eight 250 ms intervals. Synthetic size fixtures repeat and shift exported body records to exercise the intended tensor dimensions. Each cell has five eager warmups and 20 measurements per execution path. The table shows milliseconds and peak PyTorch memory for one profile at a time. Memory includes a check against eager execution after changing the first action buffer.

| Parameters | Bodies | Branches | Eager median | CUDA Graph median / p95 | Allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|
| 267,672 | 5 | 128 | 66.89 | 4.58 / 4.61 | 22 / 56 |
| 267,672 | 8 | 128 | 41.72 | 5.41 / 5.50 | 25 / 78 |
| 267,672 | 16 | 128 | 40.31 | 11.17 / 11.22 | 43 / 106 |
| 267,672 | 32 | 128 | 39.02 | 32.96 / 33.04 | 113 / 266 |
| 267,672 | 64 | 32 | 39.05 | 28.51 / 28.61 | 109 / 260 |
| 267,672 | 8 | 512 | 38.96 | 16.87 / 16.93 | 47 / 110 |
| 1,941,144 | 8 | 128 | 54.01 | 13.50 / 13.59 | 37 / 86 |

Captured graphs used fixed shapes and addresses. After changing an action, replay matched fresh eager execution within the test tolerance and changed the first predicted state. The graph median excludes capture, host transfer, scene extraction, proposal generation, scoring, physics verification, UI and cold start. GPU memory figures exclude driver and other process overhead. Training memory and browser deployment remain unmeasured. Do not equate this timing with a complete interactive search.

## Reproduce from the repository root

The Node scripts require the existing sandbox dependencies. The sizing script requires the CUDA environment. Use `--checks-only` for CPU structural checks after exporting states.

```powershell
Push-Location sandbox
node pilot/world-model-state.mjs
node pilot/world-model-audit.mjs
node pilot/world-model-motion.mjs
Pop-Location
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_rigid_probe
```

The first script writes raw public states into `sandbox/test-output/`. The next two write the JSON files there for comparison against the saved copies above. The Python script writes `preflight.json` in this directory. Run the timing sweep without simultaneous CPU or GPU benchmarks.

