# Afterimage · Where the collision prediction goes wrong

[Inspect individual cases](viewer.html) · [Full metrics by world](impact.json) · [Original comparison](../afterimage-mesh-training/README.md)

**The largest recoverable error is in the target's velocity at the end of the impact step.** Correcting that 3D vector once cut final target error by 49–61% across the four frozen networks. All 16 model–world combinations improved. Supplying only the right magnitude made the aggregate error worse for every model. The direction of the correction matters.

## Contact detection and timing

The original [Delivery v2](../../../sandbox/pilot/unfamiliar/delivery-v2/README.md) test split contains 1,457 ball-to-ball contacts in 56,848 plans. We replayed all hits on City, Hall, Quarters and Town. Timing uses the peak logit among 32 bins at 37.5 ms resolution. The detection threshold comes from the previous development split. A missed contact still has a peak, so we report both all-hit and detected-only errors.

| Model | Detected | Mean absolute timing error | Detected only | Exact bin | Same 150 ms interval | Mean signed error |
|---|---:|---:|---:|---:|---:|---:|
| 301K | 70.0% | 75.6 ms | 48.0 ms | 25.8% | 68.8% | −43.8 ms |
| 1.12M | 71.5% | 79.3 ms | 51.8 ms | 23.4% | 70.4% | −55.0 ms |
| 5.03M | 67.9% | 70.2 ms | 48.5 ms | 25.6% | 68.8% | −38.9 ms |
| 19.75M | 54.4% | 97.4 ms | 56.3 ms | 18.4% | 61.0% | −55.2 ms |

Negative signed errors mean early peaks. In the [current model](../../../afterimage_wm/rigid_probe.py) the contact and state heads read related features, but the predicted contact logits never enter the state update. Overriding the pair event readout on City changed the logits and left all four models' trajectories bit-identical. Better timing supervision could still improve shared features. Editing only the output logits at inference cannot repair the trajectory.

## Contact geometry and momentum

We replayed each schedule with ball-to-ball collision disabled while keeping the same mesh, gravity, actions and initial state. In 1,442 cases the target's velocity first differed from the control by more than 0.001 m/s one 120 Hz tick after Rapier signaled contact. Fifteen never reached that threshold. For 68 contacts, that single tick shifts the response into the following 150 ms step. Timing above uses the event. Velocity diagnostics use the step containing the first observable response.

We measure **net transfer** at the end of that step. Subtract the no-contact simulator velocity from the true or predicted target velocity and multiply by the 1 kg target mass. This includes effects of the environment during the interval. It cannot isolate the instantaneous contact impulse. The common reference also means an inaccurate passive trajectory can affect the estimated transfer. A separate contrast below subtracts the model's own no-action forecast.

For 1,395 transfers of at least 0.25 N·s, median reference magnitude was 1.42 N·s. The axis is the line from the cue to the target at the true event time, using linear interpolation of the model's 150 ms samples. Interpolating the simulator samples the same way has 1.4° median error. The real transfer differs from the measured axis by a median 8.6°.

| Model | Median axis error | Median transfer angle error | Median predicted / true magnitude | Below half strength | Magnitude on exact timing bins |
|---|---:|---:|---:|---:|---:|
| 301K | 13.7° | 94.1° | 30% | 74.9% | 27% |
| 1.12M | 15.4° | 77.8° | 29% | 75.6% | 29% |
| 5.03M | 17.3° | 70.0° | 35% | 70.0% | 32% |
| 19.75M | 17.0° | 69.5° | 44% | 56.7% | 37% |

The last column conditions on a peak in the correct bin, regardless of confidence. The angle comparison is descriptive. It does not show that the network explicitly represents a contact normal. Excluding predicted transfers smaller than 0.25 N·s still gives median errors of 93°, 81°, 69° and 69°. In the ground plane alone the medians are 101°, 69°, 62° and 62°.

## Controlled interventions

For final errors we require a transfer of at least 0.25 N·s and **at least 300 ms remaining** after the response step. This leaves 832 identical cases across widths. Without that restriction a last-step reset could set the final answer directly. Each intervention replaces only the named values at a single boundary, then resumes the same frozen model with all remaining commands. Results are mean Euclidean errors in centimeters at 1.2 s. They are diagnostic interventions using simulator information, with no access to these corrections during ordinary inference.

| Model | Uncorrected | Transfer direction only | Transfer magnitude only | Target velocity | Target position | Full state of both bodies |
|---|---:|---:|---:|---:|---:|---:|
| 301K | 90.1 | 73.4 | 120.6 | 36.8 | 70.6 | 33.2 |
| 1.12M | 76.3 | 61.2 | 102.6 | 29.8 | 61.0 | 23.0 |
| 5.03M | 77.5 | 64.1 | 84.1 | 37.7 | 60.4 | 26.2 |
| 19.75M | 87.0 | 72.3 | 95.5 | 44.3 | 64.7 | 22.6 |

Direction and magnitude are changed relative to the no-contact reference, keeping the other predicted component. Correcting both sets the true target velocity. This helped on 752, 744, 739 and 716 of 832 individual trajectories respectively. The same pattern holds on the 649 cases at or above 1 N·s. The interventions overlap and their effects cannot be added.

### Before impact

Replacing the two positions at the start of the response step lowered mean final error by 2–8 cm. Replacing the two linear velocities at that boundary increased it, even though these are simulator values.

| Model | Uncorrected | Positions reset | Linear velocities reset | Rotation and spin reset | All pre-impact state reset |
|---|---:|---:|---:|---:|---:|
| 301K | 90.1 | 85.4 | 118.8 | 95.2 | 121.5 |
| 1.12M | 76.3 | 73.9 | 115.8 | 82.0 | 127.7 |
| 5.03M | 77.5 | 72.7 | 97.5 | 84.5 | 111.9 |
| 19.75M | 87.0 | 78.5 | 113.3 | 90.5 | 125.2 |

The model may already be spreading a response across multiple steps or relying on state errors that compensate for one another. These restarts do not distinguish those explanations. Even with the complete correct input state at the step boundary, median transfer angle errors remain 79–85° and magnitude ratios 32–36% over the 1,395 transfers. Improving the approach alone is unlikely to solve this.

### Timing of motion and subsequent drift

For each rollout compare the target velocity sequence to its predicted no-action counterpart. Locate the largest step-to-step change in this difference. This is a response timing proxy and can include later bounces. The no-contact simulator control ended at the same target position as no action in every case. The largest reference change was in the first response interval in 786 of 832 cases.

| Model | Peak change early | Same interval | Late | Error after 150 ms | After 300 ms | After 450 ms |
|---|---:|---:|---:|---:|---:|---:|
| 301K | 437 | 95 | 300 | 10.6 cm | 18.0 cm | 29.5 cm |
| 1.12M | 229 | 185 | 418 | 9.8 cm | 14.3 cm | 22.1 cm |
| 5.03M | 84 | 233 | 515 | 8.7 cm | 16.7 cm | 26.4 cm |
| 19.75M | 333 | 241 | 258 | 8.6 cm | 14.0 cm | 22.6 cm |

Drift columns use a fixed subset of 480 impacts with 450 ms remaining, starting from both exact post-impact states. Some later motion can include secondary contacts. All four mean errors exceed the 14 cm goal radius by 300 ms.

On the 649 stronger cases, the 5M model's median target velocity change versus its no-action forecast was 0.37 m/s at the response boundary and 0.67 m/s 300 ms later. The simulator equivalents were 1.96 and 1.41 m/s. Delayed response does not account for the entire magnitude gap.

## What to test next

Start with a contact-conditioned update on the 5M model. Estimate a contact time and normal, predict a nonnegative normal impulse and a bounded tangential component, apply equal and opposite pair impulses, then integrate the remaining time with external forces handled separately. Compare against an identical-width residual model with extra velocity-change supervision alone. Track pre-contact motion on misses, the time of peak response and verified goals at a fixed search budget. Use fresh worlds for confirmation because these four were inspected during diagnosis.

## Reproduction and checks

Use the four local [training checkpoints and saved predictions](../afterimage-mesh-training/README.md). From the repository root run

```powershell
node sandbox/pilot/unfamiliar/mesh-impact.mjs
.\.venv\Scripts\python.exe -B -m afterimage_wm.mesh_impact
.\.venv\Scripts\python.exe -B -m afterimage_wm.report_mesh_impact
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_mesh_impact
```

The [replay script](../../../sandbox/pilot/unfamiliar/mesh-impact.mjs) matched every cached first-contact tick. The largest replay endpoint difference was 6.4 mm. Pre-contact positions matched the disabled-contact controls at all model boundaries. [Batched restarts](../../../afterimage_wm/mesh_impact.py) reproduce saved terminal positions of the target, peak scores and bins within numerical tolerance. Restarting from a model's own state reproduces its endpoint. The [report](../../../afterimage_wm/report_mesh_impact.py) checks prior detection counts, timing and contact endpoint errors. The 16 starts share many schedules, so observations are correlated. Each width has one seed. No training, new thresholds, editor modifications or checkpoint writes are part of this diagnostic.

