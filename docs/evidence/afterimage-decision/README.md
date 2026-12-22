# Decision-focused V2 before training

The [decision head](../../../afterimage_wm/gen2/decision.py) and [live planner](../../../sandbox/mujoco_native/decision_planner.py) rank competing actions, measure disagreement and choose whether to keep searching. The planner uses the existing frozen motor readouts and MuJoCo. Its 16,475 new parameters have received **no training**. Zero-initialized output layers leave an explicit voting and stopping rule in control. The default browser planner is unchanged.

## Try it locally

From `sandbox`, run `npm run check:decision` with the [project environment](../../../sandbox/README.md) and CUDA PyTorch. The [check](../../../sandbox/mujoco_native/check_decision.py) runs synthetic cases, scores the saved banks and compares 12 live searches with archived decisions. It writes [results and selections](results.json). It verifies all frozen weight digests and the decision head's initial and final state.

For an imported actuated MJCF, use this Python API with `sandbox/mujoco_native` on the module path. Start the public model and demonstration from its default reset pose. The demonstration is a single 1.5-second clip with 18 increasing native end ticks, 18 held actuator vectors and 18 frames of center-of-mass positions in native coordinates, ordered by `v2_adapter.moving_bodies(base)`. The task takes the native scenario compiler's rules and duration in ticks.

```python
from decision_planner import DecisionRuntime
from demo_physics import Demo

runtime = DecisionRuntime()  # reuse across worlds
planner = runtime.calibrate(base, Demo(ticks, commands, positions))
result = planner.search(dict(steps=steps, rules=rules), budget=49, seed=3181)
print(result['status'], result['selected'], result['examined'])
print(result['ranked'][:5], result['history'])
```

A commit returns a proposed three-stage or constant direct-control recipe with `verified=False`. The caller owns validation in the actual environment. Abstention returns no recipe. This interface does not execute an action, accept arbitrary starting snapshots, or infer unobserved control schedules. It is a research interface for local simulation.

## Decision inputs and policy

- Calibrate four physics estimates from the same demonstration. They are the quick conventional fit, analytic V2, V2 with learned residuals and V2 without the analytic estimate. Reuse them across goals. The public nominal model proposes actions sequentially. Each estimate simulates each proposed action. The hidden simulator is reserved for evaluation.
- Model inputs are a three-stage control sequence per action, four signed normalized goal margins and four contact timelines. The weakest predicate sets the margin. Ordered contact, avoidance and deadline rules use their native Boolean result with margin ±1. Contact timelines record any nonpositive-distance contact at each solver tick. They cannot identify the pair of bodies responsible. The head pools actuator features across variable control dimensions.
- Initial ranking uses the median margin divided by a scale of 0.10 plus the population standard deviation of the four margins plus 0.25 times the fraction of ticks where the estimates disagree about contact. A sigmoid converts this score to a confidence proxy p. Ambiguity is 4p(1−p). Both confident failures and confident successes have low ambiguity. Neither this value nor p is a calibrated probability.
- Three of four estimates must predict success and p must be at least 0.5. Rank eligible candidates by score, retaining the first on ties. Before the deadline, require at least five stable candidates, p ≥ 0.85 and estimated gain ≤ 0.10. With R slots left, the initial gain is (1−p)R/(R+4). The trainable continuation readout also sees the best candidate, running averages and remaining budget. At the deadline, take the best eligible proposal or abstain. Unstable simulations consume budget and cannot be selected. These defaults are design choices, not optimized thresholds.
- The forward pass uses only running prefixes. Future commands and oracle results cannot influence earlier choices. The live generator stops proposing when the policy commits. The separate loss function supports hit classification, pairwise ranking with more weight on hard finalists, a signed-margin Laplace loss and a continuation target for prefixes whose incumbent would fail while a later candidate succeeds. Synthetic targets exercised the losses. No validation or test labels were used for fitting.

## Frozen replay

The [existing ranking panel](../afterimage-ranking/README.md) was already examined in earlier work. These checks assess wiring and behavior on known cases. They provide no fresh generalization claim. The 960 main requests cover 160 configurations, three seed pairs and two goals. The 180 imported requests are separate. The replay supplies only the four public channels to the head. Outcome labels are scored after choices are sealed. Live checks regenerate commands, margins and stopping decisions from the public model and observed demonstration.

| Policy on main panel | Solved /960 | Failed proposals | Abstained | Mean actions examined | Mean simulator calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Analytic V2, first passing | 550 | 230 | 180 | 25.45 | 49.91 |
| Analytic V2, best of 49 | 599 | 181 | 180 | 49.00 | 97.00 |
| Frozen residual, best of 49 | 574 | 195 | 191 | 49.00 | 97.00 |
| Decision head, all 49 | 567 | 96 | 297 | 49.00 | 244.00 |
| Decision head, adaptive | 563 | 100 | 297 | 38.56 | 191.79 |
| Decision head, cap of 19 | 331 | 48 | 581 | 17.31 | 85.56 |

Adaptive stopping ended 397/960 searches early. It examined 21.3% fewer candidate actions than the same head with all 49, at a net cost of four solves. It succeeded on 563/663 submitted proposals (84.9%) and 563/960 requests (58.6%). On imported worlds it solved 96/180, submitted 126 proposals and stopped early 96 times. Full-budget analytic V2 solved 92/180 there. The adaptive head gives up coverage to reduce incorrect submissions.

Simulator calls are counts implied by the saved prefixes. For K actions the ensemble uses four simulations per candidate plus K−1 public proposal replays. A single estimate uses K simulations plus K−1 public replays. These counts exclude calibration, final execution, scoring and startup. The live ensemble separately calibrates each method with five simulations. **The adaptive ensemble still costs more than a single estimator.** Limiting it to 19 actions keeps the maximum calls below a full 49-action single-estimator bank, but gives up many successful plans. This is not a wall-clock speedup.

| Ambiguity of selected proposal | Main failures | Imported failures |
| --- | ---: | ---: |
| Below 0.25 | 11/218 (5.0%) | 9/63 (14.3%) |
| 0.25 to below 0.75 | 35/261 (13.4%) | 6/39 (15.4%) |
| At least 0.75 | 54/184 (29.3%) | 15/24 (62.5%) |

Ambiguity separated easier and riskier proposals on these panels. The estimates share inputs, model assumptions and biases, so consensus can be wrong. The next useful test is a cheap single-estimator screen with extra simulations reserved for uncertain finalists. Keep the current test banks out of training and compare verified successes at matched total simulation cost.
