# Afterimage V2 on 25 unfamiliar imports

**Use the known simulator by default.** A short demonstration helped select a better simulation in many worlds, but the current neural corrections reduced accuracy overall. Keep V2 available for side-by-side comparison. There is no case here for silently overriding a user's game physics or robot model.

We measured 975 demonstrations and 3,900 forecasts with the frozen sandbox model on an RTX 3050 Laptop GPU. The 25 imported colliders include interiors, cities, terrain and game maps, from 50 to 93,621 triangles. Five files were new to this study. Twenty came from prior planner work. None matched the 240 V2 training meshes. Each test uses added rigid bodies, a known impulse and exact positions, with one control or one hidden effect. The reference is simulated. These results cover neither real recordings nor project import with scripts and controllers.

## Which forecast should we use?

Mean position error of the pushed object over 1.5 seconds in centimetres. Lower is better. Each demonstration is followed by four new actions from reset. The replay choices below use only the demonstration and remain fixed for those four actions.

| Conditions | Queries | Physics | V2 with nominal demo | V2 with real demo | Two-sample estimator | Choose physics or estimator | Also allow V2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Known control | 300 | 0 | 34.0 | 34.0 | 0 | 0 | 0 |
| Six familiar laws | 1,800 | 38.4 | 52.3 | 48.7 | 31.6 | 17.6 | 17.0 |
| Six laws absent from training | 1,800 | 28.1 | 46.4 | 49.3 | 29.5 | 23.2 | 23.8 |
| All hidden conditions | 3,600 | 33.2 | 49.3 | 49.0 | 30.6 | 20.4 | 20.4 |

The two-way choice is an exploratory ablation added after inspecting early results. Choose the option with smaller demonstration replay error, keeping physics on ties. Across unseen laws this improved mean error in 24 of 25 worlds, including all five new imports. The world-level paired 95% bootstrap interval for error saved was 3.8–6.0 cm. Frozen V2 alone beat standard physics in **zero of 25** worlds averaged over these laws. Endpoints within 25 cm rose from 38.1% with physics to 43.3% with the two-way choice. V2 reached 12.4%. Even the best of these aggregate results leaves most endpoints outside that tolerance.

Adding V2 as a third choice saved 0.6 cm on familiar effects but cost about 0.6 cm on unseen laws. Over all hidden effects the interval for its incremental benefit spanned −0.26 to +0.36 cm. The learned component has no demonstrated overall advantage here. The five new imports alone gave 33.7 cm for physics, 45.1 cm for V2 and 20.1 cm for the two-way choice across all hidden effects.

![Paired error changes per effect, with confidence intervals](effects.png)

- **Crosswind** was the sole law on which V2 clearly improved on physics on average, 62.5 to 35.8 cm. The two-sample physics estimate alone reached 11.0 cm. The real demonstration also helps V2 relative to its nominal observation for gravity, but V2 still trails ordinary physics there.
- **Replay selection** helped with wind, mass, gravity, drag, magnet, vortex, buoyancy and speed lift. The two-way choice gave little or no benefit on friction, restitution or bungee. Speed limiting got worse, from 20.9 to 24.7 cm. A good fit to the original push can extrapolate badly across thresholds.
- **Early contacts** are a major failure mode. With hidden mass the simple estimator averaged 1.9 cm on solo balls versus 214.8 cm in the three-body setup. For that setup V2 still scored 175.5 cm versus 35.6 cm for plain physics. Early collisions can look like a change in mass or acceleration to a two-sample estimate. Setup also changes initial location and push, so a controlled timing experiment is needed for causal attribution.
- **Unnecessary changes** matter. On known scenes conventional physics was exact by construction. V2 introduced 34.0 cm of actor error and 39.9 cm on other bodies in multi-body scenes. On unfamiliar laws, other-body errors averaged 2.8 cm for physics, 40.1 cm for V2, 2.4 cm for the two-way choice and 7.0 cm when V2 was eligible. The chooser scores only the pushed body.
- **Numerical sensitivity** remains substantial. In 769 of 3,600 hidden queries the reference endpoint changed by over 10 cm when the tick rate doubled. Restricting to the 2,212 cases where both demo and test endpoints stayed within 10 cm left the ranking intact, with 32.9 cm for physics, 48.0 for V2 and 19.6 for the two-way choice. The driven body contacted imported geometry in 3,792 of all 3,900 queries. In 1,137 hidden queries it contacted another moving body.
- **Local cost** was 10.2 ms median and 13.1 ms p95 for the live prediction call across 975 demonstrations. Peak PyTorch allocated memory was 29.9 MiB. This excludes the CUDA context, mesh loading, rendering, IPC and CPU physics. The measurement covers conditioning once per demonstration and says nothing about video reconstruction speed.

## Why an ordinary recording can be insufficient

![Identical recorded paths and divergent paths after a different push](same-demo.png)

The imported apartment provides a direct counterexample. During one push the ball never reaches the elastic tether's 1.35 m threshold. Its 18 positions are exactly identical with and without the tether. V2 exports the same program for both. With a new push the two true endpoints differ by 91.38 cm at 120 Hz and 91.41 cm at 240 Hz. Any single endpoint guessed from those inputs must miss at least one world by at least 45.69 cm. A second push crossing the threshold reveals the difference.

## Recommended changes before another training run

1. Preserve native physics when recorded and predicted motion agree. Expose a replay-based alternative and show its measured fit. Evaluate on fresh files before making the exploratory chooser a default.
2. Detect early contacts, withhold the free-flight estimator on contaminated frames and score all bodies. Test paired starts differing only in time to first contact. Require a second held-out demonstration before accepting learned corrections.
3. When multiple explanations match a recording, simulate a range of outcomes and suggest the action that distinguishes them. Test whether that second observation changes predictions for a third, untouched action. Include cases where all candidate simulators fail.
4. Next evaluate the complete workflow against an independent simulator with its own controllers and resettable state. Report success on prompted goals, unsupported inputs, wall time and reference replay agreement. Keep these 25 worlds as regression tests.

[Methods and reproduction](METHODS.md) · [Per-law results](summary.csv) · [Per-world results](world_scores.csv) · [All queries](queries.csv) · [GPU and checkpoint](run.json) · [Evaluation code](../../../sandbox/pilot/v2-imports)
