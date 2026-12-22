# Find actions from an outcome

[Open the sweep arm](http://127.0.0.1:4176/#mujoco) · [Saved contact sequence](examples/Contact-relay.aiworld) · [External model tests](../docs/evidence/afterimage-scenarios/README.md)

Run `npm start` in `sandbox` after the [MuJoCo setup](README.md#set-up-mujoco). Use the port printed by the server. For your own model, choose **Import**, select the MJCF and its assets or model folder, then pick the root XML if prompted. Use trusted files. Native search runs on the CPU locally and needs actuators. In the ordinary Rapier editor, the same **What should happen?** interface uses [launch search](GUIDE.md#find-an-action-from-an-english-goal) with its own vocabulary, constraints and replay.

## Try a contact sequence

1. Choose **Import → Try the sweep arm**. Keep the Ready pose, joint PD and 2.4 seconds.
2. In **What should happen?**, choose the second example or enter **Tool touches orange parcel then orange parcel touches gold parcel**. Read the two first-contact tests below the prompt.
3. Press **Find actions** or Enter. The controller panel shows the first command. For a multi-stage plan expand **Command sequence** to see later commands, with offsets in physics ticks. The timeline replays the verified controls. On the supplied model the two contacts first occurred at 0.694 s and 0.774 s.
4. Scrub to the desired starting frame for another search, or reset. Try **Knock over the orange parcel and keep the blue parcel still**. Search replaces only the future after that frame and only after successful verification. **Stop search** takes effect between batches. A miss shows the best trial's measurements and leaves playback unchanged.
5. **Save .aiworld** preserves the recorded controls and the prompt and branch tick of the last verified scenario on that timeline. Editing the prompt alone leaves the saved proof attached to the previous successful run. Manual simulation or reset clears the association. Reopening recompiles the stored request and checks the motion again. Unsupported or failed goals cannot earn a verified label. The log replays the actual control inputs, including those produced by PD.

![Ordered contact checks in the sandbox](../docs/evidence/afterimage-scenarios/relay.png)

## How to describe a goal

The parser runs locally and recognizes a bounded set of English expressions. Use **Insert name** for the imported body's number, a named geom or site, a hinge or slide, or a scalar sensor. **Examples** derives targets from the model. An example can be unreachable. Always read the interpretation before running. Use body numbers to disambiguate similar names. Names containing syntax words such as “and” can require a body number.

| Prompt | Native test |
|---|---|
| Touch the orange parcel within 1 second | A robot geom contacts the indicated body by the deadline, relative to the cursor. |
| Hand touches block then block hits wall | The first contact of the second pair occurs strictly after the first contact of the first pair. A later recontact cannot repair the wrong order. |
| Knock over #5 without touching #7 | Body 5 finishes with its local Z axis tilted at least 60° from its starting direction. Robot geoms never contact body 7. |
| Keep the blue parcel still | The body's origin stays within 1 cm of its start. Rotation is unrestricted. Use “keep #7 within 3 cm of its start” to change the threshold. |
| Move cart 25 cm forward | Finish with 25 cm displacement along world +X, within 1 cm. Orthogonal motion and terminal speed are unrestricted. |
| Raise cup at least 10 cm | Finish at least 10 cm higher. With a numeric displacement and no “at least”, tolerance is the smaller of 1 cm and 10% of the requested distance. |
| Push #3 | Finish at least 5 cm from the starting point, in any direction. This tests motion, without requiring contact. |
| Bring finger within 8 cm of geom target | Final distance between origins. “Reach” checks for any instant and “keep” checks the entire interval. “Near” means within 10 cm. |
| Keep site tip above 20 cm | World Z remains strictly above 0.2 m throughout. “Finish” only checks the end. |
| Turn wrist to -60 degrees | Final hinge coordinate within 5°. Radians also work. The test uses the actual coordinate, including turns. |
| Set slider to 20 cm | Final slide coordinate within 1 cm. |
| Finish sensor proximal above 0.1 | Final scalar reading in model units. “Keep” checks every tick. |

Combine up to six conditions with **and**. Use **then** or **before** between contacts. Distance units include mm, cm and m. Forward, left and up correspond to positive X, Y and Z in MJCF coordinates. Use “along -Y” for a signed axis. Body tests use the body frame origin, which can differ from the visible center. Site and geom tests use their own origins. Contact tests need collision geoms. An explicit body includes its attached geoms only. “Robot” groups bodies driven through joint, site and body transmissions plus their descendants. For other transmissions or multiple robots, name the specific interacting links. An avoidance request scoped to the robot allows an indirectly displaced object to hit the protected target. Add a separate pair exclusion or motion constraint when that matters.

## Choose a search method

Use **Search** under the prompt. Start with **Native physics** for reliability. The trial budget includes holding the current controls. The proposal method prepares its shortlist before checking the hold and counts probes separately. The total time includes planning and the final native replay or cleanup, ending before playback.

| Search | How it chooses what to test |
|---|---|
| Native physics | Runs each proposal at the model's authored timestep and uses the results to refine later commands. |
| Fast physics | Simulates up to 12 candidates at a time on a separate copy with roughly four times the timestep. Sends the top quarter to the native solver. |
| [Action proposals](PLANNING.md) | Tests an untrained shortlist from 4,096 approximate futures. Use direct actuator controls, 3 stages and 2–129 trials. Native probes are extra. |
| V2 + physics | Uses the same shortlist with mass, inertia scaling, sliding friction and gravity estimated from the held motion by frozen V2. Requires CUDA, the project PyTorch environment and the [bundled checkpoint](../artifacts/gen2-live/v2-5m.pt). |

Fast and V2 search can discard valid solutions. Both rank by the prompt's loss. They use full native results for subsequent refinement and acceptance. Direct actuator drafts run across four CPU threads. PD drafts recompute feedback on the coarser clock. The authored model remains unchanged. The draft supports up to 160 non-world bodies and 1,500 geoms, with an additional memory limit. Select native physics for larger scenes. Saving a solved timeline records actual controls and the prompt. Replaying the result requires no GPU.

The V2 option runs locally. The first search in each newly opened model loads the checkpoint and initializes CUDA. Subsequent searches reuse the weights. The service checks the original weight hash and only performs inference. If a dependency is missing, choose a physics method. The [comparison and limitations](../docs/evidence/afterimage-scenario-v2/README.md) explain why V2 remains experimental.

## What search and verification guarantee

[Compilation](src/scenario.js) produces numeric conditions for the active runtime. [Native search](mujoco_native/scenario.py) first holds the cursor's recorded actuator inputs, subject to control limits. Slider edits do not define the baseline. If holding succeeds, the UI reports it explicitly. Otherwise the planner tries joint targets in PD mode when applicable, single-channel sweeps, sampled sequences and perturbations of the six lowest-loss trials. A fixed seed makes retries with the same settings repeatable. Change the time horizon, stage count, mode or budget to explore different commands.

Direct commands follow model limits, with an exploratory range of −1 to 1 for unbounded channels. PD searches eligible joint limits or a neighborhood of ±π radians or ±0.25 m. The budget includes the held trial and ranges from 1 to 512. **Stages** allows 1–8 equally spaced command segments. Single commands are also considered. Duration is rounded to 1–6,000 native solver ticks per search, subject to the [timeline limits](MUJOCO.md#integration-boundary). A miss within these limits does not prove impossibility.

The [worker](mujoco_native/worker.py) restores a full native snapshot for every trial. Endpoint-only goals can advance whole segments. Contact and continuous conditions inspect the initial state and every solver tick, even between displayed frames. Contact means a MuJoCo contact record with nonpositive distance. This cannot detect an event that the solver itself missed between ticks.

Before committing a solution, the worker runs the selected controller, records actual inputs and replays the full timeline from its initial state with fresh data. It checks sampled integration state, poses and sensor readings to absolute tolerance 1e-9, checks contact counts, and evaluates the prompt again. Verification applies to this model, starting state, timestep and control log. It supplies no guarantee of real-world safety, robustness to parameter changes or optimality. The planner has no learned control policy, task scripts or open-ended language model.
