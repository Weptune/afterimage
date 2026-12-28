# Dream contamination protocol

## Development design

One recipient sees the starting frame and four observation/action transitions, dreams through 12 actions, then receives one real frame at a specified heading. A logistic readout of the frozen GRU state estimates the probability of a wall within three cells at the dream-end heading. Recontact offsets are 0, 1 or 4 turn steps. A fourth condition supplies no frame. The simulator supplies truth only for fitting independent probes and for scoring.

The donor arm starts a second world at its initial pose, observes one frame, dreams the same 12 actions and transfers its entire recurrent state. The neutral arm starts its blind rollout at the average post-observation state from calibration worlds. The recipient then sees identical real pixels across arms. Probe fitting uses separate worlds and a separate probe for each arm. The primary difference is Brier(donor) minus Brier(neutral) after direct recontact. This measures how well the wall fact can be decoded under each intervention. History, pose and probe weights can differ between arms.

Natural errors, donor geometry and the donor model's prediction are three different measurements. In the historical design the next world in the cohort supplies the donor, regardless of the wall fact. The runner now stores `donor_seed`, `donor_truth`, `donor_dream_read` and recipient truth per row. The shared precontact readout needs validation at dream time before it can support a false-belief claim. Use `scripts.describe_donor_strata` for exploratory counts and paired scores. Per-arm probes address calibration differences but can absorb a systematic change in belief.

Historical development summaries use the implementation at `205c793`. On 8 December the audit found that the simulator turned before partial and indirect recontact but the agent received only the return turn. The current runner delivers both actions to the agent when it has a state. Refitting the probes mixes recontact conditions, and the [replacement study](evidence/dream-replication-20261208/README.md) repeats the direct estimate and both development arms with refitted probes. It also evaluates a separate precontact probe with matched actions on fresh paired worlds.

The recipient observation stream is now compared by step and SHA-256 of the pixels in all seven arms. Oracle labels remain evaluator-only. The development-only audit, test commands, evidence locations and reserved final ranges are in [the handoff](archive/GEMINI.md). The original v0.1 protocol remains available at commit `205c793`.
