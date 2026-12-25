# World model plan

Written 24 December 2026, before any model was trained or evaluated here.

## What was tried, and why it lost

| Earlier attempt | Result | Why |
|---|---|---|
| 5M parameter network that guesses hidden masses and friction from one clip ([study](../../docs/evidence/afterimage-incomplete-physics/README.md)) | 78 of 180 goals. A five-simulation parameter fit solved 102. | It never learned to read mass from motor-driven motion. Its mass changes were below 0.3% when the truth was off by 30 to 50%. The simple fit wrote down the right physics. |
| Same network, 24 development worlds ([general](../../docs/evidence/afterimage-general/development.md)) | Best first pick 63.0%, against 69.2% for analytic calibration in Rapier | Lower average position error, worse decisions. Average error is the wrong target. |
| 5M mesh rollout with two balls ([mesh training](../../docs/evidence/afterimage-mesh-training/README.md), [response](../../docs/evidence/afterimage-mesh-response/README.md)) | Working launch in top 16 for 9 of 19 goals. With explicit momentum exchange, 18 of 19. Closest approach alone: 5 of 19. | Putting equal and opposite impulses in the model mattered more than size. Needs a GPU and only knows two balls. |
| 32 number MLP on one launch and one box (`src/learned.js`) | Kept as an option in the editor | It only handles a ball, one fixed target and one fixed barrier. |
| Moving closest approach rule | 188 of 192 motion variants, against 129 for the old hybrid | Cheap and strong when the goal is one direct hit. |

Three lessons. Write down the physics that is known. Learn the contact response, not free flight. Judge by decisions, not by average error.

The 78 against 102 result was about unknown masses in MuJoCo. In the present task masses and materials are known, so that exact estimator has nothing to estimate. Its counterpart here is prediction with hand-written physics and no learning. We use two versions of it, listed below, and the learned model has to beat them.

## What is different now

1. **Object-centred.** Every body has a shape, size, mass, friction, bounce, pose and velocity. The model takes any number of bodies. It never sees names, seeds, goals or file names.
2. **Known physics first.** Each coarse step (1/30 s, four solver ticks) moves bodies with gravity, zones, movers and hinges as written in the scene. A small hand-written contact rule finds touch times and gives a first impulse.
3. **Learned contact response.** For each touching pair a small shared network reads the contact in its own frame (normal, sliding direction) and predicts the correction to the impulse, twist and position over the step. Corrections are equal and opposite. This is a graph network with one message per contact, plus a summary of the other contacts on each body. The frame makes it independent of where the world is and which way it faces.
4. **Trained on its own mistakes.** First on single steps of Rapier with noise. Then the model runs freely, and Rapier is restarted from the states the model drifted to, to label the next step. This is repeated.
5. **Uncertainty.** The network also predicts the spread of its error. Random draws from that spread give several futures for one launch. The share of futures that meet the goal is the score for ranking, and the spread of end positions is the "do not trust this" number.
6. **Plain JavaScript.** One file, no server, weights well under 1 MB.

Rapier at 120, 240 and 480 Hz decides whether a goal is met. The model only chooses what Rapier runs next.

## Worlds

A family is an environment with its mechanisms. Splits are by family and by seed.

| Split | Environments | Mechanisms |
|---|---|---|
| Train | yard (random clutter), open, room, corridor, hills, road | target, wall, pillar, ramp, arch, dominoes, ball, box, gate, wind, patrol |
| Tuning | rooms, valley | the above, plus cylinder, tower, boost |
| Held out | maze, terrain, curved road, bridge, tunnel, and the hand-made example scenes in `scene-examples-15.js` | the above, plus pendulum, windmill, goalie, seesaw, updraft, cone |

Seeds: train 100000 up, tuning 300000 up, held out 700000 up. The locked 112-world final panel, the sealed folder and the held-out folder used by other work are not read.

## Test

At least 150 held-out world and goal pairs, at most two goals per world. A pair counts as solved within B real runs if one of the first B launches run in Rapier at 120 Hz meets the goal and still meets it at 240 and 480 Hz. The unchanged launch counts as a run but never as a solution. Goals that nobody solves stay in the denominator. B is 8, 16, 32, 64 and 128.

| Method | What it does |
|---|---|
| Planner | The product's current three-round guided search. Run once with its limit set to B and once with limit 128 and cut at B. The better of the two totals is used, which favours the planner. |
| Random | Uniform launches inside the same limits |
| Ballistic | Same search as the learned model, but predictions use flight, floor bounce and rolling only. Other bodies do not move. |
| Hand-written contact | Same search, same code, network switched off |
| Learned | Same search, network on |

**Primary number.** Solved fraction averaged over the five budgets, learned minus planner. 95% interval from 10,000 paired bootstrap draws over worlds.

**Pass rules, fixed now**

* **A. Better than the product today:** the interval for learned minus planner is above zero.
* **B. Learning matters:** the interval for learned minus hand-written contact is above zero. If this fails, the report says that the hand-written part does the work.
* **C. Worth the time:** at equal processor time, including prediction, learned minus planner is above zero at 0.5, 1 and 2 seconds on average, with the interval's lower end above -2 points.
* Recommend as the default search only if A and C both pass. Recommend only as an option if just A passes.

Secondary: position error over time against ballistic motion and against "nothing moves", contact precision and recall, whether stated uncertainty matches real error, and first-pick accuracy of the pass probability. Failures are listed by family.

The model, search settings and code are frozen by hash in `freeze.json` before the held-out worlds are simulated. The held-out run happens once. All choices are made on the tuning split.

## Amendment, 25 December 2026, before any held-out world was simulated

Tuning is finished: 86 pairs in 45 tuning worlds.

| Tuning result | Fewer-runs score | Equal-time score |
|---|---|---|
| Hand-written contact minus planner | +27.7 points [18.9, 36.8] | +17.4 [10.6, 25.2] |
| Learned contact network minus hand-written | -2.1 [-5.7, 0.9] | -6.6 [-10.9, -3.0] |
| Learned network and learned trust score minus hand-written | -5.1 [-10.5, -0.2] | -8.1 [-14.2, -2.7] |

So the learned parts are not expected to help. What changes, and what does not:

* **Learned** in rules A, B and C is the contact network without the trust score, because that is the better learned version on tuning. The version with the trust score is also reported.
* The product candidate is **hand-written contact**, with no network. It is recommended as the default order only if it passes A and C with "hand-written" in place of "learned". The numbers, budgets and intervals are as written above.
* If the learned version fails B, the report says that the hand-written part does the work, and the network is not shipped.
* Time is now measured. Every method is charged the measured processor time of each launch it ran, each finer check it needed, passed or failed, and its own predictions. The planner gets the better of its settings at every time limit. An independent review asked for this.
* A pair with a missing method stops the summary. Rows carry a hash of the code, weights and split.
* 80 generated held-out worlds with at most two goals each, plus the hand-made examples.
