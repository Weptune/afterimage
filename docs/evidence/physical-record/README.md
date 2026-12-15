# A physical record that exposes an opening-frame replay

Pilot, 16 December 2026. See the [design](../../PHYSICAL_RECORD_PLAN.md), [paper](../../../paper/main.pdf), [exact results](results.json), and [rendered matched example](rendered_example.npz). All scenarios are finite and synthetic. This pilot touches no existing evaluation cohort.

The writer sees two bits and an initial marker position, then may move the marker once. The reader starts without the writer's memory. A trusted side channel provides the initial position and one of the bits. The marker is read through the potentially stale camera. The reader either predicts the missing bit or says whether the camera is live. A fresh frame occurs 70% of the time. The two questions have equal weight in the main payoff. An attempt to write a different position costs 0.04. In the failed-write control the charged attempt may leave the marker in place.

| Slots | Writers covered | Missing-bit accuracy | Camera accuracy | Mean paid moves | Net score |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | .50 | .70 | 0 | .600 |
| 2 | 256 | .85 | .70 | .5 | .755 |
| 3 | 531,441 | .85 | 1.00 | 1 | .885 |

The three-position policy moves relative to the starting slot and uses the destination to encode whether the starting clues agree. The old starting slot remains the marker position that no live writer uses. Chance-level recovery on opening replays caps recall at .85, even for the optimal writer. Under the constraint of perfect opening-replay detection, a two-position track leaves just one possible destination and loses the payload. Without the trusted starting reference the optimal net score is .7983. Five independent finite searches trained on 32 simulated feedback trials per entry state and write recovered .885 on exact evaluation, as did all five with 128 trials per entry state and write.

The camera law is a material assumption. With this writer and decoder frozen, an unrelated archive frame gets marked live on two thirds of stale episodes. Replaying an image recorded after the write gets marked live on every stale episode. These replay frames are identical to the live image. A 20% chance of a failed write causes a live camera to be judged stale in 20% of live cases. The experiment identifies whether the image contains evidence of the move under the assumed observation law. It supplies no guarantee that an image with the moved marker is current.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS="1"
.\.venv-cpu\Scripts\python.exe -m scripts.physical_record
.\.venv-cpu\Scripts\python.exe paper/make_physical_record.py
```

The scorer computes the exact distribution, compares to a separate brute-force implementation on two slots, and checks the known replay limits. It writes new results only with the `--write` switch. The plotting script creates the four example RGB arrays and verifies that the live and late replay frames match byte for byte. The learning and scoring use discrete positions. Rendering supports inspection and gives a starting point for a later vision experiment.

## Closest foundations

Physical traces can reduce the memory a reinforcement-learning agent needs. Index coding shows how a shared message can serve readers who already possess different clues. The pilot combines these ideas in a task where a single move must also supply evidence about the camera that reads the message. [Artifacts as Memory Beyond the Agent Boundary](https://arxiv.org/abs/2604.08756) · [Index Coding with Side Information](https://research.ibm.com/publications/index-coding-with-side-information)
