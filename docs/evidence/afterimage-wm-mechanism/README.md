# Afterimage · Which changes made the successful shot planner work?

[Inspect the recorded interventions](inspect.html) · [Scores, chosen actions and hashes](scores.json) · [All intervention logits](mechanism.zip) · [Parent experiment](../afterimage-wm-joint-choice/README.md)

**On layout 08, the winning imagined model carries the first push into the second decision through its persistent spatial residual.** When we exchanged this state across the two pushes at a fixed starting position, every selected shot followed the donor push and failed for the recipient. The change from update 95 to 100 involves several interacting parts of the visual prediction network. We found no universal single-component fix for all failures.

## Design

We replayed both 25-aim menus from the [joint fits](../../../runs/gate-b16-joint-choice). Figures throughout are successful executions out of 12, standard grid then fresh menu. There are four situations, each tested at the selected aim and ±5 mm. These are dependent measurements on one familiar layout. Both menus had already been inspected when the successful checkpoint was identified.

The main comparison is ranking-only imagined run 2, updates 95 (3, 3) and 100 (12, 12). Controls include imagined ranking run 1 (9, 6), both imagined choice fits (6, 6 and 8, 4), and both observed fits (6, 6 and 7, 6). Only the first four failed imagined models were direct weight donors. We tested observed weights separately under both input modes to avoid confounding a change in weights with a change in observation history.

The scripts use PyTorch inference mode, the original rollout, the same menu sizes and the same candidate selection rules. They load checkpoints into temporary model instances. No parameters were optimized. We verified hashes for all seven checkpoint files and reproduced the archived predictions. The fresh score at 95 was computed here. No interventions access outcome labels to select a shot. All outcomes are lookups in existing simulator replays.

## Which state carries the first push?

The imagined model updates a shared reference grid under a home action. Each imagined branch keeps a spatial difference from that reference plus separate learned memory slots. Immediately before the second shot, we paired rows with the same starting image, reference history, last action and upcoming commands. Only the earlier push differed. We verified that the paired batch without intervention reproduced the normal logits.

| Intervention on update 100 | Grid | Fresh |
|---|---:|---:|
| Original | 12 | 12 |
| Exchange private slots across pushes | 12 | 12 |
| Exchange spatial residuals across pushes | 0 | 0 |
| Clear spatial residuals | 4 | 5 |
| Zero private slots at the cut | 12 | 12 |
| Disable memory reads in all blocks for the entire rollout | 7 | 9 |

At position A on the grid, the original choices were −90 and +10 mm. The spatial swap produced +10 and −90 mm. At B, +10 and +110 became +110 and +10. The same reversal occurred on the fresh menu. Swapped raw logits differed from the opposite push's original logits by RMS less than 0.00004 on both menus. A private slot swap left every choice unchanged. Erasing slots did move several aims within successful bands. Memory reads can affect the computation even though the push-specific signal at this boundary was carried mainly by the spatial state. This test does not identify an explicit coordinate representation or establish that the path also works with a real observed push.

## Why did the neighboring checkpoints differ?

The table gives actual scores after each intervention. The repair column starts at update 95 and imports only the named weights from 100. The reverse starts at 100 and restores the corresponding 95 weights. The component sets in the finer tests overlap and their effects cannot be added.

| Weights exchanged throughout rollout | Into 95 (grid, fresh) | Into 100 (grid, fresh) |
|---|---|---|
| None | 3, 3 | 12, 12 |
| Visual input linear layer | 9, 9 | 9, 9 |
| Position embeddings alone | 3, 3 | 12, 12 |
| Input normalization alone | 3, 3 | 12, 12 |
| All spatial attention including normalization | 9, 9 | 6, 6 |
| Spatial query, key and value projections only | 9, 9 | 9, 9 |
| All spatial head parameters excluding shared norms and output bias | 6, 6 | 6, 6 |
| Feed-forward layers and their normalization | 6, 6 | 10, 10 |
| Visual output linear layer | 5, 3 | 6, 6 |
| Outcome classifier alone | 3, 3 | 12, 12 |
| Action encoder, memory writer or memory reader, each alone | 3, 3 | 12, 12 |

We exchanged each of 16 spatial heads using the head's Q/K/V rows, biases and output columns. Only block 0 head 3 improved the old model at all (3, 6). Only block 0 head 0 lowered the winner (10, 10). Indices are zero-based. Transplanting all block 0 spatial heads gave (6, 6) and (7, 9) in the two directions. The other blocks' spatial heads, exchanged one block at a time, left both scores unchanged. Unchanged scores can conceal changes in logits or chosen offsets.

The four-way combination test crossed input, non-memory transformer dynamics, visual output and all remaining parameters. Only the all-100 combination scored 12 on both menus. For example, the input group alone raised 95 to (9, 9), yet combining input and output gave (4, 3). These are context-dependent changes in compatible weights. They do not establish that every changed parameter is important.

## When does it matter?

At each boundary we switched the model before the reference update, preserving the accumulated spatial grids, memory and actions. A self-switch reproduced the original logits. The first push and delay occupy ten transitions, followed by the seven steps of the second shot.

| Time using donor weights | 100 into 95 | 95 into 100 |
|---|---|---|
| Final two delay steps | 6, 6 | 9, 7 |
| Shot step 1 only | 3, 3 | 12, 9 |
| Shot step 2 only | 6, 6 | 7, 7 |
| Each individual step from 3 through 7 | 3, 3 | 12, 12 |
| Shot steps 2 and 3 | 6, 6 | 7, 7 |
| Shot steps 1 through 3 | 12, 7 | 7, 7 |
| Entire second shot | 12, 10 | 7, 4 |

Using only the input, non-memory transformer and output groups together on steps 2 and 3 reproduced the whole-window scores in both directions. The input linear layer, output linear layer, spatial attention and feed-forward components each had no score effect individually in this window. The old state at the cut still supported strong choices with the winning continuation. The old continuation could lose them even with the winning prefix. Calling the entire failure a loss of information during the delay would miss this distinction.

## Limits across other runs

- Transferring all non-memory transformer dynamics from the winner to ranking run 1 raised (9, 6) to (9, 11). It left choice run 1 at (6, 6) and moved choice run 2 from (8, 4) to (3, 6). The early two-step transfer helped choice run 1 to (9, 9) but reduced ranking run 1 to (4, 6).
- Router weights were identical. Forcing the winning patch selections on update 95 left (3, 3) unchanged, and the opposite intervention preserved (12, 12). Forced routes affected other runs. The router's fixed weights can select different patches when features change.
- Putting the winning weights in observed mode gave (6, 6). The observed ranking and choice models gave (6, 6) and (9, 7) when run in imagined mode. The modes have different input histories and rollout lengths. The state-swap explanation applies only to the successful imagined case.

The timing windows and finer component tests were exploratory follow-ups on the same evidence. A good next validation would freeze the spatial-swap and second-step tests and apply them to other successful layouts before drawing architecture-wide conclusions.

## Reproduce

Run the following in order on the local B1.6 artifacts. The first script creates a new output directory and refuses to overwrite [the saved audit](../../../runs/gate-b16-mechanism). Use a clean output location in a separate copy for a full rerun.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.mechanism
.\.venv\Scripts\python.exe -B -m afterimage_wm.mechanism_paths
.\.venv\Scripts\python.exe -B -m afterimage_wm.mechanism_detail
.\.venv\Scripts\python.exe -B -m afterimage_wm.mechanism_heads
.\.venv\Scripts\python.exe -B -m afterimage_wm.mechanism_timing
.\.venv\Scripts\python.exe -B -m afterimage_wm.mechanism_attention
.\.venv\Scripts\python.exe -B -m afterimage_wm.mechanism_window
.\.venv\Scripts\python.exe -B -m afterimage_wm.view_mechanism
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p 'test_gate*.py'
```

All 40 gate tests passed. The archive check rescored every saved intervention from raw logits. The 40 combinations of viewer options were checked in a simulated DOM. The viewer displays recorded choices and simulator outcomes.
