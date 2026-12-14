# Matched latch comparison of training targets: predictions before training

All runs share `scripts/latch_curriculum.py --schedule full --data-stream 2`, with batch 8, 6,000 updates, learning rate 5e-4 and the same rendered data order. Only the training targets differ.

| Targets | Seeds | Prediction (development safe choice, 768 episodes) |
|---|---|---|
| safe bay only | 1, 2, 3 | fail, < 60%, every seed |
| safe bay + recorder and current-left dominant channels | 1, 2, 3 | succeed, > 95%, every seed |
| safe bay + lamp + fault (historical heads) | 1 | fail, < 60% |
| safe bay + fault + both channels (historical successful heads, without the lamp) | 1 | succeed, > 95% |

**Unsure:** whether 6,000 updates of 8 rendered episodes is enough for the channel-supervised runs. The historical successes used 3,000 updates of 4 from the world-model stream, so this budget is larger.

**Outcome that would matter:** channel supervision failing under this matched budget. That would make the historical 50% → 100% result depend on its particular data stream.
