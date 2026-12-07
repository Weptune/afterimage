# Research log

## 2026-12-07

The upstream CPU baseline confirmed that the offline collector stores the correct action and successor pose, with a source/target palette mismatch, while the evaluator and grounded playback receive the post-action frame they score. Pure Dream re-encodes generated pixels after its first movement and continues online optimization on real transitions once the buffer reaches 32. The playback trace and screenshots are in `runs/upstream`.
