# Mini Dreamer source audit

The reference is Tomasz Wietrzykowski's MIT-licensed Mini Dreamer at `2ae370b49c6105fd3d2c391b3ec42e69b0ca9e0a`. Source line references below refer to that checkout.

| Question | Source | Finding |
| --- | --- | --- |
| Does the offline model get the target frame as input? | `collect_data.py:99–109`, `train.py:218–222` | No. The stored action moves the saved source pose to the target pose. The collector renders every source with wall palette 0 and each target with the map-selected palette. On differently colored maps this adds an appearance change unrelated to the action. Adjacent pairs then disagree at their shared time index. |
| Does the offline validation test held-out worlds? | `train.py:195–201,235–251` | It uses a random 95/5 transition split with no explicit split seed in the CLI. Neighboring transitions and the same maps can occur in both sets. The minimum batch-mean validation loss selects the checkpoint. |
| Does the recurrent model learn from contiguous sequences? | `train.py:155–168,218–222,238–242`, `play.py:138–142` | Both training paths omit the hidden argument and initialize a fresh zero state for each sample. The GRU learns a one-step transform. The interactive loop carries a state at inference, which these objectives do not train across time. |
| What does the offline evaluation compare? | `eval.py:30–51` | It advances the simulator, encodes the new frame, applies the action that produced it, and compares the prediction with that same encoded frame. The default output is a qualitative grid, without a numerical held-out protocol. The CLI accepts step counts the hard-coded sequence or grid shape cannot handle. |
| Where does Pure Dream read real observations? | `play.py:434–437,453–482` | Entering Pure Dream resets its streak. The first movement still encodes the post-action actual frame. Following movements encode the previous decoded image, with a carried hidden state. Simulator poses are used for rendering and display, and no pose tensor is directly passed to the network. |
| Are parameters and replay frozen in Pure Dream? | `play.py:96–130,453–482` | Real transitions enter replay in every mode. Once sufficiently populated, replay drives optimizer updates unless learning is separately disabled. Disabling learning still leaves replay writes active. |
| How are playback metrics defined? | `play.py:178–216` | MSE and MAE use floating-point arithmetic on the 0–255 scale; PSNR uses peak 255 and a small error floor. The reported SSIM is a global grayscale calculation. Early-run and later-run metrics compare different observations and actions, so they cannot isolate learning from trajectory difficulty. |

## Architecture and reproduction

A three-layer CNN maps an RGB frame to 64 Gaussian means and log variances. A 256-unit GRUCell advances the hidden state given a latent sample and a four-way one-hot action. The decoder combines the new hidden state and source latent. Offline training uses Adam, L1 pixel loss plus a unit-normal Gaussian KL penalty, cosine learning-rate decay, and gradient clipping. Inference uses the posterior mean. There is no learned action-conditioned stochastic prior.

The upstream dependency declaration lists NumPy, PyTorch, tqdm, Matplotlib and pygame. The Windows harness pins working versions, uses the actual `play.py` entry point, requests the default 16-frame evaluator, and injects key events into the original pygame loop with SDL's dummy video driver. All comparison PNGs come from upstream execution. The harness asserts action/target alignment in the collector, direct target conditioning in the evaluator and first dream step, subsequent pixel feedback, live updates, and changed post-play weights.
