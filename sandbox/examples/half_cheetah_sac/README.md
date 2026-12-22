# HalfCheetah-v3 SAC Frozen Policy Artifact

- **Upstream source:** [`DLR-RM/rl-trained-agents`](https://github.com/DLR-RM/rl-trained-agents) (pinned commit `cd35bde610f4045bf2e0731c8f4c88d22df8fc85`, path `sac/HalfCheetah-v3_1/HalfCheetah-v3.zip`)
- **License:** MIT License (see `UPSTREAM_LICENSE.txt`)
- **Upstream `.zip` SHA-256:** `63ac27ae0c2ffe0428ded7bf93c6981c2f638352ae9d2770afc55c9ce2fdfba8`
- **Extracted actor weights:** `sac_halfcheetah_v3_actor.npz` (SHA-256 `6cb8cc2425b8df885a191b1b6e45f92e1782357605b3a7d14e0ddf4d3b29f27c`, 289 KB)
- **Matching MuJoCo XML:** `half_cheetah.xml` from [Gymnasium 1.4.0](https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/mujoco/assets/half_cheetah.xml) ([license](GYMNASIUM_LICENSE.txt)) (SHA-256 `11797a5d69e8ac955e89ca6fdd3a0087f1c990094fda401ac51420de1b6c5494`)

## Observation, Action & Runtime Contract

- **Observation (17-D):** `np.concatenate([qpos[1:], qvel])` — excludes `rootx`, zero velocity clipping, zero `VecNormalize`.
- **Network:** Deterministic SAC actor mean `17 -> 256 (ReLU) -> 256 (ReLU) -> 6 (tanh)` executed in pure NumPy `float64` (exact upcast of the frozen `float32` PyTorch actor tensors).
- **Action (6-D):** Continuous joint torques in `[-1, 1]^6` applied to `[bthigh, bshin, bfoot, fthigh, fshin, ffoot]` and held constant for `frame_skip = 5` MuJoCo ticks (`dt = 0.01 s`, frozen control period `0.05 s` / `20 Hz` across any physics substep factor).
- **Verified reference parity:** Single-step max diff vs PyTorch `float32` = `8.34e-7`; 50-step (2.5 s) closed-loop rollout max diff vs PyTorch `float64` = `2.70e-10` (observations) / `5.52e-11` (actions).

This artifact is used strictly for behavioral counterfactual auditing (observation, action, trajectory, and numerical stability analysis). No claim is made about internal neural representations or real-world transfer.
