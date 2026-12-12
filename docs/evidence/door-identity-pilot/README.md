# Same-heading door test

This development experiment follows the locked junction study in the same paper. It tests which remembered door to update after a partial glimpse when two doors face the same way and may have exchanged bays in darkness.

Run from the repository root with NumPy, Pillow and Matplotlib installed.

```powershell
python -m scripts.door_identity_pilot --summary docs/evidence/door-identity-pilot/summary.json --figure paper/figures/door_identity.pdf
```

The command scores 128 separately seeded scenes across 32 balanced cases each, checks exact pixel invariants in every return scene, and renders the two replays used in the paper. The scenes share one raycast room layout. They vary sign colors, palette and approach distance. The last glimpse is unchanged when the covered door's state flips. When the revealed identities are exchanged at a fixed pose and visible state, only sign pixels change. The task defines answers in the order in which the doors were originally seen.

The heading and bay policies each score 2,560 of 4,096 on both answers. The sign matcher scores 4,096. Among the 2,048 cases where the revealed door changed, the heading and bay policies each score 1,024 and the sign matcher scores 2,048. These are deterministic control results. The bright signs are deliberately easy to segment. Training a model to outperform this control on these exact inputs would leave no room for an accuracy gain.
