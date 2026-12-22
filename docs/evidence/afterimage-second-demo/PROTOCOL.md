# Does a chosen second recording beat a random one?

Written on 22 December 2026, before any run on the test worlds below. Local commit, not pushed. No learned model, no training and no GPU.

## Question

A planner has seen one recording of a machine with hidden physics. It may ask for one more before committing to a plan. Is it worth choosing which one?

## Arms

Every arm uses the same estimator, the same 49-proposal search, goals and seeds.

| Arm | Recordings |
|---|---|
| one | The shared first recording |
| random | First plus one drawn uniformly from the menu, averaged over four draws |
| **chosen** (primary) | First plus the one expected to cut the variance of the current plan's goal measurements most, scored on the estimated model |
| general (secondary) | First plus the one with the most expected information about all parameters |
| nominal, informed | File physics and true physics, for reference |

The menu has 32 fixed motor sequences per model, half gentle and half near full range. Requests that look unstable on the estimated model are removed for both random and chosen. All requests are fixed before any second recording is made.

## Test worlds

1. **Archived panel.** The 30 hidden worlds and 180 attempts per arm of the [incomplete-physics study](../afterimage-incomplete-physics/README.md), noise-free as before.
2. **Fresh panel.** Draws 1 to 4 of new hidden physics for the same ten models. 120 worlds, 720 attempts per arm, 5 mm position noise.

The ten model files are known from earlier work. Only the hidden physics are new, so this is development evidence.

## Stopping rule

The idea passes only if **all three** hold.

1. Fresh panel: chosen beats the random average by at least 3 percentage points.
2. Fresh panel: the 95% interval of that difference is above zero. Paired bootstrap over whole models, 20,000 resamples.
3. Archived panel: chosen is at least as good as the random average.

Otherwise the idea of choosing recordings is dropped as the main direction. The general arm cannot rescue it. There is one run, no added draws and no changed settings after looking. Whether *any* second recording helps is reported separately as random minus one.

## What development showed first

Separate hidden draws (101, 102, 111, 112, 121, 131) were used to build the method. They are not test worlds.

- The archived estimator was often stuck. In contact-heavy worlds it missed the recording by many times the noise while the true physics matched it. Fitting the opening of each recording first, then extending, fixed most of this.
- On draw 131, one recording solved 113/180, random 499/720 (69.3%), chosen 122 (67.8%), general 120 (66.7%), true physics 135 (75.0%).

## Commands

    cd sandbox/mujoco_native
    python second_demo_study.py ../../docs/evidence/afterimage-second-demo/archived.json --reps 0 --noise 0
    python second_demo_study.py ../../docs/evidence/afterimage-second-demo/fresh.json --reps 1,2,3,4 --noise .005

## Frozen code

    dbdff6c1b1d7b9891c1e9fa3b71aa172feb0d19f740582b4daa38d6efab8cab8  second_demo.py
    f6b1716058cf5f6634ae6ff27b8615b4e2bb46a0431dea247bb14dedc0e8c400  second_demo_study.py
    b93f3639bb6e822e015487bd5266b98c1fd583f7125f4cdab92cbce8eb65e58f  blind_panel.py
    59d6167298eaad49066a071096db2d4ff46e5503e1ceb2eaa709660eb5d0cbe4  blind_search.py
    360f9895467b1bce5afc280aa91bfbafb06c91df77f32712d67a80356543baf4  demo_physics.py
    473262d9af2244b8a13996cae41e68610759b8fd22c8da9403a89a8567c10e2f  scenario.py
