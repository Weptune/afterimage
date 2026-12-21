# Afterimage

Load a 3D world on your laptop, type what you want to happen, and Afterimage searches simulated futures for actions that get there. Every answer is replayed in the full physics engine before you see it.

![A robot arm is asked to knock over the orange parcel without touching the blue one, and does it](sandbox/media/goal-search.gif)

I'm building it so that anyone with an ordinary laptop can ask "what if?" about a world they control, without needing a lab's compute or its permission. You can stop a scene at any moment, change something and play it again from there, or give it a goal and let it look for a way.

It's a research project by one person, so expect rough edges.

## Run it

You need [Git](https://git-scm.com/) and [Node.js](https://nodejs.org/) 22 or newer.

```bash
git clone -b exp/afterimage-wm-v1 --depth 1 --filter=blob:none --sparse https://github.com/Weptune/afterimage.git
cd afterimage
git sparse-checkout set sandbox
npm --prefix sandbox ci
npm --prefix sandbox start
```

Then open <http://127.0.0.1:4176/#goal> to watch it search for a launch that hits a target without touching an obstacle.

That gets you the sandbox alone, about 8 MB. The full repository is around 1 GB because it includes the experiment data. Run `git sparse-checkout disable` if you want the rest.

**For robot arms and other MuJoCo models**, add Python 3.10, 3.11 or 3.12. The [MuJoCo setup](sandbox/README.md#set-up-mujoco) is two more commands, and the same page has fixes for common errors.

## What it can do

| Works now | Doesn't work yet |
| --- | --- |
| Import GLB, glTF, OBJ, FBX, STL and other 3D files, or MuJoCo models with their motors | Building a scene from a video |
| Goals in English, such as "touch the orange parcel, then orange touches gold" | Free-form language. The vocabulary is fixed and it shows you how it read your sentence |
| Search over launches in the browser, or over motor commands in MuJoCo | Long tasks. Plans so far last a few seconds |
| Check each plan by replaying it from the start | Promising the plan works on a real robot, where the physics will differ |

## Results so far

| Test | Result |
| --- | --- |
| [12 short goals](docs/evidence/afterimage-scenarios/README.md) on eight DeepMind Control models | Solved 10. Holding still solved none |
| [24 goals, three seeds each](docs/evidence/afterimage-scenario-v2/README.md), on eight more models | Plain physics search solved 54 of 72. Screening with a coarser timestep solved 49 in 62% of the time |
| [Hidden changes to mass, gravity and friction](docs/evidence/afterimage-incomplete-physics/README.md), one demonstration, one attempt | My learned model solved 78 of 180. A simple estimator that runs five simulations solved 102. Knowing the true physics solves 150 |
| [What a world model remembers](docs/evidence/confirmatory-r3-cd/README.md) after the camera goes dark and it gets one partial glimpse | Updating memory view by view got both answers right 74.1% and 71.6% of the time on two test sets. Wiping it got 47.8% and 48.3% |

The third row is a loss for the learned model. [Tracing it](docs/evidence/afterimage-v2-diagnostic/README.md) showed that it barely reacts to changes in mass. Giving it the correct masses takes it from 78 to 116. It didn't beat plain physics on the 24 goals either, so the sandbox uses plain physics by default.

These are small tests on short goals that I wrote myself. Each linked page says what the numbers don't show.

## Papers

- [Preprint on Zenodo](https://doi.org/10.5281/zenodo.25075704): what a world model should keep when it sees only part of a scene again. There's a [plain write-up](https://www.weptune.dev/research/afterimage) too.
- [What Must a World Model Remember Before It Knows the Question?](paper/main.pdf): the longer draft that grew out of it, still in progress ([reading guide](paper/README.md)).
- [Preserving Evidence Across Resets](paper_ve/main.pdf): a separate draft about placing objects so that a camera can still check the work after a restart.

None of these has been peer reviewed.

## What's in the repository

| Folder | Contents |
| --- | --- |
| [`sandbox`](sandbox/README.md) | The tool: editor, goal search and MuJoCo bridge |
| `afterimage_wm` | The learned physics model (V2) and its training code |
| `artifacts` | Trained weights, including the V2 checkpoint |
| [`docs/evidence`](docs/evidence) | Results, raw runs and figures for each experiment |
| `afterimage`, `scripts`, `configs` | The maze world models from the memory studies |
| `paper`, `paper_ve` | Paper sources |
| `mujoco_afterimage`, `afterimage_3d`, `afterimage_sdk`, `verifiable_exec` | Code for the object placement paper |

The older project README, with the commands for the memory and placement studies, is in the [research notes](docs/RESEARCH_NOTES.md).

## Get in touch

If you try it and it breaks, please [open an issue](https://github.com/Weptune/afterimage/issues). I'd also like to hear about worlds or goals it should handle and doesn't.

## License

[MIT](LICENSE). The original baseline comes from [Mini Dreamer](https://github.com/tomaszwi66/mini-dreamer-world-model) by Tomasz Wietrzykowski. See the [attribution](ATTRIBUTION.md).
