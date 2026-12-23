# Afterimage

**Type what you want to happen in a 3D world. Afterimage simulates hundreds of attempts on your laptop and shows you one that works.**

[![Three goals typed in English and solved: a ball arcs over a wall into a gold block, a ball topples a line of dominoes, and a cue ball bounces off a rail into the red ball](docs/media/afterimage-studies.gif)](docs/media/afterimage-studies.mp4)

*Three goals, 256 simulated launches each. [Watch the full quality video](docs/media/afterimage-studies.mp4). To run these scenes yourself, follow the steps below and open <http://127.0.0.1:4176/#showcase/arc>.*

## Try it

You need [Git](https://git-scm.com/) and [Node.js](https://nodejs.org/) 22 or newer. You don't need a GPU or an account.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/Weptune/afterimage.git
cd afterimage
git sparse-checkout set sandbox
npm --prefix sandbox ci
npm --prefix sandbox start
```

Open <http://127.0.0.1:4176/#goal> and it starts looking for a launch that hits the bumper without touching the first obstacle. Then type your own goal:

- `Hit obstacle 1 then hit the end bumper`
- `Hit the end bumper within 2 seconds`
- `Travel at least 5 m and rise 1 m`

To [build a world from text](sandbox/README.md#build-a-world-from-a-prompt), open <http://127.0.0.1:4176/#build>. Try “A heavy orange ball facing a row of 10 teal dominoes spaced 55 cm apart. Knock over all the dominoes.” Inspect the 3D preview, then choose **Build & search** to compare launches and replay the ones that work. The builder understands a limited vocabulary of shapes, measurements and goals.

You can also drag in objects or import a GLB, OBJ, FBX or STL file. Stop at any moment, change something, and play it again from there.

These commands download only the sandbox and its dependencies. The full repository is around 1 GB because it holds all the experiment data. Run `git sparse-checkout disable` to get the rest.

## Use it with robots

<img src="sandbox/media/goal-search.gif" width="480" alt="A robot arm knocks over the orange parcel without touching the blue one">

Afterimage also opens MuJoCo models, such as an arm, a walker or your own MJCF file. There it searches for motor commands, and it replays the whole motion from the start before calling it solved.

This part needs Python 3.10, 3.11 or 3.12 and [two more commands](sandbox/README.md#set-up-mujoco).

### Audit a frozen agent

What happens if a running robot suddenly has a heavier torso? [Try the HalfCheetah example](sandbox/README.md#audit-a-frozen-agent) to compare its original motion, the same motor commands in a changed world, and the response of a pretrained policy. You can inspect the first changed action, check the result at three physics rates and save a replay. The policy runs locally on the CPU. MuJoCo simulates the world.

## Why I'm building it

I think anyone with an ordinary laptop should be able to ask "what if?" about a world they control, without needing a lab's compute or its permission.

## How well it works

- It solved [10 of 12 short goals](docs/evidence/afterimage-scenarios/README.md) on eight DeepMind Control models. On [24 more goals](docs/evidence/afterimage-scenario-v2/README.md), tried three times each, it solved 54 of 72.
- It struggles when the model's masses or friction are wrong. In [that test](docs/evidence/afterimage-incomplete-physics/README.md) my learned model got one demonstration and solved 78 of 180 goals. A simple estimator solved 102, so the sandbox uses plain physics by default.
- It understands a fixed set of phrases. It shows you how it read your goal before it runs, and tells you when it can't.
- The goals so far take a few seconds of simulated time. A plan that works here may not work on a real robot.

## Papers

None of these has been peer reviewed.

- [What should a world model forget when it looks again?](https://www.weptune.dev/research/afterimage) A short write-up, with the [preprint on Zenodo](https://doi.org/10.5281/zenodo.25075704).
- [What Must a World Model Remember Before It Knows the Question?](paper/main.pdf) A longer draft on the same subject.
- [Preserving Evidence Across Resets](paper_ve/main.pdf) A separate draft on placing objects so a camera can still check the work after a restart.

## More

- [Sandbox setup and common errors](sandbox/README.md)
- [Guide to the editor](sandbox/GUIDE.md) and [to prompts for robots](sandbox/SCENARIOS.md)
- [Experiments and how to rerun them](sandbox/EXPERIMENTS.md)
- [Research notes](docs/RESEARCH_NOTES.md) from the earlier memory and placement studies

Found a bug, or a goal it should handle? [Open an issue](https://github.com/Weptune/afterimage/issues).

[MIT license](LICENSE). The first version was built on [Mini Dreamer](https://github.com/tomaszwi66/mini-dreamer-world-model) by Tomasz Wietrzykowski ([attribution](ATTRIBUTION.md)).
