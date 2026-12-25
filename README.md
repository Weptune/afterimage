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

Open <http://127.0.0.1:4176/>. Click one of the ready-made worlds to see one solved, or choose **Describe a world** and type your own, such as:

> A heavy orange ball facing a row of 10 teal dominoes spaced 55 cm apart. Knock over all the dominoes.

Typing directly works for a limited set of shapes, measurements and goals. For anything richer, let an AI assistant write the scene (below).

You can also drag in objects, or open your own 3D scene (GLB, glTF, OBJ, FBX or STL). Afterimage finds the separate things in it, works out what can move and suggests goals to try. Sizes and weights are guesses that you can correct. Stop at any moment, change something, and play it again from there.

These commands download only the sandbox and its dependencies. The full repository is around 1 GB because it holds all the experiment data. Run `git sparse-checkout disable` to get the rest.

## What you can ask

- **How do I make this happen?** It tries 255 launches, picks one that works, and runs it again with physics steps two and four times smaller. If the result changes, it says so.
- **What if I change one thing?** Put it on the Moon, cut the rope, drain the pool or add a crosswind, and compare the two runs side by side.
- **What should I change?** Give it the goal and it looks for a small change to the world that makes it work, makes it more reliable, or stops it from happening.
- **What if one push isn't enough?** It can plan two or three, one after another.

<img src="docs/media/maze-three-pushes.png" width="720" alt="A red ball goes through three gaps in a maze and reaches the target in three pushes">

*"Hit the target through the maze." None of 255 single launches gets through all three gaps. This plan does it in three pushes.*

Worlds can have balls, boxes, ramps, dominoes, hinges, ropes, springs, links that break, pools that things float in, conveyor belts, magnets, wind and buttons that trigger other things. It doesn't simulate cloth, fire, tearing or real fluids, and it tells you so when you ask.

## Use it with an AI assistant

There are two ways, and neither needs an API key.

- **Copy and paste.** Describe your scene, click **Copy the request for your assistant**, and paste it into ChatGPT, Claude, Gemini or another assistant. Paste its answer back. [One page guide](sandbox/BUILD_WITH_AI.md).
- **Connect it.** Afterimage includes a local [MCP server](sandbox/mcp/README.md), so Claude Desktop, Cursor and similar apps can build a world, fix their own mistakes, find a launch and ask what-ifs without you copying anything.

Assistants make mistakes. Afterimage reads your sentence itself and measures the scene against it. Each part comes back as matching, not matching or not checked, and a scene that doesn't match can't be searched until it is fixed.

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
- On [eight worlds that no single launch solves](sandbox/benchmark/multistep/results.json), the several-push planner solved all 24 runs. Random pushes with the same budget solved 9.
- I broke [24 working worlds](sandbox/benchmark/design/results-dev.json) on purpose. "What should I change?" repaired all 24, and it didn't claim a repair for any of the 6 that had none. I wrote these worlds while building the feature, so expect it to do worse on yours.
- Typed sentences only work for a fixed set of phrases. It shows you how it read your goal before it runs, and tells you when it can't.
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
