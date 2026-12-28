# Afterimage

[![Tests](https://github.com/Weptune/afterimage/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Weptune/afterimage/actions/workflows/test.yml)
[![License · MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Node.js 22+](https://img.shields.io/badge/Node.js-22%2B-417e38)](https://nodejs.org/)

**Explore what could happen in a 3D world on your laptop.** Describe a goal, let Afterimage try hundreds of actions, then replay a solution. Change the world and see whether the same action still works.

[Quick start](#try-it) · [Documentation](docs/README.md) · [Results](docs/README.md#how-well-it-works) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

[![Three goals typed in English and solved: a ball arcs over a wall into a gold block, a ball topples a line of dominoes, and a cue ball bounces off a rail into the red ball](docs/media/afterimage-studies.gif)](docs/media/afterimage-studies.mp4)

*Three goals, 256 simulated launches each. [Watch the full video](docs/media/afterimage-studies.mp4).*

## Try it

You need [Git](https://git-scm.com/) and [Node.js](https://nodejs.org/) 22 or newer. You don't need a GPU or an account.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/Weptune/afterimage.git
cd afterimage
git sparse-checkout set sandbox
npm --prefix sandbox ci
npm --prefix sandbox start
```

Open the [first demo](http://127.0.0.1:4176/#showcase/arc) to watch a shot clear a wall. To build a scene yourself, open the [editor](http://127.0.0.1:4176/), choose **Describe a world** and try this prompt.

> A heavy orange ball facing a row of 10 teal dominoes spaced 55 cm apart. Knock over all the dominoes.

The parser supports a specific vocabulary of shapes, measurements and goals. Check how it read your request before searching.

The sparse checkout keeps research data out of your download. Run `git sparse-checkout disable` for the full repository. After the build, you can open `sandbox/dist/Afterimage.html` offline for the browser sandbox.

## What can you try?

| Start with | Experiment | Guide |
| --- | --- | --- |
| A scene you build | Compare two launches, add wind or cut a rope. Search for a small edit that changes the outcome. | [Editor](sandbox/GUIDE.md) |
| An imported model | Open a GLB, glTF, OBJ, FBX or STL. Check the suggested movable objects, scale and masses before searching. | [Setup and imports](sandbox/README.md) |
| A short video | Track motion such as a bouncing ball, fit a physical model and compare its prediction with the recording. | [Film experiments and limits](sandbox/benchmark/film/README.md) |
| A robot | Open an MJCF model, search for motor commands or compare a frozen policy with command replay after a mass change. | [MuJoCo setup](sandbox/README.md#set-up-mujoco) · [Policy audit](sandbox/README.md#audit-a-frozen-agent) |
| An AI assistant | Generate a scene description, check it against the request and run the search locally. | [Copy and paste](sandbox/BUILD_WITH_AI.md) · [MCP server](sandbox/mcp/README.md) |

### When one push isn't enough

<img src="docs/media/maze-three-pushes.png" width="720" alt="A red ball goes through three gaps in a maze and reaches the target in three pushes">

*“Hit the target through the maze.” None of the 255 single launches tried here cleared all three gaps. This plan uses three pushes.*

## What does a verified result mean?

The browser sandbox uses Rapier. For launch verification, Afterimage repeats the action with smaller physics steps and flags outcomes that change. The optional MuJoCo backend replays robot commands from the initial state and requires Python 3.10–3.12.

A replay checks the simulation. Imported masses and collision shapes can be wrong, video tracking can fail, and a simulated plan can fail on a real robot. A failed search only tells you what happened within its budget.

[See the evaluation results](docs/README.md#how-well-it-works), including where conventional physics beat the learned models.

## Contributing

[Report a bug or suggest a scenario](https://github.com/Weptune/afterimage/issues/new/choose). A small scene, the exact goal and what you expected make a good starting point. The [contributor guide](CONTRIBUTING.md) covers setup, tests and pull requests.

[MIT license](LICENSE) · Built originally on [Mini Dreamer](https://github.com/tomaszwi66/mini-dreamer-world-model) by Tomasz Wietrzykowski. See [attribution](ATTRIBUTION.md).
