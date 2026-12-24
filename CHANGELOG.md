# Changelog

What changed for people who use Afterimage. The code is in [`sandbox/`](sandbox/README.md).

## 0.2.0 (not released yet)

0.1 found a launch that met a goal in a world you built by hand. 0.2 can also build the world from your description, check it against what you asked for, and show what changes the result.

### Build a world from a sentence

- **Build from prompt** turns a short description into an editable 3D scene. Try "A heavy blue ball, a red ball 2 m away and a yellow target 3 m ahead. Hit the target via the red ball."
- New layouts include rooms with doorways, mazes, domino runs, ramps with rails and walls that move back and forth. **Reroll** gives another layout from a new seed, and the same seed gives the same layout.
- The world is checked before the search. Afterimage looks for overlapping objects and runs it for 2 seconds to see whether anything falls, tips or drifts.
- When it cannot build or check part of your request, it says which part. It does not swap in a different goal.
- Scene files and examples support ropes, springs, breakable links, water volumes, conveyor belts, magnets, launch pads and triggers. Water models buoyancy and drag. Free-flowing liquids, fire, cloth and deformable objects remain unsupported.
- The experimental contact predictor in sandbox/worldmodel/ is research code. The editor uses physics search by default. No trained weights or held-out performance claims are included for this predictor.

### Use your own AI assistant

- **Copy instructions for any AI assistant** gives you a prompt to paste into the assistant you already use. Paste its reply back and Afterimage builds the scene from it.
- Afterimage measures the reply against your sentence: counts, sizes, distances, positions, masses, gravity and goal. Anything missing or wrong is underlined.
- **Copy repair prompt** writes the list of problems for the assistant to fix.
- Checks written by the assistant need your tick before they are used. Nothing is sent anywhere by Afterimage. See [BUILD_WITH_AI.md](sandbox/BUILD_WITH_AI.md).

- **Or connect the assistant directly.** `npm run mcp` starts a local server for Claude Desktop, Cursor and other MCP clients. The assistant builds a world, reads what is wrong, repairs it, searches, and asks what-ifs without copying. See [mcp/README.md](sandbox/mcp/README.md).

### Several pushes

- Some goals need more than one push. The planner looks for up to five in a row and confirms the whole plan at 120, 240 and 480 Hz. On eight development scenes that no single launch solves, including the maze, it solved 24 of 24 runs. Random pushes with the same budget solved 9.

### More goals

- Hit something through a doorway, or without going through it.
- Knock an object off a support, leave it on a surface, or finish inside a container.
- Cross a gap, do something after another event, or set off a chain in order.
- Ask for exactly, at least or at most a number of objects.
- **Hit A then hit B** now needs the contacts in that order.

### What if?

- **Compare what-if** replays the same launches after one change, such as double or half the mass, Moon gravity, an added pillar, no wind or no moving obstacle. It shows which results change. It can also score the same launches against other goals.
- **Flip points** looks for the value of gravity, mass, friction, bounce or wind at which the result changes, and says when a property has no effect.
- The original and changed worlds can be played side by side.
- In a world made with the builder, a solution is run again at 120, 240 and 480 Hz. If the goal changes with the timestep, Afterimage tells you and tries the next launch.

### MuJoCo agents

- **Load policy** opens your own fixed neural network controller from a file. No change to the repository is needed.
- Stability checks now keep the handover time you picked. They used to go back to the default.

### Install and run

- The offline page is 3.9 MB, down from 9.9 MB. It works the same. The physics engine was stored four times and is now stored once.
- If port 4176 is taken, Afterimage says so and prints the command for another port. It used to print an error dump.
- With a version of Node.js older than 22, it stops with a message that says what to install.
- The offline page now includes the notices for fflate, base64-js and the HalfCheetah model.

### Known limits

- The built-in builder reads a limited vocabulary. On 76 development prompts that rigid objects could satisfy, it got 13 right, built 1 wrong and turned down 62. An AI assistant covers more, and its reply still has to pass the checks.
- The claims check compares measurements and words. It cannot tell whether a scene looks the way you pictured it, so look at the preview.
- The search changes one object's velocity, once or in up to five pushes. It does not control robots. The robot part does that in MuJoCo.
- Finding nothing means nothing worked among the launches tried. It is not proof that the goal is impossible.
- Agreement at three timesteps says the simulation is steady. It says nothing about the real world.
- Moving walls made in 0.2 do not open in 0.1.
- Small local language models were not good enough to write scenes, so none is included. [The numbers](sandbox/GUIDE.md#ai-assistant-scene-workflow--local-model-evaluation-notes).
- Tested on Windows and Linux. macOS has not been tested.

## 0.1.0

First public version: the 3D editor, typed goals, the launch search with replay checks, imports, mechanisms, `.aiworld` files, and the MuJoCo part with its frozen agent audit.
