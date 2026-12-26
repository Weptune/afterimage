# Changelog

What changed for people who use Afterimage. The code is in [`sandbox/`](sandbox/README.md).

## 0.3.0 (not released yet)

### Learn from an ordinary video

- **Learn → Use a video.** Choose a film of one thing moving, taken from the side with the camera in one place. Afterimage follows it, works out how it falls, bounces, rolls or grips, and builds that world. Everything stays on your computer, and no trained model is involved.
- It tests itself first: it learns from the first half, predicts the second half and says how far off it was.
- It also reads things that swing on a string, weights that bob on a spring, and two things that run into each other. From a swing alone it tells how long the string is. From a knock it tells how the two weights compare and how well they bounce.
- Then ask what if. What if the slope were steeper, the can were empty, the throw were harder, this were the Moon? What if the string were longer, or broke, or one ball were heavier? The answer is drawn over the film. **Make it get somewhere** asks the other way round: click a place, and it works out what gets it there. **Open it as a world** puts everything into the editor.
- **From a ramp to a spot you choose.** Film a ball that is let go on a ramp and rolls out over a table. Click a place on the table, and Afterimage says how far up the ramp to let it go and how sure it is. Keep the prediction, do it for real, open the film of the try, and it says who was right. On 50 made-up desks it typically missed a cup by 0.3 cm (a tape measure: 0.9 cm) and a spot on the table by 1.0 cm. On the table the rule "twice as high, twice as far" is just as good. See the [test](sandbox/benchmark/loop/README.md).
- **Move a plank.** Film a ball that falls from plank to plank. Afterimage works out where the planks lie and how the ball bounces off each. Drag one of them in the picture, or add one, and it shows where the ball would go then, and for how long it is sure. On 60 made-up courses that it had never seen, filmed and played out by another physics engine, it was off by 0.4 cm (median) after a plank had been moved, where taking no notice of the move is off by 4.7 cm. In 57% it stayed within 3 cm all the way. What it said it was sure of held nine times out of ten. Nobody has tried it with real planks yet. See the [test](sandbox/benchmark/course/README.md).
- Asked what a full can would do if it were empty (and the reverse), it was off by 3.3 cm (median) at the end of a 48 cm path, compared with real films of the other can. Without that change it is off by 13.8 cm. An earlier version of this page said 2.0 cm. That number came from a comparison that did not use the same number of pictures for every film.
- **The strict test.** Each of 180 real films was cut off in the middle before anything looked at it. On the 109 that were not used to build it, it made a prediction for 91. In 65 it was off by less than a tenth of the way that was still to come. Rolling cans were off by 0.7 cm over 37, one thing on a string by 1.2 cm over 86, balls that fall and bounce by 4.4 cm over 45 (medians). Thrown balls are its weak side: half a throw is only a few pictures, and none of 18 was that close. The numbers that stood here before were too good, because the program that follows the ball had seen the whole film. See the [results](sandbox/benchmark/film/README.md).
- **Two arms joined end to end.** Click the last arm of a double pendulum. From that arm alone it works out where the hidden joints are, how long both arms are and what rubs, and predicts where they go. It also says for how long that can be right. On a film kept back it was right for 1.5 of the 2.1 unseen seconds. It had expected 1.9. Two even bars of the same size, without learning, went wrong at once.
- Five short films are built in to try it with: two rolling cans, two steel balls, a ball on a rod and a double pendulum. Two more, a ball on a ramp and a ball on planks, were drawn by a computer.

### Learn what is different about a world

- **Learn** compares what really happened after a throw with what the scene says should happen, and finds the reason: a wrong weight, grip or bounce, wind, other gravity, thick air, a push in one place, a magnet, a spring, spin, or two of them. If nothing with a name fits, it learns the push itself and says so.
- When several reasons fit, it says which throw would settle it, and plans throws that work under all of them.
- In 60 made-up rooms kept back for the test, one launch reached 90 of 153 goals after learning from one recording, 56 without, and 109 when told the truth. See the [results](sandbox/benchmark/learn/README.md).
- What it finds becomes an ordinary part of the world. **Hide something** makes a mystery to try it on.
- Balls and cylinders can be solid, hollow or loose inside, like a full can. That changes how they roll.

### For AI assistants

- `learn_from_video` follows two things when it is given a second click.
- `learn_from_recording` and `learn_from_video` do the same over MCP. Reading a video file needs ffmpeg on the computer.

### Open your own 3D scene

- Open a model of a room, a table or a whole street, and Afterimage finds the separate things in it, decides which can move and holds the rest still. It works from names where there are any, and from shape where a scene arrives as one mesh or as one mesh per material. Hilly ground works too.
- Things that move keep their real shape. A cup can be filled, a ball can roll under a table, and a ball is round. Before, every moving model was a solid lump.
- Small detailed things stand still. A real chess set opens with all 32 pieces standing and movable, named White king, Black pawn 3 and so on.
- After opening, it says what it found, suggests goals that fit the scene and runs one with a click. If nothing is easy to throw, it adds a ball.
- Sizes, weights and what can move are guesses. **Correct my guesses** sets one real size (the rest keeps its proportion), any weight, and what can move. It stays available under World.
- Magnets, water, springs, ropes and learned pushes can be changed and removed under **World**, including the ones that were found from a recording.
- Weights, grip and bounce in an opened scene are guesses, so after finding a throw it tries it with twelve other sets of them, says in how many it still works, and offers a throw that works in more.
- "Get the ball into the bowl" works for hollow things in opened scenes, and still counts if the bowl was pushed along.
- "Within 15 cm of the bench" measures from surface to surface in opened scenes. Between centers, a long bench was out of reach. Balls there slow down as they roll, so "stop on the table" can have an answer.
- **Find one** uses the fast forecast in opened scenes too. For goals about knocking things over, it takes turns with the ordinary search.
- Draco and Meshopt files open. Both decoders are built in, so nothing is downloaded.
- Assistants connected over MCP can open a model with `open_model`.
- `benchmark/opened` measures all of this on models and whole scenes made by other people, including what does not work yet. See its [results](sandbox/benchmark/opened/RESULT.md).

### Fixed

- "Get the ball into the bowl" was read as a request to bowl, so half of the search tried only level pushes.

## 0.2.0 (25 December 2026)

0.1 found a launch that met a goal in a world you built by hand. 0.2 can also build the world from your description, check it against what you asked for, and show what changes the result.

### Finds a launch in fewer tries

- Guided **Find one** and the Node search engine now use a fast forecast for supported worlds. The full sweep still uses the original planner. On 153 held-out goals across 96 project-generated or authored worlds, the forecast solved 114 within 8 simulation attempts compared with 79 for the planner. At 128 attempts it solved 122 compared with 114. The method and full result are in [`sandbox/worldmodel/RESULT.md`](sandbox/worldmodel/RESULT.md).
- The forecast is hand-written physics. We also trained a small neural network to improve it. Its advantage was inconclusive. The research files include its weights, and the product uses only the hand-written forecast.
- The forecast only chooses the order. Rapier simulates the candidates. Verified solutions pass at 120, 240 and 480 Hz. Worlds with ropes, water, belts, magnets or triggers use the old search.

### Understands more requests

- "Roll", "push" and "slide" now look for a level push first. If only a throw works, Afterimage says so.
- The MCP launch search withholds credit when the unchanged scene already meets the goal.
- Runny food, mixing and cracking eggs are refused instead of being replaced with something else.
- In a sealed test on an earlier build, a new assistant solved 8 of 16 possible requests cleanly and refused all 4 impossible ones: 12 of 20, against a target of 14. The four correct scenes that the checker blocked there are now accepted. See [`sandbox/benchmark/sealed/RESULT.md`](sandbox/benchmark/sealed/RESULT.md).
- Fewer correct scenes are blocked: toy-sized objects, "the bedroom" as a setting, "the cue ball" among other balls, and "all four" with something that must stay standing.

### Several pushes

- A plan of several pushes is now the selected action everywhere. "What should I change?" tests those exact pushes, and applying a change replays them in the new world. Before, it silently went back to the last single launch.
- The app numbers each push in the scene and shows its direction.
- The planner prefers pushes that go where they point and drops pushes the goal does not need.
- Each physics effect example has one goal, and is ready when submitted with its own sentence.
- Fixed: applying a suggested change raised a hidden error. The phone header covered the back button. One test could not find its files on Windows.

### Build a world from a sentence

- **Build from prompt** turns a short description into an editable 3D scene. Try "A heavy blue ball, a red ball 2 m away and a yellow target 3 m ahead. Hit the target via the red ball."
- New layouts include rooms with doorways, mazes, domino runs, ramps with rails and walls that move back and forth. **Reroll** gives another layout from a new seed, and the same seed gives the same layout.
- The world is checked before the search. Afterimage looks for overlapping objects and runs it for 2 seconds to see whether anything falls, tips or drifts.
- When it cannot build or check part of your request, it says which part. It does not swap in a different goal.
- It refuses fire, cloth, soft objects and splashing water, and says so. Ropes, springs, belts, magnets and floating need a scene from your AI assistant or an example, because a typed sentence cannot lay them out yet.

### Use your own AI assistant

- **Copy instructions for any AI assistant** gives you a prompt to paste into the assistant you already use. Paste its reply back and Afterimage builds the scene from it.
- Afterimage measures the reply against your sentence: counts, sizes, distances, positions, masses, gravity and goal. Anything missing or wrong is underlined.
- **Copy repair prompt** writes the list of problems for the assistant to fix.
- Checks written by the assistant need your tick before they are used. Nothing is sent anywhere by Afterimage. See [BUILD_WITH_AI.md](sandbox/BUILD_WITH_AI.md).

- **Or connect the assistant directly.** `npm run mcp` starts a local server for Claude Desktop, Cursor and other MCP clients. The assistant builds a world, reads what is wrong, repairs it, searches, and asks what-ifs without copying. See [mcp/README.md](sandbox/mcp/README.md).
- The simulation runs in its own process, so cancelling a call cannot stop the server. Cancelling a call that is still waiting releases its id. If the simulation ends by itself, the answer gives the exit code.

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
