# Build a world with your own AI assistant

Afterimage can read short sentences by itself. For anything richer, such as a table with cups on it or a crate hanging from a rope, let an assistant write the scene. Afterimage then checks the answer, because assistants often get counts, distances and goals wrong.

You need any assistant you already use. There's no API key, and everything except your chat with the assistant stays on your computer.

## Copy and paste

1. **Describe it.** Open Afterimage and choose **Describe a world**. Type what is in the scene and what should happen, for example:

   > Three hurdles between a ball and a crate 8 m away. Hit the crate without touching any hurdle.

2. **Ask your assistant.** Click **Copy the request for your assistant**, paste it into a new chat, and copy the whole reply back into the answer box. Text around the JSON is fine.

3. **Look at what doesn't match.** Your words appear next to what Afterimage measured.

   | You see | It means |
   | --- | --- |
   | Matches | Afterimage measured it, and it's right |
   | Does not match | It's wrong. The measured and wanted values are shown |
   | Not checked | Afterimage can't measure that word. Look at the 3D view and decide yourself |

   If something doesn't match, click **Copy the repair request**, paste it into the same chat, and paste the new answer back.

   ![A pasted answer with the wrong parts marked beside the words they come from](docs/ai-flow-claims-check.png)

4. **Find a way.** Read the line that says what Afterimage will test. If the assistant wrote that test, confirm it's what you meant. Then click **Find a way**.

   ![A solved scene with its replay](docs/ai-flow-verified-replay.png)

## Connect the assistant instead

Apps that support MCP, such as Claude Desktop and Cursor, can use Afterimage directly. The assistant builds the scene, reads what's wrong, fixes it, finds a launch and answers what-ifs without you copying anything. Setup takes a few lines in a settings file: see [mcp/README.md](mcp/README.md).

## What it can build

Balls, boxes, cylinders, cones, ramps and dominoes, in rows, stacks, rings and groups. Hinges, sliders, springs, ropes and links that break. Pools that things float in, conveyor belts, launch pads, sticky and icy surfaces, magnets, wind, moving obstacles, and buttons that trigger something else.

## What it can't

- Cloth, fire, tearing, shattering and soft bodies. It says so instead of building something else.
- Splashes and waves. Water pushes things up and slows them down, and that's all.
- Ropes pass through objects.
- It may not find a way even when one exists. Failing to find one isn't proof that it's impossible.

## Before you trust a result

Every launch it calls solved is run again with physics steps two and four times smaller. If those runs disagree, it tells you the result isn't reliable. A result that holds in the simulator can still fail with real objects.
