# Use Afterimage from your own assistant

This folder holds a small local server. An assistant that speaks MCP (Claude Desktop, Cursor and others) can start it, then build a world from your sentence, repair it, search for a launch that works, change one thing, and find what flips the outcome. You do not copy any JSON.

It runs on your computer, opens no network connection and needs nothing beyond the app's own packages.

## Set up

1. Install [Node.js](https://nodejs.org) 22 or newer.
2. In the `sandbox` folder run `npm install`, then `npm run build`. The build is only needed for the page that opens a world in the app.
3. Add the server to your assistant, with the full path to `server.mjs` on your computer.

### Claude Desktop

Open Settings, Developer, Edit Config. The file is `%APPDATA%\Claude\claude_desktop_config.json` on Windows and `~/Library/Application Support/Claude/claude_desktop_config.json` on a Mac. Add this, and keep any servers that are already listed.

Windows (each `\` is written twice):

```json
{
  "mcpServers": {
    "afterimage": {
      "command": "node",
      "args": ["C:\\Users\\you\\afterimage\\sandbox\\mcp\\server.mjs"]
    }
  }
}
```

Mac or Linux:

```json
{
  "mcpServers": {
    "afterimage": {
      "command": "node",
      "args": ["/Users/you/afterimage/sandbox/mcp/server.mjs"]
    }
  }
}
```

Quit Claude Desktop completely and start it again. If the server does not appear, use the full path of Node as the command, such as `C:\\Program Files\\nodejs\\node.exe`.

### Cursor

Put the same `mcpServers` block in `.cursor/mcp.json` in your project, or in `.cursor/mcp.json` in your home folder to have it everywhere. Then switch the server on in Cursor's MCP settings.

## Try it

- "Use Afterimage: a marble on a shelf 1.2 m high and an empty bucket on the floor 2 m away. Get the marble into the bucket."
- "Use Afterimage: a ball, a 1 m high fence and a crate 6 m away. Hit the crate without touching the fence. Then tell me how much stronger gravity would have to be for that shot to miss."
- "Use Afterimage: three cups on a table and a marble. Knock exactly one cup off the table. Would the same shot work on the Moon? Open it in the app."
- "Use Afterimage: open C:\Users\me\Downloads\kitchen.glb. What is in it, and can a ball end up in the bowl without touching the mug?"

Write the scene in one sentence and the goal in the next. Your assistant is told to pass both on unchanged.

## Tools

| Tool | What it does |
|---|---|
| `get_format` | The scene format, placement, goal checks, claims rules and two complete examples |
| `build_world` | Builds a scene and checks it against your sentence. Each problem names the part, what was measured and what is wanted |
| `open_model` | Opens a 3D model from your computer (.glb, .gltf, .obj, .stl, .ply), says what it found and guessed, and suggests goals. Nothing is uploaded |
| `check_world` | The full report: every measured phrase, and where each part is |
| `find_launch` | Up to 512 launches. Those it returns were replayed at 120, 240 and 480 Hz. If none works you get the closest miss |
| `plan_pushes` | Two to five pushes in a row, for goals one launch cannot reach, such as a maze |
| `what_if` | The same launch after one change: before, after, the first difference, and whether the three timesteps agree |
| `find_flip` | The smallest tested change of gravity, mass, friction, bounce, wind or obstacle position that flips the outcome |
| `suggest_change` | The reverse of `what_if`: small changes to the world that make a missing launch work, make it more reliable, or stop it. Nothing is applied |
| `learn_from_recording` | Give it what was measured after a real launch. It works out what is different about the world, such as a wrong weight or a wind, and returns a world with that in it. If several reasons fit, it names the launch that would settle it |
| `learn_from_video` | Follows one or two things in a video from your computer, learns how they fall, bounce, roll, grip, swing or knock into each other, or the last of two arms joined end to end, tests itself on the second half, and answers one what-if question about it. Needs `ffmpeg` |
| `open_in_app` | Writes a page and a small `.afterimage` file to the `Afterimage` folder in your home folder |

The reference texts are also available as resources: `afterimage://scene`, `afterimage://claims`, `afterimage://goal-checks` and `afterimage://mechanisms`.

## What to expect

- The server cannot open a window. It gives you a file path. The page is a copy of the whole app (about 10 MB) with your sentence and scene filled in. You review the checks and press **Find a way**.
- "Not found" means not found in the launches tried. It is not proof that a goal is impossible.
- If the three timesteps disagree, the answer depends on the timestep. The server says so. Do not rely on it.
- When a scene cannot be shown to match your sentence, the search stays blocked until you say to go on. The result then lists what does not match.
- Some correct scenes need your OK. For example, "a ball in front of the wall" cannot be measured yet when the ball is the thing being launched.
- Worlds are kept until the server stops, the last 40 of them.
- Limits: 150 parts, 1000 characters in a sentence, 200 kB of scene, 10 simulated seconds, about 45 s of search per call. File paths, links and scripts in a scene are refused.

Settings, as environment variables: `AFTERIMAGE_DIR` (where `open_in_app` writes) and `AFTERIMAGE_SECONDS` (search time per call, default 45).

## For developers

`server.mjs` speaks MCP directly, both the 2026-07-28 revision and the older `initialize` handshake. The protocol part is about 100 lines, so an SDK would add more than it saves. `worker.mjs` runs `../engine.mjs` in its own process, which can be stopped without losing the session. `guide.mjs` takes its rules from `src/scene-writers.js`.

Tests: `node engine.test.mjs` and `node mcp.test.mjs`. `node mcp/dev-transcripts/replay.mjs` runs eleven recorded sessions again.
