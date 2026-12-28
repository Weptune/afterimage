# Contributing

Bug reports, goals that Afterimage gets wrong and fixes are all welcome. [Open an issue](https://github.com/Weptune/afterimage/issues) first if the change is large.

## Set up

Follow [the README](README.md#try-it), then install the test browser once:

```bash
cd sandbox
npx playwright install chromium
```

For product work, start in `sandbox/`. The [repository map](docs/README.md#repository-map) separates the application from research code and saved results.

| Where | What |
| --- | --- |
| `sandbox/src/` | The page. `world-prompt.js` reads scenes, `language.js` reads goals, `claims.js` checks assistant replies, `planner.js` searches. |
| `sandbox/build.mjs` | Packs everything into one offline HTML file in `dist/` |
| `sandbox/serve.mjs` | The local server. It passes MuJoCo work to Python. |
| `sandbox/mujoco_native/` | The Python side |

For a full test run from a sparse checkout, include the saved world-search fixtures. Run this from the repository root.

```bash
git sparse-checkout add docs/evidence/afterimage-world-search
```

## Test

Run these from `sandbox/`.

| Command | What it does |
| --- | --- |
| `npm run test:fast` | The short suites. Run it before each commit. |
| `npm test` | Every suite that can run on your machine. Run it before a pull request. |
| `node run-tests.mjs claims goal` | Only these suites. Run `npm run build` first if you changed `src/`. |
| `node run-tests.mjs film` | All video checks. To isolate a failure, use `film-core`, `film-playback` or `film-planning` after building. |
| `node run-tests.mjs --jobs 2` | Two suites at a time |

The summary lists each suite, its time and why any were skipped. Logs and screenshots go to a new folder in `test-output/` for each run. Suites pick free ports, so two runs can overlap.

`npm test` skips the MuJoCo suites when Python is missing. See [Set up MuJoCo](sandbox/README.md#set-up-mujoco). The agent audit suite also needs [`requirements-hidden.txt`](sandbox/requirements-hidden.txt). If the summary asks for a folder outside `sandbox`, run the command it prints.

A new `name.test.mjs` file runs with the full set by itself. Add its name to a list in `run-tests.mjs` to stop the reminder. Use `out()` and `startServer()` from `test-env.mjs` for files and ports.

GitHub runs the fast suites on Windows and Linux for each push. It runs the full set for `main`, `release/*` and pull requests into `main`.

## Before you send a change

- A bug fix comes with a test that fails without it.
- If Afterimage cannot do what the user typed, it must say so. It must never change the request quietly.
- Say where any number in the docs came from, with the command that produced it.
- Tests must not change tracked files. To refresh the pictures in `BUILD_WITH_AI.md`, run `node ai-flow.test.mjs --update-docs`.
- Write for someone who has never seen the project. Short sentences, plain words.
- A new package that ends up in the page needs its licence added to the list in `build.mjs`.
- Add a line to [CHANGELOG.md](CHANGELOG.md) if users will notice.

By contributing you agree to license your work under the [MIT license](LICENSE).
