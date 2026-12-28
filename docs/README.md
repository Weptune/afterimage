# Afterimage documentation

[Start the sandbox](../README.md#try-it) · [Contribute](../CONTRIBUTING.md) · [Release notes](../CHANGELOG.md)

## Use the app

- [Installation and troubleshooting](../sandbox/README.md) and [editor guide](../sandbox/GUIDE.md)
- [Build with an assistant](../sandbox/BUILD_WITH_AI.md) or [connect the local MCP server](../sandbox/mcp/README.md)
- [Describe robot goals](../sandbox/SCENARIOS.md) and [audit a frozen policy](../sandbox/README.md#audit-a-frozen-agent)
- [Reproduce sandbox experiments](../sandbox/EXPERIMENTS.md) and [inspect the video evaluation](../sandbox/benchmark/film/README.md)

## Repository map

The application lives in [sandbox](../sandbox/). For a browser change you can work entirely in that directory. The repository also contains earlier experiments, their inputs and the papers that use them.

| Location | Contents |
| --- | --- |
| [sandbox/src](../sandbox/src/) | Browser editor, scene import, simulation, goal parsing and planning |
| [sandbox/mujoco_native](../sandbox/mujoco_native/) · [sandbox/mcp](../sandbox/mcp/) | Optional native physics backend and local assistant interface |
| [sandbox/benchmark](../sandbox/benchmark/) · [docs/evidence](evidence/) | Benchmarks, protocols and saved results |
| [Study index](AFTERIMAGE_STUDY_INDEX.md) · [evidence map](AFTERIMAGE_EVIDENCE_MAP.md) | World model experiments and the evidence behind their claims |
| [Research notes](RESEARCH_NOTES.md) · [jobs](../jobs/) · [scripts](../scripts/) | Earlier memory and placement studies, run queues and analysis |
| [Historical documents](archive/README.md) | Previous plans, status reports and handoffs. These describe earlier revisions. |

## How well it works

<img src="../sandbox/media/goal-search.gif" width="480" alt="A robot arm topples the orange parcel while avoiding the blue one">

These experiments use different worlds, goals and search budgets. Compare methods within a row. The links give the details of each test.

| Question | Result | Scope |
| --- | --- | --- |
| Can a robot meet a typed goal? | [10 of 12 goals](evidence/afterimage-scenarios/README.md) across eight DeepMind Control models. [54 of 72 attempts](evidence/afterimage-scenario-v2/README.md) in a follow-up. | The follow-up tried 24 goals three times each. |
| Can a demonstration compensate for incorrect physics? | [Frozen V2 solved 78 of 180 goals](evidence/afterimage-incomplete-physics/README.md). Quick conventional fitting solved 102 and thorough fitting solved 106. | Native search with incomplete physical information. V2 calibrated faster but solved fewer goals. |
| Can several pushes solve a difficult route? | [24 of 24 runs](../sandbox/benchmark/multistep/results.json) succeeded, compared with 9 for random pushes at the same budget. | Eight worlds selected for difficult single-launch searches. |
| Can a small scene edit repair a failed goal? | [24 of 24 repairable cases](../sandbox/benchmark/design/results-dev.json) recovered. The planner claimed no repair in the six negative controls. | These scenes were used during development. Results on unfamiliar scenes can differ. |

The text parser supports a limited vocabulary. The robot tasks cover short simulated motions. Real hardware requires separate validation.

## Papers

None of these has been peer reviewed.

- [What should a world model forget when it looks again?](https://www.weptune.dev/research/afterimage) A short write-up, with the [preprint on Zenodo](https://doi.org/10.5281/zenodo.25075704).
- [What Must a World Model Remember Before It Knows the Question?](../paper/main.pdf) A longer draft on the same subject.
- [Preserving Evidence Across Resets](../paper_ve/main.pdf) A separate draft on placing objects so a camera can still check the work after a restart.
