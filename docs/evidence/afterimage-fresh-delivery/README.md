# Afterimage on fresh imported worlds

[Interactive comparison](compare.html) · [Protocol and reproduction](protocol.md) · [Audited summary](summary.json) · [Raw times](results.json) · [Freeze](freeze.json)

**Analytic motion won the primary speed comparison.** At 64 attempts it delivered 3.57 verified solves per second on this laptop, 1.82 times Afterimage's 1.96. Afterimage solved seven additional goals overall and needed about half as many candidate checks. The GPU ranking cost outweighed the saved simulations.

## Measured performance

Each row uses the same 29 solvable goals on eight previously unseen imported worlds. Failed queries count toward total time. A solve requires the same action sequence to succeed at 120, 240 and 480 Hz. All times are for loaded worlds on an RTX 3050 Laptop GPU and Ryzen 5 6600H. All three planners use the same serial CPU verifier.

| 64 attempts | Solved | Checks per pass | Seconds per pass | Verified solves/s | Median query | 90th percentile |
|---|---:|---:|---:|---:|---:|---:|
| Afterimage, frozen 5.03M | 20/29 | 719 | 10.21 | 1.96 | 287 ms | 582 ms |
| Analytic motion | 13/29 | 1,448 | 3.64 | **3.57** | 97 ms | 243 ms |
| Physics, random shooting | 0/29 | 1,856 | 3.70 | 0.00 | 76 ms | 304 ms |

The three passes gave 1.74, 1.85 and 2.41 solves/s for Afterimage, versus 3.58, 3.54 and 3.59 for analytic motion. All three methods reproduced their full rankings across passes. The reported rate pools successes and time. The repeats measure timing variability on the same tasks.

| Search limit | Afterimage | Analytic motion | Physics, random shooting |
|---|---:|---:|---:|
| 16 attempts, estimated from timed prefixes | **18/29 · 1.94/s** | 2/29 · 1.32/s | 0/29 · 0/s |
| 64 attempts, primary | 20/29 · 1.96/s | **13/29 · 3.57/s** | 0/29 · 0/s |
| Continue until solved, maximum 3,553, one pass | 29/29 · 1.22/s | **29/29 · 3.33/s** | 29/29 · 0.24/s |

The 16-attempt advantage depends on restricting the number of physics checks. In the full-search pass, **15 Afterimage queries finished within 500 ms**, compared with 24 analytic and 7 random-shooting queries. This is a descriptive timing cutoff from one pass. Full completion took 23.74, 8.71 and 120.90 seconds respectively.

## Where time went

* **Ranking.** Afterimage averaged 294.9 ms to predict and rank 3,553 actions. Analytic motion averaged 19.3 ms. At 64 attempts the respective live verification costs averaged 56.3 and 105.9 ms. The wall timer also includes transfers and communication. Holding outcomes, verification times and other overhead fixed, the estimated break-even cost for neural ranking is **136 ms per query**.
* **Occasional large rank errors.** Afterimage placed the winning plan first on six goals and had a median winning rank of 7, compared with zero and 80 for analytic motion. However, the winning ranks of 2,954 in Apartment, 1,321 in Terrain and 3,119 in VR Gallery consumed 7,394 of 9,366 full-search checks. Those three goals alone required more checks than analytic motion used across all 29.
* **Setup.** The solver took 0.219 seconds total to open the eight scenes. Afterimage used an additional 2.383 seconds for scene preparation and CUDA graph capture. Charging setup once per world over one average pass gives 1.56/s for Afterimage and 3.37/s for analytic motion. Loading the model and preparing commands took another 1.125 seconds once, excluded from both rates. Peak PyTorch allocations were 119 MiB with 230 MiB reserved. These figures exclude CUDA runtime and other applications.

## Transfer by world

| World | Goals | Afterimage at 64 | Analytic at 64 |
|---|---:|---:|---:|
| Apartment | 2 | 0 | 0 |
| Area Lights Room | 3 | 3 | 3 |
| Car Showroom | 6 | 5 | 3 |
| Snowfield | 6 | 4 | 4 |
| Terrain | 1 | 0 | 0 |
| Village | 3 | 3 | 0 |
| Virtual City | 2 | 1 | 0 |
| VR Gallery | 6 | 4 | 3 |

Ten goals were solved by both, ten only by Afterimage, three only by analytic motion and six by neither within 64 checks. On the [earlier panel](../afterimage-mesh-response/README.md) the model solved 19/19 at 64. The new panel shows the limits of that result. The two panels have different tasks and difficulty.

## Interpretation and limits

The model has value when only a few plans can be checked. The analytic planner is the better speed default for this task and hardware. A useful next experiment would time a frozen model on smaller candidate sets and compare against analytic motion at equal elapsed time. That experiment would require a separate evaluation panel.

The source list contained 12 scenes. Two required unsupported compression. Ten imported successfully and had geometry hashes distinct from the old panel. Of 40 valid starts, 18 produced certified goals. FPS Map and Underwater produced none. Every scored goal had just **one** winning schedule out of 3,553. A uniform 64-attempt search would therefore average only 0.52 solves over this panel. The zero observed in this single seeded ordering is plausible. Parallel and adaptive physics search remain untested.

The task uses two moving spheres on static triangle meshes, a fixed action menu and the same physics engine for generation and verification. The test supports claims about this delivery task on new geometry. Generalization to other objects, dynamics, arbitrary goals and real-world physics remains open.

The [audit](../../../afterimage_wm/fresh_report.py) matched all 261 live searches to sealed goal certificates and checked ranking digests. The architecture, checkpoint and scoring dependencies passed their before-and-after hash checks. No training, tuning or editor deployment took place.

