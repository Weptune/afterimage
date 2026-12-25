# Opening other people's models: what was measured

25 December 2026, two CPU cores, no GPU. The runner is [`run.mjs`](run.mjs), the models are listed in [`fetch.md`](fetch.md) and every row is in the JSON files beside this page.

## The run that counts

Version `600a426`. 575 models by one artist studio (Polygonal Mind, ten of its projects). The code was frozen before they were first opened, and they were run once. Other projects by the same studio had been used before, so the style was not entirely new.

| Question | Result |
|---|---|
| Are things separated correctly when the scene is one unnamed mesh? | 31 of 35 things |
| Do the goals the app suggests have an answer? | 17 of 17 |
| Do goals from fixed templates have an answer? | 30 of 45 |
| Shared volume of the collision shape and the model, median of 413 models | 80%, against 56% for one convex hull |
| The same for 228 models with much empty space | 62%, against 25% |
| Time to open a scene, median and worst | 0.3 s and 0.5 s |
| Time to a confirmed answer, median | 0.3 s |

An answer counts when the same launch works at 120, 240 and 480 steps per second, within 128 tries. "Shared volume" is the overlap of the two shapes divided by everything either one covers.

162 models had no clear inside, such as leaves and open sheets, and were left out of the shape score.

## What the numbers do not say

- **The scenes are not found scenes.** A seeded rule stands up to five props on a table or bench. The models are other people's and the layouts are ours, except three published GRASPA layouts in the development set. Whole rooms made by others were opened by hand and are not scored here.
- **The fixed templates include impossible goals**, such as stopping a ball on top of a candle. Nobody has worked out which ones are possible, so 45 is not the right denominator for the search.
- **The suggested goals are chosen by the app**, which prefers easy ones.
- **Rapier is the judge.** An answer that holds in Rapier may not hold in a real room. Weight, friction and bounce are guesses.
- **Collision shapes are still rough for thin and hollow models**: 62% shared volume is far from the real shape.
- **Sizes and weights were only checked on 16 scanned products** (the YCB set), and densities were adjusted after seeing them. With names, the size was within 1.5 times for 16 of 16 in metres, 9 in centimetres, 11 in millimetres and 11 in inches. Without names: 16, 4, 7 and 9. Weight was within 2 times for 10 of 16 with names and 7 of 16 without, and within 5 times for 14 of 16 either way. Give one real size when it matters.

## How it got here

Each collection was run once before anything was changed because of it. After that it counted as development data. The two columns are therefore different versions of the code. The "now" columns come after the chess set below.

| Collection | First run: separated | now | First run: suggested | now | First run: fixed | now | First run: shape | now |
|---|---|---|---|---|---|---|---|---|
| Restaurant, YCB and GRASPA | development from the start | 62/66 | | 28/28 | | 44/66 | | 92% |
| Furniture | 17/37 | 34/37 | 20/20 | 20/20 | 24/48 | 29/48 | 87% | 94% |
| Halloween | 39/47 | 44/47 | 18/18 | 18/18 | 21/48 | 29/48 | 77% | 82% |
| Dungeon | 40/49 | 42/49 | 16/17 | 16/17 | 21/45 | 26/45 | 82% | 86% |
| Space base (shapes only) | | | | | | | 93% | 94% |
| Polygonal Mind, 3 projects | 28/34 | 29/34 | 16/18 | 16/18 | 22/36 | 25/36 | 73% | 78% |
| Polygonal Mind, 5 more | 28/29 | 28/29 | 14/14 | 14/14 | 18/33 | 31/33 | 83% | 83% |
| **Polygonal Mind, last 10** | **31/35** | 31/35 | **17/17** | 17/17 | **30/45** | 30/45 | **80%** | 80% |

What the first runs led to:

- **Furniture:** table legs, end panels, trestles and lampshades now join the thing they belong to. A burger on a bun, or books on a shelf, are still taken apart, which may be what you want.
- **Polygonal Mind, first set:** fences and furniture are modelled as separate planks. Those planks are now used as collision pieces, which is closer than cutting the whole thing.
- **Polygonal Mind, second set:** "within 15 cm of the bench" was measured between centers, so a long bench was out of reach. It is now measured from surface to surface. Balls rolled for half a minute without slowing, so nothing could "stop on the table". They now slow down.

- **A chess set** ([ABeautifulGame](https://github.com/KhronosGroup/glTF-Sample-Assets), by Moeen and Mujtaba Sayed), opened by hand after the last run: only 10 of its 33 things could move, because most pieces slowly tipped over by themselves. The physics engine handles two small loose shapes badly, and the pieces were modelled 1 to 3 mm inside the board. Pieces that are nearly boxes or cylinders now become exactly that, the rest get a thin rounded skin, and things that are slightly sunk are lifted first. All 33 now stand and can move. The collections above barely show this problem: of props with a level surface under them, 83 of 94 stood before and after.

Every "now" column and the last row use the surface-to-surface meaning of "within". It is easier to meet for large things, so part of the rise in fixed goals comes from fixing the question and not from a better search.

## Run it

```sh
node benchmark/opened/run.mjs DATA --collection polygonal-mind-3
node benchmark/opened/run.mjs DATA stand --collection polygonal-mind-3 --scale 0.1
```

It takes about ten minutes for the largest collection. A new collection only counts as unseen the first time.
