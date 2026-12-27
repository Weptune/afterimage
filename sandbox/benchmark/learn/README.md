# Learning hidden physics from one recording

A room with a ball, three to five things that can move and a wall. Something about it is not as it looks: a wrong weight,
grip or bounce, wind, other gravity, thick air, a push in one place, a magnet, a magnetic thing, a spring, spin, or two of
these. The program sees one throw of two seconds, 30 places a second, each off by about 3 mm. Then it is asked for three
things in that room that nobody has tried, and gets one launch for each.

**Test.** Seeds 9001 to 9060, kept back until the code of commit `74ab4df` was frozen, run once on 26 December 2026
(`node benchmark/learn/run.mjs 9001 60`). Seeds below 200 were used to build it. Every room is in `results.json`.

| | Goals reached with one launch, 51 rooms with something hidden | Where a new throw ends up, median error |
|---|---:|---:|
| Trust how the room looks | 56 of 153 | 1.05 m |
| Correct weight, grip, bounce, rolling and gravity only | 63 | 0.80 m |
| **Learn from the recording** | **90** | **1.2 cm** |
| Learn, and plan for every explanation still open | 94 | |
| Told the truth | 109 | 0 |

- The hidden thing was named exactly in 31 of 38 rooms with one, but in only 3 of 13 rooms with two. In 8 of the 51 rooms it
  made no visible difference to the recording.
- In all 9 rooms with nothing hidden it said that nothing was unusual.
- It took 3 seconds in the middle and 18 at most, on two shared processor cores.

These are simulated rooms, and the program that looks for the reason uses the same physics engine that made them. What
happens with real films is measured in [`benchmark/film`](../film/README.md).
