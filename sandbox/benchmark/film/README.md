# Learning from real films

Written before the held-out films were looked at (26 December 2026).

**Films.** Morpheus real-world videos (MIT licence, `physics-from-video/morpheus-real-world` on Hugging Face): thrown and
bounced balls, falling balls, and a full can, an empty can and an orange rolling down a ramp. IRIS (CC BY-NC 4.0,
`rasulkhanbayov/IRIS`): three balls of measured size dropped from one metre in front of a wall. The films are not in this
repository.

**Development and test.** Takes numbered 0 to 2 of Morpheus and 01 to 03 of IRIS were used to build this. All other takes
of these groups are the test. They were not looked at before the code was frozen, and nothing is changed afterwards. IRIS
films taken from above and its sliding cones are left out: the first are not side views, and the measured ramp angles do
not agree with the pictures.

**What the program is told.** Kind of thing (ball or can). For things in the air: that Morpheus uses a 4 cm ball and an
unknown slow motion, and that IRIS is not slowed down; never the size of an IRIS ball. For the ramp: a can is 6.6 cm
wide, the orange is taken as 7 cm, and slow motion is 8 times (240 pictures a second shown at 30). Nobody marks, trims or
clicks anything.

**Questions.**
1. Learn from the first half of a film and predict the second half. Error: mean distance between the predicted and the seen
   middle of the thing, in cm and as a share of the path still to come. Compared with the same world before learning, and
   with a parabola through the first half.
2. How wide is each IRIS ball, judged only by how it falls? Truth: 22, 14 and 8 cm.
3. Does it tell the full can, the empty can and the orange apart by how they roll? Learned from the whole film.
4. Learn from one film of a can, then predict other films of the same can, given their first 10 pictures.
5. **What if it were the other can?** Learn from a film of the full can, change only what is inside it to “hollow”, and
   compare with the films of the real empty can. And the other way round, with “full of liquid”.

Films the tracker cannot follow are counted, not dropped.

# Result of the test

61 films, run once on 26 December 2026 with the code of commit `2c0d923`. Every film is in `results.json`.

| Median error | Films | Error on the unseen half | Same world before learning | Curve through the first half |
|---|---:|---:|---:|---:|
| Dropped balls that bounce, IRIS | 19 of 20 | 5.6 cm | 13.6 cm | 48.4 cm |
| Bounced ball, one flight | 9 of 9 | 1.7 cm | 3.6 cm | 1.5 cm |
| Falling ball | 9 of 9 | 0.8 cm | 0.8 cm | 0.7 cm |
| Rolling cans and orange | 5 of 5 | 0.4 cm | 2.4 cm | 0.7 cm |
| Thrown ball | 12 of 18 | 9.7 cm | 10.3 cm | 17.0 cm |

- **What if it were the other can?** Learned from the full can, changed to hollow, compared with the real empty can, and
  the other way round: off by 1.4 cm at the end of a 35 cm path (8 pairs). Without the change it is off by 13 cm.
- Another film of the same can: off by 1.3 cm at the end of 35 cm (4 pairs).
- It told the full can (0.10, 0.06), the orange (1.00) and the empty can (2.14, 1.96) apart in all five films. 1 is solid,
  a tube is 2, and a drink that does not turn with its can is near 0.
- Width of the balls, only from how they fall: 21.9 cm for 22, 7.9 cm for 8 and 16.3 cm for 14. The middle one comes out
  too wide in every film.

**What does not work.** Thrown balls: a small dark ball in front of dark equipment is lost in six of eighteen films and
followed badly in most others. For one smooth flight or fall, a plain curve predicts the rest as well as this does. The
difference is with bounces, and with questions about a change, which a curve cannot answer. A camera that moves, films from
above, and several moving things are not supported.

# After the test

A test on drawn paths then showed two mistakes that the real films had hidden: the simulation holds a ball on the floor for
one step before it lets go, which made the floor about 1.5 cm too low, and the first fall was often left out. Both are
mended, and the program now refuses a path whose parts do not fall equally hard instead of answering with nonsense.
`results-later.json` holds the same 61 films with that version. **It is not a second test**, because those films had been
seen by then.

| Median error | Films | Error on the unseen half | Path still to come |
|---|---:|---:|---:|
| Dropped balls that bounce | 19 of 20 | 8.6 cm (9%) | 97 cm |
| Bounced ball, one flight | 8 of 9 | 1.6 cm (4%) | 39 cm |
| Falling ball | 9 of 9 | 0.8 cm (2%) | 33 cm |
| Rolling cans and orange | 5 of 5 | 0.4 cm (2%) | 24 cm |
| Thrown ball | 10 of 18 | 9.2 cm (37%) | 26 cm |

The dropped balls look worse than in the test (8.6 against 5.6 cm) because more of each film is now used, so more bounces
have to be predicted. For one of the two full cans the first number is now 0.49 instead of 0.10. The question about the
other can has the same answer: off by 1.4 cm at the end of 35 cm.
