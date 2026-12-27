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
  the other way round: off by 1.4 cm at the end of a 35 cm path (8 pairs). Without the change it is off by 13 cm. This was
  too kind: see below.
- Another film of the same can: off by 1.3 cm at the end of 35 cm (4 pairs).
- It told the full can (0.10, 0.06), the orange (1.00) and the empty can (2.14, 1.96) apart in all five films. 1 is solid,
  a tube is 2, and a drink that does not turn with its can is near 0.
- Width of the balls, only from how they fall: 21.9 cm for 22, 7.9 cm for 8 and 16.3 cm for 14. The middle one comes out
  too wide in every film.

**What did not work.** Thrown balls are lost in six of eighteen films and followed badly in most others. For one smooth flight or fall, a plain curve predicts the rest as well as this does. The
difference is with bounces, and with questions about a change, which a curve cannot answer. A camera that moves, films from
above, and several moving things are not supported.

# After the test

Three things were mended afterwards:

- A test on drawn paths showed that the simulation holds a ball on the floor for one step before it lets go. That made the
  floor about 1.5 cm too low. The first fall was also often left out.
- Thrown balls were lost because they are fast: 15 to 60 pixels from one picture to the next, in films of 12 to 45 pictures
  with some pictures missing. The program now also looks for a chain of patches that could be one throw, and works out from
  the even sideways steps which pictures are missing.
- A film from a hand is now held still before anything is followed.

It also refuses a path whose parts do not fall equally hard, instead of answering with nonsense. `results-later.json` holds
the same 61 films with that version. **It is not a second test**, because these films had been seen by then.

| Median error | Films | Error on the unseen half | Before learning | Curve |
|---|---:|---:|---:|---:|
| Dropped balls that bounce | 19 of 20 | 8.2 cm (8%) | 22.3 cm | 61.7 cm |
| Bounced ball, one flight | 9 of 9 | 1.5 cm (4%) | 3.8 cm | 1.4 cm |
| Falling ball | 9 of 9 | 1.1 cm (3%) | 1.1 cm | 1.2 cm |
| Rolling cans and orange | 5 of 5 | 0.6 cm (2%) | 2.9 cm | 0.9 cm |
| Thrown ball | 12 of 18 | 1.9 cm (3%) | 1.9 cm | 1.2 cm |

The dropped balls look worse than in the test because more of each film is used now, so more bounces have to be predicted.
**What if it were the other can, asked properly.** In the test, the angle of the ramp was read from the whole path of the
can that had to be predicted, which gives part of the answer away. Now the ramp comes from the film that was learned from,
and the new film gives only its first 10 pictures. **Replaced: see *Three measurements done again* below.** Off by 2.0 cm at the end of 46 cm (8 pairs of the test films), and by
16 cm without the change. On the development films it is 1.7 cm of 51 cm, and 14 cm without (18 pairs). **Use these numbers,
not the 1.4 cm of the test.**

Three of the five thrown balls that are still refused are seen in fewer than eight pictures.

**A shaking hand.** Six of the development films were shaken by computer: up to 12 pixels, half a degree and one percent of
size. The place of the thing then differs from the film that was not shaken by 0.3 to 0.8 pixels in the middle. Films really
taken by hand have not been tested.

## Strings, springs and things that run into each other

Written before the test films were followed or scored. `more.mjs` does it.

**Films.** Morpheus (MIT): a ball on a rod, a weight on a spring, and two steel balls that meet on a ruler. IRIS (CC BY-NC
4.0): one ball on a string let go at 20, 45 and 90 degrees, and two balls side by side on strings, one or both let go.
Not used: the double pendulum and the skittles, which this cannot do yet.

**Development.** IRIS takes 01 to 03. Morpheus rod below 6, spring 0 to 2, big hits small 0 and 1, equal 0, small hits big 0 and
1. **Test:** IRIS takes 04 to 06 (04 and 05 for the single string, which are 700 MB each), and all other Morpheus takes.

**Clicks.** Two things have to be pointed at. In the IRIS films a script does it by colour, in one picture around the middle in
which the two are apart. In the Morpheus films the first picture is used. Nothing else is given by hand. The program is
told that the IRIS films run at normal speed, and for Morpheus how wide the thing is (rough) and, except for the rod, that the
film is slowed down 8 times (a guess: nobody wrote it down, and it only changes the units).

**What is measured.** (1) The second half from the first half: mean distance in millimetres, against the same world before
anything was learned and, for one thing that goes back and forth, against doing the last swing again. (2) The length of the
strings, which the makers of IRIS give as 50 cm. (3) How the two weights compare. (4) What was learned from one film, carried
to another in which something else was done with the same things. From that film only the beginning is used.

### Result

48 films, run once on 26 December 2026 with the code of commit `5d0f1e7`. Every film is in `more.json`. One film of the 48
got its clicks by hand, and one from an earlier picture, because the script found no picture in which the two balls were apart.

| Second half from the first | Films | Median error | Worst film | Path still to come | Before learning | Last swing again |
|---|---:|---:|---:|---:|---:|---:|
| One ball on a string | 6 of 6 | 9.3 mm | 33 mm | 6.2 m | 16 mm | 105 mm |
| A ball on a rod | 9 of 13 | 2.4 mm | 25 mm | 87 cm | 7.8 mm | 56 mm |
| A weight on a spring | 4 of 4 | 2.0 mm | 2.4 mm | 40 cm | 2.2 mm | 2.7 mm |
| Two on strings, one let go | 9 of 9 | 7.9 mm | 16 mm | 60 cm | 22 mm | |
| Two on strings, both let go | 9 of 9 | 8.4 mm | 19 mm | 28 cm | 32 mm | |
| Two steel balls on a ruler | 7 of 7 | 4.5 mm | 8.0 mm | 9 cm | 31 mm | |

“Before learning” already knows the arc and the period, which are read off the picture. For one thing on a spring that is
nearly everything, so learning adds little there: it was better in 2 of 4 films.

- **Length of the strings**, only from how they swing: median 52.3 cm for one ball (51.8 to 53.5), 48.1 and 47.5 cm for two
  (47.8 to 49.5, and 44.0 to 50.0). The makers give 50 cm and do not say to which point of the ball.
- **Weights.** The two hanging balls come out between 0.91 and 1.03 times as heavy as each other. They look the same, but nobody
  wrote down what they weigh. The large steel ball comes out 3.6 to 4.8 times as heavy as the small one. From their width in the
  picture one would expect about 3.5 to 4.
- **Carried to another film**, using only its beginning:

| Learned from | Asked | Pairs | Median error | Path | Equal weights, perfect bounce |
|---|---|---:|---:|---:|---:|
| One ball let go | Both let go | 81 | 24 mm | 1.7 m | 82 mm |
| Both let go | One let go | 81 | 31 mm | 2.0 m | 42 mm |
| Large hits small | Small hits large | 6 | 30 mm | 24 cm | 266 mm |
| Small hits large | Large hits small | 6 | 16 mm | 21 cm | 61 mm |
| Let go from 45° | From 20° and 90° | 8 | 83 mm | 7.3 m | |

The second row is no real gain: the plain guess was better in 46 of the 81 pairs.

**What did not work.** In four films of the ball on a rod it was lost when it passed in front of dark equipment, and the program
then followed a piece of empty wall. All four were turned down as something it does not recognise.

**Checked separately.** The table was counted again from `more.json` in another language, with the same result. With an even number of films
it shows the upper of the two middle ones; the usual median is 8.4 mm for one ball on a string and 1.4 mm for the spring.

`check.py` uses none of this code. It fits the textbook equation of a pendulum, with two kinds of drag, to the first half of the same 15
films with one ball and predicts the second half. Its median error is 4.7% of the length on a string and 2.8% on a rod. The learner's is 1.6% and
1.1%, and it is closer in all 15. The check assumes that the picture is not squeezed and was not tuned further, so it shows that these errors are
real and small, not that no better pendulum program exists.

### After the test

The tracker now notices when it no longer sees a thing, stops, and looks for it again. The same 48 films were then followed and
learned from again (`more-later.json`). These films had been seen by then, so this shows that the fix works and that nothing else
got worse. It is not a second test.

47 of 48 films are read instead of 44. For the ball on a rod it is 12 of 13 instead of 9, off by 4.6 mm over 90 cm; the added films are the harder ones.
The other medians moved by less than 2 mm: 9.7 mm (one ball), 2.4 mm (spring), 9.5 and 8.1 mm (two balls on strings) and 4.0 mm (steel balls).
Going from both let go to one let go is still no real gain.

### The question the other way round

`aim.mjs` learns from one film of two steel balls and asks how fast the first ball has to be so that the second gets to where it
really was at the end of another film. From that film come only where the balls lie at first and that last place and time. The
answer is compared with how fast the first ball really was. Nothing was adjusted to these films after the first run, but some of
them had been used to build the learner, so this is not a clean test.

**Replaced: see *Three measurements done again* below.** 38 pairs of films: off by 10% (median, worst 32%). Without learning, with weights from the sizes, no rolling drag and a usual
bounce, off by 42%. Closer after learning in 37 of 38.

## Two arms joined end to end

Written before the third film was tried. Morpheus has three films of a real double pendulum, let go in different ways. Only the
last arm is followed, from one click on it. Where the hidden joints are, how long and heavy the arms are and what rubs all comes from
how that arm moves. The program is told that the film plays 4 times slower than life and nothing else.

Films 0 and 1 were used to build this. Film 2 is the test. It was not looked at, apart from its first picture for the click and a
count of the pictures in which a first colour filter found the arm. The same code runs once on film 2, and once for each pair with it.

- Learn from the first half and predict the second. How long does the prediction stay within a quarter of the arms' reach?
  Before it sees the second half, it also says how long it expects that to be.
- The same without learning: two even bars as large as in the picture, with nothing that rubs, and the start that fits best.
- Learn from one film. Then, from the first 15% of another one, predict the rest of it.

### Result

| Film | Second half | Prediction stays right for | It had expected | Without learning |
|---|---:|---:|---:|---:|
| 0 (used to build it) | 2.2 s | 1.7 s | 1.9 s | 0.1 s |
| 1 (used to build it) | 2.1 s | 1.8 s | 1.7 s | 0.1 s |
| **2 (test)** | 2.1 s | **1.5 s** | 1.9 s | 0.0 s |

Seconds are real ones; in the films they last four times as long. Off by 4.8 cm on average over the whole second half of film 2, for
arms that reach 33 cm. On the test film it was too sure of itself by 0.4 s.

From one film to another, after about 0.6 s of the new one: right for 1.5 s in both pairs that ask about film 2 (expected 1.6 and 1.4),
for 1.4 and 1.2 s in the two that learned from film 2 (expected 1.6 and 1.2), and for 1.5 and 3.2 s between films 0 and 1.

The hidden first arm comes out 18.6, 18.9 and 18.6 cm long, and the last one 14.6, 14.8 and 14.6 cm. The makers do not give the lengths, and
these follow from the slow motion of 4 times, so only their agreement counts.

This is one test film of one machine. No prediction of such arms can
last: by the learned numbers, a very small difference in how they are let go is 3 to 340 times as large three seconds later.

## The strict test: the film really ends in the middle

Written on 26 December 2026 before the run. A review by another program (Codex) found that everything above has a leak. The program did
learn from the first half only, but what it learned from had been prepared with the whole film: the tracker had seen all of it, and so had the steps that
judge how large the thing is, what kind of motion it is, which pictures are missing and where the usable part ends. So the numbers above do not
show what the program knows after half a film. They are kept as they were, and this test replaces them.

`blind.mjs` cuts each film off at the picture given in `cuts.json` before anything looks at it. The video is not even decoded further. The
tracker, the empty scene, the kind of motion, the scale, the clock, the fit and the expected errors come from that first part alone. What is given from
outside is written down beforehand: where the first part ends, a click on the thing in a picture of the first part, how wide it is or how much the film is
slowed down, and where it is (in the air, on a string and so on). The prediction is made in pixels for each later picture and a fingerprint of it is stored. Only then are the tracks of
the whole film opened, to score it. Pictures in which the thing is not seen are counted.

The films are the same as before, so this is a corrected measurement and not a test on new films. The tracker was changed after the leak was found, using only the films
that were for development from the start. Groups: *development* and *kept back*, as above. Nothing is changed after the run.

Compared with: the same world before learning, a parabola through the first part (things in the air or on a slope), and the last swing over and over (one thing on a string or spring).

### Result (26 December 2026, code `95cf100`, one run)

| What the film shows | Films | No prediction | Went ahead (cm) | Off (cm) | Within a tenth of the way | Before learning (cm) | Simple rule (cm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A ball or an apple falls or bounces, kept back | 38 | 0 | 44.8 | 4.4 | 28 of 38 | 9.3 | 12.7 |
| A thrown ball, kept back | 18 | 9 | 48.1 | 17.4 | 0 of 18 | 19.2 | 32.5 |
| A can or an orange rolls down a slope, kept back | 5 | 0 | 36.6 | 0.7 | 5 of 5 | 6.8 | 1.2 |
| One thing swings on a string, kept back | 19 | 4 | 86.4 | 1.2 | 13 of 19 | 2.1 | 5.2 |
| Two things on strings that hit each other, kept back | 18 | 5 | 54.2 | 1.1 | 11 of 18 | 3.1 | – |
| A block on a spring, kept back | 4 | 0 | 39.4 | 0.3 | 4 of 4 | 0.3 | 0.3 |
| Two steel balls hit each other, kept back | 7 | 0 | 9.7 | 0.6 | 4 of 7 | 4.3 | – |
| A ball or an apple falls or bounces, development | 16 | 0 | 84.1 | 5.8 | 14 of 16 | 8.9 | 25.4 |
| A thrown ball, development | 3 | 0 | 67.9 | 4.0 | 3 of 3 | 3.9 | 5.4 |
| A can or an orange rolls down a slope, development | 9 | 0 | 34.1 | 0.9 | 9 of 9 | 3.0 | 1.3 |
| One thing swings on a string, development | 14 | 3 | 427.0 | 1.3 | 11 of 14 | 2.7 | 8.1 |
| Two things on strings that hit each other, development | 18 | 5 | 59.1 | 1.2 | 9 of 18 | 6.7 | – |
| A block on a spring, development | 3 | 0 | 30.3 | 0.2 | 3 of 3 | 0.2 | 0.3 |
| Two steel balls hit each other, development | 5 | 0 | 9.3 | 0.3 | 4 of 5 | 2.0 | – |
| Two arms joined end to end, development | 3 | 0 | 316.5 | 4.8 | 3 of 3 | – | – |

Kept back: 109 films, 18 without a prediction, 65 off by less than a tenth of the way. Better than before learning in 70 of 91, better than the rule in 56 of 69. Off by more than half of the way: Falling_ball_mid_05, Two_Moving_Pendulums_pendulum_45_06, Two_Moving_Pendulums_pendulum_90_06, projectile-16, projectile-17, projectile-9.

Development: 71 films, 8 without a prediction, 56 off by less than a tenth of the way. Better than before learning in 50 of 60, better than the rule in 36 of 42. Off by more than half of the way: Two_Moving_Pendulums_pendulum_20_03, Two_Moving_Pendulums_pendulum_45_02, Two_Moving_Pendulums_pendulum_90_01.

Off is the mean distance between the predicted and the seen place over the rest of the film, and the table gives the middle film of each group. Every film is in
[blind.json](blind.json).

What this shows. For things that roll, swing, spring or fall, half a film is mostly enough to say what comes next to within a few percent of the way. A thrown ball is not one of them:
half of a throw is only a few pictures, nine of the 18 films kept back have fewer than the eight that are needed, and no prediction is within a tenth of the way.
Two films on strings (`90_01`, `90_06`) and one single string (`Pendulum_90_05`) are badly wrong because the thing was not followed: the learned string is then up to 54 m long, and
the program did not notice. In eight films on strings, everything still hangs or is held when the first part ends, so there is nothing to learn from. They count as no prediction.
On a spring, learning adds nothing: the world with the usual numbers is as good. For a full can, an empty can and an orange, a parabola is nearly as good.

## Three measurements done again

The same review (26 December 2026) asked for independent truth and equal conditions in three places. All films here had been seen before, so these are corrected
measurements and not new tests.

**What if the full can were empty** (`cans.mjs`, `cans.json`). Everything about the ramp, the scale and the can comes from one film. From the other film the program gets
exactly ten pictures, really cut off there, and the clock is the camera's. 50 pairs with the other can: off by 3.3 cm (median, worst 9.3) at the end of a path of
47.8 cm. Without the change it is off by 13.8 cm, and the change brings it closer in 50 of 50. For scale, 40 pairs with the same can: 2.5 cm.

**How fast must the first ball be** (`aim.mjs`, `aim.json`). The answer is now compared with a speed measured in the picture without any model: a line or a parabola through the
places of the first ball before it touches the second. 38 pairs made of 12 films: off by 11% (median, worst 56%), without learning 44%, closer in 37 of 38. Counting each film
once it is 11% as well. Two equal balls are the weakest, with 28%.

**Two arms joined end to end**, from the strict test. The program is told that the film plays four times slower than life. The reach of both arms is 34 cm.

| Film | Still to come | Stays within 5% of the reach | Within 10% | Within 25% | It had expected 25% for | Pictures where the arm was not found |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 2.21 s | 0.10 s | 0.13 s | 1.68 s | 1.84 s | 84 of 181 |
| 1 | 2.05 s | 1.13 s | 1.33 s | 1.76 s | 1.78 s | 40 of 206 |
| 2 | 2.10 s | 0.17 s | 1.02 s | 1.48 s | 2.03 s | 72 of 180 |

An error counts from the first picture in which it is too large. In the pictures where the arm was not found nobody can say how large the error was. The last column of times is a little too hopeful in all three.
If fewer than five of the fits explain the first half, the program gives no time at all.
