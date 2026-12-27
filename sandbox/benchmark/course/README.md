# A ball that falls from plank to plank

One film of a ball on a few planks and a table. Afterimage learns from it where the planks lie, how the ball bounces off each and how they hold it back. Then it is asked
two things that the film does not show: what happens if the ball is let go somewhere else, and what happens if **one of the planks is somewhere else**.

- **Courses** (`setup.py`). One to three planks of 18 to 42 cm above a table or floor, 5 to 20 degrees steep, in a zigzag or one after the other. Balls of 1.6 to 4.5 cm, solid or hollow. How well the ball
  bounces (15 to 70% of its speed), how much each surface holds it back and how well it grips differ from plank to plank. The world is [MuJoCo](https://mujoco.org), which shares no code with Afterimage.
- **Films** (`film.py`). A camera a degree or two askew, grain, blur from movement, 60 or 120 pictures a second, H.264, in half of them a finger that lets go. Four seconds at most.
- **What Afterimage gets.** The film, the width of the ball, whether it is solid or hollow, and that the film is not slowed down. The ball it finds by itself. Planks that the ball never touched it cannot know about, so each of those is clicked once, about 3 pixels off, and so is the table if the ball left the picture before it got there. Results
  are given with and without these clicks. For a moved plank it is told how far the ends moved, as somebody would who drags it.
- **What is asked** (`questions` in `film.py`). Four other places on the first plank (35, 50, 65 and 80% of the way up). Three times one plank is moved by up to 5 cm each way and turned by up to 6 degrees.
- **What is counted** (`score.mjs`). How far the ball is off on average as long as it is in the picture, whether it stays within 3 cm all the way, and whether it stays within 3 cm for as long as Afterimage had said it was sure (meant to be about
  nine of ten). A film without an answer counts as wrong. For comparison: how far off the prediction is that takes no notice of the move.

```
python3 benchmark/course/film.py 0 40 films
node benchmark/course/score.mjs films
```

Needs Python with `mujoco`, `numpy` and `opencv-python`, and ffmpeg. Seeds below 1000 were used to build this.

## The test

Written on 26 December 2026 before the run: seeds 2001 to 2060, never used before, run once with the code frozen. Everything is counted, also films that could not be read. Nothing is changed afterwards.

**52 of the 60 films were read.** In five the program said that it could not explain the path, in three it did not recognise a course. These eight count as wrong below.

| | asked | off on average along the way, median | within 3 cm all the way |
|---|---|---|---|
| Let go somewhere else | 240 | 0.4 cm | 139 (58%) |
| The same without any clicks | 240 | 0.4 cm | 137 (57%) |
| **One plank moved** | 180 | **0.4 cm** | 103 (57%) |
| The same, if the move is ignored | 180 | 4.7 cm | |

The ball goes about 90 cm in the picture. The answers are either very good or, once a knock went differently, wrong from there on: a quarter of the moved planks is off by more than 2.8 cm on average, and a quarter of the new starts by more than 5.2 cm.
In 113 of the answered cases the move made a real difference (more than 3 cm). There Afterimage was off by 0.35 cm in the median, and ignoring the move by 6.8 cm.

**It knows when to stop trusting itself.** The prediction stayed within 3 cm for as long as Afterimage had said it was sure in 328 of 364 answers (90%, meant to be about 90%). When it was sure to the very end, it was right in 204 of 220. It was sure for 78% of the time that the ball was in the picture.

On the 80 practice courses it had been much the same: 58% and 65%. The usual reason for a miss there: the ball lands on something that it never touched in the film, and nobody can know how it bounces off that.

## The second test, with the drawing put right

Written on 26 December 2026 before the run. The films of the first test had a mistake: the underside of planks above the camera was drawn at the height of their top. That is put right in `film.py`, and since then the program finds the ends of
planks, and the planks that are clicked, by their colour. So: seeds 2101 to 2160, never used before, run once with the code of commit `1fac6e2`. The same counting as above, films that cannot be read count as wrong, and nothing is changed afterwards.
It is a test of the new code on new films. A difference to the first test can come from the code, the drawing or the other films.

**55 of the 60 films were read.** The five others count as wrong.

| | asked | off on average along the way, median | within 3 cm all the way |
|---|---|---|---|
| Let go somewhere else | 240 | 0.4 cm | 143 (60%) |
| The same without any clicks | 240 | 0.6 cm | 129 (54%) |
| **One plank moved** | 180 | **0.3 cm** | 117 (65%) |
| The same, if the move is ignored | 180 | 4.3 cm | |

The prediction stayed within 3 cm for as long as Afterimage had said it was sure in 341 of 385 answers (89%): 157 of 165 for moved planks, but only 184 of 220 (84%) for new starts, where it is too sure of itself. When it was sure to the very end, it was right in 194 of 209.

## From the hand

Afterwards, eight of the practice films were made worse on purpose: the camera wanders by up to 20 of 1280 pixels and turns a little, and 3% of the pictures are missing, as in films from many phones. Before this was dealt with none of them could be used.
Now seven of eight are read, and moved planks are off by 0.4 cm in the median, as with a camera that stands still. This is on practice films, not on kept back ones.

## What this does not show

The films are drawn and the world is a simulation, a cleaner one than a kitchen table: planks do not wobble or bend, and the ball stays in one plane. Whether it works as well with real planks takes a person with a phone. The same
steps apply: film once, ask, write the answer down, move the plank, film again.
