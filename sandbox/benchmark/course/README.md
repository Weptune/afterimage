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

RESULTS

## What this does not show

The films are drawn and the world is a simulation, a cleaner one than a kitchen table: planks do not wobble or bend, and the ball stays in one plane. Whether it works as well with real planks takes a person with a phone. The same
steps apply: film once, ask, write the answer down, move the plank, film again.
