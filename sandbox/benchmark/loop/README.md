# The whole loop: film it, ask, do it, check

Everything else here predicts films that already exist. This one is about being told what to do. A ball is let go on a ramp and filmed. A spot is marked, on the
table or on the floor beyond its edge. Afterimage says where on the ramp to let the ball go. Someone does that, films it, and the second film says who was right.

## On made-up desks

`loop.py` plays the person and the world, `loop.mjs` is Afterimage. The world is [MuJoCo](https://mujoco.org), which shares no code with Afterimage. Afterimage gets two
films, the size of the ball and the spot that was clicked, and nothing else.

- **Desks** (`setup.py`). Straight ramps, bent ones and ramps of two pieces, 12 to 50 cm long. Balls of 1.6 to 7 cm, solid or hollow. Tables that hold the ball back with 2 to 13% of its
  weight and are up to a few tenths of a degree out of level. For the cup, a table that ends 8 to 30 cm after the ramp and a fall of 35 to 80 cm.
- **Films** (`film.py`). A camera with perspective, a few degrees off, a lens that bends lines a little, grain, blur from movement, 30, 60 or 120 pictures a second, H.264. In half of the films a
  finger holds the ball first and covers part of it. For the second film the phone has been put back a few millimetres and a fraction of a degree away.
- **People.** The first time the ball is let go from the top 15% of the ramp. The spot is one that this ramp can reach. The click is a pixel or so off, and nobody lets go exactly on the mark: 1.5 mm off on average (standard deviation).
- **Compared with** what someone with a tape measure and the same tracked film would do, with the same slip of the hand. *Length*: twice as far up the ramp, twice as far out. *Height*: twice as high, twice as far out; for the cup, four times as high.
  *Book*, for the cup: all of the height becomes the speed of a solid ball.

```
python3 benchmark/loop/loop.py 0 40 out.json        # stop at a spot on the table
python3 benchmark/loop/loop.py 0 40 out.json cup    # fall into a cup
```

Needs Python with `mujoco`, `numpy` and `opencv-python`, and ffmpeg. Seeds below 1000 were used to build this.

### The test

Written on 26 December 2026 before the run: seeds 2001 to 2050, never used before, once for each of the two tasks, with the code frozen. Counted: every desk, also those where Afterimage gives no answer. Looked at: how far the
ball ends from the spot, how often that is within what Afterimage had said beforehand (meant to be about nine of ten), the same for the rules, and whether the second film is judged as it really was. Nothing is changed afterwards.

RESULTS

## On a real desk

No number above comes from a real ball. That takes a person, and this is how to do it so that the result counts.

1. Build a ramp that does not move: tape it down. Put the phone on something solid, to the side, level with the table. Lock focus and exposure if it can.
2. Film the ball once from near the top of the ramp until it has stopped or is on the floor. Open the film, choose **Learn from this**.
3. Choose the spots before anything else, for example by rolling a die: ten places, 5 cm apart. Write them down.
4. For each spot: click it, **Keep this prediction**, mark the place on the ramp with a pencil, let the ball go **once**, and film that. No practice throws, and no second try if it goes wrong.
5. Open each kept prediction, then its film. Write down all ten results, the bad ones too.
6. To compare: do the same ten spots by eye, or with the rule "twice as far up, twice as far out", in mixed order.

What would count as a success, decided beforehand: at least 8 of 10 within the distance that Afterimage gave, and a smaller middle error than the rule.
