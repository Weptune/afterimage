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
