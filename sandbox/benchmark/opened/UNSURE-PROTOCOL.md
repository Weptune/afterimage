# Does a guessed weight change the answer?

Written on 26 December 2026, before any run. Stage 1 of the joint plan. No learned model, no training, processor only.

**Question.** When someone opens a model, Afterimage guesses each weight. If the true weight, friction and bounce are different, does the launch it found still work? If not, does some other launch work anyway? What is left is the most that watching a recording could ever add.

## Worlds

The scenes and goals of `run.mjs` (suggested and fixed goals) in seven collections that have all been used before: restaurant, furniture, halloween, dungeon and polygonal-mind 1 to 3. These are development results. The unit of analysis is the scene.

## What is redrawn

A ball that Afterimage adds is known. Everything else in the scene is not. Each condition has 32 test draws with fixed seeds.

| Condition | Redrawn, separately for each thing |
|---|---|
| nudge (control) | weight within 2% |
| weight | guess divided by one of the 16 ratios measured on scanned products with names (`size` in development-kaykit-restaurant.json) |
| friction | 0.55 times a factor from 0.5 to 2, even in the logarithm, at most 1. An assumption |
| bounce | evenly from 0 to 0.5. An assumption |
| all | weight, friction and bounce together |

Shapes, sizes and positions stay as read, which is kind to the app. The densities behind the weight guesses were adjusted after seeing the 16 products, which is also kind.

## Launches compared

Up to 6 launches that pass at 120, 240 and 480 Hz with the guessed values are collected within 128 tries of the usual search.

- **First:** the one the app answers with today.
- **Steady:** the one of the six that passes most often in 16 other draws at 120 Hz. Ties go to the earlier one. No recording is used.
- **Informed:** the draw's true values are known. A draw counts when any of the six holds, or the usual search finds a launch within 128 tries.

A launch works in a draw only if it passes at all three rates.

## Numbers, fixed now

1. Share of launches that work in at least 29 of 32 weight draws. If it is at least 80%, weight is dropped from Stage 3. Goals that only ask for the first touch ("Hit the X", with or without a time limit) are settled before any weight matters, so the rule is applied to the other goals. Both numbers are reported.
2. Steady minus first, all draws. Is a steadier choice worth building?
3. **Informed minus steady, all draws.** This is the most a perfect recording could add for these properties. If the whole 95% interval (bootstrap over scenes) is below 5 points, a recording is not worth it here.
4. The nudge control. Anything lost there is the search picking a knife-edge launch, not a wrong weight.
