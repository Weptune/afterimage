import { alternatives, clearPush, planEither, tellingPush } from './learn-plan.js'
import { explain } from './learn.js'
import { compileScenario } from './scenario.js'
import { steadier } from './steady-launch.js'
import { reach } from './film-aim.js'
import { learnFilm } from './video-world.js'

// Worker side of the Learn panel. The page never does this work itself, so it stays smooth.
export async function learnWorker({ op, world, assets, clips, from, ways, goal: text, actor, film, vel, seconds }, post) {
  try {
    if (op === 'steady') return post({ learned: steadier(world, assets, actor, text, vel, { seconds }) })
    if (op === 'aim') return post({ learned: { way: reach(film.v, film.got, film.spot) } })
    if (op === 'film') return post({ learned: learnFilm(film.points, film.fps, film.range, { ...film.options, tell: p => p.part && post({ filmPart: p.part }) }) })
    if (op === 'plan') {
      const { goal } = compileScenario(text, { engine: 'rapier', world, actor })
      return post({ learned: { best: planEither(world, ways, actor, goal, assets, { clip: clips[0] }) } })
    }
    const got = await explain(world, clips, assets, { from, tell: p => post({ learnProgress: p }) })
    const list = got.usual ? got.found.map(f => ({ ...f, main: true })) : alternatives(world, clips, got.found, assets)
    post({ learned: { ...got, ways: list, push: got.unclear ? clearPush(world, clips.at(-1), assets, { where: got.where }) : tellingPush(world, list, clips[0], assets) } })
  } catch (e) { post({ error: e.message || 'Could not work this out.' }) }
}
