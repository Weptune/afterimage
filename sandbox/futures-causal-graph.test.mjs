// Pillar 3 Unit & Integration Tests: Multi-Body Causal Event Graph & Counterfactual Necessity Attribution.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { emptySystems } from './src/systems.js'
import { buildPrompt } from './src/world-prompt.js'
import { extractMultiBodyCausalGraph, attributeCausalNecessity } from './src/futures-causal-graph.js'

await initPhysics()

console.log('1. Testing multi-body domino relay chain (Ball -> Domino 1 -> Domino 2 -> Target + Spectator Crate)...')
const dominoWorld = {
  name: 'Domino-Chain',
  gravity: 9.81,
  floor: true,
  systems: emptySystems(),
  items: [
    { id: 'ball', name: 'Ball', kind: 'Box', pos: [0, 0.25, 0], size: [0.45, 0.45, 0.45], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#ff5a15', dynamic: true, mass: 1.4, friction: 0.28, bounce: 0.1, drag: 0.05 },
    { id: 'dom1', name: 'Domino 1', kind: 'Box', pos: [1.2, 0.55, 0], size: [0.2, 1.1, 0.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#4c7be0', dynamic: true, mass: 0.8, friction: 0.4, bounce: 0.2, drag: 0.02 },
    { id: 'dom2', name: 'Domino 2', kind: 'Box', pos: [2.05, 0.55, 0], size: [0.2, 1.1, 0.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#2b9cd8', dynamic: true, mass: 0.8, friction: 0.4, bounce: 0.2, drag: 0.02 },
    { id: 'target', name: 'Target Pin', kind: 'Box', pos: [2.8, 0.55, 0], size: [0.25, 1.1, 0.6], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#18a979', dynamic: true, mass: 0.6, friction: 0.4, bounce: 0.2, drag: 0.02 },
    { id: 'spec', name: 'Spectator Crate', kind: 'Box', pos: [2.0, 0.4, 3.2], size: [0.8, 0.8, 0.8], rot: [0,0,0], vel: [0,0,0], spin: [0,0,0], color: '#999999', dynamic: true, mass: 1.0, friction: 0.5, bounce: 0.2, drag: 0.02 },
  ],
}
const dominoGoal = 'Knock over Target Pin'
const seq = [{ type: 'launch', tick: 0, vel: [3.35, 0, 0] }]

const graph = extractMultiBodyCausalGraph(dominoWorld, 0, seq, { goalText: dominoGoal, seconds: 3 })
console.log('   Causal chain:', graph.chainSummary)
console.log('   Base outcome:', graph.baseOutcome, '| relays:', graph.relayCount, '| edges:', graph.causalEdges.map(e => `${e.fromName}->${e.toName}@${e.timeSec}s(${e.edgeKind})`))
assert.equal(graph.baseOutcome.pass, true, 'Domino chain should topple Target Pin!')
assert.ok(graph.causalEdges.some(e => e.fromName === 'Ball' && e.toName === 'Domino 1'), 'Must detect Ball -> Domino 1')
assert.ok(graph.causalEdges.some(e => e.fromName === 'Domino 1' && e.toName === 'Domino 2'), 'Must detect Domino 1 -> Domino 2!')
assert.ok(graph.causalEdges.some(e => e.fromName === 'Domino 2' && e.toName === 'Target Pin'), 'Must detect Domino 2 -> Target Pin!')

const attr = attributeCausalNecessity(dominoWorld, 0, seq, { goalText: dominoGoal, seconds: 3, graph })
console.log('   Counterfactual attributions:', attr.attributions.map(a => `${a.name}:${a.necessity}(flip=${a.goalFlipped})`))
const dom1Attr = attr.attributions.find(a => a.name === 'Domino 1')
const dom2Attr = attr.attributions.find(a => a.name === 'Domino 2')
const specAttr = attr.attributions.find(a => a.name === 'Spectator Crate')
assert.equal(dom1Attr?.necessity, 'necessary', 'Domino 1 must be attributed as NECESSARY!')
assert.equal(dom2Attr?.necessity, 'necessary', 'Domino 2 must be attributed as NECESSARY!')
assert.equal(specAttr?.necessity, 'incidental', 'Spectator Crate must be attributed as INCIDENTAL!')

console.log('2. Testing Blocker Attribution on a FAILING shot (Wall blocks straight throw to Target)...')
const b = buildPrompt('A red ball, a 1.5 m tall wall 3.2 m away and a blue target 3.6 m beyond the wall. Hit the target without touching the wall.', 61501)
const failSeq = [{ type: 'launch', tick: 0, vel: [7.8, 3.6, 0] }]
const attrFail = attributeCausalNecessity(b.world, 0, failSeq, { goalText: b.goal, seconds: 4 })
console.log('   Failing shot chain:', attrFail.graph.chainSummary)
console.log('   Blocker attribution:', attrFail.attributions.map(a => `${a.name}:${a.necessity}(basePass=${a.basePass}->ablPass=${a.ablatedPass})`))
assert.equal(attrFail.graph.baseOutcome.pass, false, 'Straight low throw must fail by hitting Wall!')
assert.ok(attrFail.blockerItems.some(n => /wall/i.test(n)), 'Wall must be automatically attributed as the BLOCKER of the failing shot!')

console.log('ALL PILLAR 3 MULTI-BODY CAUSAL GRAPH & COUNTERFACTUAL ATTRIBUTION TESTS PASSED!')
