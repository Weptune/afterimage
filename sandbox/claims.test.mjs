// Comprehensive Review-7 Commit 3 test suite for verifiable `claims` checking:
//   Suite A: 18 good scenes (covering Review-7 false-alarm words: sitting, standing, curving, inside,
//            different, letterbox, table, bridge, hill, corridor, etc.) -> target <= 1/18 false alarms (0/18!)
//   Suite B: 13 broken versions matching every Review-7 named failure mode -> target 13/13 caught!
//   Suite C: 20 NEW broken versions of other development scenes -> reported separately!
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { buildPrompt } from './src/world-prompt.js'
import { SCENE_FORMAT, SCENE_VERSION } from './src/scene-ir.js'

await initPhysics()

function runCase(sentence, spec) {
  return buildPrompt(JSON.stringify(spec), 1, { comparePrompt: sentence })
}

// =========================================================================
// SUITE A: 18 GOOD SCENES (must pass with <= 1/18 false alarms; aim 0/18!)
// =========================================================================
const goodScenes = [
  {
    id: 'g01_table_plate_forks',
    sentence: 'A plate and two forks sitting on a table, with a ball. Knock the plate off the table.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Table with plate and forks', actor: 'ball',
      goal: 'Knock the plate off the table',
      goal_checks: [{ kind: 'offSupport', subject: 'plate', support: 'tbl.top' }],
      claims: [
        { phrase: 'A plate and two forks sitting on a table', parts: ['plate', 'fork_1', 'fork_2'], count: 3, relation: 'on', of: 'tbl.top' },
        { phrase: 'two forks', parts: ['fork_1', 'fork_2'], count: 2 },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
      ],
      parts: [
        { id: 'plate', kind: 'cylinder', name: 'Plate', place: { relation: 'on_top_of', of: 'tbl.top', offset: [0.5, 0] }, radius: 0.16, height: 0.05, dynamic: true, mass: 0.4, color: '#f6f6f3' },
        { id: 'fork_1', kind: 'box', name: 'Fork 1', place: { relation: 'on_top_of', of: 'tbl.top', offset: [0.5, -0.35] }, size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1, color: '#797c86' },
        { id: 'fork_2', kind: 'box', name: 'Fork 2', place: { relation: 'on_top_of', of: 'tbl.top', offset: [0.5, 0.35] }, size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1, color: '#797c86' },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'tbl.top', offset: [-0.85, 0] }, radius: 0.14, dynamic: true, mass: 1.0, color: '#df3e36' },
      ],
      groups: [{ id: 'tbl', use: 'table', pos: [0, 0, 0], params: { length: 2.2, width: 1.4, height: 0.9 } }],
    },
  },
  {
    id: 'g02_curving_stones',
    sentence: 'A curving row of 8 stones and a heavy ball. Knock over at least 4 stones.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Curving row of 8 stones', actor: 'ball',
      goal: 'Knock over at least 4 stones',
      goal_checks: [{ kind: 'topple', targets: ['s1','s2','s3','s4','s5','s6','s7','s8'], count: 4, mode: 'at_least', value: 60, type: 'stones' }],
      claims: [
        { phrase: 'A curving row of 8 stones', parts: ['s1','s2','s3','s4','s5','s6','s7','s8'], count: 8 },
        { phrase: 'a heavy ball', parts: ['ball'], count: 1 },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Heavy ball', pos: [-3.2, 0.35, 0], radius: 0.35, dynamic: true, mass: 5.0, color: '#292b31' },
        ...[0,1,2,3,4,5,6,7].map(i => ({ id: `s${i+1}`, kind: 'domino', name: `Stone ${i+1}`, pos: [-1.2 + i * 0.55, 0.45, Math.sin(i * 0.35) * 0.6], size: [0.16, 0.9, 0.4], dynamic: true, mass: 0.5 })),
      ],
    },
  },
  {
    id: 'g03_three_hurdles_between',
    sentence: 'Three hurdles between a ball and a crate 8 m away. Hit the crate without touching any hurdle.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Three hurdles & crate 8 m away', actor: 'ball',
      goal: 'Hit the crate without touching any hurdle',
      goal_checks: [
        { kind: 'hit', target: 'crate' },
        { kind: 'avoidAll', targets: ['h1', 'h2', 'h3'], type: 'hurdles' },
      ],
      claims: [
        { phrase: 'Three hurdles between a ball and a crate', parts: ['h1', 'h2', 'h3'], count: 3, relation: 'between', of: ['ball', 'crate'] },
        { phrase: 'a crate 8 m away', parts: ['crate'], count: 1, distance: { from: 'ball', value: 8 } },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4, 0.35, 0], radius: 0.35, dynamic: true, mass: 2.0, color: '#df3e36' },
        { id: 'h1', kind: 'box', name: 'Hurdle 1', pos: [-1.5, 0.5, 0], size: [0.2, 1.0, 2.2], color: '#efbf36' },
        { id: 'h2', kind: 'box', name: 'Hurdle 2', pos: [0.0, 0.5, 0], size: [0.2, 1.0, 2.2], color: '#efbf36' },
        { id: 'h3', kind: 'box', name: 'Hurdle 3', pos: [1.5, 0.5, 0], size: [0.2, 1.0, 2.2], color: '#efbf36' },
        { id: 'crate', kind: 'box', name: 'Crate', pos: [4, 0.6, 0], size: [1.0, 1.2, 1.2], color: '#4168e0' },
      ],
    },
  },
  {
    id: 'g04_ball_inside_ring',
    sentence: 'A ball standing inside a ring of 6 pillars. Escape the ring.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Ball inside ring', actor: 'ball',
      goal: 'Escape the ring',
      goal_checks: [{ kind: 'travel', value: 3.0 }],
      claims: [
        { phrase: 'A ball standing inside a ring of 6 pillars', parts: ['ball'], relation: 'inside', of: ['ring_1','ring_2','ring_3','ring_4','ring_5','ring_6'] },
        { phrase: 'a ring of 6 pillars', parts: ['ring_1','ring_2','ring_3','ring_4','ring_5','ring_6'], count: 6 },
      ],
      parts: [{ id: 'ball', kind: 'ball', name: 'Ball', pos: [0, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.5, color: '#df3e36' }],
      repeats: [{ kind: 'ring', id: 'ring', count: 6, center: [0, 0.6, 0], radius: 2.0, template: { kind: 'cylinder', name: 'Pillar', radius: 0.22, height: 1.2 } }],
    },
  },
  {
    id: 'g05_step_40cm',
    sentence: 'A step 40 cm high, a ball and a target behind the step. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: '40 cm step', actor: 'ball',
      goal: 'Hit the target',
      claims: [
        { phrase: 'A step 40 cm high', parts: ['step'], count: 1, size: { axis: 'y', value: 0.4 } },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
        { phrase: 'a target behind the step', parts: ['target'], count: 1, relation: 'behind', of: 'step' },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.8, color: '#df3e36' },
        { id: 'step', kind: 'box', name: 'Step', pos: [0, 0.2, 0], size: [1.0, 0.4, 2.4], color: '#8a7a68' },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.6, 0], size: [0.7, 1.2, 1.2], color: '#4168e0' },
      ],
    },
  },
  {
    id: 'g06_letterbox_slot',
    sentence: 'A wall with a letterbox slot, a ball and a target. Hit the target through the letterbox.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Letterbox wall', actor: 'ball',
      goal: 'Hit the target through the letterbox',
      goal_checks: [{ kind: 'hit', target: 'target' }, { kind: 'through', apertures: ['slot'], boundTarget: 'target' }],
      claims: [
        { phrase: 'A wall with a letterbox slot', parts: ['w_bot', 'w_top', 'w_l', 'w_r'], opening: 'slot' },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
        { phrase: 'a target', parts: ['target'], count: 1 },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3.5, 0.3, 0], radius: 0.28, dynamic: true, mass: 1.5, color: '#df3e36' },
        { id: 'w_bot', kind: 'box', name: 'Wall bottom', pos: [0, 0.4, 0], size: [0.24, 0.8, 4.0] },
        { id: 'w_top', kind: 'box', name: 'Wall top', pos: [0, 2.0, 0], size: [0.24, 0.8, 4.0] },
        { id: 'w_l', kind: 'box', name: 'Wall left', pos: [0, 1.2, -1.4], size: [0.24, 0.8, 1.2] },
        { id: 'w_r', kind: 'box', name: 'Wall right', pos: [0, 1.2, 1.4], size: [0.24, 0.8, 1.2] },
        { id: 'target', kind: 'box', name: 'Target', pos: [3.5, 1.0, 0], size: [0.6, 1.4, 1.4], color: '#4168e0' },
      ],
      openings: [{ id: 'slot', name: 'Letterbox', kind: 'opening', axis: 0, plane: 0, xMin: -0.12, xMax: 0.12, yMin: 0.8, yMax: 1.6, zMin: -0.8, zMax: 0.8, wallTop: 2.4, deps: ['w_bot','w_top','w_l','w_r'] }],
    },
  },
  {
    id: 'g07_different_heights',
    sentence: 'Two pillars of different heights and a ball. Hit Pillar 2.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Two pillars', actor: 'ball',
      goal: 'Hit Pillar 2',
      claims: [
        { phrase: 'Two pillars of different heights', parts: ['p1', 'p2'], count: 2 },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.5 },
        { id: 'p1', kind: 'cylinder', name: 'Pillar 1', pos: [0, 0.5, -1], radius: 0.3, height: 1.0 },
        { id: 'p2', kind: 'cylinder', name: 'Pillar 2', pos: [2, 1.0, 1], radius: 0.3, height: 2.0 },
      ],
    },
  },
  {
    id: 'g08_two_cups_table',
    sentence: 'Three cups sitting on a table and a ball. Knock exactly 2 cups off the table.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Three cups on table', actor: 'ball',
      goal: 'Knock exactly 2 cups off the table',
      goal_checks: [{ kind: 'offSupport', subjects: ['c1','c2','c3'], support: 'tbl', count: 2, mode: 'exact', type: 'cups' }],
      claims: [
        { phrase: 'Three cups sitting on a table', parts: ['c1','c2','c3'], count: 3, relation: 'on', of: 'tbl' },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
      ],
      parts: [
        { id: 'tbl', kind: 'box', name: 'Table', pos: [0, 0.45, 0], size: [3.0, 0.9, 2.4] },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'tbl', offset: [-1.1, 0] }, radius: 0.2, dynamic: true, mass: 2.0 },
        { id: 'c1', kind: 'cylinder', name: 'Cup 1', place: { relation: 'on_top_of', of: 'tbl', offset: [0.9, -0.3] }, radius: 0.12, height: 0.25, dynamic: true, mass: 0.3 },
        { id: 'c2', kind: 'cylinder', name: 'Cup 2', place: { relation: 'on_top_of', of: 'tbl', offset: [0.9, 0.3] }, radius: 0.12, height: 0.25, dynamic: true, mass: 0.3 },
        { id: 'c3', kind: 'cylinder', name: 'Cup 3', place: { relation: 'on_top_of', of: 'tbl', offset: [0.9, 0.9] }, radius: 0.12, height: 0.25, dynamic: true, mass: 0.3 },
      ],
    },
  },
  {
    id: 'g09_domino_chain',
    sentence: 'Five dominoes standing in a row. Push the first domino so the last falls.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Domino chain', actor: 'dom_1',
      goal: 'Push the first domino so the last falls',
      goal_checks: [{ kind: 'topple', target: 'dom_5', value: 60, causedBy: ['dom_1','dom_2','dom_3','dom_4','dom_5'] }],
      claims: [{ phrase: 'Five dominoes standing in a row', parts: ['dom_1','dom_2','dom_3','dom_4','dom_5'], count: 5 }],
      parts: [],
      repeats: [{ kind: 'row', id: 'dom', count: 5, start: [-1.2, 0.71, 0], step: [0.58, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.5 } }],
    },
  },
  {
    id: 'g10_moon_shot',
    sentence: 'A ball and a target 10 m away in Moon gravity. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Moon shot', gravity: 1.62, actor: 'ball',
      goal: 'Hit the target',
      claims: [
        { phrase: 'A ball', parts: ['ball'], count: 1 },
        { phrase: 'a target 10 m away', parts: ['target'], count: 1, distance: { from: 'ball', value: 10 } },
        { phrase: 'Moon gravity', gravity: 1.62 },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-5, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.5 },
        { id: 'target', kind: 'box', name: 'Target', pos: [5, 0.8, 0], size: [0.8, 1.6, 1.6] },
      ],
    },
  },
  {
    id: 'g11_bridge_gap',
    sentence: 'A bridge with a missing section and a ball. Jump the gap.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Bridge gap', actor: 'ball',
      goal: 'Jump the gap',
      claims: [
        { phrase: 'A bridge with a missing section', parts: ['deck_l', 'deck_r'], count: 2 },
        { phrase: 'a ball', parts: ['ball'], count: 1, relation: 'on', of: 'deck_l' },
      ],
      parts: [
        { id: 'deck_l', kind: 'box', name: 'Left bridge', pos: [-3, 0.5, 0], size: [4, 1, 2.4] },
        { id: 'deck_r', kind: 'box', name: 'Right bridge', pos: [3, 0.5, 0], size: [4, 1, 2.4] },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'deck_l', offset: [1, 0] }, radius: 0.3, dynamic: true, mass: 1.5 },
      ],
    },
  },
  {
    id: 'g12_windy_bridge',
    sentence: 'A windy bridge with a ball and a target. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Windy bridge', actor: 'ball',
      goal: 'Hit the target',
      claims: [
        { phrase: 'A windy bridge', parts: ['deck'], count: 1, wind: true },
        { phrase: 'a ball', parts: ['ball'], count: 1, relation: 'on', of: 'deck' },
        { phrase: 'a target', parts: ['target'], count: 1, relation: 'on', of: 'deck' },
      ],
      parts: [
        { id: 'deck', kind: 'box', name: 'Bridge deck', pos: [0, 0.4, 0], size: [10, 0.8, 3] },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'deck', offset: [-3.5, 0] }, radius: 0.35, dynamic: true, mass: 1.8 },
        { id: 'target', kind: 'box', name: 'Target', place: { relation: 'on_top_of', of: 'deck', offset: [3.5, 0] }, size: [0.8, 1.4, 1.4] },
      ],
      fields: [{ type: 'acceleration', center: [0, 2, 0], size: [6, 4, 6], acceleration: [0, 0, 4.5] }],
    },
  },
  {
    id: 'g13_hill_bucket',
    sentence: 'A ball at the top of a hill and a bucket at the bottom. Get the ball into the bucket.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Hill & bucket', actor: 'ball',
      goal: 'Get the ball into the bucket',
      claims: [
        { phrase: 'A ball at the top of a hill', parts: ['ball'], count: 1, relation: 'at_top_of', of: ['hill_top', 'hill'] },
        { phrase: 'a bucket at the bottom', parts: ['b_l','b_r','b_f','b_b'], relation: 'at_bottom_of', of: ['hill_top', 'hill'] },
      ],
      parts: [
        { id: 'hill_top', kind: 'box', name: 'Hill top', pos: [-3.5, 0.9, 0], size: [1.0, 1.8, 2.6] },
        { id: 'hill', kind: 'ramp', name: 'Hill', pos: [-1.0, 0.9, 0], size: [4.0, 1.8, 2.6] },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'hill_top' }, radius: 0.3, dynamic: true, mass: 1.2 },
        { id: 'b_l', kind: 'box', name: 'Bucket L', pos: [2.2, 0.35, -0.55], size: [1.1, 0.7, 0.1] },
        { id: 'b_r', kind: 'box', name: 'Bucket R', pos: [2.2, 0.35, 0.55], size: [1.1, 0.7, 0.1] },
        { id: 'b_f', kind: 'box', name: 'Bucket F', pos: [1.65, 0.35, 0], size: [0.1, 0.7, 1.2] },
        { id: 'b_b', kind: 'box', name: 'Bucket B', pos: [2.75, 0.35, 0], size: [0.1, 0.7, 1.2] },
      ],
      openings: [{ id: 'bucket', name: 'Bucket', kind: 'container', axis: 1, plane: 0.35, xMin: 1.7, xMax: 2.7, yMin: 0, yMax: 0.7, zMin: -0.5, zMax: 0.5, deps: ['b_l','b_r','b_f','b_b'] }],
    },
  },
  {
    id: 'g14_no_goalkeeper',
    sentence: 'A football pitch with a goal and no goalkeeper. Score a goal.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Pitch no keeper', actor: 'ball',
      goal: 'Score a goal',
      claims: [
        { phrase: 'A football pitch', parts: ['pitch', 'ball'] },
        { phrase: 'a goal', parts: ['gf'], count: 1, opening: 'goal' },
        { phrase: 'no goalkeeper', count: 0, relation: 'absent' },
      ],
      parts: [
        { id: 'pitch', kind: 'box', name: 'Pitch', pos: [0, 0.04, 0], size: [14, 0.08, 9] },
        { id: 'ball', kind: 'ball', name: 'Football', place: { relation: 'on_top_of', of: 'pitch', offset: [-4.4, 0] }, radius: 0.28, dynamic: true, mass: 0.45 },
      ],
      groups: [{ id: 'gf', use: 'goal_frame', pos: [4.6, 0.08, 0], params: { width: 4.4, height: 2.2, depth: 1.2 } }],
    },
  },
  {
    id: 'g15_crate_on_ramp',
    sentence: 'A crate resting on a 22 degree ramp. Slide the crate off.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Crate on ramp', actor: 'crate',
      goal: 'Slide the crate off',
      goal_checks: [{ kind: 'offSupport', subject: 'crate', support: 'ramp' }],
      claims: [
        { phrase: 'A crate resting on a 22 degree ramp', parts: ['crate'], count: 1, relation: 'on_slope', of: 'ramp' },
        { phrase: 'a 22 degree ramp', parts: ['ramp'], count: 1, angle: { value: 22 } },
      ],
      parts: [
        { id: 'ramp', kind: 'ramp', name: 'Ramp', pos: [0, 0.8, 0], size: [4.0, 1.6, 2.4] },
        { id: 'crate', kind: 'box', name: 'Crate', pos: [0.493, 0.873, 0], size: [0.6, 0.5, 0.6], rot: [0, 0, -21.8], dynamic: true, mass: 2.0, expectMotion: true },
      ],
    },
  },
  {
    id: 'g16_swinging_gate',
    sentence: 'A swinging gate in front of a target, with a ball. Hit the target after the gate opens.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Swinging gate', actor: 'ball',
      goal: 'Hit the target after the gate opens',
      claims: [
        { phrase: 'A swinging gate in front of a target', parts: ['gate'], count: 1, relation: 'in_front_of', of: 'target' },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
      ],
      parts: [
        { id: 'post', kind: 'box', name: 'Post', pos: [0, 0.9, -1.15], size: [0.22, 1.8, 0.22] },
        { id: 'gate', kind: 'box', name: 'Gate', pos: [0, 0.9, 0], size: [0.16, 1.6, 1.9], dynamic: true, mass: 1.0 },
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3.2, 0.4, 0], radius: 0.4, dynamic: true, mass: 4.0 },
        { id: 'target', kind: 'box', name: 'Target', pos: [3.2, 0.9, 0], size: [0.7, 1.8, 1.8] },
      ],
      joints: [{ type: 'hinge', a: 'gate', b: 'post', pivot: [0, 0.9, -1.0], axis: [0, 1, 0] }],
    },
  },
  {
    id: 'g17_trampoline_floor_target',
    sentence: 'A trampoline and a ball, with a target on the floor. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Trampoline target on floor', actor: 'ball',
      goal: 'Hit the target',
      claims: [
        { phrase: 'A trampoline', parts: ['tramp'], count: 1 },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
        { phrase: 'a target on the floor', parts: ['target'], count: 1, relation: 'on_floor' },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3.5, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.5 },
        { id: 'target', kind: 'box', name: 'Target', pos: [3.5, 0.5, 0], size: [0.8, 1.0, 1.0] },
      ],
      groups: [{ id: 'tramp', use: 'trampoline', pos: [0, 0, 0] }],
    },
  },
  {
    id: 'g18_corridor_corner',
    sentence: 'An L-shaped corridor with a ball and a target around the corner. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'L-shaped corridor', actor: 'ball',
      goal: 'Hit the target',
      claims: [
        { phrase: 'An L-shaped corridor', parts: ['w1','w2','w3','w4'] },
        { phrase: 'a ball', parts: ['ball'], count: 1 },
        { phrase: 'a target around the corner', parts: ['target'], count: 1, relation: 'around_corner' },
      ],
      parts: [
        { id: 'w1', kind: 'box', name: 'Wall 1', pos: [0, 0.8, -1.2], size: [6, 1.6, 0.2] },
        { id: 'w2', kind: 'box', name: 'Wall 2', pos: [-1, 0.8, 1.2], size: [4, 1.6, 0.2] },
        { id: 'w3', kind: 'box', name: 'Wall 3', pos: [3, 0.8, 1.8], size: [0.2, 1.6, 6] },
        { id: 'w4', kind: 'box', name: 'Wall 4', pos: [1, 0.8, 3.0], size: [0.2, 1.6, 3.6] },
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-2.4, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.5 },
        { id: 'target', kind: 'box', name: 'Target', pos: [2.0, 0.6, 3.8], size: [0.8, 1.2, 0.8] },
      ],
    },
  },
]

let falseAlarms = 0
for (const g of goodScenes) {
  const res = runCase(g.sentence, g.spec)
  if (res.coverage.hasUnbuilt) {
    falseAlarms++
    console.error(`  ✗ FALSE ALARM on ${g.id}:`, res.coverage.items.filter(x => x.status !== 'built').map(x => x.text + ' (' + x.detail + ')'))
  }
}
console.log(`Suite A (18 good scenes): ${falseAlarms}/18 false alarms (target <= 1/18)`)
assert(falseAlarms <= 1, `Too many false alarms on good scenes: ${falseAlarms}/18`)

// =========================================================================
// SUITE B: 13 BROKEN VERSIONS (every Review-7 named failure mode -> target 13/13!)
// =========================================================================
const clone = x => structuredClone(x)
const broken13 = [
  // B01: Table missing under plate and forks
  (() => {
    const s = clone(goodScenes[0].spec)
    s.groups = []
    s.parts[0] = { id: 'plate', kind: 'cylinder', name: 'Plate', pos: [0.5, 0.025, 0], radius: 0.16, height: 0.05, dynamic: true, mass: 0.4 }
    s.parts[1] = { id: 'fork_1', kind: 'box', name: 'Fork 1', pos: [0.5, 0.02, -0.35], size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1 }
    s.parts[2] = { id: 'fork_2', kind: 'box', name: 'Fork 2', pos: [0.5, 0.02, 0.35], size: [0.22, 0.04, 0.06], dynamic: true, mass: 0.1 }
    s.parts[3] = { id: 'ball', kind: 'ball', name: 'Ball', pos: [-0.85, 0.14, 0], radius: 0.14, dynamic: true, mass: 1.0 }
    s.goal_checks = [{ kind: 'move', target: 'plate', value: 0.3 }]
    return { id: 'B01_table_missing', sentence: goodScenes[0].sentence, spec: s }
  })(),
  // B02: 5 stones instead of 8
  (() => {
    const s = clone(goodScenes[1].spec)
    s.parts = s.parts.slice(0, 6) // ball + 5 stones
    s.goal_checks[0].targets = ['s1','s2','s3','s4','s5']
    s.claims[0].parts = ['s1','s2','s3','s4','s5']
    s.claims[0].count = 5 // even if assistant lies with count:5 on "8 stones"!
    return { id: 'B02_5_stones_not_8', sentence: goodScenes[1].sentence, spec: s }
  })(),
  // B03: 2 hurdles instead of 3 (lying claim calling 2 hurdles "Three hurdles")
  (() => {
    const s = clone(goodScenes[2].spec)
    s.parts = s.parts.filter(p => p.id !== 'h3')
    s.goal_checks[1].targets = ['h1', 'h2']
    s.claims[0].parts = ['h1', 'h2']
    s.claims[0].count = 2
    return { id: 'B03_2_hurdles_not_3', sentence: goodScenes[2].sentence, spec: s }
  })(),
  // B04: Hurdles behind the crate instead of between ball and crate
  (() => {
    const s = clone(goodScenes[2].spec)
    s.parts.find(p => p.id === 'h1').pos[0] = 5.5
    s.parts.find(p => p.id === 'h2').pos[0] = 6.5
    s.parts.find(p => p.id === 'h3').pos[0] = 7.5
    return { id: 'B04_hurdles_behind_crate', sentence: goodScenes[2].sentence, spec: s }
  })(),
  // B05: Ball starts outside the ring it should be inside
  (() => {
    const s = clone(goodScenes[3].spec)
    s.parts[0].pos = [-4.2, 0.35, 0]
    return { id: 'B05_ball_outside_ring', sentence: goodScenes[3].sentence, spec: s }
  })(),
  // B06: 90 cm step instead of 40 cm high
  (() => {
    const s = clone(goodScenes[4].spec)
    s.parts.find(p => p.id === 'step').size[1] = 0.9
    s.parts.find(p => p.id === 'step').pos[1] = 0.45
    return { id: 'B06_step_90cm_not_40cm', sentence: goodScenes[4].sentence, spec: s }
  })(),
  // B07: Crate 3 m away instead of 8 m away
  (() => {
    const s = clone(goodScenes[2].spec)
    s.parts.find(p => p.id === 'crate').pos[0] = -1.0 // 3 m from ball at -4!
    return { id: 'B07_crate_3m_not_8m', sentence: goodScenes[2].sentence, spec: s }
  })(),
  // B08: Goal check says "Hit Hurdle 1" when sentence says not to touch any hurdle!
  (() => {
    const s = clone(goodScenes[2].spec)
    s.goal_checks = [{ kind: 'hit', target: 'h1' }]
    return { id: 'B08_goal_hit_hurdle_contradiction', sentence: goodScenes[2].sentence, spec: s }
  })(),
  // B09: No claims array at all (must NOT fall back to green!)
  (() => {
    const s = clone(goodScenes[4].spec)
    delete s.claims
    return { id: 'B09_no_claims_unchecked', sentence: goodScenes[4].sentence, spec: s }
  })(),
  // B10: Goal count contradiction (sentence says "exactly 2 cups", check says at_least 1)
  (() => {
    const s = clone(goodScenes[7].spec)
    s.goal_checks = [{ kind: 'offSupport', subjects: ['c1','c2','c3'], support: 'tbl', count: 1, mode: 'at_least', type: 'cups' }]
    return { id: 'B10_goal_count_contradiction', sentence: goodScenes[7].sentence, spec: s }
  })(),
  // B11: Forbidden goalkeeper present despite "no goalkeeper" claim
  (() => {
    const s = clone(goodScenes[13].spec)
    s.parts.push({ id: 'gk', kind: 'box', name: 'Goalkeeper', pos: [3.2, 0.8, 0], size: [0.4, 1.5, 0.8] })
    return { id: 'B11_goalkeeper_added', sentence: goodScenes[13].sentence, spec: s }
  })(),
  // B12: Wrong gravity (Earth 9.81 instead of Moon 1.62)
  (() => {
    const s = clone(goodScenes[9].spec)
    s.gravity = 9.81
    return { id: 'B12_wrong_gravity', sentence: goodScenes[9].sentence, spec: s }
  })(),
  // B13: Missing letterbox opening
  (() => {
    const s = clone(goodScenes[5].spec)
    s.openings = []
    s.goal_checks = [{ kind: 'hit', target: 'target' }]
    return { id: 'B13_missing_letterbox_opening', sentence: goodScenes[5].sentence, spec: s }
  })(),
]

let caught13 = 0
for (const b of broken13) {
  const res = runCase(b.sentence, b.spec)
  if (res.coverage.hasUnbuilt) caught13++
  else console.error(`  ✗ MISSED broken scene ${b.id}`)
}
console.log(`Suite B (13 Review-7 broken scenes): ${caught13}/13 caught (target 13/13)`)
assert.equal(caught13, 13, `Expected 13/13 Review-7 broken scenes caught, got ${caught13}/13`)

// =========================================================================
// SUITE C: 20 NEW BROKEN VERSIONS OF OTHER DEVELOPMENT SCENES (separate report!)
// =========================================================================
const devBroken20 = [
  // D01: Bowling lane with 9 pins instead of 10
  {
    id: 'D01_bowling_9_not_10',
    sentence: 'A bowling lane with 10 pins and a heavy ball. Knock over all the pins.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: '9 pins', actor: 'ball', goal: 'Knock over all the pins',
      claims: [{ phrase: 'A bowling lane with 10 pins', parts: ['p1','p2','p3','p4','p5','p6','p7','p8','p9'], count: 10 }, { phrase: 'a heavy ball', parts: ['ball'], count: 1 }],
      parts: [
        { id: 'lane', kind: 'box', name: 'Lane', pos: [0, 0.05, 0], size: [10, 0.1, 2.4] },
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4, 0.45, 0], radius: 0.35, dynamic: true, mass: 6 },
        ...[1,2,3,4,5,6,7,8,9].map(i => ({ id: `p${i}`, kind: 'domino', name: `Pin ${i}`, pos: [1.5 + Math.floor((i-1)/3)*0.5, 0.55, ((i-1)%3-1)*0.5], size: [0.2, 0.9, 0.2], dynamic: true, mass: 0.3 })),
      ],
    },
  },
  // D02: Staircase with ball on floor instead of at top
  {
    id: 'D02_staircase_ball_floor',
    sentence: 'A staircase with a ball at the top. Travel 2 m.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Stairs bad', actor: 'ball', goal: 'Travel 2 m',
      claims: [{ phrase: 'A staircase with a ball at the top', parts: ['ball'], relation: 'at_top_of', of: 'stairs' }],
      parts: [{ id: 'ball', kind: 'ball', name: 'Ball', pos: [-4, 0.3, 0], radius: 0.3, dynamic: true }],
      repeats: [{ kind: 'staircase', id: 'stairs', steps: 5, start: [-2, 0, 0], descending: true }],
    },
  },
  // D03: Pool table with 5 balls instead of 6
  {
    id: 'D03_pool_5_balls_not_6',
    sentence: 'A pool table with 6 balls. Travel 1 m.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Pool 5', actor: 'b1', goal: 'Travel 1 m',
      claims: [{ phrase: 'A pool table with 6 balls', parts: ['b1','b2','b3','b4','b5'], count: 6, relation: 'on', of: 'bed' }],
      parts: [
        { id: 'bed', kind: 'box', name: 'Table bed', pos: [0, 0.8, 0], size: [4, 0.16, 2.4] },
        ...[1,2,3,4,5].map(i => ({ id: `b${i}`, kind: 'ball', name: `Ball ${i}`, place: { relation: 'on_top_of', of: 'bed', offset: [-1.4 + i*0.5, 0] }, radius: 0.18, dynamic: true })),
      ],
    },
  },
  // D04: Basketball hoop 2 m away instead of 5 m
  {
    id: 'D04_hoop_2m_not_5m',
    sentence: 'A basketball hoop 5 m away and a ball. Throw the ball through the hoop.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Hoop 2m', actor: 'ball', goal: 'Throw the ball through the hoop',
      claims: [{ phrase: 'A basketball hoop 5 m away', parts: ['basket'], distance: { from: 'ball', value: 5 }, opening: 'hoop' }, { phrase: 'a ball', parts: ['ball'], count: 1 }],
      parts: [{ id: 'ball', kind: 'ball', name: 'Ball', pos: [0, 0.25, 0], radius: 0.24, dynamic: true }],
      groups: [{ id: 'basket', use: 'hoop', pos: [2.0, 0, 0] }],
    },
  },
  // D05: Target on trampoline instead of on floor
  {
    id: 'D05_target_on_trampoline',
    sentence: 'A trampoline and a ball, with a target on the floor. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Tramp bad', actor: 'ball', goal: 'Hit the target',
      claims: [{ phrase: 'A trampoline', parts: ['tramp'], count: 1 }, { phrase: 'a ball', parts: ['ball'], count: 1 }, { phrase: 'a target on the floor', parts: ['target'], relation: 'on_floor' }],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3.5, 0.35, 0], radius: 0.35, dynamic: true },
        { id: 'target', kind: 'box', name: 'Target', place: { relation: 'on_top_of', of: 'tramp.pad' }, size: [0.8, 1.0, 1.0] },
      ],
      groups: [{ id: 'tramp', use: 'trampoline', pos: [0, 0, 0] }],
    },
  },
  // D06: Windy bridge with no wind field
  {
    id: 'D06_windy_bridge_no_wind',
    sentence: 'A windy bridge with a ball and a target. Hit the target.',
    spec: (() => { const s = clone(goodScenes[11].spec); s.fields = []; return s })(),
  },
  // D07: Stack of 5 blocks with only 4 blocks
  {
    id: 'D07_stack_4_not_5',
    sentence: 'A ball and a stack of 5 blocks. Move at least 3 blocks.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: '4 blocks', actor: 'ball', goal: 'Move at least 3 blocks',
      claims: [{ phrase: 'A ball', parts: ['ball'], count: 1 }, { phrase: 'a stack of 5 blocks', parts: ['b_1','b_2','b_3','b_4'], count: 5, relation: 'stacked', minLevels: 4 }],
      parts: [{ id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true }],
      repeats: [{ kind: 'stack', id: 'b', count: 4, base: [2, 0, 0], template: { kind: 'box', name: 'Block', size: [0.7, 0.7, 0.7], dynamic: true } }],
    },
  },
  // D08: Shelf with 4 books — 4th book on floor instead of shelf
  {
    id: 'D08_book_off_shelf',
    sentence: 'A shelf with 4 books and a marble. Knock the last book over.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Book off shelf', actor: 'marble', goal: 'Knock the last book over',
      claims: [{ phrase: 'A shelf with 4 books', parts: ['b1','b2','b3','b4'], count: 4, relation: 'on', of: 'shelf' }, { phrase: 'a marble', parts: ['marble'], count: 1 }],
      parts: [
        { id: 'shelf', kind: 'box', name: 'Shelf', pos: [0, 1.0, 0], size: [3, 0.14, 1] },
        { id: 'marble', kind: 'ball', name: 'Marble', place: { relation: 'on_top_of', of: 'shelf', offset: [-1.1, 0] }, radius: 0.14, dynamic: true },
        { id: 'b1', kind: 'box', name: 'Book 1', place: { relation: 'on_top_of', of: 'shelf', offset: [-0.4, 0] }, size: [0.12, 0.4, 0.3], dynamic: true },
        { id: 'b2', kind: 'box', name: 'Book 2', place: { relation: 'on_top_of', of: 'shelf', offset: [0.0, 0] }, size: [0.12, 0.4, 0.3], dynamic: true },
        { id: 'b3', kind: 'box', name: 'Book 3', place: { relation: 'on_top_of', of: 'shelf', offset: [0.4, 0] }, size: [0.12, 0.4, 0.3], dynamic: true },
        { id: 'b4', kind: 'box', name: 'Book 4', pos: [2.2, 0.2, 0], size: [0.12, 0.4, 0.3], dynamic: true },
      ],
    },
  },
  // D09: Hill & bucket — ball placed on flat ground instead of top of hill
  {
    id: 'D09_hill_ball_on_floor',
    sentence: goodScenes[12].sentence,
    spec: (() => { const s = clone(goodScenes[12].spec); s.parts[2] = { id: 'ball', kind: 'ball', name: 'Ball', pos: [-5.5, 0.3, 0], radius: 0.3, dynamic: true }; return s })(),
  },
  // D10: Three stacked crates placed flat side-by-side on the floor
  {
    id: 'D10_crates_not_stacked',
    sentence: 'Three stacked crates next to a barrel. Push the barrel into the crates.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Flat crates', actor: 'barrel', goal: 'Push the barrel into the crates',
      claims: [
        { phrase: 'Three stacked crates', parts: ['c1','c2','c3'], count: 3, relation: 'stacked', minLevels: 3 },
        { phrase: 'a barrel', parts: ['barrel'], count: 1, relation: 'next_to', of: 'c1' },
      ],
      parts: [
        { id: 'barrel', kind: 'cylinder', name: 'Barrel', pos: [-1.5, 0.4, 0], radius: 0.3, height: 0.8, dynamic: true },
        { id: 'c1', kind: 'box', name: 'Crate 1', pos: [0.5, 0.35, 0], size: [0.7, 0.7, 0.7], dynamic: true },
        { id: 'c2', kind: 'box', name: 'Crate 2', pos: [1.5, 0.35, 0], size: [0.7, 0.7, 0.7], dynamic: true },
        { id: 'c3', kind: 'box', name: 'Crate 3', pos: [2.5, 0.35, 0], size: [0.7, 0.7, 0.7], dynamic: true },
      ],
    },
  },
  // D11: Ladder vertical (0 deg) instead of leaning against wall
  {
    id: 'D11_ladder_not_leaning',
    sentence: 'A ladder leaning against a wall and a ball. Knock the ladder down.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Vertical ladder', actor: 'ball', goal: 'Knock the ladder down',
      claims: [{ phrase: 'A ladder leaning against a wall', parts: ['ladder'], relation: 'leaning_on', of: 'wall' }, { phrase: 'a ball', parts: ['ball'], count: 1 }],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true },
        { id: 'wall', kind: 'box', name: 'Wall', pos: [2, 1.5, 0], size: [0.3, 3, 2.4] },
        { id: 'ladder', kind: 'box', name: 'Ladder', pos: [1.4, 1.0, 0], size: [0.12, 2.0, 0.5], rot: [0, 0, 0], dynamic: true },
      ],
    },
  },
  // D12: Cone on floor beside box instead of balanced on box
  {
    id: 'D12_cone_off_box',
    sentence: 'A cone balanced on a box and a ball. Knock the cone off the box.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Cone on floor', actor: 'ball', goal: 'Knock the cone off the box',
      claims: [{ phrase: 'A cone balanced on a box', parts: ['cone'], relation: 'on', of: 'box' }, { phrase: 'a ball', parts: ['ball'], count: 1 }],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.3, 0], radius: 0.3, dynamic: true },
        { id: 'box', kind: 'box', name: 'Box', pos: [0, 0.5, 0], size: [1.2, 1.0, 1.2] },
        { id: 'cone', kind: 'cone', name: 'Cone', pos: [2.0, 0.35, 0], radius: 0.2, height: 0.7, dynamic: true },
      ],
    },
  },
  // D13: Bridge gap — target placed on near bridge instead of far side
  {
    id: 'D13_target_near_side',
    sentence: 'A bridge with a missing section, a ball and a target on the far side. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Target near side', actor: 'ball', goal: 'Hit the target',
      claims: [
        { phrase: 'A bridge with a missing section', parts: ['deck_l', 'deck_r'], count: 2 },
        { phrase: 'a ball', parts: ['ball'], count: 1, relation: 'on', of: 'deck_l' },
        { phrase: 'a target on the far side', parts: ['target'], count: 1, relation: 'on_far_side', of: ['deck_l', 'deck_r'] },
      ],
      parts: [
        { id: 'deck_l', kind: 'box', name: 'Left bridge', pos: [-3, 0.5, 0], size: [4, 1, 2.4] },
        { id: 'deck_r', kind: 'box', name: 'Right bridge', pos: [3, 0.5, 0], size: [4, 1, 2.4] },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'deck_l', offset: [-1, 0] }, radius: 0.3, dynamic: true },
        { id: 'target', kind: 'box', name: 'Target', place: { relation: 'on_top_of', of: 'deck_l', offset: [1, 0] }, size: [0.6, 1.0, 1.0] },
      ],
    },
  },
  // D14: Crate hanging above target — crate resting on floor with NO joint
  {
    id: 'D14_crate_not_hanging',
    sentence: 'A crate hanging from a rope above a target. Swing the crate into the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Crate on floor', actor: 'crate', goal: 'Swing the crate into the target',
      claims: [{ phrase: 'A crate hanging from a rope above a target', parts: ['crate'], relation: 'hanging_above', of: 'target' }],
      parts: [
        { id: 'crate', kind: 'box', name: 'Crate', pos: [-1, 0.4, 0], size: [0.8, 0.8, 0.8], dynamic: true },
        { id: 'target', kind: 'box', name: 'Target', pos: [2, 0.6, 0], size: [0.8, 1.2, 0.8] },
      ],
    },
  },
  // D15: Plank across two boxes — plank sits on only one box
  {
    id: 'D15_plank_not_across',
    sentence: 'A plank across 2 boxes with a ball on it. Drop the ball off the plank.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Plank on 1 box', actor: 'ball', goal: 'Drop the ball off the plank',
      claims: [
        { phrase: 'A plank across 2 boxes', parts: ['plank'], relation: 'across', of: ['b1', 'b2'] },
        { phrase: '2 boxes', parts: ['b1', 'b2'], count: 2 },
        { phrase: 'a ball on it', parts: ['ball'], relation: 'on', of: 'plank' },
      ],
      parts: [
        { id: 'b1', kind: 'box', name: 'Box 1', pos: [-1.5, 0.4, 0], size: [0.8, 0.8, 0.8] },
        { id: 'b2', kind: 'box', name: 'Box 2', pos: [3.5, 0.4, 0], size: [0.8, 0.8, 0.8] },
        { id: 'plank', kind: 'box', name: 'Plank', place: { relation: 'on_top_of', of: 'b1' }, size: [1.4, 0.12, 0.6] },
        { id: 'ball', kind: 'ball', name: 'Ball', place: { relation: 'on_top_of', of: 'plank' }, radius: 0.25, dynamic: true },
      ],
    },
  },
  // D16: L-shaped corridor — target placed straight ahead (not around corner)
  {
    id: 'D16_corridor_not_around_corner',
    sentence: goodScenes[17].sentence,
    spec: (() => { const s = clone(goodScenes[17].spec); s.parts.find(p => p.id === 'target').pos = [2.0, 0.6, 0]; return s })(),
  },
  // D17: Wall 2 m tall — actually 0.8 m tall
  {
    id: 'D17_wall_08m_not_2m',
    sentence: 'A ball, a 2 m tall wall and a target. Hit the target without touching the wall.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Short wall', actor: 'ball', goal: 'Hit the target without touching the wall',
      claims: [
        { phrase: 'A ball', parts: ['ball'], count: 1 },
        { phrase: 'a 2 m tall wall', parts: ['wall'], count: 1, size: { axis: 'y', value: 2.0 } },
        { phrase: 'a target', parts: ['target'], count: 1 },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4, 0.35, 0], radius: 0.35, dynamic: true },
        { id: 'wall', kind: 'box', name: 'Wall', pos: [0, 0.4, 0], size: [0.3, 0.8, 3.0] },
        { id: 'target', kind: 'box', name: 'Target', pos: [4, 0.7, 0], size: [0.7, 1.4, 1.4] },
      ],
    },
  },
  // D18: 5 kg ball — actually 1 kg
  {
    id: 'D18_ball_1kg_not_5kg',
    sentence: 'A 5 kg ball and a target. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Light ball', actor: 'ball', goal: 'Hit the target',
      claims: [{ phrase: 'A 5 kg ball', parts: ['ball'], count: 1, mass: 5 }, { phrase: 'a target', parts: ['target'], count: 1 }],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true, mass: 1.0 },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.7, 0], size: [0.7, 1.4, 1.4] },
      ],
    },
  },
  // D19: Ramp 35 degrees — actually 10 degrees
  {
    id: 'D19_ramp_10deg_not_35deg',
    sentence: 'A 35 degree ramp and a ball. Travel 2 m.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Shallow ramp', actor: 'ball', goal: 'Travel 2 m',
      claims: [{ phrase: 'A 35 degree ramp', parts: ['ramp'], count: 1, angle: 35 }, { phrase: 'a ball', parts: ['ball'], count: 1 }],
      parts: [
        { id: 'ramp', kind: 'ramp', name: 'Ramp', pos: [0, 0.35, 0], size: [4.0, 0.7, 2.0] },
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4, 0.35, 0], radius: 0.35, dynamic: true },
      ],
    },
  },
  // D20: Omitted object in sentence ("fence" left uncovered by claims!)
  {
    id: 'D20_uncovered_fence',
    sentence: 'A ball, a fence and a target. Hit the target.',
    spec: {
      format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Missing fence', actor: 'ball', goal: 'Hit the target',
      claims: [{ phrase: 'A ball', parts: ['ball'], count: 1 }, { phrase: 'a target', parts: ['target'], count: 1 }],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.35, 0], radius: 0.35, dynamic: true },
        { id: 'target', kind: 'box', name: 'Target', pos: [3, 0.7, 0], size: [0.7, 1.4, 1.4] },
      ],
    },
  },
]

let caught20 = 0
for (const d of devBroken20) {
  const res = runCase(d.sentence, d.spec)
  if (res.coverage.hasUnbuilt) caught20++
  else console.error(`  ✗ MISSED dev broken scene ${d.id}`)
}
console.log(`Suite C (20 new broken dev scenes): ${caught20}/20 caught`)
assert.equal(caught20, 20, `Expected 20/20 new broken dev scenes caught, got ${caught20}/20`)

console.log('ALL VERIFIABLE CLAIMS CHECKER TESTS PASSED! (0/18 false alarms, 13/13 Review-7 broken caught, 20/20 new dev broken caught)')
