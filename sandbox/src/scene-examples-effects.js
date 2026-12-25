// One example world for each effect. Every goal is reachable by a single launch.
const base = { format: 'afterimage-scene', version: 1, gravity: 9.81 }

export const EFFECT_SCENES = [
  {
    id: 'rope_wrecker',
    prompt: 'A heavy ball hangs from a beam on a 2 m rope beside a stack of 3 crates. Move at least 2 crates with the ball.',
    spec: {
      ...base, name: 'Ball on a rope and three crates', actor: 'ball', goal: 'Move at least 2 crates with the ball',
      claims: [
        { phrase: 'A heavy ball', parts: ['ball'] },
        { phrase: 'hangs from a beam on a 2 m rope', parts: ['ball'], of: ['beam'] },
        { phrase: 'a stack of 3 crates', parts: ['crate'] },
      ],
      parts: [
        { id: 'post_l', kind: 'box', name: 'Post left', pos: [0, 1.6, -1.4], size: [0.24, 3.2, 0.24], color: '#5d6775' },
        { id: 'post_r', kind: 'box', name: 'Post right', pos: [0, 1.6, 1.4], size: [0.24, 3.2, 0.24], color: '#5d6775' },
        { id: 'beam', kind: 'box', name: 'Beam', pos: [0, 3.3, 0], size: [0.3, 0.2, 3.2], color: '#383e48' },
        { id: 'ball', kind: 'ball', name: 'Heavy ball', place: { relation: 'hanging_from', of: 'beam', length: 2 }, radius: 0.3, dynamic: true, mass: 8, bounce: 0.2, color: '#292b31' },
      ],
      repeats: [
        { kind: 'stack', id: 'crate', count: 3, base: [1.15, 0, 0], gap: 0.002, template: { kind: 'box', name: 'Crate', size: [0.6, 0.45, 0.6], dynamic: true, mass: 0.8, friction: 0.5, color: '#c98f4e' } },
      ],
      assumptions: ['The rope is 2 m long and only pulls. It does not collide with anything.', 'The ball weighs 8 kg.'],
    },
  },
  {
    id: 'snap_rope',
    prompt: 'A 6 kg crate hangs on a weak rope, 5 m from a ball. Snap the rope.',
    spec: {
      ...base, name: 'Snap the rope', actor: 'ball', goal: 'Snap the rope',
      claims: [
        { phrase: 'A 6 kg crate', parts: ['crate'] },
        { phrase: 'hangs on a weak rope', parts: ['crate'], of: ['beam'] },
        { phrase: '5 m from a ball', parts: ['crate'], of: ['ball'] },
      ],
      parts: [
        { id: 'post_l', kind: 'box', name: 'Post left', pos: [2.5, 1.6, -1.2], size: [0.22, 3.2, 0.22], color: '#5d6775' },
        { id: 'post_r', kind: 'box', name: 'Post right', pos: [2.5, 1.6, 1.2], size: [0.22, 3.2, 0.22], color: '#5d6775' },
        { id: 'beam', kind: 'box', name: 'Beam', pos: [2.5, 3.3, 0], size: [0.28, 0.2, 2.7], color: '#383e48' },
        { id: 'crate', kind: 'box', name: 'Crate', place: { relation: 'hanging_from', of: 'beam', length: 1.6, breakForce: 95 }, size: [0.7, 0.7, 0.7], dynamic: true, mass: 6, color: '#c98f4e' },
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-2.5, 0.35, 0], radius: 0.34, dynamic: true, mass: 3, bounce: 0.35, color: '#df3e36' },
      ],
      assumptions: ['The rope holds 95 N. The crate alone pulls with 59 N.', 'The ball weighs 3 kg.'],
    },
  },
  {
    id: 'pool_float',
    prompt: 'A beach ball, a pool of water 1.2 m deep and a wooden crate floating in the pool. Finish floating in the water.',
    spec: {
      ...base, name: 'Pool with a wooden crate', actor: 'ball', goal: 'Finish floating in the water',
      claims: [
        { phrase: 'A beach ball', parts: ['ball'] },
        { phrase: 'a pool of water 1.2 m deep', parts: ['pool'] },
        { phrase: 'a wooden crate floating in the pool', parts: ['crate'], of: ['pool'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Beach ball', pos: [-3.6, 0.31, 0], radius: 0.3, dynamic: true, density: 60, bounce: 0.6, color: '#efbf36' },
        { id: 'crate', kind: 'box', name: 'Wooden crate', pos: [1.6, 1.02, 0.5], size: [0.7, 0.6, 0.7], dynamic: true, density: 600, color: '#c98f4e' },
      ],
      water: [{ id: 'pool', name: 'Pool', center: [1, 0.6, 0], size: [3.6, 1.2, 3], tank: true }],
      assumptions: ['The water is a box volume with buoyancy and drag. It has no waves or splashes.', 'Wood: 600 kg/m³. Beach ball: 60 kg/m³.'],
    },
  },
  {
    id: 'belt_and_pad',
    prompt: 'A conveyor belt runs towards a launch pad, and a ledge stands behind the pad. Hit the launch pad and finish on the ledge.',
    spec: {
      ...base, name: 'Conveyor, launch pad and ledge', actor: 'ball', goal: 'Hit the launch pad and finish on the ledge',
      claims: [
        { phrase: 'A conveyor belt', parts: ['belt'] },
        { phrase: 'runs towards a launch pad', parts: ['belt'], of: ['pad'] },
        { phrase: 'a ledge stands behind the pad', parts: ['ledge'], of: ['pad'] },
      ],
      parts: [
        { id: 'belt', kind: 'box', name: 'Conveyor belt', pos: [-1, 0.25, 0], size: [4, 0.5, 1.4], friction: 0.7, bounce: 0.05, color: '#5d6775' },
        { id: 'shelf', kind: 'box', name: 'Start shelf', pos: [-3.8, 0.25, 0], size: [1.4, 0.5, 1.4], color: '#8a7a68' },
        { id: 'pad', kind: 'box', name: 'Launch pad', pos: [2, 0.1, 0], size: [1.7, 0.2, 1.4], color: '#383e48' },
        { id: 'ledge', kind: 'box', name: 'Ledge', pos: [5.2, 0.7, 0], size: [2.8, 1.4, 1.8], friction: 0.8, bounce: 0.05, color: '#43aa5b' },
        { id: 'stop', kind: 'box', name: 'Back wall', pos: [6.75, 1.2, 0], size: [0.3, 2.4, 1.8], bounce: 0.1, color: '#797c86' },
        { id: 'ball', kind: 'box', name: 'Parcel', pos: [-3.8, 0.702, 0], size: [0.4, 0.4, 0.4], dynamic: true, mass: 1.5, friction: 0.5, bounce: 0.05, color: '#fb782d' },
      ],
      surfaces: [
        { id: 'belt_run', part: 'belt', type: 'conveyor', speed: 2.6, direction: '+x' },
        { id: 'pad_kick', part: 'pad', type: 'bouncy', launchSpeed: 6.6 },
      ],
      assumptions: ['The belt runs at 2.6 m/s.', 'The pad throws anything that lands on it upwards at 6.6 m/s.'],
    },
  },
  {
    id: 'magnet_catch',
    prompt: 'A strong magnet, fixed under a crane arm, behind a wall, and a steel ball. Finish within 80 cm of the magnet without touching the wall.',
    spec: {
      ...base, name: 'Catch the ball with a magnet', actor: 'ball', goal: 'Finish within 80 cm of the magnet without touching the wall',
      claims: [
        { phrase: 'A strong magnet', parts: ['magnet'] },
        { phrase: 'fixed under a crane arm', parts: ['magnet'], of: ['arm'] },
        { phrase: 'behind a wall', parts: ['magnet'], of: ['wall'] },
        { phrase: 'a steel ball', parts: ['ball'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Steel ball', pos: [-4, 0.23, 0], radius: 0.22, dynamic: true, mass: 1, bounce: 0.2, color: '#aeb6c2' },
        { id: 'wall', kind: 'box', name: 'Wall', pos: [-0.8, 0.8, 0], size: [0.3, 1.6, 3], color: '#8a7a68' },
        { id: 'mast', kind: 'box', name: 'Crane mast', pos: [2.6, 1.9, 0], size: [0.3, 3.8, 0.4], color: '#383e48' },
        { id: 'arm', kind: 'box', name: 'Crane arm', pos: [1.75, 3.9, 0], size: [2, 0.2, 0.4], color: '#efbf36' },
        { id: 'magnet', kind: 'cylinder', name: 'Magnet', pos: [1.1, 3.5, 0], radius: 0.4, height: 0.6, bounce: 0.05, color: '#4a63d8' },
      ],
      magnets: [{ id: 'pull', part: 'magnet', strength: 22, range: 2.5, falloff: 'inverse_square' }],
      assumptions: ['The magnet pulls with 22 N at 1 m, falling with the square of the distance, up to 2.5 m. The ball weighs 9.8 N.'],
    },
  },
  {
    id: 'button_gate',
    prompt: 'A button fixed to a post, a gate, a heavy ball at the top of a ramp and five dominoes behind the gate. Pressing the button opens the gate and lets the heavy ball go. Press the button and knock over at least 4 dominoes.',
    spec: {
      ...base, name: 'Button, gate and dominoes', actor: 'ball', goal: 'Press the button and knock over at least 4 dominoes',
      claims: [
        { phrase: 'A button fixed to a post', parts: ['button'], of: ['post'] },
        { phrase: 'a gate', parts: ['gate'] },
        { phrase: 'a heavy ball at the top of a ramp', parts: ['heavy'], of: ['ramp'] },
        { phrase: 'five dominoes behind the gate', parts: ['dom'], of: ['gate'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3.6, 0.26, 2], radius: 0.25, dynamic: true, mass: 1, bounce: 0.4, color: '#df3e36' },
        { id: 'post', kind: 'box', name: 'Button post', pos: [1.5, 0.6, 2], size: [0.4, 1.2, 0.9], color: '#5d6775' },
        { id: 'button', kind: 'box', name: 'Button', pos: [1.249, 0.75, 2], size: [0.1, 0.7, 0.7], color: '#e2463c' },
        { id: 'ramp', kind: 'ramp', name: 'Ramp', pos: [-1.75, 0.9, -0.5], size: [2.7, 1.8, 1.2], friction: 0.5, color: '#efbf36' },
        { id: 'heavy', kind: 'ball', name: 'Heavy ball', pos: [-2.349, 1.844, -0.5], radius: 0.45, dynamic: true, mass: 5, bounce: 0.1, color: '#292b31' },
        { id: 'gate', kind: 'box', name: 'Gate', pos: [0.4, 0.712, -0.5], size: [0.14, 1.4, 1.3], dynamic: true, mass: 6, color: '#4168e0' },
        { id: 'gate_l', kind: 'box', name: 'Gate post left', pos: [0.4, 1.6, -1.3], size: [0.24, 3.2, 0.24], color: '#383e48' },
        { id: 'gate_r', kind: 'box', name: 'Gate post right', pos: [0.4, 1.6, 0.3], size: [0.24, 3.2, 0.24], color: '#383e48' },
      ],
      repeats: [
        { kind: 'row', id: 'dom', count: 5, start: [1.5, 0.4, -0.5], step: [0.6, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.12, 0.8, 0.7], dynamic: true, mass: 0.45, friction: 0.65, color: '#15a79c' } },
      ],
      joints: [{ id: 'gate_slide', type: 'slider', a: 'gate', b: 'gate_l', pivot: [0.4, 0.712, -0.5], axis: [0, 1, 0], limits: [0, 1.7], motor: { speed: 2.5, maxForce: 400, on: false } }],
      triggers: [{ id: 'press', name: 'Button', when: { touch: 'button', by: 'ball' }, do: [{ action: 'open', target: 'gate_slide' }, { action: 'release', target: 'heavy' }] }],
      assumptions: ['The gate weighs 6 kg and its motor lifts it at 2.5 m/s.', 'The heavy ball is held still until the button is pressed.'],
    },
  },
  {
    id: 'tower_guard',
    prompt: 'A tower of 4 blocks on a table, and behind it a bell hanging on a rope. Hit the bell and keep the tower standing for 4 seconds.',
    spec: {
      ...base, name: 'Ring the bell, spare the tower', actor: 'ball', goal: 'Hit the bell and keep the tower standing for 4 seconds',
      claims: [
        { phrase: 'A tower of 4 blocks on a table', parts: ['block'], of: ['tbl.top'] },
        { phrase: 'behind it a bell', parts: ['bell'], of: ['block'] },
        { phrase: 'hanging on a rope', parts: ['bell'], of: ['beam'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-4.5, 0.23, 0], radius: 0.22, dynamic: true, mass: 0.8, bounce: 0.4, color: '#df3e36' },
        { id: 'post_l', kind: 'box', name: 'Post left', pos: [3.4, 1.7, -1.2], size: [0.2, 3.4, 0.2], color: '#5d6775' },
        { id: 'post_r', kind: 'box', name: 'Post right', pos: [3.4, 1.7, 1.2], size: [0.2, 3.4, 0.2], color: '#5d6775' },
        { id: 'beam', kind: 'box', name: 'Beam', pos: [3.4, 3.5, 0], size: [0.24, 0.2, 2.6], color: '#383e48' },
        { id: 'bell', kind: 'cone', name: 'Bell', place: { relation: 'hanging_from', of: 'beam', length: 0.9 }, size: [0.8, 0.8, 0.8], dynamic: true, mass: 3, color: '#efbf36' },
      ],
      groups: [{ id: 'tbl', use: 'table', pos: [0.6, 0, 0], params: { length: 1.4, width: 1.4, height: 0.8 } }],
      repeats: [
        { kind: 'stack', id: 'block', count: 4, onTopOf: 'tbl.top', gap: 0.002, template: { kind: 'box', name: 'Tower block', size: [0.5, 0.35, 0.5], dynamic: true, mass: 0.5, friction: 0.6, color: '#4168e0' } },
      ],
      assumptions: ['Standing means no block drops 10 cm or tips 30 degrees.'],
    },
  },
]
