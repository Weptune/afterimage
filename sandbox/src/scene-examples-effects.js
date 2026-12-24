// One example world for each effect. Every goal is reachable by a single launch.
const base = { format: 'afterimage-scene', version: 1, gravity: 9.81 }

export const EFFECT_SCENES = [
  {
    id: 'rope_wrecker',
    prompt: 'A heavy ball hangs from a beam on a 2 m rope beside a stack of 3 crates. Knock over or move at least 2 crates with the ball.',
    spec: {
      ...base, name: 'Ball on a rope and three crates', actor: 'ball', goal: 'Move at least 2 crates',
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
    prompt: 'A pool of water 1.2 m deep, 3 m from a beach ball and next to a floating wooden crate. Throw the ball into the pool so it ends up floating.',
    spec: {
      ...base, name: 'Pool with a wooden crate', actor: 'ball', goal: 'Finish floating in the water',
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
    prompt: 'A conveyor belt runs towards a launch pad, and a ledge stands behind the pad. Send the ball over the pad and finish on the ledge.',
    spec: {
      ...base, name: 'Conveyor, launch pad and ledge', actor: 'ball', goal: 'Hit the launch pad and finish on the ledge',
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
    prompt: 'A strong magnet hangs from a crane over a wall. Throw the steel ball over the wall so the magnet catches it.',
    spec: {
      ...base, name: 'Catch the ball with a magnet', actor: 'ball', goal: 'Finish within 80 cm of the magnet without touching the wall',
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
]
