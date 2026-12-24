// 16 hand-written scenes from the 25 ordinary-world prompts, authored purely
// in `afterimage-scene` v1 (parts, spatial relations, repeats, first-class
// multi-axis openings, fields, movers, and declarative groups — zero special cases).
// `goal` is the last sentence of `prompt`, word for word, and each check tests what that sentence says.

export const HANDWRITTEN_SCENES = [
  {
    id: 'ramp_stack',
    prompt: 'A ball rolling down a ramp into a stack of boxes. Knock over the stack.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Ramp into stack of boxes',
      actor: 'ball', goal: 'Knock over the stack',
      goal_checks: [
        { kind: 'offSupport', subjects: ['box_2', 'box_3', 'box_4'], support: 'box_1', count: 3, mode: 'at_least', type: 'boxes' },
      ],
      claims: [
        { phrase: 'A ball rolling down a ramp', parts: ['ball'], of: ['ramp'] },
        { phrase: 'a stack of boxes', parts: ['box_1', 'box_2', 'box_3', 'box_4'] },
      ],
      parts: [
        { id: 'ramp', kind: 'ramp', name: 'Ramp', pos: [-2.6, 0.55, 0], size: [3.2, 1.1, 1.8], rot: [0, 0, 0], friction: 0.15, color: '#efbf36' },
        { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-3.9, 1.48, 0], radius: 0.36, dynamic: true, mass: 3.5, bounce: 0.35, color: '#df3e36', expectMotion: true },
      ],
      repeats: [
        { kind: 'stack', id: 'box', count: 4, base: [1.8, 0, 0], gap: 0.004, template: { kind: 'box', name: 'Box', size: [0.85, 0.85, 0.85], dynamic: true, mass: 0.45, friction: 0.45, color: '#4168e0' } },
      ],
    },
  },
  {
    id: 'bowling_lane',
    prompt: 'A bowling lane with ten pins and a heavy ball. Knock over all the pins.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Bowling lane · 10 pins',
      actor: 'bowling_ball', goal: 'Knock over all the pins',
      claims: [
        { phrase: 'A bowling lane', parts: ['lane', 'gutter_l', 'gutter_r'] },
        { phrase: 'ten pins', parts: ['pin'] },
        { phrase: 'a heavy ball', parts: ['bowling_ball'] },
      ],
      assumptions: ['Used upright tall cylinder/domino pins in a 4-row 10-pin triangle rack'],
      parts: [
        { id: 'lane', kind: 'box', name: 'Lane deck', pos: [0, 0.06, 0], size: [12, 0.12, 2.6], friction: 0.08, bounce: 0.1, color: '#d8b684' },
        { id: 'gutter_l', kind: 'box', name: 'Left rail', pos: [0, 0.22, -1.42], size: [12, 0.32, 0.2], color: '#383e48' },
        { id: 'gutter_r', kind: 'box', name: 'Right rail', pos: [0, 0.22, 1.42], size: [12, 0.32, 0.2], color: '#383e48' },
        { id: 'bowling_ball', kind: 'ball', name: 'Heavy ball', place: { relation: 'on_top_of', of: 'lane', offset: [-4.6, 0] }, radius: 0.38, dynamic: true, mass: 7.0, friction: 0.06, bounce: 0.2, color: '#292b31' },
      ],
      repeats: [
        { kind: 'triangle', id: 'pin', rows: 4, apex: [2.8, 0, 0], onTopOf: 'lane', spacingX: 0.56, spacingZ: 0.58, template: { kind: 'domino', name: 'Pin', size: [0.22, 0.9, 0.22], dynamic: true, mass: 0.35, friction: 0.35, bounce: 0.25, color: '#f6f6f3' } },
      ],
    },
  },
  {
    id: 'pool_table',
    prompt: 'A pool table with six balls. Shoot the red ball into the corner pocket.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Pool table · 6 balls',
      actor: 'red_ball', goal: 'Shoot the red ball into the corner pocket',
      claims: [
        { phrase: 'A pool table', parts: ['bed_main', 'bed_front_r', 'base', 'rail_back', 'rail_left', 'rail_right', 'rail_end'] },
        { phrase: 'six balls', parts: ['red_ball', 'rack', 'loose'] },
      ],
      parts: [
        { id: 'bed_main', kind: 'box', name: 'Table bed', pos: [-0.35, 0.90, 0], size: [5.5, 0.16, 3.6], friction: 0.08, bounce: 0.15, color: '#2b7a4b' },
        { id: 'base', kind: 'box', name: 'Table base', pos: [-0.35, 0.41, 0], size: [4.6, 0.82, 2.8], color: '#5b3a29' },
        { id: 'bed_front_r', kind: 'box', name: 'Table bed corner', pos: [2.85, 0.90, -0.45], size: [0.9, 0.16, 2.7], friction: 0.08, bounce: 0.15, color: '#2b7a4b' },
        { id: 'rail_back', kind: 'box', name: 'Back cushion', pos: [-3.22, 1.10, 0], size: [0.24, 0.32, 3.9], bounce: 0.8, color: '#5b3a29' },
        { id: 'rail_left', kind: 'box', name: 'Left cushion', pos: [0.1, 1.10, -1.92], size: [6.8, 0.32, 0.24], bounce: 0.8, color: '#5b3a29' },
        { id: 'rail_right', kind: 'box', name: 'Right cushion', pos: [-0.35, 1.10, 1.92], size: [5.5, 0.32, 0.24], bounce: 0.8, color: '#5b3a29' },
        { id: 'rail_end', kind: 'box', name: 'End cushion', pos: [3.42, 1.10, -0.45], size: [0.24, 0.32, 2.9], bounce: 0.8, color: '#5b3a29' },
        { id: 'red_ball', kind: 'ball', name: 'Red ball', place: { relation: 'on_top_of', of: 'bed_main', offset: [-1.8, 0] }, radius: 0.22, dynamic: true, mass: 0.8, friction: 0.06, bounce: 0.85, color: '#df3e36' },
      ],
      repeats: [
        { kind: 'triangle', id: 'rack', rows: 2, apex: [0.4, 0, -0.35], onTopOf: 'bed_main', spacingX: 0.5, spacingZ: 0.52, template: { kind: 'ball', name: 'Pool ball', radius: 0.22, dynamic: true, mass: 0.8, friction: 0.06, bounce: 0.85, color: '#efbf36' } },
        { kind: 'row', id: 'loose', count: 2, start: [1.4, 0, -0.87], step: [0, 0, 0.52], onTopOf: 'bed_main', template: { kind: 'ball', name: 'Loose ball', radius: 0.22, dynamic: true, mass: 0.8, friction: 0.06, bounce: 0.85, color: '#4168e0' } },
      ],
      openings: [
        { id: 'corner_pocket', name: 'Corner pocket', kind: 'pocket', axis: 1, plane: 0.90, expectedDir: -1, xMin: 2.4, xMax: 3.3, yMin: 0.82, yMax: 0.98, zMin: 0.9, zMax: 1.8, deps: ['bed_main', 'bed_front_r', 'rail_right', 'rail_end'] },
      ],
    },
  },
  {
    id: 'staircase_ball',
    prompt: 'A staircase with a ball at the top. Get the ball to the bottom.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Staircase descent',
      actor: 'ball', goal: 'Get the ball to the bottom',
      goal_checks: [{ kind: 'hit', target: 'bottom_pad' }],
      claims: [
        { phrase: 'A staircase', parts: ['stairs'] },
        { phrase: 'a ball at the top', parts: ['ball'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Top ball', place: { relation: 'at_edge_of', of: 'stairs_step_1', side: '-x', inset: 0.45 }, radius: 0.32, dynamic: true, mass: 1.5, bounce: 0.35, color: '#df3e36' },
        { id: 'bottom_pad', kind: 'box', name: 'Bottom pad', place: { relation: 'next_to', of: 'stairs_step_6', side: '+x', gap: 0.4, alignY: 'ground' }, size: [1.6, 0.14, 2.4], color: '#43aa5b' },
      ],
      repeats: [
        { kind: 'staircase', id: 'stairs', name: 'Step', steps: 6, start: [-3.0, 0, 0], stepWidth: 2.4, stepDepth: 0.95, stepHeight: 0.34, dir: '+x', descending: true },
      ],
    },
  },
  {
    id: 'seesaw_launch',
    prompt: 'A seesaw with a ball on one end, and a heavy box on a ledge. Move the ball by at least 50 cm.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Seesaw launch',
      actor: 'heavy_box', goal: 'Move the ball by at least 50 cm',
      claims: [
        { phrase: 'A seesaw', parts: ['ss', 'stop_l', 'stop_r'] },
        { phrase: 'a ball', parts: ['payload_ball'] },
        { phrase: 'a heavy box', parts: ['heavy_box'] },
        { phrase: 'a ledge', parts: ['shelf'] },
      ],
      parts: [
        { id: 'stop_l', kind: 'box', name: 'Seesaw left stop', pos: [-1.5, 0.14, 0], size: [0.3, 0.28, 1.1], color: '#5d6775' },
        { id: 'stop_r', kind: 'box', name: 'Seesaw right rest', pos: [1.45, 0.319, 0], size: [0.3, 0.638, 1.1], color: '#5d6775' },
        { id: 'shelf', kind: 'box', name: 'Drop ledge', pos: [-2.85, 1.65, 0], size: [1.1, 0.16, 1.2], color: '#5d6775' },
        { id: 'shelf_post', kind: 'box', name: 'Ledge post', pos: [-3.25, 0.785, 0], size: [0.3, 1.57, 1.0], color: '#5d6775' },
        { id: 'payload_ball', kind: 'ball', name: 'Ball', place: { relation: 'at_edge_of', of: 'ss.beam', side: '+x', inset: 0.4 }, radius: 0.3, dynamic: true, mass: 0.4, friction: 0.6, bounce: 0.45, color: '#4168e0' },
        { id: 'heavy_box', kind: 'box', name: 'Heavy box', place: { relation: 'on_top_of', of: 'shelf' }, size: [0.75, 0.75, 0.75], dynamic: true, mass: 8.0, color: '#df3e36' },
      ],
      groups: [
        { id: 'ss', use: 'seesaw', pos: [0, 0, 0], params: { length: 3.8, width: 1.2, height: 0.62 } },
      ],
    },
  },
  {
    id: 'wrecking_tower',
    prompt: 'A tower of 10 blocks and a wrecking ball. Move at least 8 blocks.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Wrecking ball & 10-block tower',
      actor: 'wrecking_ball', goal: 'Move at least 8 blocks',
      assumptions: ['The wrecking ball hangs from a crane made of a beam and two posts'],
      claims: [
        { phrase: 'A tower of 10 blocks', parts: ['blk'] },
        { phrase: 'a wrecking ball', parts: ['wrecking_ball'] },
      ],
      parts: [
        { id: 'gantry', kind: 'box', name: 'Crane beam', pos: [-1.2, 5.2, 0], size: [0.4, 0.35, 3.2], color: '#383e48' },
        { id: 'post_l', kind: 'box', name: 'Crane post L', pos: [-1.2, 2.6, -1.5], size: [0.3, 5.2, 0.3], color: '#5d6775' },
        { id: 'post_r', kind: 'box', name: 'Crane post R', pos: [-1.2, 2.6, 1.5], size: [0.3, 5.2, 0.3], color: '#5d6775' },
        { id: 'wrecking_ball', kind: 'ball', name: 'Wrecking ball', place: { relation: 'attached_by_ball_joint', to: 'gantry', pivot: [-1.2, 5.0, 0], offset: [0, -3.1, 0] }, radius: 0.6, dynamic: true, mass: 12.0, bounce: 0.3, color: '#292b31' },
      ],
      repeats: [
        { kind: 'stack', id: 'blk', count: 10, base: [1.4, 0, 0], gap: 0.002, template: { kind: 'box', name: 'Block', size: [0.95, 0.48, 0.95], dynamic: true, mass: 0.4, friction: 0.6, color: '#4168e0' } },
      ],
    },
  },
  {
    id: 'kitchen_cup',
    prompt: 'A kitchen table with a cup near the edge. Knock the cup off the table.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Kitchen table & cup',
      actor: 'striker', goal: 'Knock the cup off the table',
      goal_checks: [{ kind: 'offSupport', subject: 'cup', support: 'tbl.top' }],
      claims: [
        { phrase: 'A kitchen table', parts: ['tbl'] },
        { phrase: 'a cup', parts: ['cup'] },
      ],
      assumptions: ['No cup size given; used 12 cm diameter × 18 cm tall cylinder'],
      parts: [
        { id: 'cup', kind: 'cylinder', name: 'Cup', place: { relation: 'at_edge_of', of: 'tbl.top', side: '+x', inset: 0.14 }, radius: 0.06, height: 0.18, dynamic: true, mass: 0.25, friction: 0.4, color: '#f6f6f3' },
        { id: 'striker', kind: 'ball', name: 'Launch ball', place: { relation: 'at_edge_of', of: 'tbl.top', side: '-x', inset: 0.25 }, radius: 0.14, dynamic: true, mass: 0.9, bounce: 0.4, color: '#df3e36' },
      ],
      groups: [
        { id: 'tbl', use: 'table', pos: [0, 0, 0], params: { length: 2.2, width: 1.2, height: 0.9 } },
      ],
    },
  },
  {
    id: 'icy_car',
    prompt: 'A car on an icy road, a stop line and a wall. Finish within 1.5 m of the stop line without touching the wall.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Car on icy road',
      actor: 'car', goal: 'Finish within 1.5 m of the stop line without touching the wall',
      claims: [
        { phrase: 'A car', parts: ['car'] },
        { phrase: 'an icy road', parts: ['road'] },
        { phrase: 'a stop line', parts: ['stop_line'] },
        { phrase: 'a wall', parts: ['wall'] },
      ],
      parts: [
        { id: 'road', kind: 'box', name: 'Icy road', pos: [0, 0.05, 0], size: [14, 0.1, 3.6], friction: 0.05, bounce: 0.05, color: '#cde4f2' },
        { id: 'car', kind: 'box', name: 'Car', place: { relation: 'on_top_of', of: 'road', offset: [-5.2, 0] }, size: [1.5, 0.65, 0.95], dynamic: true, mass: 10.0, friction: 0.05, bounce: 0.1, color: '#df3e36' },
        { id: 'stop_line', kind: 'box', name: 'Stop line', place: { relation: 'on_top_of', of: 'road', offset: [3.4, 0], gap: 0.001 }, size: [0.35, 0.02, 3.2], color: '#efbf36' },
        { id: 'wall', kind: 'box', name: 'Wall', place: { relation: 'next_to', of: 'stop_line', side: '+x', gap: 1.4, alignY: 'ground' }, size: [0.45, 2.0, 3.6], color: '#5d6775' },
      ],
    },
  },
  {
    id: 'basketball_hoop',
    prompt: 'A basketball hoop 5 m away and a ball. Throw the ball through the hoop.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Basketball hoop · 5 m',
      actor: 'basketball', goal: 'Throw the ball through the hoop',
      claims: [
        { phrase: 'A basketball hoop 5 m away', parts: ['basket'] },
        { phrase: 'a ball', parts: ['basketball'] },
      ],
      parts: [
        { id: 'basketball', kind: 'ball', name: 'Basketball', pos: [-2.5, 0.25, 0], radius: 0.24, dynamic: true, mass: 0.62, bounce: 0.78, color: '#fb782d' },
      ],
      groups: [
        { id: 'basket', use: 'hoop', pos: [2.5, 0, 0], params: { height: 2.7, rimSize: 0.95 } },
      ],
    },
  },
  {
    id: 'two_rooms',
    prompt: 'Two rooms joined by a doorway, a ball and a target. Hit the target.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Two rooms joined by a doorway',
      actor: 'ball', goal: 'Hit the target',
      claims: [
        { phrase: 'Two rooms joined by a doorway', parts: ['rooms'] },
        { phrase: 'a ball', parts: ['ball'] },
        { phrase: 'a target', parts: ['target'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.8, 0.42, 0], radius: 0.4, dynamic: true, mass: 2.0, bounce: 0.55, color: '#df3e36' },
        { id: 'target', kind: 'box', name: 'Target', pos: [4.8, 0.78, 0], size: [0.7, 1.56, 1.56], color: '#4168e0' },
      ],
      groups: [
        { id: 'rooms', use: 'room', pos: [0, 0, 0], params: { length: 14, width: 6.2, partitions: [{ x: 0, doorZ: 0, doorWidth: 2.3 }] } },
      ],
    },
  },
  {
    id: 'trampoline_platform',
    prompt: 'A ball and a trampoline, with a target on a high platform. Hit the target.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Trampoline to high platform',
      actor: 'ball', goal: 'Hit the target',
      claims: [
        { phrase: 'A ball', parts: ['ball'] },
        { phrase: 'a trampoline', parts: ['tramp'] },
        { phrase: 'a target', parts: ['target'] },
        { phrase: 'a high platform', parts: ['platform'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.2, 0.42, 0], radius: 0.4, dynamic: true, mass: 1.4, bounce: 0.92, color: '#df3e36' },
        { id: 'platform', kind: 'box', name: 'High platform', pos: [4.2, 2.2, 0], size: [2.4, 0.3, 2.8], color: '#5d6775' },
        { id: 'platform_post', kind: 'box', name: 'Platform post', pos: [4.6, 1.025, 0], size: [0.4, 2.05, 0.4], color: '#383e48' },
        { id: 'target', kind: 'box', name: 'Target', place: { relation: 'on_top_of', of: 'platform' }, size: [0.8, 1.4, 1.4], color: '#4168e0' },
      ],
      groups: [
        { id: 'tramp', use: 'trampoline', pos: [-0.2, 0, 0], params: { width: 2.6, length: 2.6, boostY: 28 } },
      ],
    },
  },
  {
    id: 'pendulum_dominoes',
    prompt: 'A pendulum hitting a row of 5 dominoes. Knock over all the dominoes.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Pendulum & 5 dominoes',
      actor: 'ball', goal: 'Knock over all the dominoes',
      goal_checks: [
        { kind: 'topple', targets: ['dom_1', 'dom_2', 'dom_3', 'dom_4', 'dom_5'], count: 5, mode: 'at_least', value: 60, type: 'dominoes' },
        { kind: 'chain', via: 'pend.paddle', targets: ['dom_1', 'dom_2', 'dom_3', 'dom_4', 'dom_5'], type: 'dominoes' },
      ],
      claims: [
        { phrase: 'A pendulum', parts: ['pend'] },
        { phrase: 'a row of 5 dominoes', parts: ['dom_1', 'dom_2', 'dom_3', 'dom_4', 'dom_5'] },
      ],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.4, 0.52, 0], radius: 0.5, dynamic: true, mass: 2.5, bounce: 0.45, color: '#df3e36' },
      ],
      groups: [
        { id: 'pend', use: 'pendulum', pos: [-0.6, 0, 0] },
      ],
      repeats: [
        { kind: 'row', id: 'dom', count: 5, start: [0.82, 0.72, 0], step: [0.56, 0, 0], template: { kind: 'domino', name: 'Domino', size: [0.18, 1.42, 0.86], dynamic: true, mass: 0.48, friction: 0.72, bounce: 0.05, color: '#15a79c' } },
      ],
    },
  },
  {
    id: 'football_pitch',
    prompt: 'A football pitch with a goal and a goalkeeper. Score a goal without touching the goalkeeper.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Football pitch · goal & goalkeeper',
      actor: 'football', goal: 'Score a goal without touching the goalkeeper',
      claims: [
        { phrase: 'A football pitch', parts: ['pitch'] },
        { phrase: 'a goal', parts: ['gf'] },
        { phrase: 'a goalkeeper', parts: ['keeper'] },
      ],
      parts: [
        { id: 'pitch', kind: 'box', name: 'Pitch', pos: [0, 0.04, 0], size: [14, 0.08, 9], friction: 0.32, bounce: 0.25, color: '#4b9b57' },
        { id: 'football', kind: 'ball', name: 'Football', place: { relation: 'on_top_of', of: 'pitch', offset: [-4.6, 0] }, radius: 0.28, dynamic: true, mass: 0.45, bounce: 0.72, color: '#f6f6f3' },
        { id: 'keeper', kind: 'box', name: 'Goalkeeper', place: { relation: 'on_top_of', of: 'pitch', offset: [3.2, 0] }, size: [0.45, 1.5, 0.9], dynamic: true, mass: 6.0, friction: 0.02, color: '#df3e36' },
      ],
      groups: [
        { id: 'gf', use: 'goal_frame', pos: [4.6, 0.08, 0], params: { width: 4.4, height: 2.2, depth: 1.2 } },
      ],
      movers: [
        { type: 'patrol', body: 'keeper', axis: 'z', origin: 0, amplitude: 1.5, frequency: 0.5, phase: 0, limit: 45 },
      ],
    },
  },
  {
    id: 'long_tunnel',
    prompt: 'A long tunnel with a ball and a target at the end. Hit the target.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Long tunnel',
      actor: 'ball', goal: 'Hit the target',
      claims: [
        { phrase: 'A long tunnel', parts: ['tun_l', 'tun_r', 'tun_roof'] },
        { phrase: 'a ball', parts: ['ball'] },
        { phrase: 'a target', parts: ['target'] },
      ],
      parts: [
        { id: 'tun_l', kind: 'box', name: 'Tunnel wall L', pos: [0, 1.2, -1.7], size: [8.4, 2.4, 0.28], bounce: 0.65, color: '#5d6775' },
        { id: 'tun_r', kind: 'box', name: 'Tunnel wall R', pos: [0, 1.2, 1.7], size: [8.4, 2.4, 0.28], bounce: 0.65, color: '#5d6775' },
        { id: 'tun_roof', kind: 'box', name: 'Tunnel roof', pos: [0, 2.54, 0], size: [8.4, 0.28, 3.68], color: '#383e48' },
        { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-5.8, 0.46, 0], radius: 0.44, dynamic: true, mass: 2.0, bounce: 0.55, color: '#df3e36' },
        { id: 'target', kind: 'box', name: 'Target', pos: [5.8, 0.8, 0], size: [0.7, 1.6, 1.8], color: '#4168e0' },
      ],
      openings: [
        { id: 'tunnel', name: 'Tunnel', kind: 'tunnel', axis: 0, plane: 0, xMin: -4.2, xMax: 4.2, yMin: 0, yMax: 2.4, zMin: -1.56, zMax: 1.56, wallTop: 2.68, deps: ['tun_l', 'tun_r', 'tun_roof'] },
      ],
    },
  },
  {
    id: 'pinball_bumpers',
    prompt: 'A pinball table with three bumpers. Hit all the bumpers.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Pinball table · 3 bumpers',
      actor: 'pinball', goal: 'Hit all the bumpers',
      claims: [
        { phrase: 'A pinball table', parts: ['playfield', 'wall_l', 'wall_r', 'wall_top', 'wall_bot'] },
        { phrase: 'three bumpers', parts: ['bumper_1', 'bumper_2', 'bumper_3'] },
      ],
      parts: [
        { id: 'playfield', kind: 'box', name: 'Pinball table', pos: [0, 0.06, 0], size: [7.6, 0.12, 4.4], friction: 0.04, bounce: 0.2, color: '#293241' },
        { id: 'wall_l', kind: 'box', name: 'Left rail', pos: [0, 0.4, -2.32], size: [7.8, 0.68, 0.24], bounce: 0.85, color: '#3d5a80' },
        { id: 'wall_r', kind: 'box', name: 'Right rail', pos: [0, 0.4, 2.32], size: [7.8, 0.68, 0.24], bounce: 0.85, color: '#3d5a80' },
        { id: 'wall_top', kind: 'box', name: 'Top rail', pos: [3.92, 0.4, 0], size: [0.24, 0.68, 4.88], bounce: 0.85, color: '#3d5a80' },
        { id: 'wall_bot', kind: 'box', name: 'Bottom rail', pos: [-3.92, 0.4, 0], size: [0.24, 0.68, 4.88], bounce: 0.85, color: '#3d5a80' },
        { id: 'bumper_1', kind: 'cylinder', name: 'Bumper 1', place: { relation: 'on_top_of', of: 'playfield', offset: [0.4, -0.9] }, radius: 0.45, height: 0.55, bounce: 0.95, color: '#efbf36' },
        { id: 'bumper_2', kind: 'cylinder', name: 'Bumper 2', place: { relation: 'on_top_of', of: 'playfield', offset: [0.4, 0.9] }, radius: 0.45, height: 0.55, bounce: 0.95, color: '#e9539d' },
        { id: 'bumper_3', kind: 'cylinder', name: 'Bumper 3', place: { relation: 'on_top_of', of: 'playfield', offset: [2.1, 0] }, radius: 0.45, height: 0.55, bounce: 0.95, color: '#15a79c' },
        { id: 'pinball', kind: 'ball', name: 'Pinball', place: { relation: 'on_top_of', of: 'playfield', offset: [-2.8, 0] }, radius: 0.24, dynamic: true, mass: 0.8, friction: 0.03, bounce: 0.92, color: '#f6f6f3' },
      ],
    },
  },
  {
    id: 'moving_walls',
    prompt: 'A ball, two moving walls and a target. Hit the target without touching the walls.',
    spec: {
      format: 'afterimage-scene', version: 1, name: 'Two moving walls',
      actor: 'ball', goal: 'Hit the target without touching the walls',
      claims: [
        { phrase: 'A ball', parts: ['ball'] },
        { phrase: 'two moving walls', parts: ['wall_1', 'wall_2'] },
        { phrase: 'a target', parts: ['target'] },
      ],
      parts: [
        { id: 'wall_1', kind: 'box', name: 'Moving wall 1', pos: [-0.8, 0.72, 0], size: [0.4, 1.4, 1.6], dynamic: true, mass: 8, friction: 0.02, color: '#df3e36' },
        { id: 'wall_2', kind: 'box', name: 'Moving wall 2', pos: [1.8, 0.72, 0], size: [0.4, 1.4, 1.6], dynamic: true, mass: 8, friction: 0.02, color: '#fb782d' },
        { id: 'ball', kind: 'ball', name: 'Launch ball', pos: [-4.6, 0.46, 0], radius: 0.44, dynamic: true, mass: 2.0, bounce: 0.5, color: '#4168e0' },
        { id: 'target', kind: 'box', name: 'Target', pos: [5.2, 0.8, 0], size: [0.7, 1.6, 1.6], color: '#43aa5b' },
      ],
      movers: [
        { type: 'patrol', body: 'wall_1', axis: 'z', origin: 0, amplitude: 2.0, frequency: 0.45, phase: 0, limit: 48 },
        { type: 'patrol', body: 'wall_2', axis: 'z', origin: 0, amplitude: 2.0, frequency: 0.45, phase: 3.1416, limit: 48 },
      ],
    },
  },
]
