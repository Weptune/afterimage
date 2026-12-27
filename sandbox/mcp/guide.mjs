// What an assistant needs to write a scene. The rules come from src/scene-writers.js, so the
// app's copy-and-paste prompt and this server cannot drift apart. The rest fills in what they leave out.
import { LOCAL_MODEL_SYSTEM_PROMPT, GOAL_CHECKS_REFERENCE, CLAIMS_REFERENCE, MECHANISMS_REFERENCE, UNSUPPORTED_RULES } from '../src/scene-writers.js'
import { BUILTIN_GROUPS } from '../src/scene-groups.js'
import { LIMITS } from '../engine.mjs'

const RULES = LOCAL_MODEL_SYSTEM_PROMPT.slice(
  LOCAL_MODEL_SYSTEM_PROMPT.indexOf('CRITICAL RULES:'), LOCAL_MODEL_SYSTEM_PROMPT.indexOf(GOAL_CHECKS_REFERENCE)).trim()

const COORDINATES = `Coordinates and units
- Metres, kilograms, seconds, degrees. Y is up, the floor's top is y=0. The usual launch direction is +x. z is sideways.
- "pos" is the CENTRE of a part. A box of height 1 resting on the floor has pos y = 0.5. "size" is the full [x, y, z] length.
- Parts are fixed unless "dynamic": true. Everything the goal wants moved, toppled or launched must be dynamic.
- friction 0 to 1, bounce 0 to 1, mass 0.01 to 200. cylinder and cone: use radius and height, or a size with equal x and z.
- A domino is thin in x and falls along x. A ramp is high at its -x end and slopes down towards +x. Turn it round with "rot": [0, 180, 0].
- The actor is launched from rest at its position by giving it one velocity. Leave open space around it. Put it at the -x side, a few metres before what it must hit.
- Goals are judged 4 seconds after the launch, later if a deadline needs it or you pass "seconds". Keep distances short enough: under 15 m or so.

Placement ("place" instead of "pos"; the height is worked out for you)
- {"relation":"on_top_of","of":"table.top","offset":[x,z]}   offset is from the centre of the support
- {"relation":"at_edge_of","of":"shelf","side":"+x","inset":0.2,"along":0}
- {"relation":"next_to","of":"wall","side":"-x","gap":0.3,"alignY":"ground|center|top"}
- {"relation":"between","a":"ball","b":"crate","t":0.5}   stands on the floor
- {"relation":"inside","of":"box","offset":[x,y,z]}, {"relation":"attached_by_hinge","to":"post","pivot":[x,y,z],"axis":[0,1,0]}, {"relation":"attached_by_ball_joint","to":"beam","pivot":[x,y,z],"offset":[0,-2,0]}

Repeats make parts named <id>_1, <id>_2, ...  Do not list those parts again.
- row {count, start:[x,y,z], step:[x,y,z]}; stack {count, base:[x,y,z]} (base y is the surface it stands on); ring {count, center, radius, faceCenter}; grid {rows, cols, origin, stepX, stepZ}; triangle {rows, apex, spacingX, spacingZ}; row, grid and triangle also take "onTopOf": "<part id>" (heights follow the support, x and z are then offsets from its centre)
- staircase {id, steps, start, stepWidth, stepDepth, stepHeight, dir:"+x", descending:true} makes <id>_step_1, ...

Joints: the two jointed parts may overlap. A hanging part needs its pivot at the support, straight above it, so that it rests. A seesaw tips under any weight: put a fixed box under the loaded end, its top at params.height + 0.015.`

function groupNotes() {
  const lines = Object.entries(BUILTIN_GROUPS).map(([name, expand]) => {
    const params = new Set()
    const made = expand(new Proxy({}, { get: (_, k) => { if (typeof k === 'string') params.add(k) } }))
    const kids = made.parts.map(p => p.id + (p.dynamic ? '*' : ''))
    const holes = (made.openings ?? []).map(o => o.id)
    return `- ${name}: params ${[...params].filter(p => !/color/i.test(p)).join(', ')}. Parts ${kids.join(', ')}.${holes.length ? ` Opening ${holes.join(', ')}.` : ''}`
  })
  return `Built-in groups: {"id":"tbl","use":"table","pos":[0,0,0],"params":{"height":0.8}}. Refer to pieces as tbl.top and openings as hoop.hoop_opening. * marks a piece that moves. Give a group an id that differs from its params.name (id "bkt", name "Bucket"), or claims about it see only its opening.\n${lines.join('\n')}`
}

const CLAIM_TIPS = `More about claims
- Cover every word and number of the scene sentence (the part before the goal). Small words such as "a", "with" and "on" need no claim. The goal sentence needs none.
- "phrase" must be copied exactly from the sentence. Phrases may overlap.
- parts may name one part, a repeat ("dom" means dom_1, dom_2, ...) or a group ("tbl" counts as 1).
- size: {"axis":"x|y|z","value":metres}. distance: {"from":"ball","value":metres}, centre to centre or gap to gap. angle: degrees, a ramp's slope is atan(height / length). mass: kg. gravity: m/s2. wind: true. opening: "<opening id>".
- "behind X" means further from the launched object than X. "in front of X" means nearer to it. "between" needs "of": [a, b].`

export const EXAMPLES = [
  {
    sentence: 'A ball, a 1 m high fence and a crate 6 m away. Hit the crate without touching the fence.',
    scene: {
      format: 'afterimage-scene', version: 1, name: 'Crate behind a fence', gravity: 9.81, actor: 'ball', goal: 'Hit the crate without touching the fence',
      claims: [
        { phrase: 'A ball', parts: ['ball'] },
        { phrase: 'a 1 m high fence', parts: ['fence'], size: { axis: 'y', value: 1 } },
        { phrase: 'a crate 6 m away', parts: ['crate'], distance: { from: 'ball', value: 6 } },
      ],
      assumptions: ['Ball 60 cm wide, 1 kg', 'Crate 1 m, 3 kg', 'Fence halfway'],
      parts: [
        { id: 'ball', kind: 'ball', name: 'Ball', pos: [-3, 0.3, 0], radius: 0.3, dynamic: true, mass: 1, color: '#df3e36' },
        { id: 'fence', kind: 'box', name: 'Fence', pos: [0, 0.5, 0], size: [0.2, 1, 3], color: '#efbf36' },
        { id: 'crate', kind: 'box', name: 'Crate', pos: [3, 0.5, 0], size: [1, 1, 1], dynamic: true, mass: 3, color: '#4168e0' },
      ],
    },
  },
  {
    sentence: 'A marble at one end of a table and three cups standing on the other end. Knock exactly one cup off the table.',
    scene: {
      format: 'afterimage-scene', version: 1, name: 'Three cups on a table', actor: 'marble', goal: 'Knock exactly one cup off the table',
      goal_checks: [{ kind: 'offSupport', subjects: ['cup_1', 'cup_2', 'cup_3'], support: 'tbl.top', count: 1, mode: 'exact', type: 'cups' }],
      claims: [
        { phrase: 'A marble at one end of a table', parts: ['marble'], relation: 'on', of: 'tbl.top' },
        { phrase: 'a table', parts: ['tbl'] },
        { phrase: 'three cups standing on the other end', parts: ['cup'], count: 3, relation: 'on', of: 'tbl.top' },
      ],
      assumptions: ['Table 2.2 m long, 80 cm high', 'Cups 16 cm tall, 200 g', 'Marble 10 cm wide'],
      parts: [{ id: 'marble', kind: 'ball', name: 'Marble', place: { relation: 'at_edge_of', of: 'tbl.top', side: '-x', inset: 0.2 }, radius: 0.05, dynamic: true, mass: 0.3, color: '#df3e36' }],
      groups: [{ id: 'tbl', use: 'table', pos: [0, 0, 0], params: { length: 2.2, width: 1.2, height: 0.8, name: 'Table' } }],
      repeats: [{ kind: 'row', id: 'cup', count: 3, onTopOf: 'tbl.top', start: [0.95, 0, -0.35], step: [0, 0, 0.35], template: { kind: 'cylinder', name: 'Cup', radius: 0.05, height: 0.16, dynamic: true, mass: 0.2, color: '#f6f6f3' } }],
    },
  },
]
const examples = EXAMPLES.map(e => `Sentence: "${e.sentence}"\nScene: ${JSON.stringify(e.scene)}`).join('\n\n')

const CANNOT = `Not simulated: ${UNSUPPORTED_RULES.map(r => r.reason.replace(/^Unsupported: /, '').replace(/ (?:are|is) not supported.*$/, '')).join('; ')}. If the user asks for one, say so. Do not build a stand-in without their agreement.
Limits: ${LIMITS.bodies} parts, ${LIMITS.sentence} characters in a sentence, one launched object, no files or links.`

export const TOPICS = {
  scene: { title: 'Scene format', about: 'Root fields, units, placement, repeats, groups, two complete examples', text: () => [RULES, COORDINATES, groupNotes(), CANNOT, 'Two complete scenes that pass every check\n' + examples].join('\n\n') },
  goal_checks: { title: 'Goal checks', about: 'Every test a goal can be turned into', text: () => GOAL_CHECKS_REFERENCE + '\n\nLeave goal_checks out for plain goals such as "Hit the crate", "Hit the crate without touching the fence" or "Knock over all the dominoes". Afterimage reads those itself. If it cannot read a goal, build_world says so and you add goal_checks. "goal" stays the user\'s exact words either way.' },
  mechanisms: { title: 'Mechanisms', about: 'Examples for joints, wind, movers, openings and placement', text: () => MECHANISMS_REFERENCE + '\n\n' + groupNotes() },
  claims: { title: 'Claims rules', about: 'How each phrase of the sentence is measured in the built scene', text: () => CLAIMS_REFERENCE + '\n\n' + CLAIM_TIPS },
}
export const everything = () => ['scene', 'claims', 'goal_checks', 'mechanisms'].map(k => '# ' + TOPICS[k].title + '\n' + (k === 'mechanisms' ? MECHANISMS_REFERENCE : TOPICS[k].text())).join('\n\n')

export const INSTRUCTIONS = `Afterimage builds small rigid-body worlds, checks them against the user's sentence, searches for a launch that meets the goal, and shows what one change does.
Order of work: get_format once, then build_world with the user's exact sentence and your scene, repair until ready, then find_launch (plan_pushes if one launch cannot reach the goal, as in a maze), then what_if or find_flip, and open_in_app when the user wants to see it.
When the user gives a 3D model file instead of a description, start with open_model.
When the user has a video of something moving, start with learn_from_video. When they measured what really happened in a world, use learn_from_recording.
Rules:
1. Pass the user's sentence word for word. Never shorten, correct or complete it. If it has no goal, ask the user for one.
2. Never change the goal to make it easier. Repair the scene, not the request. If it cannot be done, say so.
3. Tell the user what you assumed (sizes, masses, positions) and which goal check was used.
4. A launch is a result only if it works at 120, 240 and 480 Hz. When the three timesteps disagree, say that the answer depends on the timestep and should not be trusted.
5. Report failures and misses as they are. "Not found" means not found in the launches tried, not impossible.`
