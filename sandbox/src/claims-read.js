// Reads the user's scene sentence into things that can be measured. Nothing the assistant wrote is used here.
// Words that are not understood come back in `unread`, so the user can be told they were not checked.

const S = (kinds, min, max, words, more = {}) => words.split(' ').map(w => [w, { kinds: kinds.split(' '), min, max, ...more }])
const BOXY = 'Box Domino', ROUND = 'Cylinder', ANY = 'Ball Box Cylinder Cone Domino'
// noun -> shapes it may be drawn as, and the smallest and largest believable size in metres.
// many: may be built from several parts. flat: things rest on it. open: needs an opening. joint: needs a joint.
export const NOUNS = new Map([
  ...S('Ball', .04, 6, 'ball sphere marble football basketball baseball bowlingball pinball globe pearl orb'),
  ...S('Ball Cylinder Box Domino', .04, 4, 'stone rock boulder puck disc disk coin'),
  ...S('Box', .1, 6, 'crate cube block brick box chest package parcel carton suitcase safe weight', { flat: true }),
  ...S(BOXY, .1, 4, 'domino book tile'),
  ...S('Box Ramp', .5, 14, 'car truck van bus', { many: true, flat: true }),
  ...S('Box Ramp', .3, 14, 'sled cart sofa couch settee bed wardrobe fridge cabinet', { many: true, flat: true }),
  ...S('Box Cylinder Domino', .5, 4, 'goalkeeper goalie keeper defender person player robot guard', { many: true, upright: true }),
  ...S('Cylinder Box Domino Cone', .1, 4, 'pin skittle bottle', { upright: true }),
  ...S('Cylinder Box', .2, 30, 'pillar column post pole mast', { upright: true, flat: true }),
  ...S('Cylinder Box', .2, 30, 'tower', { flat: true, many: true }),
  ...S(ROUND, .05, 6, 'cylinder can barrel drum log pipe tube cup mug glass', { flat: true }),
  ...S('Cylinder Box Ball', .1, 4, 'bumper peg button'),
  ...S('Cylinder Box Ball Domino', .1, 8, 'target'),
  ...S('Cone', .1, 5, 'cone'),
  ...S('Cylinder Box', .05, 3, 'plate tray saucer dish', { flat: true, many: true }),
  ...S('Ramp Box', .4, 60, 'ramp slope hill incline wedge slide', { many: true, slope: true, flat: true }),
  ...S('Box', .3, 60, 'wall barrier fence panel divider screen barricade net', { flat: true, wall: true }),
  ...S('Box Cylinder', .3, 6, 'hurdle obstacle', { many: true }),
  ...S('Box Cylinder', .4, 40, 'plank board beam girder ladder rail log', { long: true, flat: true }),
  ...S('Box Cylinder', .2, 6, 'chair stool', { flat: true, many: true }),
  ...S('Box Cylinder', .4, 60, 'platform stage ledge shelf counter step pedestal bench plinth', { flat: true }),
  ...S('Box', .6, 200, 'floor ice road lane pitch street track path rink field court runway deck playfield bridge', { flat: true, level: true, many: true }),
  ...S('Box Cylinder', .5, 20, 'table desk', { flat: true, many: true }),
  ...S('Box', .1, 60, 'line strip stripe mat rug carpet doormat', { flat: true }),
  ...S('Box', .1, 10, 'door gate flap hatch', { many: true }),
  ...S('Box Ramp', .5, 40, 'staircase stair stairway', { many: true, flat: true, steps: true }),
  ...S('Box Cylinder', .5, 30, 'seesaw', { many: true, joint: true, flat: true }),
  ...S('Box Cylinder Ball', .2, 30, 'pendulum windmill turnstile', { many: true, joint: true }),
  ...S('Box Cylinder', .3, 60, 'hoop goal tunnel arch archway doorway pocket slot letterbox window opening', { many: true, open: true }),
  ...S('Box Cylinder', .1, 60, 'bucket bin basket container bowl pen cage', { many: true, hollow: true }),
  ...S('Box Cylinder', .8, 200, 'room corridor maze hallway house arena', { many: true, hollow: true }),
  ...S('Box Cylinder', .3, 10, 'trampoline', { many: true, springy: true, flat: true }),
  // Everyday things. A plain shape stands in for them, so only the name, the size and the place are measured.
  ...S('Ball', .04, 3, 'cannonball beachball', { stand: true }),
  ...S(ANY, .03, 8, 'lamp lantern bell gong vase candle goblet statue trophy anvil cake apple egg hat bag sack sign cliff buoy matchbox pot jar jug kettle lid gift urn clock mirror radio television laptop piano keg toolbox gnome snowman duck flag beacon doll helmet lunchbox bucketlid cannon loaf melon pumpkin coconut lemon turnip cork iceberg wreath cushion switch lever bracket dice die skull shield barbell dumbbell basin birdhouse bollard bust candlestick chandelier crown figurine fountain hammer haystack heater hydrant jewel kennel ladle letter mailbox mallet mushroom nest pear pawn pear pillow plant potato printer rattle rug satellite scarecrow sculpture shoe snail speaker sponge stump teapot tent tomato totem tub turret umbrella wagon whistle wok lunchbox parasol sandcastle signpost postbox branch trolley cactus parrot cabin doghouse barbecue bathtub birdcage boot bowtie broom canister chessboard dummy easel feather guitar igloo kayak kite microphone moose mummy owl paddle penguin pig pine puppet rooster saddle sail seal sheep shovel skateboard spade speedboat squirrel surfboard tablet teddy toaster toadstool totempole tortoise tripod tulip turtle violin wheelbarrow wreck yacht zebra bear cat dog cow horse rabbit bird', { stand: true }),
  ...S(ANY, .1, 30, 'raft boat ship canoe tree cliff', { stand: true, flat: true }),
  ...S('Box', .1, 8, 'pallet cupboard bookcase drawer', { flat: true }),
  ...S('Box Cylinder', .2, 40, 'pad springboard', { flat: true }),
  ...S('Box', .3, 80, 'belt conveyor', { flat: true, many: true, level: true }),
  ...S('Box Cylinder', .01, 60, 'gap', { many: true, open: true, gap: true }),
])
// Working parts that a plain box only pretends to be. Real ones leave an entry in the world's systems.
export const DEVICES = new Map(Object.entries({
  rope: /rope|chain|distance/, string: /rope|chain|distance/, cord: /rope|chain|distance/, cable: /rope|chain|distance/, chain: /rope|chain|distance/,
  spring: /spring/, bungee: /spring|rope/, magnet: /magnet/, conveyor: /conveyor|belt/, belt: /conveyor|belt/, water: /water|fluid|buoy/, pool: /water|fluid|buoy/, lake: /water|fluid|buoy/, pond: /water/, river: /water/, sea: /water/, ocean: /water/, stream: /water/,
  motor: /motor/, engine: /motor|thrust/, fan: /acceleration|wind/, rocket: /thrust|motor/, hinge: /hinge/, joint: /hinge|spherical|slider|fixed/, pivot: /hinge|spherical/, trigger: /trigger|sensor/, portal: /portal/, explosive: /blast|explo/, bomb: /blast|explo/,
}))
// What a device word asks for in the world's systems.
export const DEVICE_FAMILY = new Map(Object.entries({ rope: 'rope', string: 'rope', cord: 'rope', cable: 'rope', chain: 'rope', spring: 'spring', bungee: 'spring', water: 'water', pool: 'water', lake: 'water', pond: 'water', river: 'water', sea: 'water', ocean: 'water', stream: 'water', tank: 'water', magnet: 'magnet', conveyor: 'belt', belt: 'belt' }))
const SAME = [
  'ball sphere marble football basketball baseball pinball globe orb puck', 'box crate cube block brick package parcel carton chest', 'stone rock boulder',
  'cylinder barrel drum can log pipe tube', 'cup mug glass', 'pillar column post pole mast', 'pin skittle bottle', 'plate dish saucer tray', 'plank board beam girder seesaw',
  'ramp slope hill incline wedge slide', 'wall barrier fence panel divider screen barricade hurdle', 'platform shelf ledge stage table desk counter step pedestal bench plinth',
  'sofa couch settee', 'goalkeeper goalie keeper defender', 'road street track path lane deck bridge', 'staircase stair stairway step', 'car truck van bus',
  'hoop basket rim backboard', 'goal net', 'door gate flap hatch', 'arch archway', 'bucket bin container', 'room corridor maze hallway arena wall', 'bumper peg',
  'field pitch court', 'table playfield bed', 'tunnel wall roof', 'person player', 'windmill blade', 'pendulum paddle bob', 'slot letterbox window opening hole', 'tower gantry', 'ladder', 'ball cannonball beachball', 'vase pot urn jar jug', 'goblet cup', 'raft boat ship canoe', 'bell gong', 'lamp lantern', 'gap opening slot', 'pad trampoline', 'tyre tire wheel', 'pool pond lake tank water',
].map(s => new Set(s.split(' ')))
export const sameNoun = (a, b) => a === b || SAME.some(g => g.has(a) && g.has(b))

const NUM = Object.assign(Object.create(null), Object.fromEntries('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(' ').map((w, i) => [w, i])),
  { thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90, hundred: 100, both: 2, twin: 2 })
export const COLOURS = new Set('red orange yellow green teal blue purple pink black gray grey white'.split(' '))
export const QUALITIES = new Set('tall high low short long wide narrow thin thick heavy light small tiny little large big huge giant icy slippery bouncy sticky steep fixed static movable dynamic upright'.split(' '))
const MOTION = Object.assign(Object.create(null), {
  hanging: 'hanging', hangs: 'hanging', hang: 'hanging', hung: 'hanging', suspended: 'hanging', dangling: 'hanging', dangles: 'hanging', dangle: 'hanging', patrols: 'moving', patrol: 'moving', slides: 'moving', shuttles: 'moving', glides: 'moving', gliding: 'moving', float: 'floating', drifting: 'floating', drifts: 'floating', hovers: 'floating', hovering: 'floating', swing: 'swinging', spin: 'spinning', roll: 'rolling', move: 'moving', slide: null,
  swinging: 'swinging', swings: 'swinging', hinged: 'swinging', moving: 'moving', moves: 'moving', travelling: 'moving', sliding: 'moving', patrolling: 'moving', oscillating: 'moving',
  spinning: 'spinning', spins: 'spinning', rotating: 'spinning', rolling: 'rolling', rolls: 'rolling', falling: 'falling', falls: 'falling', dropping: 'falling', flying: 'moving',
  floating: 'floating', floats: 'floating', leaning: 'leaning', leans: 'leaning', tilted: 'tilted', sloped: 'tilted', slanted: 'tilted', angled: 'tilted', inclined: 'tilted', stacked: 'stacked', piled: 'stacked',
})
// Verbs that only say something is there.
const POSE = new Set('sitting sits standing stands resting rests lying lies balanced balancing perched placed positioned located set mounted laid parked waiting waits wait held kept riding rides seated leans rested stood stand sit rest lie ride rides balance balances centred centered beached nestled hidden propped starts travels travelling'.split(' '))
const ARRANGE = Object.assign(Object.create(null), { stack: 'stack', pile: 'stack', tower: 'stack', column: 'stack', row: 'row', line: 'row', queue: 'row', chain: 'row', ring: 'ring', circle: 'ring', grid: 'grid', triangle: 'triangle', rack: 'triangle', pyramid: 'pyramid' })
const LOOSE = new Set('set group bunch collection cluster number series team flight pack box'.split(' '))
const CONNECT = new Set(('a an the and or but with of in on at to from by for is are was were be been being has have had there here it its them they their this that these those which who where so as than then '
  + 'just very also build make create place put add scene world setup each some any all every do does can could will should must want get please me i we you now both picture imagine suppose think say consider something thing things it\'s have see while whose starts start ends finally freely together exactly roughly approximately about halfway somewhere when whenever mum dad someone somebody us my your our nothing anything set needs has just slightly simply only either').split(' '))
const GLUE = new Set('kitchen bowling pool pinball snooker basketball football wrecking dining coffee tennis hockey crane garden ice tin curling conveyor launch starting office garden picnic soccer billiard toy cargo shipping traffic demolition golf cue stop finish'.split(' '))
// Nouns about place or measure, never objects of their own.
const ABSTRACT = new Set('top bottom edge end side middle centre center front back foot left right distance height width length depth size radius diameter mass weight angle degree gravity air way space section gap surface launch shape corner time second kind part square pattern pair arrangement start beginning half rest row line meter metre foot inch pound gram kilogram newton moment time while bit lot way other one it them further farther ground height'.split(' '))
const RELATIONS = new Map(Object.entries({
  'on top of': 'on', 'on': 'on', 'onto': null, 'upon': 'on', 'in front of': 'in_front_of', 'ahead of': 'in_front_of', 'before': 'in_front_of', 'behind': 'behind', 'beyond': 'behind', 'surrounded by': 'ringed', 'encircled by': 'ringed', 'ringed by': 'ringed', 'on opposite sides of': 'opposite_sides', 'on either side of': 'opposite_sides', 'on each side of': 'opposite_sides', 'on both sides of': 'opposite_sides', 'fastened to': 'attached', 'linked to': 'attached', 'hitched to': 'attached', 'hung from': 'from', 'halfway along': 'between', 'along': 'on', 'guarding': 'in_front_of', 'guards': 'in_front_of', 'leads to': 'toward', 'leading to': 'toward', 'points at': 'toward', 'centred between': 'between', 'centered between': 'between', 'fixed to': 'attached', 'hooked to': 'attached', 'secured to': 'attached', 'faces': 'facing', 'halfway between': 'between', 'midway between': 'between', 'past': 'behind', 'after': 'behind',
  'next to': 'next_to', 'beside': 'next_to', 'alongside': 'next_to', 'touching': 'touching', 'near': 'near', 'close to': 'near', 'by': 'near', 'between': 'between', 'in between': 'between',
  'inside': 'inside', 'inside of': 'inside', 'within': 'inside', 'outside': 'outside', 'outside of': 'outside', 'in': 'in', 'above': 'above', 'over': 'above', 'below': 'below', 'under': 'below', 'underneath': 'below', 'beneath': 'below',
  'across': 'across', 'spanning': 'across', 'against': 'against', 'around': 'around', 'surrounding': 'around', 'down': 'slope', 'up': 'slope', 'through': null, 'toward': null, 'towards': null, 'into': null, 'off': null,
  'opposite': null, 'facing': null, 'hitting': null, 'approaching': null, 'aimed at': null, 'pointing at': null, 'heading for': null, 'blocking': null, 'guarding': null, 'to': null, 'from': 'from',
  'to the left of': 'left', 'on the left of': 'left', 'on the left side of': 'left', 'left of': 'left', 'to the right of': 'right', 'on the right of': 'right', 'on the right side of': 'right', 'right of': 'right',
  'attached to': 'attached', 'connected to': 'attached', 'joined by': 'joined', 'connected by': 'joined', 'linked by': 'joined', 'tied to': 'attached', 'joined to': 'attached',
}))
// Places named without a second object: "at the top", "near the edge".
const SPOTS = new Map(Object.entries({
  'on top': 'ontop', 'on its left': 'left', 'on its right': 'right', 'on its far end': 'far', 'at its far end': 'far', 'on its near end': 'near_end', 'at its near end': 'near_end', 'at the near end': 'near_end', 'on the near end': 'near_end', 'on its top': 'ontop', 'at its top': 'top', 'in its middle': 'middle', 'at the top': 'top', 'on the top': 'top', 'at the bottom': 'bottom', 'at the foot': 'bottom', 'at the base': 'bottom', 'near the edge': 'edge', 'at the edge': 'edge', 'on the edge': 'edge', 'close to the edge': 'edge', 'by the edge': 'edge',
  'on one end': 'end', 'at one end': 'end', 'on one side': 'side', 'on the other': 'end', 'at the other': 'end', 'on the other end': 'end', 'at the other end': 'end', 'on the other side': 'other_side', 'on either side': 'either', 'on each side': 'either', 'on both sides': 'either', 'at the end': 'last', 'at the far end': 'last',
  'on the far side': 'far', 'on the far end': 'far', 'around the corner': 'corner', 'in the middle': 'middle', 'in the centre': 'middle', 'in the center': 'middle', 'in the corner': null, 'on the left': 'left', 'on the right': 'right', 'to the left': 'left', 'to the right': 'right',
  'on the floor': 'floor', 'on the ground': 'floor', 'on the grass': 'floor', 'in the air': 'air', 'in midair': 'air', 'off the ground': 'air', 'off the floor': 'air', 'above the ground': 'air', 'above the floor': 'air',
}))
const DIMS = Object.assign(Object.create(null), {
  tall: 'height', high: 'height', height: 'height', tallness: 'height', wide: 'width', width: 'width', long: 'length', length: 'length', thick: 'thickness', thickness: 'thickness', deep: 'depth', depth: 'depth', diameter: 'diameter', radius: 'radius', across: 'diameter',
})
const PLANETS = Object.assign(Object.create(null), { moon: 1.62, lunar: 1.62, mars: 3.71, martian: 3.71, earth: 9.81, jupiter: 24.79, venus: 8.87, mercury: 3.7, saturn: 10.44, titan: 1.35, space: 0 })
const IRREGULAR = Object.assign(Object.create(null), { shelves: 'shelf', people: 'person', leaves: 'leaf', boxes: 'box', dominoes: 'domino', dominos: 'domino', men: 'man', buses: 'bus', discs: 'disc', sizes: 'size', mars: 'mars', glasses: 'glass', gas: 'gas', lens: 'lens' })

export function singularize(word) {
  const s = String(word ?? '').toLowerCase()
  if (IRREGULAR[s]) return IRREGULAR[s]
  return joinedNoun(oneOf(s))
}
// "sandbag" is a bag and "flowerpot" is a pot.
const joinedNoun = s => {
  if (s.length < 6 || NOUNS.has(s) || DEVICES.has(s) || /^(?:cardboard|matchbox|toucan|elephant)$/.test(s)) return s
  for (let n = s.length - 3; n >= 3; n--) if (NOUNS.has(s.slice(-n))) return s.slice(-n)
  return s
}
function oneOf(s) {
  if (s.endsWith('ies') && s.length > 4) return s.slice(0, -3) + 'y'
  if (s.length > 4 && /(?:ch|sh|x|z|ss)es$/.test(s)) return s.slice(0, -2)
  if (s.length > 3 && s.endsWith('s') && !/(?:ss|us|is)$/.test(s)) return s.slice(0, -1)
  return s
}
export const isPlural = w => (IRREGULAR[w] ?? oneOf(w)) !== w
export const wordsOf = text => String(text ?? '').slice(0, 200).toLowerCase().split(/[^a-z]+/).filter(Boolean).map(singularize)

export function tokenize(text) {
  const out = []
  for (const m of String(text ?? '').slice(0, 1200).matchAll(/\d*\.\d+|\d+|[a-z]+(?:['’][a-z]+)*|[°²,;:()/]|[.!?](?=\s)/gi)) {
    const t = m[0].toLowerCase().replace(/’/g, "'").replace(/^(there|here|it|that|what|which|who)'s$/, '$1').replace(/[.!?]$/, '.')
    out.push({ t, start: m.index, end: m.index + m[0].length, n: /^\.?\d/.test(t) ? Number(t) : null })
  }
  return out
}

// Metres in one unit. "in" is an inch only where a word that needs one follows, see readMeasure.
const UNIT = Object.assign(Object.create(null), { m: 1, meter: 1, metre: 1, cm: .01, centimeter: .01, centimetre: .01, mm: .001, millimeter: .001, millimetre: .001, km: 1000, kilometer: 1000, kilometre: 1000, ft: .3048, foot: .3048, feet: .3048, inch: .0254, inche: .0254, yard: .9144, yd: .9144 })
const unitOf = u => UNIT[u] ?? UNIT[String(u ?? '').replace(/s$/, '')]
const LENGTH = { test: u => unitOf(u) !== undefined }
const KILOS = Object.assign(Object.create(null), { kg: 1, kilo: 1, kilogram: 1, kilogramme: 1, g: .001, gram: .001, gramme: .001, ton: 1000, tonne: 1000, lb: .45359, pound: .45359, oz: .02835, ounce: .02835 })
const kilosOf = u => KILOS[u] ?? KILOS[String(u ?? '').replace(/s$/, '')]
function readNumber(k, i) {
  const t = j => k[j]?.t
  if (k[i]?.n != null) return { n: k[i].n, next: i + 1 }
  if (t(i) === 'half' && t(i + 1) === 'a' && t(i + 2) === 'dozen') return { n: 6, next: i + 3 }
  if (t(i) === 'half' && t(i + 1) === 'a') return LENGTH.test(t(i + 2) ?? '') ? { n: .5, next: i + 2 } : null
  if (t(i) === 'a' && t(i + 1) === 'dozen') return { n: 12, next: i + 2 }
  if (t(i) === 'a' && t(i + 1) === 'hundred') return { n: 100, next: i + 2 }
  if ((t(i) === 'a' || t(i) === 'the') && ['pair', 'couple'].includes(t(i + 1)) && t(i + 2) === 'of') return { n: 2, next: i + 3 }
  if (t(i) === 'a' && t(i + 1) === 'few') return { min: 2, next: i + 2 }
  if (t(i) === 'a' && t(i + 1) === 'lot' && t(i + 2) === 'of') return { min: 4, next: i + 3 }
  if (t(i) === 'a' && t(i + 1) === 'couple') return { n: 2, next: i + 2 }
  if (t(i) === 'dozen' || t(i) === 'dozens') return { min: 12, next: i + (t(i + 1) === 'of' ? 2 : 1) }
  if (t(i) === 'several') return { min: 3, next: i + 1 }
  if (t(i) === 'many' || t(i) === 'lots') return { min: 4, next: i + (t(i + 1) === 'of' ? 2 : 1) }
  if (!(t(i) in NUM)) return null
  let n = NUM[t(i)], next = i + 1
  if (n >= 20 && n < 100 && NUM[t(next)] > 0 && NUM[t(next)] < 10) n += NUM[t(next++)]
  if (n < 20 && t(next) === 'hundred') { n *= 100; next++ }
  if (t(next) === 'dozen') { n *= 12; next++ }
  return { n, next }
}
function readMeasure(k, i) {
  const num = readNumber(k, i)
  if (num?.n == null) return null
  let j = num.next, u = k[j]?.t ?? ''
  if (u === 'and' && k[j + 1]?.t === 'a' && k[j + 2]?.t === 'half') { num.n += .5; j += 3; u = k[j]?.t ?? '' }
  const slash = k[j + 1]?.t === '/' || k[j + 1]?.t === 'per', per = slash ? k[j + 2]?.t ?? '' : ''
  if (unitOf(u) !== undefined && /^(?:s|sec|seconds?)$/.test(per)) {
    const sq = k[j + 3]?.t === '²' || k[j + 3]?.n === 2 || k[j + 3]?.t === 'squared'
    return { kind: sq ? 'accel' : 'speed', value: num.n * unitOf(u), next: j + (sq ? 4 : 3) }
  }
  if (u === 'mph' || (/^miles?$/.test(u) && per === 'hour')) return { kind: 'speed', value: num.n * .44704, next: j + (u === 'mph' ? 1 : 3) }
  if (u === 'kph' || (unitOf(u) === 1000 && /^(?:h|hour)$/.test(per))) return { kind: 'speed', value: num.n / 3.6, next: j + (u === 'kph' ? 1 : 3) }
  if (/^(?:n|newtons?)$/.test(u)) return unitOf(per) ? { kind: 'stiffness', value: num.n / unitOf(per), next: j + 3 } : { kind: 'force', value: num.n, next: j + 1 }
  if (u === 'in' && (/^(?:tall|high|wide|long|thick|deep|across|away|apart|diameter)$/.test(k[j + 1]?.t ?? ''))) return { kind: 'length', value: num.n * .0254, next: j + 1 }
  if (LENGTH.test(u)) {
    const more = unitOf(u) === .3048 && k[j + 1]?.n != null && /^(?:in|inch|inches)$/.test(k[j + 2]?.t ?? '') ? k[j + 1].n * .0254 : 0 // 5 ft 6 in
    return { kind: 'length', value: num.n * unitOf(u) + more, next: j + (more ? 3 : 1) }
  }
  if (kilosOf(u) !== undefined) return { kind: 'mass', value: num.n * kilosOf(u), next: j + 1 }
  if (/^(?:°|deg|degrees?)$/.test(u)) return { kind: 'angle', value: num.n, next: j + 1 }
  if (/^(?:s|sec|seconds?)$/.test(u)) return { kind: 'time', value: num.n, next: j + 1 }
  return null
}
// Longest entry of a phrase table that starts here.
function lookup(table, k, i, most = 6) {
  for (let n = Math.min(most, k.length - i); n > 0; n--) {
    const key = k.slice(i, i + n).map(x => x.t).join(' ')
    if (table.has(key)) return { code: table.get(key), key, next: i + n }
  }
  return null
}

// Phrases about working parts and movement. Each is read with its own small pattern over the sentence's words.
// The words it covers are taken out of the sentence, nouns stay, so the rest is read as before.
const NUMBER = String.raw`(?:\d*\.?\d+|(?:a |one )?half an?|${Object.keys(NUM).join('|')})`, MEASURE = String.raw`(${NUMBER} [a-z]+(?: (?:/|per) [a-z]+)?(?: (?:²|2|squared)\b)?)`
const NAME = '(?:(?:the|a|an|its|that|this) )?(?:[a-z]+ )?[a-z]+'
const PHRASES = [
  ['magnet', String.raw`\b(attracts?|attracting|pulls?|pulling|draws|repels?|repelling|pushes|pushing)\b(?= )`, /\bmagnet/],
  ['magnet', String.raw`\b(away|back|in|towards it|toward it)? ?with(?: a force of| a strength of| up to| about)? ${MEASURE}`, /\bmagnet/, 'force'],
  ['reach', String.raw`\b(?:up to|within|from up to|over|out to)(?: a range of)? ${MEASURE}(?: (?:from|of) it| away)?`, /\bmagnet/, 'length'],
  ['belt', String.raw`\b(?:which |that )?(?:is )?(?:runs?|running|moves?|moving|travels?|travelling|goes|going|rolls?|rolling)(?: along)?(?: at| with)?(?: a speed of)?(?: ${MEASURE})?(?: (towards?|away from|to the left|to the right|left|right|forwards?|backwards?)\b)?(?: (?:at )?${MEASURE})?`, /\b(?:belt|conveyor)\b/, 'speed', /(?:belt|conveyor)(?: of [a-z ]+)?$/],
  ['speed', String.raw`\bat(?: a speed of)? ${MEASURE}`, /\b(?:belt|conveyor)\b/, 'speed'],
  ['break', String.raw`\b(?:(?:that|which|and|it) )?(?:snaps?|breaks?|tears?|gives way|fails|holds?|can (?:only )?(?:hold|take|bear|carry))(?: (?:at most|up to|at|above|under|over|with|beyond|only|about|no more than|more than|a|pull|load|force|of|than))* ${MEASURE}`, null, 'force'],
  ['break', String.raw`\b(weak|fragile|breakable|brittle|thin)\b(?= (?:rope|string|chain|cord|cable|spring|joint|thread))`, null],
  ['stiffness', String.raw`\b(?:with |of )?(?:an? )?(?:stiffness|spring constant)(?: of)? ${MEASURE}`, null, 'stiffness'],
  ['launch', String.raw`\b(?:that |which )?(?:throws|launches|kicks|flings|bounces|shoots|sends|tosses|hurls)(?: (?:things|objects|anything|everything|whatever lands on it|the ball|balls|it|up|upwards?|off|into the air|away))*(?: at| with)?(?: a speed of)? ${MEASURE}`, null, 'speed'],
  ['touch', String.raw`\b(?:that |which )?(opens?|lifts?|rises?|goes up|slides? (?:up|open|down|away)|starts?|turns on|swings open|is released|drops?|falls?|lets go|breaks?) (?:when|once|if|as soon as|after) (?=${NAME} (?:is |gets |has been )?(?:pressed|touched|hit|pushed|struck|stepped on))`, null],
  ['', String.raw`\b(?:is |gets |has been )?(?:pressed|touched|stepped on)\b`, /\b(?:when|once|if|as soon as|after)\b/],
  ['press', String.raw`\b(?:touching|pressing|hitting|pushing)\b(?= ${NAME} (?:slides|opens|releases|lifts|starts|drops|raises|turns on|breaks))`, null],
  ['does', String.raw`\b(?:that |which )?(slides|opens|releases|lifts|starts|drops|raises|turns on)\b(?= (?:the|a|an) )`, /\b(?:button|switch|plate|lever|pad|trigger)\b/],
  ['', String.raw`\b(?:up|open)\b(?= \.|$| ,)`, /\b(?:touching|pressing|hitting|pushing|button|switch)\b/],
  ['after', String.raw`\b(?:and )?(?:(?:is|gets|are) )?(let go|released|lets go|drops|dropped|falls|opens|starts|turns on|switches on|breaks|snaps)(?: by itself)? (?:after|at|in) ${MEASURE}`, null, 'time'],
  ['path', String.raw`\b(?:from )?(side to side|left and right|left to right|back and forth|to and fro|up and down)\b(?! of)`, /\b(?:mov|slid|glid|patrol|swing|shuttl|travel|run|roll|pac|go|oscillat|drift|walk|fl)/],
  ['slope', String.raw`\b(?:sloping|going|leading|running|rising|descending|climbing|slopes?|leads?|goes|climbs?)(?: (up|down|upwards?|downwards?))\b`, /\b(?:ramp|slope|hill|stair|staircase|stairs|steps|slide)\b/],
  ['farther', String.raw`${MEASURE} (?:further|farther) (?:away )?(?:from|behind|than|along|back|on|down|up)\b`, null, 'length'],
  ['still', String.raw`\b(?:still|calm|standing)(?= (?:water|pool|pond|lake))`, null],
  ['current', String.raw`\b(?:with |that has )?(?:an? )?(?:[a-z]+ )?current(?: of ${MEASURE})?`, null, 'speed'],
  ['current', String.raw`\b(?:that |which )?(?:flows|flowing|streams)(?: gently| slowly| quickly| fast)?(?: at)?(?: a speed of)?(?: ${MEASURE})?`, /\b(?:river|stream|water|canal|pool)\b/, 'speed'],
  ['beside', String.raw`\bside by side\b`, null],
  ['spacing', String.raw`\b(?:with|at) (?:a )?(?:spacing of |gaps of |intervals of )?${MEASURE}(?: (?:spacing|intervals|between (?:them|each|neighbours|neighbors|centres|centers))\b)`, null, 'length'],
  ['facing', String.raw`\b(?:face|faces|facing) (?:each other|one another)\b`, null],
  ['nextto', String.raw`\bnext to (?:each other|one another)\b`, null],
  ['sides', String.raw`\bwith ${MEASURE} (?:sides|edges)\b`, /\b(?:cube|box|block|crate)\b/, 'length'],
  ['ratio', String.raw`\b(${NUMBER}|twice) (?:times )?(?:as )?(heavy|heavier|tall|taller|high|higher|long|longer|wide|wider|big|bigger)(?: as| than)`, /\b(?:times|twice)\b/],
  ['connect', String.raw`\b(connects|joins|links|ties|holds|fastens|attaches)\b(?= )`, /\b(?:rope|string|chain|cord|cable|spring|bungee|hinge)\b/],
  ['further', String.raw`\b(?:further|farther) (?:back|away|behind|along)\b`, null],
  ['form', String.raw`\b(?:forms?|forming|makes?|making|arranged in|placed in|standing in|set out in)(?= (?:an? )?(?:[a-z]+ )?(?:circle|ring|row|line|grid|triangle|pyramid)\b)`, null],
  ['', String.raw`\b(?:pushes|blows|pushing|blowing)(?= (?:the |a )?(?:ball|sideways|across))|\bsideways\b|\bon its way to\b|\bblows?\b`, /\b(?:wind|crosswind|headwind|tailwind|breeze|gale|gust)\b/],
].map(([type, source, need, unit, prev]) => ({ type, re: new RegExp(source, 'dg'), need, unit, prev }))

function readPhrases(k) {
  const starts = [], out = [], taken = new Uint8Array(k.length)
  let line = ''
  for (const x of k) { starts.push(line.length); line += x.t + ' ' }
  line = line.trimEnd()
  const at = pos => { let i = starts.length - 1; while (i > 0 && starts[i] > pos) i--; return i }
  for (const { type, re, need, unit, prev } of PHRASES) {
    if (need && !need.test(line)) continue
    for (const m of line.matchAll(re)) {
      if (prev && !prev.test(line.slice(0, m.index).trimEnd())) continue
      const from = at(m.index), to = at(m.index + m[0].trimEnd().length - 1) + 1
      if (taken.slice(from, to).some(Boolean)) continue
      let value = null, bad = false, word = null
      for (let g = 1; g < m.length; g++) if (m[g] !== undefined) {
        const read = /^(?:\d|\.)/.test(m[g]) || readNumber(k, at(m.indices[g][0])) ? readMeasure(k, at(m.indices[g][0])) : null
        if (read && unit) { if (read.kind === unit) value = read.value; else bad = true } else if (unit && g > 0 && readNumber(k, at(m.indices[g][0]))) bad = true
        else word = m[g]
      }
      if (type === 'ratio') { value = word && m[1] === 'twice' ? 2 : readNumber(k, at(m.indices[1][0]))?.n ?? null; word = m[2] }
      if (bad || (unit && value === null && !/belt|current/.test(type))) continue
      taken.fill(1, from, to)
      out.push({ type, word, value, from, to })
    }
  }
  return { taken, list: out.sort((a, b) => a.from - b.from) }
}

export function readSentence(text) {
  const source = String(text ?? ''), k = tokenize(source), t = j => k[j]?.t
  const out = { tokens: k, mentions: [], relations: [], distances: [], exclusions: [], gravity: null, winds: [], unread: [], notes: [], phrases: [] }
  const used = new Uint8Array(k.length)
  const mark = (a, b) => { for (let j = a; j < b; j++) used[j] = 1 }
  const slice = (a, b) => b > a ? source.slice(k[a].start, k[Math.min(b, k.length) - 1].end) : ''
  const span = (a, b) => ({ from: a, to: b, text: slice(a, b), start: k[a]?.start ?? 0, end: k[Math.min(b, k.length) - 1]?.end ?? 0 })
  const phrases = readPhrases(k)
  out.phrases = phrases.list.filter(p => p.type).map(p => ({ ...p, ...span(p.from, p.to) }))
  let object = null, pending = null, host = null, last = null, root = null, joined = false, posed = false

  // [a] [three] {2 m tall, red, heavy} noun, with "stack of" and friends in front.
  function readObject(i) {
    const from = i, m = { count: null, facts: [], arrange: null, words: [] }
    let definite = false, label = null, steps = 0
    while (i < k.length && steps++ < 24) {
      const w = t(i)
      if (phrases.taken[i] || w === '.') break
      const size = readMeasure(k, i)
      if (size && size.kind !== 'time') {
        let j = size.next
        if (t(j) === ',') j++
        const dim = size.kind === 'length' ? DIMS[t(j)] : null
        if (size.kind === 'length' && !dim && (lookup(RELATIONS, k, j) || /^(?:away|apart|ahead)$/.test(t(j) ?? ''))) break
        m.facts.push({ kind: size.kind, value: size.value, dim: dim ?? null, ...span(i, dim ? j + 1 : size.next) })
        i = dim ? j + 1 : size.next
        continue
      }
      const num = !m.count && !(w === 'one' && m.facts.length) ? readNumber(k, i) : null
      if (num && !(w === 'one' && (i + 1 >= k.length || CONNECT.has(t(i + 1)) || t(i + 1) === ','))) { m.count = { n: num.n ?? null, min: num.min ?? null, said: slice(i, num.next) }; i = num.next; continue }
      if (/^(?:a|an|the|another|each|every|some|any|all|this|that|these|those|its|exactly|identical|same|different|first|second|third|last|other|far|nearest|farthest|nearer|farther)$/.test(w)) {
        if (/^(?:the|this|that|these|those|each|every|its)$/.test(w)) definite = true
        if (w === 'some') m.some = true
        if (/^(?:identical|same|different|first|second|third|last|other|far|nearest|farthest|nearer|farther)$/.test(w)) m.facts.push({ kind: 'word', word: w, ...span(i, i + 1) })
        i++; continue
      }
      if (ARRANGE[singularize(w)] && (t(i + 1) === 'of' || t(i + 1) === 'shaped')) { m.arrange = { kind: ARRANGE[singularize(w)], count: m.count, ...span(i, i + 1) }; m.count = null; for (const f of m.facts) if (f.kind !== 'word') Object.assign(f, { kind: 'word', word: f.text }); i += 2; continue }
      if (LOOSE.has(singularize(w)) && t(i + 1) === 'of') { if (m.count?.n > 1) { m.clusters = m.count.n; m.count = null } i += 2; continue }
      if (!w || /[^a-z']/.test(w) || (CONNECT.has(w) && !(w === 'can' && i > from && !(NOUNS.has(singularize(t(i - 1))))) ) || /^(?:weighing|measuring|spaced|pushing|blowing|made|built)$/.test(w) || POSE.has(w)) break
      if (COLOURS.has(w)) { m.facts.push({ kind: 'colour', word: w, ...span(i, i + 1) }); i++; continue }
      const follows = phrases.taken[i + 1] ? undefined : t(i + 1), more = follows && /^[a-z']+$/.test(follows) && !/^(?:weighing|measuring|spaced|pushing|blowing|made|built)$/.test(follows) && (!CONNECT.has(follows) || (follows === 'can' && !NOUNS.has(singularize(w)))) && !POSE.has(follows) && (!lookup(RELATIONS, k, i + 1)) && !(MOTION[follows] && !k[i + 2]?.t) && (!readNumber(k, i + 1) || /^ones?$/.test(follows))
      if (QUALITIES.has(w) && more) { m.facts.push({ kind: 'quality', word: w, ...span(i, i + 1) }); i++; continue }
      if (MOTION[w]) { if (!more) break; m.facts.push({ kind: 'motion', word: MOTION[w], ...span(i, i + 1) }); i++; continue }
      if (lookup(RELATIONS, k, i)) break
      const s = singularize(w)
      if (/^ones?$/.test(w) && i > from && root && m.facts.length) { const group = m.facts.some(f => /^(?:first|last|second|third)$/.test(f.word)) && out.mentions.findLast(x => x.count.n > 1); m.noun = (group || root).noun; if (group) definite = true; m.said = w; m.plural = w === 'ones'; m.at = i++; break }
      // "bottles stand", "a tray holding": a noun we know, then a word we do not. The part names settle "door frame" later.
      if (more && NOUNS.has(s) && !NOUNS.has(singularize(follows)) && !COLOURS.has(follows) && !QUALITIES.has(follows) && !MOTION[follows]) {
        m.noun = s; m.said = w; m.plural = isPlural(w); m.at = i; i++
        if (!/(?:ing|ed|ly)$/.test(follows) && !readNumber(k, i)) m.tail = { word: singularize(follows), ...span(i, i + 1) }
        break
      }
      // "a truck blocks the road": the plural is the verb.
      if (more && NOUNS.has(s) && w === s && i > from && isPlural(follows) && NOUNS.has(singularize(follows)) && (/^(?:a|an|the)$/.test(t(i + 2) ?? '') || readNumber(k, i + 2))) { m.noun = s; m.said = w; m.plural = false; m.at = i++; break }
      if (more && (!NOUNS.has(s) || w === s) && !(MOTION[follows])) {
        // A word in front of the noun. Some are part of the name ("pool table"), the rest cannot be measured.
        if (!GLUE.has(w) && !NOUNS.has(s) && !ABSTRACT.has(s)) m.facts.push({ kind: 'word', word: w, ...span(i, i + 1) })
        if (w === 'wrecking') m.facts.push({ kind: 'motion', word: 'wrecking', ...span(i, i + 1) })
        m.words.push(s); i++; continue
      }
      m.noun = s; m.said = w; m.plural = isPlural(w); m.at = i; i++
      if (k[i]?.n != null && !readMeasure(k, i)) label = k[i++].n
      break
    }
    if (!m.noun) return null
    // A bare word we do not know is more likely a verb than a thing.
    if (!NOUNS.has(m.noun) && !DEVICES.has(m.noun) && !m.count && !definite && !m.plural && !/^(?:a|an|another|some|any)$/.test(t(from)) && !m.facts.some(f => f.kind !== 'word')) return null
    Object.assign(m, span(from, i), { next: i, definite, label })
    return m
  }
  const earlier = noun => out.mentions.findLast(m => m.noun === noun) ?? null
  function add(m) {
    if (m.clusters && m.count?.n) m.count.n *= m.clusters
    // "the wall" after "a wall" is the same wall.
    const known = m.definite && !m.count ? earlier(m.noun) ?? (ARRANGE[m.noun] ? out.mentions.findLast(x => x.arrange?.kind === ARRANGE[m.noun]) : null) : null
    if (known) { known.facts.push(...m.facts); return known }
    if (m.plural && !m.count) m.count = m.noun === 'stair' ? { n: 1, min: null, said: '' } : { n: null, min: 2, said: m.said }
    m.count ??= { n: 1, min: null, said: '' }
    if (m.arrange?.count?.n > 1) { const a = m.arrange; if (a.kind === 'row' && m.count?.n) m.rows = { n: a.count.n, each: m.count.n, ...span(a.from, a.to) }; if (m.count?.n) m.count.n *= a.count.n; m.arrange = null; m.clusters = a.count.n; if (!m.rows) m.facts.push({ kind: 'word', word: a.text, from: a.from, to: a.to, text: a.text, start: a.start, end: a.end }) }
    m.facts = m.facts.filter(f => {
      if (f.word === 'windy') out.winds.push({ word: 'windy', ...f })
      else if (f.word === 'stacked') m.arrange ??= { ...f, kind: 'stack' }
      else if (/^curv/.test(f.word ?? '') && m.arrange) m.arrange.curved = true
      else return true
      return false
    })
    m.index = out.mentions.length
    out.mentions.push(m)
    return m
  }
  const WINDY = /^(?:wind|crosswind|headwind|tailwind|updraft|breeze|gust|gale)$/
  function lookAhead(i, want, skip) { let j = i; while (j < i + 5 && skip(t(j) ?? '')) j++; return j > i && want(t(j) ?? '') ? j : i }
  const link = (rel, a, b, sp, more = {}) => out.relations.push({ rel, a, b, ...sp, ...more })
  // The thing a bare place word refers to: the nearest earlier object that others can be on or in.
  const suits = (m, want) => { const n = NOUNS.get(m.noun); return want === 'slope' ? n?.slope || n?.steps : want === 'one' ? n?.flat && m.count.n === 1 : want === 'long' ? n?.long || n?.joint || n?.level || n?.hollow || n?.open || n?.steps || /^(?:table|desk|platform|shelf|wall)$/.test(m.noun) : n?.flat || n?.many }
  const hostOf = (a, want = 'any') => {
    const back = out.mentions.filter(m => m !== a).reverse(), first = want === 'one' ? back : [host, root, ...back].filter(m => m && m !== a)
    return first.find(m => suits(m, want)) ?? first.find(m => suits(m, 'any')) ?? (host !== a && host) ?? back[0] ?? null
  }

  let i = 0, guard = 0
  while (i < k.length && guard++ < 2000) {
    const w = t(i), start = i
    if (phrases.taken[i]) {
      const p = out.phrases.find(p => i >= p.from && i < p.to)
      if (p && i === p.from) p.of = last
      if (p && /^(?:magnet|does|press|connect|launch|touch|ratio)$/.test(p.type)) object = root
      if (p?.type === 'path' && last && !last.facts.some(f => f.kind === 'motion')) last.facts.push({ kind: 'motion', word: 'moving', ...span(i, p.to) })
      if (p?.type === 'spacing' && last) out.distances.push({ value: p.value, a: last, alt: null, b: null, apart: true, joined: null, ...span(i, p.to) })
      if (p?.type === 'sides' && last) last.facts.push({ kind: 'length', value: p.value, dim: null, ...span(i, p.to) })
      if (p?.type === 'form') { mark(i, p.to); i = p.to; while (/^(?:a|an|perfect|straight|single)$/.test(t(i) ?? '')) mark(i, ++i); if (last && ARRANGE[singularize(t(i))]) { last.arrange = { kind: ARRANGE[singularize(t(i))], ...span(i, i + 1) }; mark(i, ++i) } continue }
      while (i < k.length && phrases.taken[i] && (!p || i < p.to)) mark(i, ++i)
      joined = false; continue
    }
    if (w === '.') { mark(i, ++i); joined = true; pending = host = null
      const next = t(i) ?? ''
      last = /^(?:it|they|its|each|both|all|every)$/.test(next) ? root : null
      object = null
      continue
    }
    if (/^(?:is|are|was|were|has)$/.test(w) && root && last !== root && last && !/^(?:that|which|and|,)$/.test(t(i - 1) ?? '') && out.relations.at(-1)?.a === root) { mark(i, ++i); last = root; continue }
    if (w === ',' || w === ';' || w === 'and' || w === 'then') { joined = true; if (pending?.a === null) pending = null; mark(i, ++i); continue }
    // gravity
    if (PLANETS[w] != null && (/^(?:gravity|surface)$/.test(t(i + 1) ?? '') || /^(?:on|in|under)$/.test(t(i - 1) ?? '') || (t(i - 1) === 'the' && /^(?:on|in)$/.test(t(i - 2) ?? '')))) {
      out.gravity = { value: PLANETS[w], ...span(i, i + 1) }
      mark(i, i + 1 + (t(i + 1) === 'gravity' ? 1 : 0)); i += t(i + 1) === 'gravity' ? 2 : 1; pending = null; continue
    }
    if ((w === 'low' || w === 'high' || w === 'zero' || w === 'no' || w === 'half') && t(i + 1) === 'gravity') {
      out.gravity = { value: w === 'zero' || w === 'no' ? 0 : w === 'half' ? 4.905 : null, below: w === 'low' ? 6 : null, above: w === 'high' ? 12 : null, ...span(i, i + 2) }
      mark(i, i += 2); pending = null; continue
    }
    if (w === 'gravity') {
      let j = i + 1
      while (/^(?:of|is|at|to|set|only|about)$/.test(t(j) ?? '')) j++
      const g = readMeasure(k, j) ?? (k[j]?.n != null ? { value: k[j].n, next: j + 1 } : null)
      if (g) { out.gravity = { value: g.value, ...span(i, g.next) }; mark(i, i = g.next) } else i++
      pending = null; continue
    }
    { // "3.7 m/s² gravity"
      const g = readMeasure(k, i)
      if (g?.kind === 'accel') { out.gravity = { value: g.value, ...span(i, g.next) }; mark(i, i = g.next); if (t(i) === 'gravity') mark(i, ++i); pending = null; continue }
    }
    { // "a strong side wind"
      const n = lookAhead(i, x => WINDY.test(x), x => /^(?:a|an|the|very|strong|gentle|light|weak|steady|constant|stiff|mild|slight|side|cross|head|tail)$/.test(x))
      if (n > i) { mark(i, i = n); continue }
    }
    if (/^(?:wind|windy|crosswind|headwind|tailwind|updraft|breeze|gust|gale)$/.test(w)) {
      const said = k.slice(Math.max(0, i - 3), i).map(x => x.t), before = said.find(x => /^(?:strong|gentle|light|weak|stiff|mild|slight)$/.test(x))?.replace('stiff', 'strong').replace(/mild|slight/, 'gentle')
      const side = said.find(x => /^(?:side|cross|head|tail)$/.test(x)), force = readMeasure(k, t(i + 1) === 'of' ? i + 2 : i + 1), near = k.slice(i, i + 14).map(x => x.t)
      const way = near.find((x, n) => /^(?:left|right|up|upward|upwards|down|downward)$/.test(x) && !near.slice(0, n).some(y => y === ',' || y === '.'))
      const from = way && near[near.indexOf(way) - 1] === 'the' && near.includes('from')
      const pushed = force && /^(?:accel|speed)$/.test(force.kind) ? force : null, till = Math.max(way ? i + near.indexOf(way) + 1 : i + 1, pushed ? pushed.next : 0)
      out.winds.push({ word: side ? (side === 'side' ? 'cross' : side) + 'wind' : w, force: pushed, strong: before === 'strong', gentle: /^(?:gentle|light|weak)$/.test(before ?? ''), way: w === 'updraft' ? 'up' : way ? (from ? { left: 'right', right: 'left' }[way] ?? way : way.replace(/wards?$/, '')) : null, ...span(i, till) })
      mark(i, i = till); if (w !== 'windy') pending = null
      continue
    }
    // things that must not be there
    if (w === 'no' || w === 'without') {
      if (/^(?:wind|breeze)$/.test(t(i + 1) ?? '')) { out.winds.push({ none: true, ...span(i, i + 2) }); mark(i, i += 2); continue }
      const o = readObject(i + 1)
      if (o) { out.exclusions.push({ noun: o.noun, ...span(i, o.next) }); mark(i, i = o.next); continue }
    }
    if (w === 'with') {
      // "a plank on two boxes with a ball on it" is about the plank, "a ramp up to a platform with a bucket on it" may be about either.
      const either = last && root && last !== root && !joined && t(i - 1) !== ',' && last.count.n === 1 && NOUNS.get(last.noun)?.flat && NOUNS.get(root.noun)?.flat
      if (last && !joined) { host = either ? last : root ?? last; pending = { rel: 'with', a: null, host, from: i, soft: either } } else host = null; mark(i, ++i); continue }

    if (/^(?:right|directly|immediately|straight|well|close|sits?|partly)$/.test(w) && lookup(RELATIONS, k, i + 1)?.code && !lookup(RELATIONS, k, i)) { mark(i, ++i); continue }
    if (w === 'one' && COLOURS.has(t(i + 1)) && last?.count.n > 1) { last.facts.push({ kind: 'oneof', word: t(i + 1), ...span(i, i + 2) }); mark(i, i += 2); continue } // "two jars, one red and one blue"
    { // "a red, a green and a blue pin": the noun comes last
      const j = /^(?:a|an|one|the)$/.test(w) ? i + 1 : i
      if (COLOURS.has(t(j)) && /^(?:,|and)$/.test(t(j + 1) ?? '')) {
        let q = j + 1
        while (q < j + 12 && (/^(?:,|and|a|an|one|the)$/.test(t(q) ?? '') || COLOURS.has(t(q)))) q++
        const noun = singularize(t(q))
        if (NOUNS.has(noun) && COLOURS.has(t(q - 1))) {
          const m = add({ noun, said: t(q), plural: false, words: [], arrange: null, count: isPlural(t(q)) ? null : { n: 1, min: null, said: '' }, facts: [{ kind: 'colour', word: t(j), ...span(j, j + 1) }], definite: false, label: null, ...span(i, j + 1), at: j, next: j + 1 })
          m.joined = null; m.with = []; mark(i, j + 1); last = root = m; joined = false; i = j + 1; continue
        }
      }
    }
    const spot = lookup(SPOTS, k, i, 5)
    if (spot?.code === 'end' && /other/.test(spot.key) && out.relations.at(-1)?.rel === 'at_side') spot.code = 'side'
    // "on the other" needs no noun after it, but "on the left side of the wall" is a relation.
    if (spot && !(t(spot.next) === 'of' || (t(spot.next) === 'side' && t(spot.next + 1) === 'of')) && !(spot.code === 'floor' && !last)) {
      let next = spot.next
      if (/^(?:end|side)$/.test(t(next) ?? '')) next++
      if (joined && last && /^(?:a|an|two|three|four|five|six|\d+)$/.test(t(next) ?? '') && spot.code && !/floor|air|either/.test(spot.code) && readObject(next)) { // "and at the top a flag"
        const b = hostOf(null, /^(?:top|bottom)$/.test(spot.code) ? 'slope' : 'any')
        pending = { rel: spot.code === 'ontop' ? 'on' : 'at_' + spot.code, a: null, b, b2: null, sp: span(i, next) }; mark(i, i = next); joined = false; last = null; continue
      }
      if (last && spot.code === 'either') { if (last.count.n === 1 && !last.count.said) last.count = { n: 2, min: null, said: spot.key } }
      if (last && spot.code === 'ontop') link('on', last, hostOf(last, 'one'), span(i, next))
      else if (last) link('at_' + (spot.code ?? 'unknown'), last, spot.code === 'floor' || spot.code === 'air' ? null : hostOf(last, /^(?:top|bottom)$/.test(spot.code) ? 'slope' : /^(?:end|last|far)$/.test(spot.code) ? 'long' : 'any'), span(i, next), { spot: true, alt: root !== last ? root : null })
      mark(i, i = next); continue
    }
    if (spot && t(spot.next) === 'of' && !RELATIONS.has(spot.key + ' of')) {
      const o = readObject(spot.next + 1)
      if (o && last) { const a = last, b = add(o); mark(i, o.next); link('at_' + (spot.code ?? 'unknown'), a, b, span(i, spot.next), { spot: true }); last = b; i = o.next; continue }
    }
    if (/^each$/.test(w) && last && readMeasure(k, i + 1)?.kind === 'length') {
      const d = readMeasure(k, i + 1), dim = DIMS[t(d.next)] ?? null, next = d.next + (dim ? 1 : 0)
      last.facts.push({ kind: 'length', value: d.value, dim, each: true, ...span(i, next) }); mark(i, i = next); joined = false; continue
    }
    // a measure after the object: "6 m from the ball", "2 m tall", "weighing 5 kg"
    let j = i
    const cued = pending?.rel === 'with' && /^(?:a|an)$/.test(w) && t(i + 1) in DIMS
    if (cued || /^(?:tilted|sloped|inclined|angled|turned|rotated|leaning|weighing|weighs|weigh|measuring|measures|spaced|about|at|by|exactly|roughly)$/.test(w)) j = cued ? i : i + 1
    while (/^(?:at|by|of|a|an|about|exactly|distance|angle|height|width|length|radius|diameter|mass|weight|depth)$/.test(t(j) ?? '') && (j > i || cued) && j < i + 6 && !readMeasure(k, j)) j++
    let size = last ? readMeasure(k, j) : null
    // "by a 1 m string" starts a new object.
    if (size && j > i && /^(?:a|an)$/.test(t(j - 1)) && t(size.next) && !DIMS[t(size.next)] && !CONNECT.has(t(size.next)) && !/^[.,;)]$/.test(t(size.next)) && !lookup(RELATIONS, k, size.next)) size = null
    // "2 m behind the bench stands a lamp" is about the lamp.
    { const d = joined || !last ? readMeasure(k, i) : null, rel = d?.kind === 'length' ? lookup(RELATIONS, k, d.next) : null
      if (rel?.code) {
        const it = t(rel.next) === 'it' && root, b = it ? { ...it, next: rel.next + 1 } : readObject(rel.next)
        let next = b?.next ?? 0
        while (/^(?:is|are|there|,)$/.test(t(next) ?? '') || POSE.has(t(next))) next++
        const a = b && next > b.next ? readObject(next) : null
        if (a) {
          const ref = it || add(b), who = add(a)
          out.distances.push({ value: d.value, a: who, b: ref, rel: rel.code === 'from' ? undefined : rel.code, ...span(i, b.next) })
          mark(i, a.next); last = root = who; joined = posed = false; i = a.next; continue
        }
      }
    }
    // After "and", "2 m high" belongs to the last object only when no new object follows it.
    if (size && joined && j === i) { const f = t(size.next), g = t(size.next + 1); if (!(/^(?:apart|away|from)$/.test(f ?? '') || (DIMS[f] && (!g || g === ',' || CONNECT.has(g))))) size = lookup(SPOTS, k, size.next)?.code === 'air' || f === 'up' || (lookup(RELATIONS, k, size.next)?.code && !/^(?:with|from)$/.test(f)) ? size : null; if (size && root && (!DIMS[f] || lookup(RELATIONS, k, size.next)?.key.includes(' '))) last = root }
    if (size) {
      const named = k.slice(i, j).map(x => DIMS[x.t]).find(Boolean) ?? null
      let next = size.next, dim = size.kind === 'length' ? named ?? DIMS[t(next)] ?? null : null
      if (!named && dim) next++
      if (!dim && t(next) === 'in' && DIMS[t(next + 1)]) { dim = DIMS[t(next + 1)]; next += 2 }
      if (size.kind === 'length' && !dim) {
        const after = t(next)
        if (after === 'up' && !/^(?:the|a|an)$/.test(t(next + 1) ?? '')) { out.distances.push({ value: size.value, a: last, alt: root !== last ? root : null, b: null, floor: true, rel: 'above', ...span(i, next + 1) }); mark(i, i = next + 1); continue }
        if (after === 'away' || after === 'ahead' || after === 'apart') {
          next++
          const from = after !== 'apart' && (t(next) === 'from' || t(next) === 'of') ? readObject(next + 1) : null
          const back = !from && after !== 'apart' && t(next) === 'from' && t(next + 1) === 'it' ? out.mentions.filter(m => m !== last).at(-1) : null
          if (back) { out.distances.push({ value: size.value, a: last, b: back, ...span(i, next + 2) }); mark(i, i = next + 2); continue }
          const d = { value: size.value, a: last, alt: root !== last ? root : null, b: null, apart: after === 'apart', joined: last.joined, ...span(i, from ? from.next : next) }
          if (from) { d.b = add(from); next = from.next }
          if (d.b && /^(?:with|that|which|\()$/.test(t(next) ?? '')) last = d.b
          out.distances.push(d); mark(i, i = next); continue
        }
        const spotAfter = lookup(SPOTS, k, next, 5)
        if (spotAfter && t(spotAfter.next) !== 'of') { out.distances.push({ value: size.value, a: last, alt: root !== last ? root : null, b: null, floor: spotAfter.code === 'air', rel: spotAfter.code === 'air' ? 'above' : spotAfter.code, ...span(i, spotAfter.next) }); mark(i, i = spotAfter.next); continue }
        if (NOUNS.get(last.noun)?.gap) { last.facts.push({ kind: 'length', value: size.value, dim: null, ...span(i, next) }); mark(i, i = next); continue }
        if (/^(?:onto|into)$/.test(after ?? '') && k.slice(Math.max(0, i - 8), i).some(x => /^(?:drop|drops|dropped|dropping|falls?|falling|height)$/.test(x.t))) { out.distances.push({ value: size.value, a: last, alt: root !== last ? root : null, b: null, floor: true, rel: 'above', ...span(i, next) }); mark(i, i = next); continue }
        if (after === 'from' && /^(?:one another|each other)$/.test(t(next + 1) + ' ' + t(next + 2))) { out.distances.push({ value: size.value, a: last, alt: null, b: null, apart: true, joined: last.joined, ...span(i, next + 3) }); mark(i, i = next + 3); continue }
        const rel = after === 'from' ? { code: 'from', next: next + 1 } : lookup(RELATIONS, k, next)
        if (rel) {
          const side = /^(?:left|right)$/.test(rel.code ?? '')
          const o = readObject(rel.next)
          const floor = o && /^(?:ground|floor)$/.test(o.noun)
          const it = !o && /^(?:it|them)$/.test(t(rel.next) ?? '') ? hostOf(last) : null
          const b = o ? (floor ? null : add(o)) : it
          const d = { value: size.value, a: last, b, floor, ...span(i, o ? o.next : it ? rel.next + 1 : rel.next) }
          if (rel.code && rel.code !== 'from') d.rel = side ? rel.code : rel.code
          if (b && o && /^(?:with|that|which|\()$/.test(t(o.next) ?? '')) last = b
          out.distances.push(d); mark(i, i = o ? o.next : it ? rel.next + 1 : rel.next); continue
        }
      }
      last.facts.push({ kind: size.kind, value: size.value, dim, turned: /^(?:turned|rotated)$/.test(w), ...span(i, next) })
      mark(i, i = next); continue
    }
    if (w === 'of' && t(i + 1) === 'the' && t(i + 2) === 'same' && last && /^(?:height|size|colou?r|weight)$/.test(t(i + 3) ?? '')) { last.facts.push({ kind: 'compare', same: true, what: t(i + 3), ...span(i, i + 4) }); mark(i, i += 4); continue }
    if (w === 'of' && /^(?:different|equal|same|the)$/.test(t(i + 1) ?? '') && last && /^(?:heights?|sizes?|colou?rs?|weights?)$/.test(t(i + 2) ?? '') && t(i + 1) !== 'the') {
      last.facts.push({ kind: 'compare', same: t(i + 1) !== 'different', what: singularize(t(i + 2)), ...span(i, i + 3) }); mark(i, i += 3); continue
    }
    { // "in two columns of five"
      const g = last && w === 'in' ? readNumber(k, i + 1) : null
      if (g?.n > 1 && ARRANGE[singularize(t(g.next))]) {
        const kind = ARRANGE[singularize(t(g.next))]
        let next = g.next + 1, per = null
        if (t(next) === 'of') { const each = readNumber(k, next + 1); per = each?.n ?? null; next = each ? each.next : next }
        last.clusters = g.n; last.arrange = null
        if (kind === 'row' || t(g.next) === 'columns') last.rows = { n: g.n, each: per, ...span(i, next) }
        else last.facts.push({ kind: 'word', word: 'groups', ...span(i, next) }); mark(i, i = next); continue
      }
    }
    if (last && (w === 'in') && (ARRANGE[t(i + 1)] || (/^(?:a|an)$/.test(t(i + 1) ?? '') && (ARRANGE[t(i + 2)] || ARRANGE[t(i + 3)])))) {
      const at = ARRANGE[t(i + 1)] ? i + 1 : ARRANGE[t(i + 2)] ? i + 2 : i + 3
      if (last.arrange && ARRANGE[t(at)] === last.arrange.kind) { mark(i, i = at + 1); continue }
      if (at === i + 3 && !/^(?:straight|curved|curving|long|single|circular)$/.test(t(i + 2))) { /* not an arrangement */ } else if (t(at + 1) !== 'of') {
        last.arrange = { kind: ARRANGE[t(at)], curved: /^curv/.test(t(at - 1)), ...span(i, at + 1) }; mark(i, i = at + 1); continue
      }
    }
    if (last && lookup(new Map([['on top of each other', 1], ['on each other', 1], ['on top of one another', 1]]), k, i, 5)) {
      const e = lookup(new Map([['on top of each other', 1], ['on each other', 1], ['on top of one another', 1]]), k, i, 5)
      last.arrange = { kind: 'stack', ...span(i, e.next) }; mark(i, i = e.next); continue
    }
    if (MOTION[w] === 'stacked' && last && last.count.n === 1 && /^(?:on|onto)$/.test(t(i + 1) ?? '')) { mark(i, ++i); continue }
    if (/^(?:piled|heaped)$/.test(w) && t(i + 1) === 'up' && last && !joined) { last.arrange ??= { kind: 'pile', ...span(i, i + 2) }; mark(i, i += 2); continue }
    if (MOTION[w] === 'stacked' && last && !joined) { last.arrange ??= { kind: 'stack', ...span(i, i + 1) }; mark(i, ++i); continue }
    if (MOTION[w] && pending?.a === null && pending.b === last) { pending.motion = { kind: 'motion', word: MOTION[w], ...span(i, i + 1) }; mark(i, ++i); continue } // "between two trees hangs a tyre"
    if (MOTION[w] && last && !joined) { last.facts.push({ kind: 'motion', word: MOTION[w], ...span(i, i + 1) }); mark(i, ++i); continue }
    if (/^(?:that|which)$/.test(w) && last) { mark(i, ++i); continue }
    if (/^(?:made|built)$/.test(w) && last && /^(?:of|from)$/.test(t(i + 1) ?? '')) {
      const o = readObject(i + 2)
      if (o) { const whole = last; whole.madeOf = add(o); mark(i, o.next); last = o.plural || o.count ? whole : whole.madeOf; i = o.next; continue }
    }
    if (w === 'of' && last && NOUNS.get(last.noun)?.many) {
      const o = readObject(i + 1)
      if (o && o.count && NOUNS.has(o.noun)) { last.madeOf = add(o); mark(i, o.next); i = o.next; continue }
    }
    if (POSE.has(w) && last) { posed = true; if (/^stand/.test(w)) last.facts.push({ kind: 'motion', word: 'standing', ...span(i, i + 1) }); mark(i, ++i); continue }
    const rel = lookup(RELATIONS, k, i)
    if (rel && !(rel.key === 'to' && !last)) {
      const subject = last
      let next = rel.next
      if (rel.code === 'on' && rel.key === 'on' && last?.facts.at(-1)?.word === 'leaning' && last.facts.at(-1).to === i) rel.code = 'against'
      const it = /^(?:it|them|each other|itself)$/.test(t(next) ?? '')
      if (it && joined && subject) { // "a wall and behind it a magnet"
        while (/^(?:is|are|stands?|sits?|lies|waits?|there)$/.test(t(next + 1) ?? '')) mark(next + 1, ++next + 1)
        const o = readObject(next + 1)
        if (o) { mark(i, next + 1); pending = { rel: rel.code ?? rel.key, a: null, b: root ?? subject, b2: null, sp: span(i, next + 1) }; i = next + 1; continue }
      }
      if (rel.code === 'between' && subject && (next >= k.length || /^[.,]$/.test(t(next)))) {
        const others = out.mentions.filter(m => m !== subject).slice(-2)
        if (others.length === 2) { link('between', subject, others[0], span(i, next), { b2: others[1] }); mark(i, i = next); continue }
      }
      if (it) {
        const others = out.mentions.filter(m => m !== subject), two = t(next) === 'them' && rel.code === 'between' && !(others.at(-1)?.count.n > 1)
        const to = t(next) === 'it' && subject?.host && NOUNS.get(subject.host.noun)?.flat && rel.code !== 'between' ? subject.host : two ? others.at(-2) ?? null : rel.code === 'between' ? others.at(-1) ?? null : hostOf(subject, t(next) === 'it' && rel.code === 'on' ? 'one' : 'any')
        if (subject) link(rel.code ?? rel.key, subject, to, span(i, next + 1), { b2: two ? others.at(-1) ?? null : null, soft: subject.hostSoft || (!two && others.length > 1 && to !== subject.host) })
        mark(i, i = next + 1); continue
      }
      let o = readObject(next)
      // "on the tip of a pole": a part of the thing that matters.
      if (o && !NOUNS.has(o.noun) && !DEVICES.has(o.noun) && !ABSTRACT.has(o.noun) && t(o.next) === 'of') { const whole = readObject(o.next + 1); if (whole) { if (DEVICE_FAMILY.get(whole.noun) !== 'water') out.unread.push(span(next, o.next)); mark(next, o.next + 1); o = whole } }
      if (!o) { if (CONNECT.has(w)) { mark(i, rel.next) } i = rel.next; continue }
      const air = /^(?:gravity|wind|breeze|updraft|crosswind)$/.test(o.noun)
      if (!air && ABSTRACT.has(o.noun) && !NOUNS.has(o.noun)) { mark(i, rel.next); i = rel.next; if (t(i) && !used[i]) { /* the place word itself stays unread */ i = o.next } continue }
      if (PLANETS[o.noun] != null && /^(?:on|in)$/.test(w)) { mark(i, rel.next); i = rel.next; while (/^(?:the|a)$/.test(t(i) ?? '')) i++; continue }
      if (air || o.words.includes('gravity')) { mark(i, rel.next); i = rel.next; while (/^(?:a|the|strong|gentle)$/.test(t(i) ?? '')) mark(i, ++i); continue }
      const b = add(o)
      if (out.mentions.at(-1) === b) b.after = true
      let b2 = null, end = o.next
      if (rel.code === 'between' && b.count.n === 1 && t(end) === 'and') { const p = readObject(end + 1); if (p) { b2 = add(p); end = p.next } }
      mark(i, end)
      if (subject && rel.code === 'ringed') link('around', b, subject, span(i, rel.next))
      else if (subject) link(rel.code ?? rel.key, subject, b, span(i, rel.next), { b2, unknown: rel.code === null, others: posed ? subject.with : [], alt: root !== subject ? root : null })
      else pending = { rel: rel.code ?? rel.key, a: null, b, b2, sp: span(i, rel.next) }
      last = b2 ?? b; joined = posed = false
      i = end
      if (!subject && t(i) === ',') mark(i, ++i)
      continue
    }
    // "one 5 m away and one 8 m away" picks from the objects just named.
    if (w === 'one' && root && !(root.count.n === 1) && readMeasure(k, i + 1)?.kind === 'length') {
      const d = readMeasure(k, i + 1)
      if (/^(?:away|ahead)$/.test(t(d.next) ?? '')) { out.distances.push({ value: d.value, a: root, b: null, pick: true, ...span(i, d.next + 1) }); mark(i, i = d.next + 1); joined = false; continue }
    }
    // A bare word right after an object is a verb, even one that can be a noun: "two blocks slide on", "a beam bridges two boxes".
    if (last && !joined && !pending && NOUNS.has(singularize(w)) && out.mentions.at(-1) === last && last.next === i && !(NOUNS.get(last.noun)?.many && t(i - 1) === 'of')) {
      if (w === 'slide' || w === 'roll') { last.facts.push({ kind: 'motion', word: w === 'roll' ? 'rolling' : 'moving', ...span(i, i + 1) }); mark(i, ++i) } else { i++; joined = true; last = null }
      continue
    }
    // "a crate blocks a doorway": a plural right after one object, with an article behind it, is a verb.
    if (last && !joined && last.count.n === 1 && !pending && NOUNS.has(singularize(w)) && singularize(w) !== w && /^(?:a|an|the)$/.test(t(i + 1) ?? '')) { i++; joined = true; last = null; continue }
    const o = readObject(i)
    // "eight dominoes that starts ...": an unknown bare word right after an object is a verb.
    if (o && !joined && last && !NOUNS.has(o.noun) && !DEVICES.has(o.noun) && !o.count && !o.definite && !/^(?:a|an|another|some)$/.test(w)) { i = Math.max(i + 1, o.at + 1); continue }
    if (o && !(ABSTRACT.has(o.noun) && !NOUNS.has(o.noun))) {
      const fresh = out.mentions.length, m = add(o)
      mark(i, o.next)
      if (out.mentions.length > fresh) {
        m.joined = joined && last ? last : null
        // "a plate and two forks on a table": the plate may or may not be meant too.
        m.with = m.joined && !out.relations.some(r => r.a === m.joined) ? [m.joined, ...(m.joined.with ?? [])] : []
        if (pending?.rel === 'with') { link('with', m, pending.host, span(pending.from, pending.from + 1), pending.soft ? { soft: true } : {}); m.host = pending.host; m.hostSoft = pending.soft; pending = null }
        else if (pending) { if (pending.motion) m.facts.push(pending.motion); link(pending.rel, m, pending.b, pending.sp, { b2: pending.b2 }); pending = null }
        else if (host && m.joined?.host === host) { link('with', m, host, span(o.from, o.from + 1), { soft: true }); m.host = host }
      }
      last = m; root = object ?? m; object = null; joined = posed = false; i = o.next
      continue
    }
    if (o) { if (CONNECT.has(w)) { mark(i, i + 1) } i = Math.max(i + 1, CONNECT.has(w) ? i + 1 : o.next); continue }
    if (CONNECT.has(w) || !/[a-z0-9]/.test(w)) mark(i, i + 1)
    i = Math.max(i + 1, start + 1)
  }
  for (const p of out.phrases) {
    p.of ??= null
    p.next = out.mentions.filter(m => m.from >= p.to - 1 && m.from <= p.to + 4)[0] ?? null
    p.after = out.mentions.filter(m => m.at >= p.to)
  }
  // Facts inside an object keep their own status, so words covered by the object itself are read.
  for (let q = 0; q < k.length; q++) if (!used[q] && !CONNECT.has(k[q].t) && /[a-z0-9]/.test(k[q].t)) {
    const p = out.unread.at(-1)
    if (p && p.to === q) Object.assign(p, span(p.from, q + 1))
    else out.unread.push(span(q, q + 1))
  }
  return out
}
