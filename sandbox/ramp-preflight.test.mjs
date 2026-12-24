// Tests for exact Ramp wedge collision preflight:
// Box, Cylinder, Domino, Cone, and Ball resting on a slope, hovering just above it,
// and truly sunk into it — verifying both synchronous pairPenetration/preflightGeometry
// and exact Rapier preflightRapier + compileScene.
import assert from 'node:assert/strict'
import { initPhysics } from './src/physics.js'
import { make, sample } from './src/world.js'
import { pairPenetration, preflightGeometry, preflightRapier } from './src/preflight.js'
import { compileScene, SCENE_FORMAT, SCENE_VERSION } from './src/scene-ir.js'

await initPhysics()

// Ramp centered at [0, h/2, 0] with size [w, h, d] and rot [0, 0, 0]:
// High edge at x = -w/2 (y = h), low edge at x = +w/2 (y = 0).
// Slope angle theta = atan2(h, w); outward unit normal n = (sin(theta), cos(theta), 0) = (h, w, 0) / hypot(h, w).
// Rotating a body by rotZ = -theta*180/pi aligns its local +Y axis with n!
const W = 4.0, H = 1.6, D = 2.4
const theta = Math.atan2(H, W)
const deg = theta * 180 / Math.PI
const nx = Math.sin(theta), ny = Math.cos(theta)

// Point on the slope surface at x = x0 (world Y = h * (0.5 - x0 / w))
function pointOnSlope(x0, normalOffset) {
  const ySurf = H * (0.5 - x0 / W)
  return [x0 + nx * normalOffset, ySurf + ny * normalOffset, 0]
}

const ramp = make('Ramp', [0, H / 2, 0], { id: 'ramp', name: 'Ramp', size: [W, H, D], rot: [0, 0, 0], dynamic: false })

const cases = [
  { name: 'Crate (Box)', kind: 'Box', size: [0.6, 0.5, 0.6], halfY: 0.25 },
  { name: 'Barrel (Cylinder)', kind: 'Cylinder', size: [0.44, 0.7, 0.44], halfY: 0.35 },
  { name: 'Domino', kind: 'Domino', size: [0.18, 1.0, 0.6], halfY: 0.5 },
  { name: 'Cone', kind: 'Cone', size: [0.44, 0.7, 0.44], halfY: 0.35 },
  { name: 'Ball', kind: 'Ball', size: [0.5, 0.5, 0.5], halfY: 0.25 },
]

for (const c of cases) {
  const rot = c.kind === 'Ball' ? [0, 0, 0] : [0, 0, -deg]
  // 1) Resting cleanly on slope (+0.002 m contact margin, inside the ramp's AABB!)
  const resting = make(c.kind, pointOnSlope(0.4, c.halfY + 0.002), { id: 'obj', name: c.name, size: c.size, rot, dynamic: true, mass: 1.5 })
  // 2) Hovering 4 cm above the slope (still well inside the ramp's bounding box!)
  const above = make(c.kind, pointOnSlope(0.4, c.halfY + 0.04), { id: 'obj', name: c.name, size: c.size, rot, dynamic: true, mass: 1.5 })
  // 3) Truly sunk 6 cm into the slope
  const sunk = make(c.kind, pointOnSlope(0.4, c.halfY - 0.06), { id: 'obj', name: c.name, size: c.size, rot, dynamic: true, mass: 1.5 })

  const checkWorld = (body) => {
    const w = sample('empty')
    w.items = [ramp, body]
    return {
      pen: pairPenetration(body, ramp),
      geom: preflightGeometry(w, { tol: 0.005 }),
      rap: preflightRapier(w, { tol: 0.006 }),
    }
  }

  const rRest = checkWorld(resting)
  const rAbove = checkWorld(above)
  const rSunk = checkWorld(sunk)

  assert(rRest.pen <= 0.003, `${c.name} resting on slope should have ~0 penetration, got ${rRest.pen}`)
  assert.deepEqual(rRest.geom, [], `${c.name} resting on slope failed preflightGeometry: ${JSON.stringify(rRest.geom)}`)
  assert.deepEqual(rRest.rap, [], `${c.name} resting on slope failed preflightRapier: ${JSON.stringify(rRest.rap)}`)

  assert(rAbove.pen <= 0, `${c.name} hovering above slope should have <=0 penetration, got ${rAbove.pen}`)
  assert.deepEqual(rAbove.geom, [], `${c.name} hovering above slope failed preflightGeometry: ${JSON.stringify(rAbove.geom)}`)
  assert.deepEqual(rAbove.rap, [], `${c.name} hovering above slope failed preflightRapier: ${JSON.stringify(rAbove.rap)}`)

  assert(rSunk.pen >= 0.045, `${c.name} sunk 6 cm into slope must report >=4.5 cm penetration, got ${rSunk.pen}`)
  assert.equal(rSunk.geom.length, 1, `${c.name} sunk into slope must fail preflightGeometry`)
  assert.equal(rSunk.rap.length, 1, `${c.name} sunk into slope must fail preflightRapier`)

  console.log(`  ✓ ${c.name} on ramp: resting pen=${(rRest.pen * 100).toFixed(2)} cm | above pen=${(rAbove.pen * 100).toFixed(2)} cm | sunk pen=${(rSunk.pen * 100).toFixed(2)} cm (Rapier=${(rSunk.rap[0].depth * 100).toFixed(2)} cm)`)
}

// Also verify rotated ramp (rot: [0, 180, 0] — facing opposite direction!) with a crate resting, above, and sunk!
{
  const ramp180 = make('Ramp', [0, H / 2, 0], { id: 'ramp180', name: 'Ramp 180', size: [W, H, D], rot: [0, 180, 0], dynamic: false })
  // High edge at +W/2, low edge at -W/2; outward normal = (-sin(theta), cos(theta), 0); rotZ = +deg
  const pt180 = (x0, off) => [x0 - nx * off, H * (0.5 + x0 / W) + ny * off, 0]
  const crateRest = make('Box', pt180(-0.4, 0.252), { id: 'c', name: 'Crate', size: [0.6, 0.5, 0.6], rot: [0, 0, deg], dynamic: true })
  const crateSunk = make('Box', pt180(-0.4, 0.19), { id: 'c', name: 'Crate', size: [0.6, 0.5, 0.6], rot: [0, 0, deg], dynamic: true })
  assert(pairPenetration(crateRest, ramp180) <= 0.003, 'Crate resting on rotated 180-deg ramp must have ~0 pen')
  assert(pairPenetration(crateSunk, ramp180) >= 0.045, 'Crate sunk into rotated 180-deg ramp must report overlap')
  console.log('  ✓ Crate on rotated (180°) ramp passed resting & sunk checks.')
}

// End-to-end compileScene check: a crate resting on a ramp compiles & passes preflight cleanly,
// while a crate sunk into the ramp fails compileScene with a real overlap error!
{
  const goodSpec = {
    format: SCENE_FORMAT, version: SCENE_VERSION, name: 'Crate on ramp',
    actor: 'crate', goal: 'Travel 2 m',
    parts: [
      { id: 'ramp', kind: 'ramp', name: 'Ramp', pos: [0, H / 2, 0], size: [W, H, D], friction: 0.7, color: '#efbf36' },
      { id: 'crate', kind: 'box', name: 'Crate', pos: pointOnSlope(0.4, 0.252), size: [0.6, 0.5, 0.6], rot: [0, 0, -deg], dynamic: true, mass: 2.0, friction: 0.85, expectMotion: true, color: '#4168e0' },
    ],
  }
  const built = compileScene(goodSpec, { runSettle: true, runRapierPreflight: true })
  assert.equal(built.world.items.length, 2)

  const badSpec = structuredClone(goodSpec)
  badSpec.parts[1].pos = pointOnSlope(0.4, 0.18)
  assert.throws(() => compileScene(badSpec, { runSettle: false, runRapierPreflight: true }), /overlap/i, 'Sunk crate must fail compileScene preflight')
  console.log('  ✓ compileScene accepts crate resting on ramp and rejects crate sunk into ramp.')
}

console.log('ALL RAMP WEDGE PREFLIGHT TESTS PASSED!')
