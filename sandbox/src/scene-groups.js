// Reusable declarative group templates for `afterimage-scene` v1.
// Every group expands purely into standard parts, joints, openings, and fields
// with zero engine special cases.

const r4 = x => Math.round(x * 1e4) / 1e4

export const BUILTIN_GROUPS = {
  // Enclosed room with optional interior partition wall and live doorway opening.
  room(p = {}) {
    const length = p.length ?? 14
    const width = p.width ?? 6.4
    const wallHeight = p.wallHeight ?? 2.5
    const wallT = p.wallThickness ?? 0.28
    const halfL = length / 2, halfW = width / 2
    const wallColor = p.wallColor ?? '#d8d5cd'
    const trimColor = p.trimColor ?? '#5d6775'
    const parts = [
      { id: 'back_wall', kind: 'box', name: 'Back wall', pos: [-halfL, wallHeight / 2, 0], size: [wallT, wallHeight, width + wallT], color: wallColor },
      { id: 'end_wall', kind: 'box', name: 'End wall', pos: [halfL, wallHeight / 2, 0], size: [wallT, wallHeight, width + wallT], color: wallColor },
      { id: 'left_wall', kind: 'box', name: 'Left wall', pos: [0, wallHeight / 2, -halfW], size: [length, wallHeight, wallT], color: wallColor },
      { id: 'right_wall', kind: 'box', name: 'Right wall', pos: [0, wallHeight / 2, halfW], size: [length, wallHeight, wallT], color: wallColor },
    ]
    const openings = []
    const partitions = p.partitions ?? (p.doorway === false ? [] : [{ x: p.doorX ?? 0, doorZ: p.doorZ ?? 0, doorWidth: p.doorWidth ?? 2.2 }])
    partitions.forEach((pt, idx) => {
      const px = pt.x ?? 0
      const doorW = pt.doorWidth ?? 2.2
      const doorH = Math.min(wallHeight - 0.35, pt.doorHeight ?? wallHeight * 0.72)
      const doorZ = pt.doorZ ?? 0
      const leftSpan = (doorZ - doorW / 2) - (-halfW + wallT / 2)
      const rightSpan = (halfW - wallT / 2) - (doorZ + doorW / 2)
      const deps = []
      if (leftSpan > 0.2) {
        const id = `door_wall_${idx * 2 + 1}`
        parts.push({ id, kind: 'box', name: `Doorway wall ${idx * 2 + 1}`, pos: [px, wallHeight / 2, -halfW + wallT / 2 + leftSpan / 2], size: [wallT, wallHeight, leftSpan], color: trimColor })
        deps.push(id)
      }
      if (rightSpan > 0.2) {
        const id = `door_wall_${idx * 2 + 2}`
        parts.push({ id, kind: 'box', name: `Doorway wall ${idx * 2 + 2}`, pos: [px, wallHeight / 2, halfW - wallT / 2 - rightSpan / 2], size: [wallT, wallHeight, rightSpan], color: trimColor })
        deps.push(id)
      }
      const lintelH = wallHeight - doorH
      if (lintelH > 0.15) {
        const id = `door_header_${idx + 1}`
        parts.push({ id, kind: 'box', name: `Doorway header ${idx + 1}`, pos: [px, doorH + lintelH / 2, doorZ], size: [wallT, lintelH, doorW], color: trimColor })
        deps.push(id)
      }
      const tid = `threshold_${idx + 1}`
      parts.push({ id: tid, kind: 'box', name: `Threshold ${idx + 1}`, pos: [px, 0.015, doorZ], size: [0.34, 0.03, Math.max(0.2, doorW - 0.06)], color: '#e0a93b' })
      deps.push(tid)
      openings.push({
        id: `doorway_${idx + 1}`,
        name: partitions.length === 1 ? 'Doorway' : `Doorway ${idx + 1}`,
        kind: 'doorway',
        axis: 0,
        plane: r4(px),
        xMin: r4(px - wallT / 2),
        xMax: r4(px + wallT / 2),
        yMin: 0,
        yMax: r4(doorH),
        zMin: r4(doorZ - doorW / 2),
        zMax: r4(doorZ + doorW / 2),
        wallTop: r4(wallHeight),
        deps,
      })
    })
    return { parts, openings }
  },

  // Hinged seesaw beam resting symmetrically on a fixed fulcrum.
  seesaw(p = {}) {
    const length = p.length ?? 3.6
    const width = p.width ?? 1.2
    const height = p.height ?? 0.62
    const beamH = 0.18
    return {
      parts: [
        { id: 'fulcrum', kind: 'box', name: 'Seesaw fulcrum', pos: [0, height / 2, 0], size: [0.42, height, width + 0.2], color: '#383e48' },
        { id: 'beam', kind: 'box', name: 'Seesaw beam', pos: [0, height + beamH / 2 + 0.02, 0], size: [length, beamH, width], dynamic: true, mass: p.mass ?? 2.4, friction: 0.55, bounce: 0.1, color: p.color ?? '#efbf36' },
      ],
      joints: [
        { type: 'hinge', a: 'beam', b: 'fulcrum', pivot: [0, height + beamH / 2 + 0.02, 0], axis: [0, 0, 1] },
      ],
    }
  },

  // Swinging pendulum frame + hinged striker paddle.
  pendulum(p = {}) {
    const frameH = p.height ?? 2.85
    const spanZ = p.span ?? 2.1
    const paddleH = frameH - 0.35
    return {
      parts: [
        { id: 'axle', kind: 'box', name: 'Pendulum axle', pos: [0, frameH, 0], size: [0.34, 0.34, spanZ + 0.32], color: '#383e48' },
        { id: 'upright_l', kind: 'box', name: 'Pendulum upright L', pos: [0, frameH / 2, -spanZ / 2], size: [0.24, frameH, 0.24], color: '#5d6775' },
        { id: 'upright_r', kind: 'box', name: 'Pendulum upright R', pos: [0, frameH / 2, spanZ / 2], size: [0.24, frameH, 0.24], color: '#5d6775' },
        { id: 'foot_l', kind: 'box', name: 'Pendulum foot L', pos: [0, 0.1, -spanZ / 2], size: [1.3, 0.2, 0.34], color: '#383e48' },
        { id: 'foot_r', kind: 'box', name: 'Pendulum foot R', pos: [0, 0.1, spanZ / 2], size: [1.3, 0.2, 0.34], color: '#383e48' },
        { id: 'paddle', kind: 'box', name: 'Pendulum paddle', pos: [0, frameH - paddleH / 2, 0], size: [0.3, paddleH, 1.15], dynamic: true, mass: p.mass ?? 2.2, friction: 0.25, bounce: 0.25, color: p.color ?? '#3767e6' },
      ],
      joints: [
        { type: 'hinge', a: 'paddle', b: 'axle', pivot: [0, frameH, 0], axis: [0, 0, 1] },
      ],
    }
  },

  // Vertical-axis spinning windmill built from hub + blade + hinge.
  windmill(p = {}) {
    const hubH = p.height ?? 1.2
    const bladeLen = p.length ?? 3.0
    const spinY = p.spin ?? 2.6
    return {
      parts: [
        { id: 'hub', kind: 'cylinder', name: 'Windmill hub', pos: [0, hubH / 2, 0], size: [0.34, hubH, 0.34], color: '#383e48' },
        { id: 'blade', kind: 'box', name: 'Spinning blade', pos: [0, 0.72, 0], size: [0.24, 0.42, bladeLen], dynamic: true, mass: p.mass ?? 3.2, bounce: 0.45, spin: [0, spinY, 0], color: p.color ?? '#9453d4', expectMotion: true },
      ],
      joints: [
        { type: 'hinge', a: 'blade', b: 'hub', pivot: [0, 0.72, 0], axis: [0, 1, 0] },
      ],
    }
  },

  // Four-legged table with flat tabletop surface.
  table(p = {}) {
    const length = p.length ?? 2.2
    const width = p.width ?? 1.3
    const height = p.height ?? 0.9
    const topT = 0.08
    const legT = 0.1
    const legH = height - topT
    const lx = length / 2 - legT
    const lz = width / 2 - legT
    const color = p.color ?? '#c89b6e'
    return {
      parts: [
        { id: 'top', kind: 'box', name: p.name ?? 'Table top', pos: [0, height - topT / 2, 0], size: [length, topT, width], friction: 0.45, color },
        { id: 'leg_1', kind: 'box', name: 'Table leg 1', pos: [-lx, legH / 2, -lz], size: [legT, legH, legT], color: '#8f6944' },
        { id: 'leg_2', kind: 'box', name: 'Table leg 2', pos: [lx, legH / 2, -lz], size: [legT, legH, legT], color: '#8f6944' },
        { id: 'leg_3', kind: 'box', name: 'Table leg 3', pos: [-lx, legH / 2, lz], size: [legT, legH, legT], color: '#8f6944' },
        { id: 'leg_4', kind: 'box', name: 'Table leg 4', pos: [lx, legH / 2, lz], size: [legT, legH, legT], color: '#8f6944' },
      ],
    }
  },

  // Basketball hoop: pole, backboard, 4-bar square rim, and horizontal (axis: 1) downward hoop opening.
  hoop(p = {}) {
    const rimH = p.height ?? 2.8
    const inner = p.rimSize ?? 0.95
    const bar = 0.07
    const half = inner / 2 + bar / 2
    const boardX = half + 0.16
    return {
      parts: [
        { id: 'pole', kind: 'cylinder', name: 'Hoop pole', pos: [boardX + 0.18, (rimH + 0.5) / 2, 0], size: [0.16, rimH + 0.5, 0.16], color: '#383e48' },
        { id: 'backboard', kind: 'box', name: 'Backboard', pos: [boardX, rimH + 0.45, 0], size: [0.1, 1.35, 1.9], bounce: 0.65, color: '#f6f6f3' },
        { id: 'rim_front', kind: 'box', name: 'Rim front', pos: [-half, rimH, 0], size: [bar, bar, inner + bar * 2], bounce: 0.55, color: '#df3e36' },
        { id: 'rim_back', kind: 'box', name: 'Rim back', pos: [half, rimH, 0], size: [bar, bar, inner + bar * 2], bounce: 0.55, color: '#df3e36' },
        { id: 'rim_left', kind: 'box', name: 'Rim left', pos: [0, rimH, -half], size: [inner, bar, bar], bounce: 0.55, color: '#df3e36' },
        { id: 'rim_right', kind: 'box', name: 'Rim right', pos: [0, rimH, half], size: [inner, bar, bar], bounce: 0.55, color: '#df3e36' },
      ],
      openings: [
        {
          id: 'hoop_opening',
          name: p.name ?? 'Hoop',
          kind: 'hoop',
          axis: 1,
          plane: r4(rimH),
          expectedDir: -1,
          xMin: r4(-inner / 2),
          xMax: r4(inner / 2),
          yMin: r4(rimH - bar),
          yMax: r4(rimH + bar),
          zMin: r4(-inner / 2),
          zMax: r4(inner / 2),
          wallTop: r4(rimH + bar),
          deps: ['rim_front', 'rim_back', 'rim_left', 'rim_right'],
        },
      ],
    }
  },

  // Football / soccer goal frame with two posts, crossbar, backstop, and live goal-line opening.
  goal_frame(p = {}) {
    const width = p.width ?? 4.2
    const height = p.height ?? 2.2
    const depth = p.depth ?? 1.2
    const postT = 0.16
    return {
      parts: [
        { id: 'post_l', kind: 'box', name: 'Goal post L', pos: [0, height / 2, -(width / 2 + postT / 2)], size: [postT, height, postT], color: '#f6f6f3' },
        { id: 'post_r', kind: 'box', name: 'Goal post R', pos: [0, height / 2, width / 2 + postT / 2], size: [postT, height, postT], color: '#f6f6f3' },
        { id: 'crossbar', kind: 'box', name: 'Goal crossbar', pos: [0, height + postT / 2, 0], size: [postT, postT, width + postT * 2], color: '#f6f6f3' },
        { id: 'back_net', kind: 'box', name: 'Goal backstop', pos: [depth, height / 2, 0], size: [0.12, height, width], bounce: 0.15, color: '#e6e5de' },
      ],
      openings: [
        {
          id: 'goal_opening',
          name: p.name ?? 'Goal',
          kind: 'goal',
          axis: 0,
          plane: 0,
          xMin: r4(-postT / 2),
          xMax: r4(postT / 2),
          yMin: 0,
          yMax: r4(height),
          zMin: r4(-width / 2),
          zMax: r4(width / 2),
          wallTop: r4(height + postT),
          deps: ['post_l', 'post_r', 'crossbar'],
        },
      ],
    }
  },

  // High-bounce trampoline pad + frame (pure rigid-body restitution + optional spring updraft pad).
  trampoline(p = {}) {
    const width = p.width ?? 2.4
    const length = p.length ?? 2.4
    const height = p.height ?? 0.36
    return {
      parts: [
        { id: 'frame', kind: 'box', name: 'Trampoline frame', pos: [0, height / 2 - 0.04, 0], size: [length + 0.25, height - 0.08, width + 0.25], color: '#383e48' },
        { id: 'pad', kind: 'box', name: p.name ?? 'Trampoline pad', pos: [0, height - 0.04, 0], size: [length, 0.08, width], bounce: 0.98, friction: 0.2, color: '#15a79c' },
      ],
      fields: [
        {
          id: 'bounce_assist',
          enabled: true,
          center: [0, height + 0.35, 0],
          size: [length, 0.7, width],
          acceleration: [0, p.boostY ?? 28, 0],
        },
      ],
    }
  },

  // Open-top rigid bucket / bin container with 4 walls, bottom, and a first-class container volume.
  bucket(p = {}) {
    const width = p.width ?? 0.9
    const depth = p.depth ?? 0.9
    const height = p.height ?? 0.7
    const wallT = p.wallT ?? 0.08
    const color = p.color ?? '#4168e0'
    const label = p.name ?? 'Bucket'
    const halfW = width / 2, halfD = depth / 2
    return {
      parts: [
        { id: 'bottom', kind: 'box', name: `${label} bottom`, pos: [0, wallT / 2, 0], size: [width, wallT, depth], friction: 0.65, bounce: 0.12, color },
        { id: 'wall_l', kind: 'box', name: `${label} wall L`, pos: [r4(-halfW - wallT / 2), r4(height / 2), 0], size: [wallT, height, r4(depth + 2 * wallT)], friction: 0.45, bounce: 0.15, color },
        { id: 'wall_r', kind: 'box', name: `${label} wall R`, pos: [r4(halfW + wallT / 2), r4(height / 2), 0], size: [wallT, height, r4(depth + 2 * wallT)], friction: 0.45, bounce: 0.15, color },
        { id: 'wall_f', kind: 'box', name: `${label} wall F`, pos: [0, r4(height / 2), r4(-halfD - wallT / 2)], size: [width, height, wallT], friction: 0.45, bounce: 0.15, color },
        { id: 'wall_b', kind: 'box', name: `${label} wall B`, pos: [0, r4(height / 2), r4(halfD + wallT / 2)], size: [width, height, wallT], friction: 0.45, bounce: 0.15, color },
      ],
      openings: [
        {
          id: 'cavity',
          name: label,
          kind: 'container',
          axis: 1,
          plane: r4(height),
          expectedDir: -1,
          xMin: r4(-halfW),
          xMax: r4(halfW),
          yMin: r4(wallT),
          yMax: r4(height),
          zMin: r4(-halfD),
          zMax: r4(halfD),
          wallTop: r4(height),
          deps: ['bottom', 'wall_l', 'wall_r', 'wall_f', 'wall_b'],
        },
      ],
    }
  },
}
