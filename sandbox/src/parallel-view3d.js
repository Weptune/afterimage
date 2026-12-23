// Synchronized dual 3D side-by-side viewport for counterfactual timeline replay.
// Matches the Afterimage studio look (warm light, PCF shadows, grid, createView meshes)
// with ONE shared camera pose & lockstep OrbitControls across both canvases.
import * as T from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { Line2 } from 'three/addons/lines/Line2.js'
import { LineGeometry } from 'three/addons/lines/LineGeometry.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import { createView } from './world.js'

function makeRenderer(canvas) {
  const r = new T.WebGLRenderer({ canvas, antialias: true, alpha: false, preserveDrawingBuffer: true })
  r.setPixelRatio(Math.min(typeof devicePixelRatio === 'number' ? devicePixelRatio : 1, 2))
  r.setClearColor(0xf6f5f0, 1)
  r.shadowMap.enabled = true
  r.shadowMap.type = T.PCFShadowMap
  r.toneMapping = T.ACESFilmicToneMapping
  r.toneMappingExposure = 1.04
  return r
}

function makeStudioScene() {
  const scene = new T.Scene()
  scene.background = new T.Color(0xf6f5f0)
  const sun = new T.DirectionalLight(0xfff6df, 2.2)
  sun.castShadow = true
  sun.shadow.mapSize.set(1024, 1024)
  sun.shadow.bias = -0.00025
  const hemi = new T.HemisphereLight(0xffffff, 0xf2e8d8, 1.9)
  const floor = new T.Mesh(new T.PlaneGeometry(400, 400), new T.ShadowMaterial({ opacity: 0.22 }))
  floor.receiveShadow = true
  floor.rotation.x = -Math.PI / 2
  const grid = new T.GridHelper(240, 240, 0xc7c6bc, 0xd8d7ce)
  grid.material.transparent = true
  grid.material.opacity = 0.55
  grid.position.y = -0.003
  const objects = new T.Group()
  const overlays = new T.Group()
  scene.add(sun, sun.target, hemi, grid, floor, objects, overlays)
  return { scene, sun, objects, overlays }
}

function buildLine(coords, color, opacity = 0.9, dashed = false, linewidth = 3) {
  if (!coords || coords.length < 6) return null
  if (dashed) {
    const geom = new T.BufferGeometry()
    geom.setAttribute('position', new T.BufferAttribute(new Float32Array(coords), 3))
    const mat = new T.LineDashedMaterial({ color, dashSize: 0.16, gapSize: 0.1, transparent: true, opacity, depthWrite: false })
    const line = new T.Line(geom, mat)
    line.computeLineDistances()
    line.renderOrder = 4
    return line
  }
  const geom = new LineGeometry().setPositions(coords)
  const mat = new LineMaterial({ color, linewidth, transparent: true, opacity, depthWrite: false, depthTest: false })
  mat.resolution.set(440, 270)
  const line = new Line2(geom, mat)
  line.renderOrder = 5
  return line
}

function makeDivergenceHalo() {
  const geom = new T.TorusGeometry(0.62, 0.055, 14, 36)
  const mat = new T.MeshBasicMaterial({ color: 0xd9381e, transparent: true, opacity: 0.9, depthTest: false })
  const mesh = new T.Mesh(geom, mat)
  mesh.rotation.x = Math.PI / 2
  mesh.renderOrder = 6
  mesh.visible = false
  return mesh
}

export class ParallelStage3D {
  constructor(canvasLeft, canvasRight) {
    this.canvasL = canvasLeft
    this.canvasR = canvasRight
    this.rendererL = makeRenderer(canvasLeft)
    this.rendererR = makeRenderer(canvasRight)
    this.studioL = makeStudioScene()
    this.studioR = makeStudioScene()
    this.camera = new T.PerspectiveCamera(38, 420 / 260, 0.05, 600)
    this.controlsL = new OrbitControls(this.camera, canvasLeft)
    this.controlsR = new OrbitControls(this.camera, canvasRight)
    for (const c of [this.controlsL, this.controlsR]) {
      c.enableDamping = false
      c.maxPolarAngle = Math.PI * 0.49
      c.minDistance = 2
      c.maxDistance = 120
    }
    let syncing = false
    const syncFrom = (src, dst) => {
      if (syncing) return
      syncing = true
      dst.target.copy(src.target)
      dst.update()
      syncing = false
      this.render()
    }
    this.controlsL.addEventListener('change', () => syncFrom(this.controlsL, this.controlsR))
    this.controlsR.addEventListener('change', () => syncFrom(this.controlsR, this.controlsL))
    this.viewsL = new Map()
    this.viewsR = new Map()
    this.haloL = makeDivergenceHalo()
    this.haloR = makeDivergenceHalo()
    this.liveTrailL = null
    this.liveTrailR = null
    this.data = null
    this.resizeObs = new ResizeObserver(() => this.render())
    this.resizeObs.observe(canvasLeft)
    this.resizeObs.observe(canvasRight)
  }

  clearStudio(studio, viewsMap) {
    for (const grp of [studio.objects, studio.overlays]) {
      grp.traverse(n => {
        if (n.geometry && n !== this.haloL && n !== this.haloR) n.geometry.dispose()
        if (n.material && n !== this.haloL && n !== this.haloR) {
          for (const m of [n.material].flat()) m.dispose()
        }
      })
      grp.clear()
    }
    viewsMap.clear()
  }

  load(replayData, assets = new Map()) {
    this.data = replayData
    this.clearStudio(this.studioL, this.viewsL)
    this.clearStudio(this.studioR, this.viewsR)

    const populate = (studio, viewsMap, side, accentHex, otherPath, halo) => {
      for (const o of side.items) {
        const v = createView(o, assets)
        studio.objects.add(v)
        viewsMap.set(o.id, v)
      }
      const otherGhost = buildLine(otherPath, 0x8e919a, 0.52, true)
      const fullOwn = buildLine(side.path, accentHex, 0.32, true)
      const liveLine = buildLine(side.path, accentHex, 0.96, false, 3.2)
      if (otherGhost) studio.overlays.add(otherGhost)
      if (fullOwn) studio.overlays.add(fullOwn)
      if (liveLine) studio.overlays.add(liveLine)
      studio.overlays.add(halo)
      return { line: liveLine, path: side.path, accentHex }
    }

    this.liveTrailL = populate(this.studioL, this.viewsL, replayData.orig, 0x2c5cc5, replayData.mod.path, this.haloL)
    this.liveTrailR = populate(this.studioR, this.viewsR, replayData.mod, 0xd95f18, replayData.orig.path, this.haloR)

    // Frame ONE shared camera + lighting around BOTH worlds' combined bounding box!
    const box = new T.Box3().setFromObject(this.studioL.objects)
    box.union(new T.Box3().setFromObject(this.studioR.objects))
    for (const p of [replayData.orig.path, replayData.mod.path]) {
      for (let i = 0; i < p.length; i += 3) box.expandByPoint(new T.Vector3(p[i], p[i + 1], p[i + 2]))
    }
    const center = box.getCenter(new T.Vector3())
    const size = box.getSize(new T.Vector3())
    const radius = Math.max(size.length() * 0.55, 2.5)

    for (const studio of [this.studioL, this.studioR]) {
      studio.sun.target.position.copy(center)
      studio.sun.position.copy(center).addScaledVector(new T.Vector3(-0.9, 1.8, 1.1), radius)
      const sc = studio.sun.shadow.camera
      Object.assign(sc, { left: -radius * 1.4, right: radius * 1.4, top: radius * 1.4, bottom: -radius * 1.4, far: radius * 6 })
      sc.updateProjectionMatrix()
    }

    const dist = radius * 1.95
    this.camera.position.copy(center).add(new T.Vector3(-0.34 * dist, 0.80 * dist, 0.78 * dist))
    this.controlsL.target.copy(center)
    this.controlsR.target.copy(center)
    this.controlsL.update()
    this.controlsR.update()
    this.render()
  }

  setFrame(frame) {
    const d = this.data
    if (!d) return
    const f = Math.max(0, Math.min(d.frames - 1, frame))
    const applySide = (side, viewsMap, liveLine, halo) => {
      const nDyn = side.dynamicIds.length
      const poses = side.poses
      let divTargetPos = null
      for (let slot = 0; slot < nDyn; slot++) {
        const id = side.dynamicIds[slot]
        const v = viewsMap.get(id)
        if (!v) continue
        const off = (f * nDyn + slot) * 7
        v.position.set(poses[off], poses[off + 1], poses[off + 2])
        v.quaternion.set(poses[off + 3], poses[off + 4], poses[off + 5], poses[off + 6])
        if (d.firstDiv && id === d.firstDiv.bodyId) divTargetPos = v.position
      }
      if (liveLine?.line) {
        const end = Math.max(6, Math.min(liveLine.path.length, (f + 1) * 3))
        liveLine.line.geometry.setPositions(liveLine.path.slice(0, end))
      }
      if (d.firstDiv && f >= d.firstDiv.frame && divTargetPos) {
        halo.visible = true
        halo.position.copy(divTargetPos)
      } else {
        halo.visible = false
      }
    }
    applySide(d.orig, this.viewsL, this.liveTrailL, this.haloL)
    applySide(d.mod, this.viewsR, this.liveTrailR, this.haloR)
    this.render()
  }

  render() {
    const wL = Math.max(240, this.canvasL.clientWidth || this.canvasL.width || 420)
    const hL = Math.max(180, this.canvasL.clientHeight || this.canvasL.height || 260)
    const wR = Math.max(240, this.canvasR.clientWidth || this.canvasR.width || 420)
    const hR = Math.max(180, this.canvasR.clientHeight || this.canvasR.height || 260)
    this.camera.aspect = wL / hL
    this.camera.updateProjectionMatrix()
    for (const lt of [this.liveTrailL, this.liveTrailR]) {
      lt?.line?.material?.resolution?.set(wL, hL)
    }
    this.rendererL.setSize(wL, hL, false)
    this.rendererR.setSize(wR, hR, false)
    this.rendererL.render(this.studioL.scene, this.camera)
    this.rendererR.render(this.studioR.scene, this.camera)
  }

  dispose() {
    this.resizeObs.disconnect()
    this.controlsL.dispose()
    this.controlsR.dispose()
    this.clearStudio(this.studioL, this.viewsL)
    this.clearStudio(this.studioR, this.viewsR)
    this.haloL.geometry.dispose(); this.haloL.material.dispose()
    this.haloR.geometry.dispose(); this.haloR.material.dispose()
    this.rendererL.dispose()
    this.rendererR.dispose()
  }
}
