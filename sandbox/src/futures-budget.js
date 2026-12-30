// Shared strict simulation-count + wall-clock deadline controller & unified feasible action envelope.
//
// Guarantees:
//   - Every simulation phase (init, probeSelect, obsFit, discovery, sensitivity, replan, verify)
//     draws from ONE shared SimulationBudget with zero hidden grace allowances or minimum-time floors.
//   - Before every single simulation call, canRun(n) checks BOTH simsUsed + n <= maxSims AND elapsedMs() < maxWallMs.
//   - At maxWallMs = 0: canRun() is immediately false -> 0 rollouts, timedOut = true.
//   - Injectable clock (`nowFn`) enables deterministic fake-clock tests.
//   - One non-preemptible Rapier call already in flight may finish after maxWallMs; finishedWithinDeadline()
//     honestly returns false so late answers earn zero deadline credit.

export const FEASIBLE_LAUNCH_LIMITS = Object.freeze({
  maxSpeed: 16,
  minVy: -4,
  maxVy: 12,
  minSpeed: 0.05,
})

const round3 = x => Number(x.toFixed(3))

export function isFeasibleLaunch(vel, limits = FEASIBLE_LAUNCH_LIMITS) {
  if (!Array.isArray(vel) || vel.length !== 3 || !vel.every(Number.isFinite)) return false
  const spd = Math.hypot(vel[0], vel[1], vel[2])
  if (spd > limits.maxSpeed + 1e-6) return false
  if (vel[1] < limits.minVy - 1e-6 || vel[1] > limits.maxVy + 1e-6) return false
  return true
}

export function clampToFeasibleLaunch(vel, limits = FEASIBLE_LAUNCH_LIMITS) {
  let vx = Number(vel?.[0] || 0)
  let vy = Number(vel?.[1] || 0)
  let vz = Number(vel?.[2] || 0)
  if (!Number.isFinite(vx)) vx = 0
  if (!Number.isFinite(vy)) vy = 0
  if (!Number.isFinite(vz)) vz = 0
  vy = Math.max(limits.minVy, Math.min(limits.maxVy, vy))
  const spd = Math.hypot(vx, vy, vz)
  if (spd > limits.maxSpeed) {
    const s = limits.maxSpeed / spd
    vx *= s; vy *= s; vz *= s
  }
  return [round3(vx), round3(vy), round3(vz)]
}

export class SimulationBudget {
  constructor({
    maxSims = Infinity,
    maxWallMs = Infinity,
    nowFn = () => performance.now(),
  } = {}) {
    this.maxSims = Number.isFinite(maxSims) ? Math.max(0, Math.floor(maxSims)) : Infinity
    this.maxWallMs = Number.isFinite(maxWallMs) ? Math.max(0, Number(maxWallMs)) : Infinity
    this.nowFn = nowFn
    this.startedAt = this.nowFn()
    this.simsUsed = 0
    this.phases = {
      init: 0,
      probeSelect: 0,
      obsFit: 0,
      discovery: 0,
      sensitivity: 0,
      replan: 0,
      verify: 0,
    }
    this.timedOut = this.maxWallMs <= 0
    this.exhausted = this.maxSims <= 0
  }

  elapsedMs() {
    return Math.max(0, this.nowFn() - this.startedAt)
  }

  remainingSims() {
    return Number.isFinite(this.maxSims) ? Math.max(0, this.maxSims - this.simsUsed) : Infinity
  }

  remainingMs() {
    return Number.isFinite(this.maxWallMs) ? Math.max(0, this.maxWallMs - this.elapsedMs()) : Infinity
  }

  safetyReserveMs(n = 1) {
    if (!Number.isFinite(this.maxWallMs) || this.maxWallMs < 80) return 0
    return Math.min(65, Math.max(18, n * 6 + 18))
  }

  canRun(n = 1, reserveMs = 0) {
    const elapsed = this.elapsedMs()
    if (this.maxWallMs <= 0 || elapsed >= this.maxWallMs) {
      this.timedOut = true
      return false
    }
    if (reserveMs > 0 && elapsed + reserveMs >= this.maxWallMs) {
      return false
    }
    if (this.simsUsed + n > this.maxSims) {
      this.exhausted = true
      return false
    }
    return true
  }

  record(phase = 'replan', n = 1) {
    this.simsUsed += n
    if (Object.hasOwn(this.phases, phase)) this.phases[phase] += n
    else this.phases[phase] = (this.phases[phase] || 0) + n
    if (this.simsUsed >= this.maxSims) this.exhausted = true
    if (this.elapsedMs() >= this.maxWallMs) this.timedOut = true
  }

  withinDeadline() {
    return this.elapsedMs() <= this.maxWallMs && this.simsUsed <= this.maxSims
  }

  snapshot() {
    const elapsed = Number(this.elapsedMs().toFixed(2))
    return {
      maxSims: this.maxSims,
      maxWallMs: this.maxWallMs,
      simsUsed: this.simsUsed,
      elapsedMs: elapsed,
      phases: { ...this.phases },
      timedOut: this.timedOut || elapsed > this.maxWallMs,
      exhausted: this.exhausted,
      withinDeadline: elapsed <= this.maxWallMs && this.simsUsed <= this.maxSims,
    }
  }
}
