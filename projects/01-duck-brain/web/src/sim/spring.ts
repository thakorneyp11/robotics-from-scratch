// The lab's drag-to-pull spring (MuJoCo-viewer-style perturbation), shared by both ducks' sims:
// a spring from the grabbed point to the cursor target, applied through xfrc_applied as a force
// at the grab point plus the torque about the body's centre of mass. A UI aid, not robot physics.
import type { MjData, MjModel } from '@mujoco/mujoco'

export interface Perturb {
  body: number
  local: [number, number, number] // grab point in the body frame
  target: [number, number, number] // world point the spring pulls towards
}

export interface PerturbState {
  point: [number, number, number] // the grab point in the world, now
  force: [number, number, number]
}

export class Spring {
  perturb: Perturb | null = null
  state: PerturbState | null = null
  private prevGrab: [number, number, number] | null = null

  clear(): void {
    this.perturb = null
    this.state = null
    this.prevGrab = null
  }

  /** Write xfrc_applied for this physics step (zeroes it once the drag ends). `mass` scales the
   *  spring: k = 60 N/m per kg, half-critically damped, force capped at 3 x the weight. */
  apply(model: MjModel, data: MjData, dt: number, massBody = 1): void {
    const xfrc = data.xfrc_applied as Float64Array
    const p = this.perturb
    if (!p) {
      if (this.state) {
        xfrc.fill(0)
        this.state = null
        this.prevGrab = null
      }
      return
    }
    const b = p.body
    const xpos = data.xpos as Float64Array
    const xmat = data.xmat as Float64Array
    const xipos = data.xipos as Float64Array
    const m = xmat.subarray(9 * b, 9 * b + 9)
    const [lx, ly, lz] = p.local
    const w: [number, number, number] = [
      xpos[3 * b] + m[0] * lx + m[1] * ly + m[2] * lz,
      xpos[3 * b + 1] + m[3] * lx + m[4] * ly + m[5] * lz,
      xpos[3 * b + 2] + m[6] * lx + m[7] * ly + m[8] * lz,
    ]
    const mass = (model.body_subtreemass as Float64Array)[massBody] // the whole robot
    const k = 60 * mass // N/m
    const c = 2 * Math.sqrt(k * mass) * 0.5
    const v = this.prevGrab ? w.map((x, i) => (x - this.prevGrab![i]) / dt) : [0, 0, 0]
    this.prevGrab = w
    const f = w.map((x, i) => k * (p.target[i] - x) - c * v[i]) as [number, number, number]
    const fmax = 3 * mass * 9.81
    const fn = Math.hypot(...f)
    if (fn > fmax) for (let i = 0; i < 3; i++) f[i] *= fmax / fn
    const r = [w[0] - xipos[3 * b], w[1] - xipos[3 * b + 1], w[2] - xipos[3 * b + 2]]
    xfrc.fill(0)
    xfrc[6 * b] = f[0]
    xfrc[6 * b + 1] = f[1]
    xfrc[6 * b + 2] = f[2]
    xfrc[6 * b + 3] = r[1] * f[2] - r[2] * f[1]
    xfrc[6 * b + 4] = r[2] * f[0] - r[0] * f[2]
    xfrc[6 * b + 5] = r[0] * f[1] - r[1] * f[0]
    this.state = { point: w, force: f }
  }
}
