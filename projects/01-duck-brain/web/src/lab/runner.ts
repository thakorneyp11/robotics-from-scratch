// Runs a duck's sim (LabSim: Open Duck or Microduck) against the wall clock: each animation frame adds its duration x the
// playback speed to an accumulator and runs that many physics steps (2 ms / 5 ms), capped per frame so a
// slow machine runs behind real time instead of spiralling. Keeps a per-control-step track of the
// base (for the speed readout) and stops at a fall, as DuckSim.run(stop_on_fall=True) does.
import type { LabSim, LoopSnapshot } from '@/sim/labSim'
import type { OpenDuckSim } from '@/sim/openDuckSim'

type AnySim = LabSim<LoopSnapshot, unknown>
type SnapOf<T extends AnySim> = NonNullable<ReturnType<T['physicsStep']>>

export interface TrackPoint {
  t: number // sim time of the control step
  x: number // base position, world, m
  y: number
  yaw: number // rad
  fwd: number // base velocity along its heading, m/s
}

const MAX_SIM_PER_FRAME = 0.12 // s of sim per frame at most
const TRACK_MAX = 30_000 // 10 min at 50 Hz

/** Heading of a MuJoCo quaternion (w, x, y, z) about world z. */
export function yawOf(q: ArrayLike<number>, at = 3): number {
  const [w, x, y, z] = [q[at], q[at + 1], q[at + 2], q[at + 3]]
  return Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
}

export class Runner<T extends AnySim = OpenDuckSim> {
  readonly sim: T
  speed = 1
  paused = false
  stopOnFall = true
  fell = false
  /** qpos / qvel addresses of the robot's free joint (0 unless a scene puts another free body first). */
  baseAt = 0
  baseVelAt = 0
  readonly track: TrackPoint[] = []
  /** Called for every control step (the stage loop publishes to React from here). */
  onSnapshot: ((s: SnapOf<T>) => void) | null = null
  private acc = 0
  // wall-clock accounting: sim seconds per wall second, ms of compute per frame
  private window: { wall: number; sim: number; cpu: number; frames: number } = { wall: 0, sim: 0, cpu: 0, frames: 0 }
  stats = { realtime: 0, msPerFrame: 0, fps: 0 }

  constructor(sim: T) {
    this.sim = sim
  }

  reset(opts?: Parameters<T['reset']>[0]): void {
    this.sim.reset(opts)
    this.acc = 0
    this.fell = false
    this.track.length = 0
  }

  /** Advance by one animation frame of `dtWall` seconds; returns the physics steps run. */
  advance(dtWall: number): number {
    const t0 = performance.now()
    let n = 0
    if (!this.paused && !this.fell) {
      this.acc += dtWall * this.speed
      n = Math.floor(this.acc / this.sim.dt + 1e-9)
      const cap = Math.ceil(MAX_SIM_PER_FRAME / this.sim.dt)
      if (n > cap) {
        n = cap
        this.acc = 0 // behind real time: drop the backlog
      } else {
        this.acc -= n * this.sim.dt
      }
      for (let i = 0; i < n && !this.fell; i++) this.step()
    }
    const w = this.window
    w.wall += dtWall
    w.sim += n * this.sim.dt
    w.cpu += performance.now() - t0
    w.frames += 1
    if (w.wall >= 1) {
      this.stats = { realtime: w.sim / w.wall, msPerFrame: w.cpu / w.frames, fps: w.frames / w.wall }
      this.window = { wall: 0, sim: 0, cpu: 0, frames: 0 }
    }
    return n
  }

  /** One physics step (and the control step, when one is due). */
  step(): SnapOf<T> | null {
    const s = this.sim.physicsStep() as SnapOf<T> | null
    if (s) this.record(s)
    return s
  }

  /** While paused: run to the end of the next control step. */
  stepControl(): SnapOf<T> | null {
    if (this.fell) return null
    for (;;) {
      const s = this.step()
      if (s || this.fell) return s
    }
  }

  private record(s: SnapOf<T>): void {
    const q = s.qpos
    const b = this.baseAt
    const v = this.baseVelAt
    const yaw = yawOf(q, b + 3)
    const fwd = s.qvel[v] * Math.cos(yaw) + s.qvel[v + 1] * Math.sin(yaw) // free joint: world-frame linear velocity
    if (this.track.length >= TRACK_MAX) this.track.shift()
    this.track.push({ t: s.t, x: q[b], y: q[b + 1], yaw, fwd })
    if (s.fallen && this.stopOnFall) this.fell = true
    this.onSnapshot?.(s)
  }

  /** Mean forward speed along the heading over the last `seconds` of sim time. */
  meanForward(seconds = 2): number | null {
    const tr = this.track
    if (tr.length < 2) return null
    const tEnd = tr[tr.length - 1].t
    let sum = 0
    let n = 0
    for (let i = tr.length - 1; i >= 0 && tr[i].t > tEnd - seconds; i--) {
      sum += tr[i].fwd
      n++
    }
    return n ? sum / n : null
  }

  /** Heading change since reset, degrees, wrapped to (-180, 180]. */
  headingChange(): number | null {
    const tr = this.track
    if (tr.length < 2) return null
    let d = ((tr[tr.length - 1].yaw - tr[0].yaw) * 180) / Math.PI
    d = ((((d + 180) % 360) + 360) % 360) - 180
    return d
  }
}
