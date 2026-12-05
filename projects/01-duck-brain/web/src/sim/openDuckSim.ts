// The Open Duck control loop in TypeScript: a copy of DuckSim (projects/01-duck-brain/ducks/open_duck.py),
// which itself reproduces the vendor's MjInfer.run() step for step. Same init, same loop order, same
// observation, same action -> ctrl path; tests/openDuckSim.test.ts checks it against a DuckSim rollout.
//
//   physicsStep():  mj_step, counter += 1, [shove], control when counter % decimation == 0
//   control():      advance phase, sense (one physics step stale: no mj_forward), build the 101-D
//                   observation, run the policy, ctrl = home + 0.25 a, clip to +/-5.24 rad/s x dt
//
// Extra knobs, all off by default, exist for the lab's experiments and its UI aids:
//   decimation 10/12/16 (50 / 41.7 / 31.25 Hz) with the phase clock per step or kept in real time,
//   accelerometer offset on/off, zeroed action history, policy off (ctrl = user targets),
//   a base velocity kick (the README's shove test), a mouse spring (xfrc_applied), and baseHold.
import type { MjData, MjModel } from '@mujoco/mujoco'

import type { Forward, Mlp } from '@/policy/mlp'

import type { DuckMeta } from './meta'
import type { Mujoco } from './mujoco'
import { initOpenDuck, SIM_DT } from './openDuck'

export { SIM_DT }
export const BASE_DECIMATION = 10 // 50 Hz
export const ACTION_SCALE = 0.25
export const DOF_VEL_SCALE = 0.05
export const MAX_MOTOR_VELOCITY = 5.24 // rad/s
export const ACCEL_OFFSET_X = 1.3 // mujoco_infer.py:74
export const PHASE_PERIOD = 27 // PolyReferenceMotion.nb_steps_in_period (the .pkl can't be read here)
export const N_ACT = 14
export const OBS_DIM = 101

export type PhaseClock = 'step' | 'real'

export interface SimOptions {
  decimation: number // physics steps per control step at SIM_DT (10 = 50 Hz)
  phaseClock: PhaseClock // 'step': +1 tick per control step (both vendor loops); 'real': +decimation/10
  accelOffset: boolean // +1.3 on accelerometer x (mujoco_infer.py); training and robot add 0
  zeroHistory: boolean // zero the three last-action slices of the observation
  policy: boolean // false: ctrl = the user's targets, no network
  baseHold: boolean // UI aid: pin the free joint at `heldBase` after every mj_step (not robot physics)
}

export const DEFAULT_OPTIONS: SimOptions = {
  decimation: BASE_DECIMATION,
  phaseClock: 'step',
  accelOffset: true,
  zeroHistory: false,
  policy: true,
  baseHold: false,
}

/** One control step: what was sensed, what the policy saw and did, and the state after it. */
export interface Snapshot {
  k: number // control step index since reset
  t: number // sim time the command was read at: counter * SIM_DT (as DuckSim)
  command: Float64Array // 7
  gyro: Float64Array // 3, rad/s
  accel: Float64Array // 3, m/s^2, raw sensor
  contacts: Float64Array // 2: [left, right]
  phaseI: number
  phase: Float64Array // [cos, sin]
  obs: Float64Array // 101
  forward: Forward | null // normalised obs + every layer's activations (null: policy off)
  action: Float64Array // 14 (zeros when the policy is off)
  target: Float64Array // home + 0.25 a (policy) or the user's targets
  ctrl: Float64Array // what was written to data.ctrl
  actuatorForce: Float64Array // 14, N m, from the last physics step
  jointPos: Float64Array // 14
  qpos: Float64Array // nq
  qvel: Float64Array // nv
  upZ: number // IMU up-vector z
  fallen: boolean
}

export interface Perturb {
  body: number
  local: [number, number, number] // grab point in the body frame
  target: [number, number, number] // world point the spring pulls towards
}

export interface PerturbState {
  point: [number, number, number] // the grab point in the world, now
  force: [number, number, number]
}

interface Addr {
  qpos: Int32Array
  qvel: Int32Array
  gyro: number
  acc: number
  up: number
  feet: number[]
  floor: number
}

function sensorAdr(mj: Mujoco, model: MjModel, name: string): number {
  const id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR.value, name)
  if (id < 0) throw new Error(`sensor '${name}' not found`)
  return (model.sensor_adr as Int32Array)[id]
}

function bodyId(mj: Mujoco, model: MjModel, name: string): number {
  const id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, name)
  if (id < 0) throw new Error(`body '${name}' not found`)
  return id
}

export class OpenDuckSim {
  readonly mj: Mujoco
  readonly model: MjModel
  readonly meta: DuckMeta
  readonly policy: Mlp | null
  readonly dt = SIM_DT
  data!: MjData
  homeCtrl!: Float64Array
  opts: SimOptions
  readonly command = new Float64Array(7)
  /** Policy off: the ctrl targets, rad (initialised to home on reset). */
  readonly userTargets = new Float64Array(N_ACT)
  /** Where baseHold pins the free joint: x y z qw qx qy qz. */
  readonly heldBase = new Float64Array(7)
  perturb: Perturb | null = null
  perturbState: PerturbState | null = null
  /** A command schedule: called at each control step with its sim time, before the command is
   *  read (DuckSim's `cfg.command(t)`); null keeps `command` as set. */
  schedule: ((t: number, command: Float64Array) => void) | null = null
  /** Called after every physics step (after the shove, before control). */
  onPhysics: (() => void) | null = null

  private readonly addr: Addr
  private readonly geomBody: Int32Array // a copy: views into WASM memory detach when the heap grows
  private readonly ctrlLo = new Float64Array(N_ACT)
  private readonly ctrlHi = new Float64Array(N_ACT)
  private pendingKick: [number, number] | null = null
  private lastAction = new Float64Array(N_ACT)
  private lastLastAction = new Float64Array(N_ACT)
  private lastLastLastAction = new Float64Array(N_ACT)
  private motorTargets = new Float64Array(N_ACT)
  private prevMotorTargets = new Float64Array(N_ACT)
  private imitationI = 0
  private readonly imitationPhase = new Float64Array(2)
  private prevGrab: [number, number, number] | null = null
  counter = 0 // physics steps since reset (the vendor's `counter`)
  k = 0 // control steps since reset
  last: Snapshot | null = null

  constructor(mj: Mujoco, model: MjModel, meta: DuckMeta, policy: Mlp | null, opts: Partial<SimOptions> = {}) {
    this.mj = mj
    this.model = model
    this.meta = meta
    this.policy = policy
    this.opts = { ...DEFAULT_OPTIONS, ...opts }
    // the observation and ctrl share one order: joint i drives actuator i (as in DuckSim's JOINTS)
    meta.joints.forEach((j, i) => {
      if (j.actuator !== i) throw new Error(`joint ${j.name}: actuator ${j.actuator}, expected ${i}`)
    })
    if (meta.joints.length !== N_ACT || model.nu !== N_ACT) throw new Error('expected 14 actuated joints')
    // the constants above are DuckSim's; meta.json carries the exporter's copy of them
    const c = meta.control
    const same = (a: number, b: number) => Math.abs(a - b) < 1e-12
    if (c.phase_period_steps !== PHASE_PERIOD || !same(c.accel_offset_x, ACCEL_OFFSET_X) || !same(c.max_motor_velocity, MAX_MOTOR_VELOCITY) || !same(c.dof_vel_scale, DOF_VEL_SCALE) || !same(meta.action_scale, ACTION_SCALE)) {
      throw new Error('meta.json control constants differ from openDuckSim.ts')
    }
    this.addr = {
      qpos: Int32Array.from(meta.joints.map((j) => j.qposadr)),
      qvel: Int32Array.from(meta.joints.map((j) => j.dofadr)),
      gyro: sensorAdr(mj, model, 'gyro'),
      acc: sensorAdr(mj, model, 'accelerometer'),
      up: sensorAdr(mj, model, 'upvector'),
      feet: meta.control.contact_bodies.map((n) => bodyId(mj, model, n)),
      floor: bodyId(mj, model, meta.control.floor_body),
    }
    this.geomBody = Int32Array.from(model.geom_bodyid as Int32Array)
    const range = model.actuator_ctrlrange as Float64Array
    for (let i = 0; i < N_ACT; i++) {
      this.ctrlLo[i] = range[2 * i]
      this.ctrlHi[i] = range[2 * i + 1]
    }
    this.reset()
  }

  /** DuckSim.__init__ again: a fresh MjData, one mj_step from the XML pose, then home. */
  reset(opts: Partial<SimOptions> = {}): void {
    this.opts = { ...this.opts, ...opts }
    if (this.opts.decimation < 1 || !Number.isInteger(this.opts.decimation)) throw new Error('decimation must be a positive integer')
    this.data?.delete()
    const s = initOpenDuck(this.mj, this.model)
    this.data = s.data
    this.homeCtrl = s.homeCtrl
    this.userTargets.set(this.homeCtrl)
    this.lastAction = new Float64Array(N_ACT)
    this.lastLastAction = new Float64Array(N_ACT)
    this.lastLastLastAction = new Float64Array(N_ACT)
    this.motorTargets = Float64Array.from(this.homeCtrl)
    this.prevMotorTargets = Float64Array.from(this.homeCtrl)
    this.imitationI = 0
    this.imitationPhase.fill(0)
    this.counter = 0
    this.k = 0
    this.last = null
    this.pendingKick = null
    this.perturb = null
    this.perturbState = null
    this.prevGrab = null
    const q = this.data.qpos as Float64Array
    this.heldBase.set(q.subarray(0, 7))
  }

  dispose(): void {
    this.data?.delete()
  }

  get decimation(): number {
    return this.opts.decimation
  }

  get controlHz(): number {
    return 1 / (SIM_DT * this.opts.decimation)
  }

  /** Sim time: physics steps since reset x SIM_DT (data.time is one step ahead: init steps once). */
  get time(): number {
    return this.counter * SIM_DT
  }

  /** Add (vx, vy) m/s to the base's world-frame velocity after the next physics step, as the
   *  shove test does (training_eval.shove: qvel[0:2] += kick). */
  kick(vx: number, vy: number): void {
    this.pendingKick = [vx, vy]
  }

  /** One physics step; returns the control step's snapshot when one ran. */
  physicsStep(): Snapshot | null {
    const { mj, model } = this
    this.applyPerturb()
    mj.mj_step(model, this.data)
    if (this.opts.baseHold) this.holdBase()
    this.counter += 1
    if (this.pendingKick) {
      const qvel = this.data.qvel as Float64Array
      qvel[0] += this.pendingKick[0]
      qvel[1] += this.pendingKick[1]
      this.pendingKick = null
    }
    this.onPhysics?.()
    if (this.counter % this.opts.decimation === 0) return this.control()
    return null
  }

  /** Physics steps up to and including the next control step. */
  controlStep(): Snapshot {
    for (;;) {
      const s = this.physicsStep()
      if (s) return s
    }
  }

  private holdBase(): void {
    const q = this.data.qpos as Float64Array
    q.set(this.heldBase, 0)
    const v = this.data.qvel as Float64Array
    v.fill(0, 0, 6)
  }

  /** Spring from the grab point to the target: F = k (target - p) - c v, applied at the grab point
   *  through xfrc_applied (force + the torque about the body's centre of mass). */
  private applyPerturb(): void {
    const xfrc = this.data.xfrc_applied as Float64Array
    const p = this.perturb
    if (!p) {
      if (this.perturbState) {
        xfrc.fill(0)
        this.perturbState = null
        this.prevGrab = null
      }
      return
    }
    const b = p.body
    const xpos = this.data.xpos as Float64Array
    const xmat = this.data.xmat as Float64Array
    const xipos = this.data.xipos as Float64Array
    const m = xmat.subarray(9 * b, 9 * b + 9)
    const [lx, ly, lz] = p.local
    const w: [number, number, number] = [
      xpos[3 * b] + m[0] * lx + m[1] * ly + m[2] * lz,
      xpos[3 * b + 1] + m[3] * lx + m[4] * ly + m[5] * lz,
      xpos[3 * b + 2] + m[6] * lx + m[7] * ly + m[8] * lz,
    ]
    const mass = (this.model.body_subtreemass as Float64Array)[1] // the whole robot
    const k = 60 * mass // N/m
    const c = 2 * Math.sqrt(k * mass) * 0.5
    const v = this.prevGrab ? w.map((x, i) => (x - this.prevGrab![i]) / SIM_DT) : [0, 0, 0]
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
    this.perturbState = { point: w, force: f }
  }

  /** DuckSim.feet_contacts: any contact between a foot body and the floor body. */
  private feetContacts(): Float64Array {
    const out = new Float64Array(2)
    const gb = this.geomBody
    const cv = this.data.contact // a copied vector: delete every item and the vector
    const n = Math.min(this.data.ncon, cv.size())
    const pairs: [number, number][] = []
    for (let i = 0; i < n; i++) {
      const c = cv.get(i)
      if (!c) continue
      pairs.push([gb[c.geom1], gb[c.geom2]])
      c.delete()
    }
    cv.delete()
    const floor = this.addr.floor
    this.addr.feet.forEach((foot, f) => {
      out[f] = pairs.some(([a, b]) => (a === foot && b === floor) || (a === floor && b === foot)) ? 1 : 0
    })
    return out
  }

  private advancePhase(): void {
    const scale = this.opts.phaseClock === 'real' ? this.opts.decimation / BASE_DECIMATION : 1
    this.imitationI += 1.0 * scale
    this.imitationI = this.imitationI % PHASE_PERIOD
    const a = (this.imitationI / PHASE_PERIOD) * 2 * Math.PI
    this.imitationPhase[0] = Math.cos(a)
    this.imitationPhase[1] = Math.sin(a)
  }

  /** The `counter % decimation == 0` block of MjInfer.run(): phase, sense, observe, infer, act. */
  private control(): Snapshot {
    const d = this.data
    const t = this.counter * SIM_DT
    this.schedule?.(t, this.command)
    const command = Float64Array.from(this.command)
    this.advancePhase()

    const sd = d.sensordata as Float64Array // stale by one physics step, as in Python
    const gyro = sd.slice(this.addr.gyro, this.addr.gyro + 3)
    const accel = sd.slice(this.addr.acc, this.addr.acc + 3)
    const upZ = sd[this.addr.up + 2]
    const qpos = d.qpos as Float64Array
    const qvel = d.qvel as Float64Array
    const jointPos = new Float64Array(N_ACT)
    const jointVel = new Float64Array(N_ACT)
    for (let i = 0; i < N_ACT; i++) {
      jointPos[i] = qpos[this.addr.qpos[i]]
      jointVel[i] = qvel[this.addr.qvel[i]]
    }
    const contacts = this.feetContacts()

    const obs = new Float64Array(OBS_DIM)
    let o = 0
    const put = (xs: ArrayLike<number>) => {
      for (let i = 0; i < xs.length; i++) obs[o++] = xs[i]
    }
    put(gyro)
    put([accel[0] + (this.opts.accelOffset ? ACCEL_OFFSET_X : 0), accel[1], accel[2]])
    put(command)
    put(jointPos.map((q, i) => q - this.homeCtrl[i]))
    put(jointVel.map((v) => v * DOF_VEL_SCALE))
    const zero = new Float64Array(N_ACT)
    put(this.opts.zeroHistory ? zero : this.lastAction)
    put(this.opts.zeroHistory ? zero : this.lastLastAction)
    put(this.opts.zeroHistory ? zero : this.lastLastLastAction)
    put(this.motorTargets)
    put(contacts)
    put(this.imitationPhase)

    let forward: Forward | null = null
    let action = new Float64Array(N_ACT)
    let target: Float64Array
    let ctrl: Float64Array
    if (this.opts.policy && this.policy) {
      forward = this.policy.forward(obs)
      action = Float64Array.from(forward.action)
      this.lastLastLastAction = this.lastLastAction
      this.lastLastAction = this.lastAction
      this.lastAction = Float64Array.from(action)
      target = this.homeCtrl.map((h, i) => h + action[i] * ACTION_SCALE)
      const dv = MAX_MOTOR_VELOCITY * (SIM_DT * this.opts.decimation) // the vendor's association
      ctrl = target.map((x, i) => Math.min(Math.max(x, this.prevMotorTargets[i] - dv), this.prevMotorTargets[i] + dv))
      this.prevMotorTargets = Float64Array.from(ctrl)
    } else {
      target = Float64Array.from(this.userTargets)
      ctrl = target.map((x, i) => Math.min(Math.max(x, this.ctrlLo[i]), this.ctrlHi[i]))
      this.prevMotorTargets = Float64Array.from(ctrl)
    }
    this.motorTargets = Float64Array.from(ctrl)
    ;(d.ctrl as Float64Array).set(ctrl)

    const snap: Snapshot = {
      k: this.k,
      t,
      command,
      gyro,
      accel,
      contacts,
      phaseI: this.imitationI,
      phase: Float64Array.from(this.imitationPhase),
      obs,
      forward,
      action,
      target,
      ctrl,
      actuatorForce: Float64Array.from(d.actuator_force as Float64Array),
      jointPos,
      qpos: Float64Array.from(d.qpos as Float64Array),
      qvel: Float64Array.from(d.qvel as Float64Array),
      upZ,
      fallen: upZ < 0, // joystick._get_termination: IMU up-vector z < 0
    }
    this.k += 1
    this.last = snap
    return snap
  }

  /** The command source: a schedule in sim time, or (null) the fixed `command`. */
  setCommand(schedule: ((t: number, command: Float64Array) => void) | null, command?: ArrayLike<number>): void {
    this.schedule = schedule
    if (command) this.command.set(command)
  }

  /** Policy off: joint j's target, rad; reaches ctrl now (applyUserTargets). */
  setUserTarget(j: number, rad: number): void {
    this.userTargets[j] = rad
    this.applyUserTargets()
  }

  /** Policy off: write the user's targets to ctrl now (between control steps too), so a slider
   *  move reaches the servo at physics resolution. */
  applyUserTargets(): void {
    if (this.opts.policy && this.policy) return
    const ctrl = this.data.ctrl as Float64Array
    for (let i = 0; i < N_ACT; i++) ctrl[i] = Math.min(Math.max(this.userTargets[i], this.ctrlLo[i]), this.ctrlHi[i])
  }
}
