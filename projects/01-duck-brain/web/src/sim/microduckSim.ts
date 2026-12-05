// The Microduck control loop in TypeScript: a copy of MicroduckSim (projects/01-duck-brain/ducks/
// microduck.py), which reproduces Pollen's infer_policy.py without its viewer. Same init, same loop
// order, same float32 observation, same Skills state machine; tests/microduckSim.test.ts checks it
// against MicroduckSim runs (fixtures/micro/*.json).
//
//   controlStep:  keys -> joystick -> skill timers; sense (no mj_forward: the state the last mj_step
//                 left), 61-D float32 observation, policy (ELU MLP, raw outputs: no tanh, no clip),
//                 target = HOME + scale * action (float32), [robotd low-pass], BAM q_target
//   physics x 4:  [as_trained command delay], BAM update (ctrl, dof_frictionloss, dof_damping), mj_step
//
// The model is the raw scene XML as compiled in the browser; this file applies bam_convert and the
// controller's armature itself (bam.ts) and undoes them on reset, so one compiled scene serves
// every option. Options that need another scene (backlash, ball, rollers) need another model.
import type { MjData, MjModel } from '@mujoco/mujoco'

import type { Forward } from '@/policy/mlp'

import { BamController, convertModel, servoIndex, type BamIndex } from './bam'
import type { LoopSnapshot } from './labSim'
import type { MicroControlMeta, MicroMeta } from './meta'
import type { Mujoco } from './mujoco'
import { Pcg64 } from './pcg64'
import { Spring, type Perturb, type PerturbState } from './spring'

export const N_ACT = 14
export const OBS_DIM = 61
export const COMMAND_DIM = 13
const HEAD = [5, 6, 7, 8] // HEAD = slice(5, 9)
const f32 = Math.fround

export type Mode = 'reference' | 'as_trained' | 'as_deployed'
export type SceneKey = 'default' | 'ball' | 'rollers' | 'backlash'
export type SkillKey = 'sit' | 'ground_pick' | 'kick_left' | 'kick_right' | 'roulade'
export type Slot = 'walking' | 'standing' | 'sitstand' | 'ground_pick' | 'kick_left' | 'kick_right' | 'roulade'
const BEHAVIORS = ['kick_left', 'kick_right', 'roulade'] as const
const CHAINING = ['roulade'] // manifest "chain": true

/** A policy: float32 observation in, its forward pass (action = raw outputs) out. */
export type PolicyFn = (obs: Float32Array) => Forward

export interface MicroOptions {
  mode: Mode
  decimation: number // physics steps per control step at 5 ms (4 = 50 Hz; 3 / 5 / 6 = 66.7 / 40 / 33.3 Hz)
  bam: boolean // false: the XML position actuators (infer_policy --no-bam)
  vin: number // BAM supply voltage, and the pack voltage robotd's voltage compensation reads
  vinDropGain: number
  maxCurrent: number | null
  zeroLastAction: boolean
  rawAccelerometer: boolean
  // mode presets (null / 'mode' = the mode's value, as Config.get)
  actionScale: number | null
  lowpass: [number, number] | null | 'mode'
  voltageAdapt: boolean | null
  backlash: boolean | null
  integrator: 'euler' | 'implicitfast' | null
  solverIterations: [number, number] | null | 'mode'
  cmdDelay: [number, number] | null
  jointVelLag: number | null
  // Skills (Config)
  switchThreshold: number
  groundPickPeriod: number
  behaviorS: Record<string, number>
  sitRiseS: number | null
  chain: number
  // lab only
  policy: boolean // false: BAM targets = the user's targets, no network
  baseHold: boolean // pin the free joint after every mj_step (a UI aid, not robot physics)
}

export function defaultOptions(c: MicroControlMeta): MicroOptions {
  return {
    mode: 'reference',
    decimation: c.decimation,
    bam: true,
    vin: c.bam.vin,
    vinDropGain: c.bam.vin_drop_gain ?? 0,
    maxCurrent: c.bam.max_current,
    zeroLastAction: false,
    rawAccelerometer: false,
    actionScale: null,
    lowpass: 'mode',
    voltageAdapt: null,
    backlash: null,
    integrator: null,
    solverIterations: 'mode',
    cmdDelay: null,
    jointVelLag: null,
    switchThreshold: c.switch_threshold,
    groundPickPeriod: c.ground_pick_period,
    behaviorS: { ...c.behavior_s },
    sitRiseS: null,
    chain: 0,
    policy: true,
    baseHold: false,
  }
}

/** Python's experiments.micro_configs kwargs -> options (camelCase), for the lab's switches. */
export function optionsFromConfig(cfg: Record<string, unknown>, control: MicroControlMeta): Partial<MicroOptions> {
  const o: Partial<MicroOptions> = {}
  for (const [k, v] of Object.entries(cfg)) {
    if (k === 'control_hz') o.decimation = Math.round(1 / ((v as number) * control.sim_dt))
    else if (k === 'zero_last_action') o.zeroLastAction = v as boolean
    else if (k === 'raw_accelerometer') o.rawAccelerometer = v as boolean
    else if (k === 'bam') o.bam = v as boolean
    else if (k === 'backlash') o.backlash = v as boolean
    else if (k === 'mode') o.mode = v as Mode
    else if (k === 'action_scale') o.actionScale = v as number
    else if (k === 'lowpass') o.lowpass = v as [number, number] | null
    else if (k === 'vin') o.vin = v as number
    else if (k === 'collisions') continue // the lab has the ground-contact robot only
    else throw new Error(`optionsFromConfig: unknown Config field ${k}`)
  }
  return o
}

/** Resolved mode presets (Config.get). */
export interface Resolved {
  actionScale: number
  lowpass: [number, number] | null
  voltageAdapt: boolean
  backlash: boolean
  integrator: 'euler' | 'implicitfast'
  solverIterations: [number, number] | null
  cmdDelay: [number, number]
  jointVelLag: number
}

export function resolve(o: MicroOptions, c: MicroControlMeta): Resolved {
  const m = c.modes[o.mode] as Record<string, unknown>
  if (!m) throw new Error(`unknown mode ${o.mode}`)
  const pick = <T>(v: T | null, k: string): T => (v === null ? (m[k] as T) : v)
  return {
    actionScale: pick(o.actionScale, 'action_scale'),
    lowpass: o.lowpass === 'mode' ? (m.lowpass as [number, number] | null) : o.lowpass,
    voltageAdapt: pick(o.voltageAdapt, 'voltage_adapt'),
    backlash: pick(o.backlash, 'backlash'),
    integrator: pick(o.integrator, 'integrator'),
    solverIterations: o.solverIterations === 'mode' ? (m.solver_iterations as [number, number] | null) : o.solverIterations,
    cmdDelay: pick(o.cmdDelay, 'cmd_delay'),
    jointVelLag: pick(o.jointVelLag, 'joint_vel_lag'),
  }
}

/** The scene file an option set and a skill scene need (backlash is the default scene's variant). */
export function sceneOf(o: MicroOptions, c: MicroControlMeta, skillScene: 'default' | 'ball' | 'rollers' = 'default'): SceneKey {
  if (resolve(o, c).backlash) {
    if (skillScene !== 'default') throw new Error(`backlash: the lab has no ${skillScene} scene with backlash`)
    return 'backlash'
  }
  return skillScene
}

export interface BamSnapshot {
  vinEff: number
  load: number
  duty: Float64Array
  volts: Float64Array
  torque: Float64Array
  frictionloss: Float64Array
  damping: Float64Array
  external: Float64Array
  frictionForce: Float64Array
  stribeck: Float64Array
}

export interface SkillState {
  policy: string // Skills.current_policy
  behavior: string | null
  timeLeft: number
  chainsLeft: number
  groundPick: boolean
  groundPickPhase: number
  sitMode: boolean
  sitRiseLeft: number | null
}

/** One control step (LoopSnapshot's fields, as Open Duck's, plus the Microduck's own). */
export interface MicroSnapshot extends LoopSnapshot {
  policy: string // which network ran (Skills.current_policy)
  gravity: Float64Array // 3, projected gravity as the observation read it
  jointVel: Float64Array // 14
  qTarget: Float64Array // 14, BAM's firmware target after the low-pass (Python's `ctrl`)
  bam: BamSnapshot | null // after the control period's last physics step
  skill: SkillState
  tilt: number // deg
  wheelVel: Float64Array
  ball: Float64Array | null // ball position, world
  delayLag: number | null // as_trained: the lag drawn at the last physics step
}

class Skills {
  readonly sim: MicroduckSim
  vel = new Float32Array(3)
  head = new Float32Array(4)
  body = new Float32Array(6)
  command = new Float32Array(COMMAND_DIM)
  sitMode = false
  sitRiseLeft: number | null = null
  groundPickMode = false
  groundPickPhase = 0
  behaviorMode: string | null = null
  behaviorTimeLeft = 0
  chainsLeft = 0
  current = 'walking'
  private lastJoystick: Float64Array | null = null
  private prevTwist = new Float64Array(3)

  constructor(sim: MicroduckSim) {
    this.sim = sim
  }

  private has(s: Slot): boolean {
    return !!this.sim.policies[s]
  }

  joystick(c: Float64Array): void {
    if (this.lastJoystick && c.every((x, i) => x === this.lastJoystick![i])) return
    const first = this.lastJoystick === null
    this.lastJoystick = Float64Array.from(c)
    this.head = Float32Array.from(c.subarray(3, 7))
    this.body = Float32Array.from(c.subarray(7, 13))
    if (first || !(c[0] === this.prevTwist[0] && c[1] === this.prevTwist[1] && c[2] === this.prevTwist[2])) this.setVel(c[0], c[1], c[2])
    else this.updateCommand()
    this.prevTwist = Float64Array.from(c.subarray(0, 3))
  }

  key(name: string): void {
    if (name === 'sit') this.toggleSit()
    else if (name === 'ground_pick') this.triggerGroundPick()
    else if ((BEHAVIORS as readonly string[]).includes(name)) this.triggerBehavior(name)
    else throw new Error(`unknown key ${name}`)
  }

  tick(dt: number): void {
    this.updateGroundPickPhase(dt)
    this.updateBehavior(dt)
    this.updateSitRise(dt)
  }

  updateCommand(): void {
    if (this.behaviorMode !== null) {
      this.command = new Float32Array(COMMAND_DIM)
      return
    }
    const cmd = new Float32Array(COMMAND_DIM)
    if (this.current === 'walking') cmd.set(this.vel, 0)
    else if (this.current === 'sit') cmd[0] = this.sitMode ? 1 : 0
    cmd.set(this.head, 3)
    cmd.set(this.body, 7)
    this.command = cmd
  }

  private updatePolicySession(): void {
    if (!(this.has('walking') && this.has('standing'))) return
    if (this.groundPickMode || this.sitMode || this.behaviorMode !== null) return
    // np.linalg.norm of a float32 vector (computed in double here: the threshold is 0.05)
    const mag = Math.hypot(this.vel[0], this.vel[1], this.vel[2])
    const next = mag <= this.sim.opts.switchThreshold ? 'standing' : 'walking'
    if (next !== this.current) {
      this.current = next
      this.updateCommand()
    }
  }

  setVel(vx: number, vy: number, wz: number): void {
    this.vel = Float32Array.of(vx, vy, wz)
    this.updatePolicySession()
    this.updateCommand()
  }

  private backToGait(): void {
    this.vel = new Float32Array(3)
    if (this.has('walking')) this.current = 'walking'
    else if (this.has('standing')) this.current = 'standing'
    else this.current = 'sit'
    this.updateCommand()
  }

  private triggerGroundPick(): void {
    if (!this.has('ground_pick') || this.groundPickMode || this.sitMode || this.behaviorMode !== null) return
    this.groundPickMode = true
    this.groundPickPhase = 0
    this.current = 'ground_pick'
  }

  private updateGroundPickPhase(dt: number): void {
    if (!this.groundPickMode) return
    const next = this.groundPickPhase + dt / this.sim.opts.groundPickPeriod
    if (next >= this.sim.meta.control.end_phase) {
      this.groundPickMode = false
      this.backToGait()
      return
    }
    this.groundPickPhase = next
    this.command[0] = Math.cos(2 * Math.PI * this.groundPickPhase)
    this.command[1] = Math.sin(2 * Math.PI * this.groundPickPhase)
    this.command[2] = 0
  }

  private triggerBehavior(name: string): void {
    if (!this.has(name as Slot) || this.behaviorMode !== null || this.groundPickMode || this.sitMode) return
    if (name === 'kick_left' || name === 'kick_right') this.sim.placeBall(name === 'kick_left' ? 'left' : 'right')
    this.behaviorMode = name
    this.behaviorTimeLeft = this.sim.opts.behaviorS[name]
    this.chainsLeft = this.sim.opts.chain
    this.vel = new Float32Array(3)
    this.current = name
    this.updateCommand()
  }

  private updateBehavior(dt: number): void {
    if (this.behaviorMode === null) return
    this.behaviorTimeLeft -= dt
    if (this.behaviorTimeLeft <= 0) {
      if (CHAINING.includes(this.behaviorMode) && this.chainsLeft > 0) {
        this.chainsLeft -= 1
        this.behaviorTimeLeft = this.sim.opts.behaviorS[this.behaviorMode]
        return
      }
      this.behaviorMode = null
      this.backToGait()
    }
  }

  private toggleSit(): void {
    if (!this.has('sitstand') || this.groundPickMode || this.behaviorMode !== null) return
    if (this.sitRiseLeft !== null) return
    this.sitMode = !this.sitMode
    if (this.sitMode) {
      this.vel = new Float32Array(3)
      this.current = 'sit'
    } else if (this.sim.opts.sitRiseS !== null) this.sitRiseLeft = this.sim.opts.sitRiseS
    this.updateCommand()
  }

  private updateSitRise(dt: number): void {
    if (this.sitRiseLeft === null) return
    this.sitRiseLeft -= dt
    if (this.sitRiseLeft <= 0) {
      this.sitRiseLeft = null
      this.backToGait()
    }
  }

  /** current_policy -> the Sessions slot it runs. */
  slot(): Slot {
    return (this.current === 'sit' ? 'sitstand' : this.current) as Slot
  }

  state(): SkillState {
    return {
      policy: this.current,
      behavior: this.behaviorMode,
      timeLeft: this.behaviorTimeLeft,
      chainsLeft: this.chainsLeft,
      groundPick: this.groundPickMode,
      groundPickPhase: this.groundPickPhase,
      sitMode: this.sitMode,
      sitRiseLeft: this.sitRiseLeft,
    }
  }
}

interface Addr {
  qpos: Int32Array
  qvel: Int32Array
  blQpos: Int32Array | null
  blQvel: Int32Array | null
  gyro: number
  acc: number
  trunk: number
  baseQ: number
  baseV: number
  feet: number[]
  floor: number
  ballQ: number | null
  ballV: number | null
  wheels: Int32Array
  passiveDofs: Int32Array
}

const PRISTINE_KEYS = ['actuator_gainprm', 'actuator_biasprm', 'actuator_biastype', 'actuator_forcelimited', 'actuator_forcerange', 'actuator_ctrllimited', 'actuator_ctrlspec', 'actuator_gear', 'dof_damping', 'dof_frictionloss', 'dof_solref', 'dof_solimp', 'dof_armature'] as const
type Arr = Float64Array | Int32Array | Uint8Array
const PRISTINE = new WeakMap<MjModel, { arrays: Map<string, Arr>; opt: { integrator: number; iterations: number; ls_iterations: number } }>()

function id(mj: Mujoco, model: MjModel, type: 'mjOBJ_JOINT' | 'mjOBJ_BODY' | 'mjOBJ_GEOM' | 'mjOBJ_SENSOR', name: string, required = true): number {
  const i = mj.mj_name2id(model, mj.mjtObj[type].value, name)
  if (i < 0 && required) throw new Error(`${type} '${name}' not found`)
  return i
}

export class MicroduckSim {
  readonly mj: Mujoco
  readonly model: MjModel
  readonly meta: MicroMeta
  readonly scene: SceneKey
  readonly dt: number
  policies: Partial<Record<Slot, PolicyFn>>
  data!: MjData
  opts: MicroOptions
  res!: Resolved
  readonly home: Float32Array
  /** The joystick (13: twist, head pose, body pose), applied when it changes (Skills.joystick). */
  readonly joystick = new Float64Array(COMMAND_DIM)
  /** A command schedule: called at each control step with t = k * control_dt (Config.command). */
  schedule: ((t: number, command: Float64Array) => void) | null = null
  /** Test hook: replaces the policy's action (teacher forcing). */
  actionOverride: ((k: number, obs: Float32Array) => Float32Array | null) | null = null
  /** Called after every physics step (after the shove). */
  onPhysics: (() => void) | null = null
  /** Policy off: BAM targets, rad (HOME on reset). */
  readonly userTargets = new Float64Array(N_ACT)
  readonly heldBase = new Float64Array(7)
  readonly spring = new Spring()
  bam: BamController | null = null
  skills!: Skills
  counter = 0
  k = 0
  last: MicroSnapshot | null = null

  private readonly addr: Addr
  private readonly idx: BamIndex
  private readonly pristine: Map<string, Arr>
  private readonly pristineOpt: { integrator: number; iterations: number; ls_iterations: number }
  private lastAction = new Float32Array(N_ACT)
  private prevTargets: Float64Array | null = null
  private prevJointVel: Float32Array | null = null
  private rng: Pcg64 | null = null
  private delayHist: Float64Array[] = []
  private qCmd: Float64Array | null = null
  private lastLag: number | null = null
  private clock = 0
  private keys: string[] = []
  private events: [number, string][] = []
  private pending: MicroSnapshot | null = null
  private pendingKick: [number, number] | null = null

  constructor(mj: Mujoco, model: MjModel, meta: MicroMeta, scene: SceneKey, policies: Partial<Record<Slot, PolicyFn>>, opts: Partial<MicroOptions> = {}) {
    this.mj = mj
    this.model = model
    this.meta = meta
    this.scene = scene
    this.policies = policies
    this.opts = { ...defaultOptions(meta.control), ...opts }
    this.home = Float32Array.from(meta.control.home_f32)
    this.dt = meta.control.sim_dt
    if (model.nu !== N_ACT) throw new Error(`expected ${N_ACT} actuators, got ${model.nu}`)
    this.idx = servoIndex(mj, model)
    const names = meta.joints.map((j) => j.name)
    this.idx.jointIds.forEach((j, i) => {
      if (mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT.value, j) !== names[i]) throw new Error(`actuator ${i} drives joint ${j}, expected ${names[i]}`)
    })
    const hasBacklash = id(mj, model, 'mjOBJ_JOINT', `passive_${names[0]}_backlash`, false) >= 0
    if (hasBacklash !== (scene === 'backlash')) throw new Error(`scene ${scene}: backlash joints ${hasBacklash ? 'present' : 'absent'}`)
    const qadr = model.jnt_qposadr as Int32Array
    const dadr = model.jnt_dofadr as Int32Array
    const bl = hasBacklash ? names.map((n) => id(mj, model, 'mjOBJ_JOINT', `passive_${n}_backlash`)) : null
    const sensorAdr = model.sensor_adr as Int32Array
    const fj = id(mj, model, 'mjOBJ_JOINT', 'trunk_base_freejoint')
    const ball = id(mj, model, 'mjOBJ_JOINT', 'ball_free', false)
    const wheels: number[] = []
    const passive: number[] = []
    for (let j = 0; j < model.njnt; j++) {
      const n = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT.value, j) ?? ''
      if (n.endsWith('_wheel')) wheels.push(dadr[j])
      if (n.startsWith('passive_')) passive.push(dadr[j])
    }
    this.addr = {
      qpos: this.idx.qpos,
      qvel: this.idx.dof,
      blQpos: bl ? Int32Array.from(bl, (j) => qadr[j]) : null,
      blQvel: bl ? Int32Array.from(bl, (j) => dadr[j]) : null,
      gyro: sensorAdr[id(mj, model, 'mjOBJ_SENSOR', 'imu_ang_vel')],
      acc: sensorAdr[id(mj, model, 'mjOBJ_SENSOR', 'imu_accel')],
      trunk: id(mj, model, 'mjOBJ_BODY', 'trunk_base'),
      baseQ: qadr[fj],
      baseV: dadr[fj],
      feet: meta.control.foot_geoms.map((n) => id(mj, model, 'mjOBJ_GEOM', n, false)).filter((g) => g >= 0),
      floor: id(mj, model, 'mjOBJ_GEOM', 'floor'),
      ballQ: ball >= 0 ? qadr[ball] : null,
      ballV: ball >= 0 ? dadr[ball] : null,
      wheels: Int32Array.from(wheels),
      passiveDofs: Int32Array.from(passive),
    }
    // the compiled scene as it came from the XML (kept per model, as a model outlives its sims):
    // reset restores it before converting again
    let p = PRISTINE.get(model)
    if (!p) {
      p = {
        arrays: new Map(PRISTINE_KEYS.map((k) => [k, (model[k] as Arr).slice()])),
        opt: { integrator: model.opt.integrator, iterations: model.opt.iterations, ls_iterations: model.opt.ls_iterations },
      }
      PRISTINE.set(model, p)
    }
    this.pristine = p.arrays
    this.pristineOpt = p.opt
    this.reset()
  }

  get decimation(): number {
    return this.opts.decimation
  }

  get controlDt(): number {
    return this.decimation * this.dt
  }

  get controlHz(): number {
    return 1 / this.controlDt
  }

  /** Sim time: physics steps since reset x 5 ms. */
  get time(): number {
    return this.counter * this.dt
  }

  get perturb(): Perturb | null {
    return this.spring.perturb
  }

  set perturb(p: Perturb | null) {
    this.spring.perturb = p
  }

  get perturbState(): PerturbState | null {
    return this.spring.state
  }

  /** MicroduckSim.__init__ again (a fresh copy of the converted model and a fresh MjData). */
  reset(opts: Partial<MicroOptions> = {}): void {
    const { mj, model } = this
    this.opts = { ...this.opts, ...opts }
    const o = this.opts
    if (o.decimation < 1 || !Number.isInteger(o.decimation)) throw new Error('decimation must be a positive integer')
    const c = this.meta.control
    const r = (this.res = resolve(o, c))
    if (r.backlash !== (this.scene === 'backlash')) throw new Error(`backlash=${r.backlash} needs the ${r.backlash ? 'backlash' : 'non-backlash'} scene, this sim has ${this.scene}`)

    // the model: restore the XML values, then load_model (bam_convert) and __init__'s edits
    for (const [k, v] of this.pristine) (model[k as (typeof PRISTINE_KEYS)[number]] as Arr).set(v as never)
    const opt = model.opt
    opt.integrator = this.pristineOpt.integrator
    opt.iterations = this.pristineOpt.iterations
    opt.ls_iterations = this.pristineOpt.ls_iterations
    opt.timestep = c.sim_dt
    if (o.bam) convertModel(model, this.idx, c.bam, o.vin)
    if (r.integrator === 'implicitfast') opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST.value
    if (r.solverIterations) [opt.iterations, opt.ls_iterations] = r.solverIterations
    if (this.scene === 'rollers') {
      const fl = model.dof_frictionloss as Float64Array
      for (const d of this.addr.passiveDofs) fl[d] = c.wheel_frictionloss
    }
    this.data?.delete()
    this.data = new mj.MjData(model)
    const d = this.data
    if (o.bam) {
      this.bam = new BamController(mj, c.bam, this.idx, o.vin)
      this.bam.vinDropGain = o.vinDropGain || null
      this.bam.maxCurrent = o.maxCurrent
      this.bam.install(mj, model, d) // armature + mj_setConst(model, data), as MujocoController
      this.bam.backlashQpos = this.addr.blQpos
    } else {
      this.bam = null
      // derived constants back to the plain model's (a BAM run changed the armature); on a
      // scratch MjData, because Python's no-BAM path never runs mj_setConst on its data
      const tmp = new mj.MjData(model)
      mj.mj_setConst(model, tmp)
      tmp.delete()
    }

    this.lastAction = new Float32Array(N_ACT)
    this.prevTargets = null
    this.prevJointVel = null
    this.rng = new Pcg64(c.delay_rng)
    this.delayHist = []
    this.qCmd = null
    this.lastLag = null
    this.skills = new Skills(this)
    this.schedule?.(0, this.joystick)
    this.skills.joystick(this.joystick)
    const q = d.qpos as Float64Array
    const b = this.addr.baseQ
    q[b] = 0
    q[b + 1] = 0
    q[b + 2] = this.scene === 'rollers' ? c.trunk_z0_roller : c.trunk_z0
    q.set([1, 0, 0, 0], b + 3)
    this.addr.qpos.forEach((a, i) => (q[a] = this.home[i]))
    this.bam?.reset(d)
    this.userTargets.set(this.home)
    this.setTargets(Float64Array.from(this.home))
    mj.mj_forward(model, d)

    this.counter = 0
    this.k = 0
    this.clock = 0
    this.keys = []
    this.last = null
    this.pending = null
    this.pendingKick = null
    this.spring.clear()
    this.heldBase.set((d.qpos as Float64Array).subarray(b, b + 7))
  }

  dispose(): void {
    this.data?.delete()
  }

  /** Scripted key presses: [control step, key] (Config.events), processed at that step. */
  setEvents(events: [number, string][]): void {
    this.events = [...events].sort((a, b) => a[0] - b[0])
  }

  /** A key press (sit, ground_pick, kick_left, kick_right, roulade), handled at the next control step. */
  key(name: SkillKey): void {
    this.keys.push(name)
  }

  /** Add (vx, vy) m/s to the base's world-frame velocity after the next physics step (the shove test). */
  kick(vx: number, vy: number): void {
    this.pendingKick = [vx, vy]
  }

  /** PolicyInference._place_ball: the ball at rest ahead of the kicking foot, in the trunk's yaw frame. */
  placeBall(foot: 'left' | 'right'): void {
    const a = this.addr
    if (a.ballQ === null || a.ballV === null) return
    const b = this.meta.control.ball
    const q = this.data.qpos as Float64Array
    const x = q[a.baseQ]
    const y = q[a.baseQ + 1]
    const [qw, qx, qy, qz] = [q[a.baseQ + 3], q[a.baseQ + 4], q[a.baseQ + 5], q[a.baseQ + 6]]
    const yaw = Math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    const offY = foot === 'right' ? -b.offset_abs_y : b.offset_abs_y
    const bx = x + Math.cos(yaw) * b.offset_x - Math.sin(yaw) * offY
    const by = y + Math.sin(yaw) * b.offset_x + Math.cos(yaw) * offY
    q.set([bx, by, b.radius, 1, 0, 0, 0], a.ballQ)
    ;(this.data.qvel as Float64Array).fill(0, a.ballV, a.ballV + 6)
  }

  /** skills.py capture(): pre-place the ball, then mj_forward (the one extra forward Python makes). */
  preplaceBall(foot: 'left' | 'right'): void {
    this.placeBall(foot)
    this.mj.mj_forward(this.model, this.data)
  }

  // --- sensing ---------------------------------------------------------------------------------
  private jointPos(): Float64Array {
    const q = this.data.qpos as Float64Array
    const { qpos, blQpos } = this.addr
    return Float64Array.from(qpos, (a, i) => (blQpos ? q[a] + q[blQpos[i]] : q[a]))
  }

  private jointVel(): Float64Array {
    const v = this.data.qvel as Float64Array
    const { qvel, blQvel } = this.addr
    return Float64Array.from(qvel, (a, i) => (blQvel ? v[a] + v[blQvel[i]] : v[a]))
  }

  /** infer_policy quat_rotate_inverse(quat, [0, 0, -1]) in float32, op for op (np.cross included). */
  private projectedGravity(): Float32Array {
    const xq = this.data.xquat as Float64Array
    const i = 4 * this.addr.trunk
    const w = f32(xq[i])
    const a = [f32(xq[i + 1]), f32(xq[i + 2]), f32(xq[i + 3])]
    const v = [0, 0, -1]
    const cross = (p: number[], q: number[]) => [f32(f32(p[1] * q[2]) - f32(p[2] * q[1])), f32(f32(p[2] * q[0]) - f32(p[0] * q[2])), f32(f32(p[0] * q[1]) - f32(p[1] * q[0]))]
    const t = cross(a, v).map((x) => f32(x * 2))
    const c2 = cross(a, t)
    return Float32Array.from(v, (x, k) => f32(f32(x - f32(w * t[k])) + c2[k]))
  }

  /** --raw-accelerometer: -accel / |accel| (float32; the norm summed in order, numpy may use BLAS). */
  private rawAccelerometer(): Float32Array {
    const sd = this.data.sensordata as Float64Array
    const neg = [0, 1, 2].map((k) => -f32(sd[this.addr.acc + k]))
    const mag = f32(Math.sqrt(f32(f32(f32(neg[0] * neg[0]) + f32(neg[1] * neg[1])) + f32(neg[2] * neg[2]))))
    return mag > 0.1 ? Float32Array.from(neg, (x) => f32(x / mag)) : this.projectedGravity()
  }

  private upZ(): number {
    return (this.data.xmat as Float64Array)[9 * this.addr.trunk + 8]
  }

  private feetContacts(): Float64Array {
    const out = new Float64Array(2)
    const { feet, floor } = this.addr
    if (!feet.length) return out
    const cv = this.data.contact
    const n = Math.min(this.data.ncon, cv.size())
    for (let i = 0; i < n; i++) {
      const c = cv.get(i)
      if (!c) continue
      feet.forEach((g, j) => {
        if ((c.geom1 === g && c.geom2 === floor) || (c.geom1 === floor && c.geom2 === g)) out[j] = 1
      })
      c.delete()
    }
    cv.delete()
    return out
  }

  // --- acting ----------------------------------------------------------------------------------
  private setTargets(targets: Float64Array): void {
    if (this.bam) {
      if (this.res.cmdDelay[1] > 0) this.qCmd = Float64Array.from(targets)
      else this.bam.qTarget.set(targets)
    } else (this.data.ctrl as Float64Array).set(targets)
  }

  /** Policy off: joint j's target, rad, sent now. */
  setUserTarget(j: number, rad: number): void {
    this.userTargets[j] = rad
    this.applyUserTargets()
  }

  applyUserTargets(): void {
    if (this.opts.policy && this.policies.walking) return
    this.setTargets(Float64Array.from(this.userTargets))
  }

  /** One loop iteration of infer_policy.main up to the physics steps (MicroduckSim.control). */
  private control(): MicroSnapshot {
    const d = this.data
    const o = this.opts
    const r = this.res
    const t = this.k * this.controlDt
    let dt = 0
    if (this.k > 0) {
      const prev = this.clock
      this.clock = this.clock + this.controlDt
      dt = this.clock - prev
    }
    while (this.events.length && this.events[0][0] <= this.k) this.skills.key(this.events.shift()![1])
    for (const k of this.keys.splice(0)) this.skills.key(k)
    this.schedule?.(t, this.joystick)
    this.skills.joystick(this.joystick)
    this.skills.tick(dt)
    const upZ = this.upZ()
    const qpos = Float64Array.from(d.qpos as Float64Array)
    const qvel = Float64Array.from(d.qvel as Float64Array)
    const contacts = this.feetContacts()
    const wheelVel = Float64Array.from(this.addr.wheels, (a) => qvel[a])

    const sd = d.sensordata as Float64Array
    const gyro = Float32Array.from(sd.subarray(this.addr.gyro, this.addr.gyro + 3))
    const grav = o.rawAccelerometer ? this.rawAccelerometer() : this.projectedGravity()
    const q = this.jointPos()
    const jpos = Float32Array.from(q, (x, i) => f32(f32(x) - this.home[i]))
    let jvel: Float32Array = Float32Array.from(this.jointVel())
    if (r.jointVelLag) {
      const cur = jvel
      jvel = this.prevJointVel ?? cur
      this.prevJointVel = cur
    }
    const last = o.zeroLastAction ? new Float32Array(N_ACT) : this.lastAction
    const command = Float32Array.from(this.skills.command)
    const obs = new Float32Array(OBS_DIM)
    let at = 0
    for (const part of [gyro, grav, jpos, jvel, last, command]) {
      obs.set(part, at)
      at += part.length
    }

    let forward: Forward | null = null
    let action = new Float32Array(N_ACT)
    let target: Float64Array
    let ctrl: Float64Array
    const slot = this.skills.slot()
    const net = this.policies[slot]
    if (o.policy && net) {
      const forced = this.actionOverride?.(this.k, obs) ?? null
      if (forced) action = Float32Array.from(forced)
      else {
        forward = net(obs)
        action = Float32Array.from(forward.action)
      }
      this.lastAction = Float32Array.from(action)
      let scale = r.actionScale
      if (r.voltageAdapt) scale = scale * (this.meta.control.nominal_v / Math.min(Math.max(o.vin, this.meta.control.volt_clamp[0]), this.meta.control.volt_clamp[1]))
      const s32 = f32(scale)
      const t32 = Float32Array.from(action, (a, i) => f32(this.home[i] + f32(a * s32)))
      target = Float64Array.from(t32)
      ctrl = Float64Array.from(t32)
      if (r.lowpass) {
        if (this.prevTargets) {
          const prev = this.prevTargets
          ctrl = ctrl.map((x, i) => {
            const al = HEAD.includes(i) ? r.lowpass![0] : r.lowpass![1]
            return al * x + (1 - al) * prev[i]
          })
        }
        this.prevTargets = Float64Array.from(ctrl)
      }
    } else {
      target = Float64Array.from(this.userTargets)
      ctrl = Float64Array.from(target)
    }
    this.setTargets(ctrl)

    const snap: MicroSnapshot = {
      k: this.k,
      t,
      policy: this.skills.current,
      command: Float64Array.from(command),
      gyro: Float64Array.from(gyro),
      gravity: Float64Array.from(grav),
      contacts,
      obs: Float64Array.from(obs),
      forward,
      action: Float64Array.from(action),
      target,
      ctrl,
      qTarget: ctrl,
      actuatorForce: new Float64Array(N_ACT),
      jointPos: q,
      jointVel: this.jointVel(),
      qpos,
      qvel,
      upZ,
      fallen: upZ < 0,
      tilt: (Math.acos(Math.min(Math.max(upZ, -1), 1)) * 180) / Math.PI,
      bam: null,
      skill: this.skills.state(),
      wheelVel,
      ball: this.addr.ballQ !== null ? qpos.slice(this.addr.ballQ, this.addr.ballQ + 3) : null,
      delayLag: null,
    }
    this.k += 1
    return snap
  }

  private physics(): void {
    const { mj, model } = this
    const d = this.data
    if (this.bam) {
      const [lo, hi] = this.res.cmdDelay
      if (hi > 0 && this.qCmd) {
        this.delayHist.push(Float64Array.from(this.qCmd))
        let lag = this.rng!.integers(lo, hi + 1)
        lag = Math.min(lag, this.delayHist.length - 1)
        this.lastLag = lag
        this.bam.qTarget.set(this.delayHist[this.delayHist.length - 1 - lag])
        if (this.delayHist.length > hi + 1) this.delayHist.splice(0, this.delayHist.length - (hi + 1))
      }
      this.bam.update(model, d)
    }
    mj.mj_step(model, d)
    this.counter += 1
    if (this.opts.baseHold) {
      const q = d.qpos as Float64Array
      q.set(this.heldBase, this.addr.baseQ)
      ;(d.qvel as Float64Array).fill(0, this.addr.baseV, this.addr.baseV + 6)
    }
    if (this.pendingKick) {
      const v = d.qvel as Float64Array
      v[this.addr.baseV] += this.pendingKick[0]
      v[this.addr.baseV + 1] += this.pendingKick[1]
      this.pendingKick = null
    }
    this.onPhysics?.()
  }

  /** One physics step (the control step first when one is due); returns the control step's
   *  snapshot once its physics steps are done. */
  physicsStep(): MicroSnapshot | null {
    if (this.counter % this.decimation === 0) this.pending = this.control()
    this.spring.apply(this.model, this.data, this.dt, 1)
    this.physics()
    if (this.counter % this.decimation !== 0 || !this.pending) return null
    const s = this.pending
    this.pending = null
    s.actuatorForce = Float64Array.from((this.data.actuator_force as Float64Array).subarray(0, N_ACT))
    s.delayLag = this.lastLag
    if (this.bam) {
      const t = this.bam.tel
      s.bam = {
        vinEff: t.vinEff,
        load: t.load,
        duty: t.duty.slice(),
        volts: t.volts.slice(),
        torque: t.torque.slice(),
        frictionloss: t.frictionloss.slice(),
        damping: t.damping.slice(),
        external: t.external.slice(),
        frictionForce: t.frictionForce.slice(),
        stribeck: t.stribeck.slice(),
      }
    }
    this.last = s
    return s
  }

  /** Physics steps up to and including the end of the next control period. */
  controlStep(): MicroSnapshot {
    for (;;) {
      const s = this.physicsStep()
      if (s) return s
    }
  }
}
