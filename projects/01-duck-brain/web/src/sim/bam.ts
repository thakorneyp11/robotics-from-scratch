// BAM (better-actuator-models, the pip package `bam`) in TypeScript: the XL330 M6 servo model the
// Microduck's Python port runs every 5 ms physics step (ducks/microduck.py, bam/mujoco.py
// MujocoController). Every constant comes from meta.json (web_export.py reads them from the
// installed package: bam/params/xl330/m6.json and the XL330 firmware gains).
//
//   convertModel   bam_convert's spec edits, applied to the compiled model: each servo's position
//                  actuator becomes a torque motor bounded by vin*kt/R, its joint's damping and
//                  frictionloss are zeroed and its friction constraint stiffened
//   install        the controller's constructor: armature on the servo dofs, then mj_setConst
//   update         one physics step: firmware P loop -> PWM duty -> volts (with supply sag) ->
//                  DC motor torque into ctrl; then the M6 friction budget into the model's
//                  dof_frictionloss / dof_damping, from qfrc_bias, qfrc_constraint, qfrc_actuator
//                  and the friction constraint rows (efc_*) as the last mj_step left them
//
// BAM's indexing quirk is copied as is (bam/mujoco.py:147-161): the friction force it subtracts is
// the FRICTION_DOF row whose efc_id equals the actuated JOINT id, while friction rows carry DOF ids.
// So each servo reads the friction row of dof number <its joint id>. A "fixed" port would not match.
import type { MjData, MjModel } from '@mujoco/mujoco'

import type { Mujoco } from './mujoco'

export interface BamParams {
  friction_base: number
  friction_stribeck: number
  load_friction_motor: number
  load_friction_external: number
  load_friction_motor_stribeck: number
  load_friction_external_stribeck: number
  load_friction_motor_quad: number
  load_friction_external_quad: number
  dtheta_stribeck: number
  alpha: number
  friction_viscous: number
  kt: number
  R: number
  armature: number
}

export interface BamConstants {
  package: string
  rev: string
  params_source: string
  params: BamParams
  kp_fw: number
  vin: number
  vin_drop_gain: number | null
  vin_min: number | null
  max_current: number | null
  error_gain: number
  max_pwm: number
  kt: number
  R: number
  kt2: number // kt**2, computed in Python
  armature: number
  force_limit: number // at the nominal vin
  solref_friction: [number, number]
  solimp_friction: number[]
  quirk: string
  refs: Record<string, string>
}

/** The servo joints a controller drives, as indices into the model / data arrays. */
export interface BamIndex {
  act: Int32Array // actuator ids (ctrl)
  jointIds: Int32Array // the actuated joint ids (actuator_trnid[:, 0]): what BAM compares efc_id with
  qpos: Int32Array // jnt_qposadr of those joints
  dof: Int32Array // jnt_dofadr of those joints
}

/** Resolve the servo joints from the model by actuator: every actuator whose joint is not a
 *  passive_* joint, in actuator order (bam_convert's set; MicroduckSim passes all names). */
export function servoIndex(mj: Mujoco, model: MjModel): BamIndex {
  const trnid = model.actuator_trnid as Int32Array
  const qadr = model.jnt_qposadr as Int32Array
  const dadr = model.jnt_dofadr as Int32Array
  const act: number[] = []
  for (let i = 0; i < model.nu; i++) {
    const j = trnid[2 * i]
    const name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT.value, j) ?? ''
    if (!name.startsWith('passive_')) act.push(i)
  }
  const jointIds = act.map((i) => trnid[2 * i])
  return {
    act: Int32Array.from(act),
    jointIds: Int32Array.from(jointIds),
    qpos: Int32Array.from(jointIds, (j) => qadr[j]),
    dof: Int32Array.from(jointIds, (j) => dadr[j]),
  }
}

/** ducks/microduck.py bam_convert, on the compiled model (it edits the spec before compiling;
 *  web_export.py --fixtures exports Python's arrays and the test compares them). */
export function convertModel(model: MjModel, idx: BamIndex, c: BamConstants, vin: number): void {
  const forceLimit = (vin * c.kt) / c.R // vin * m.kt.value / m.R.value
  const gainprm = model.actuator_gainprm as Float64Array
  const biasprm = model.actuator_biasprm as Float64Array
  const biastype = model.actuator_biastype as Int32Array
  const forcelimited = model.actuator_forcelimited as Uint8Array
  const ctrllimited = model.actuator_ctrllimited as Uint8Array
  const ctrlspec = model.actuator_ctrlspec as Int32Array
  const forcerange = model.actuator_forcerange as Float64Array
  const gear = model.actuator_gear as Float64Array
  const nGain = gainprm.length / model.nu
  const nBias = biasprm.length / model.nu
  const damping = model.dof_damping as Float64Array
  const frictionloss = model.dof_frictionloss as Float64Array
  const solref = model.dof_solref as Float64Array
  const solimp = model.dof_solimp as Float64Array
  const nRef = solref.length / model.nv
  const nImp = solimp.length / model.nv
  idx.act.forEach((a, i) => {
    // set_to_motor: gain 1, no bias
    gainprm.fill(0, a * nGain, (a + 1) * nGain)
    gainprm[a * nGain] = 1
    biasprm.fill(0, a * nBias, (a + 1) * nBias)
    biastype[a] = 0 // mjBIAS_NONE
    forcelimited[a] = 1
    forcerange[2 * a] = -forceLimit
    forcerange[2 * a + 1] = forceLimit
    ctrllimited[a] = 0
    ctrlspec[a] = 0
    gear.fill(0, 6 * a, 6 * a + 6)
    gear[6 * a] = 1
    const d = idx.dof[i]
    damping[d] = 0
    frictionloss[d] = 0
    solref[d * nRef] = c.solref_friction[0]
    solref[d * nRef + 1] = c.solref_friction[1]
    for (let k = 0; k < nImp; k++) solimp[d * nImp + k] = c.solimp_friction[k]
  })
}

/** What BAM computed for each servo in the latest physics step. */
export interface BamTelemetry {
  vinEff: number // supply voltage after the sag (V)
  load: number // sum |torque| of the previous step, N m (what the sag is computed from)
  duty: Float64Array // PWM duty, -max_pwm..max_pwm
  volts: Float64Array // vin_eff * duty
  torque: Float64Array // DC motor torque written to ctrl (MuJoCo clamps it to +/-forcerange)
  frictionloss: Float64Array // written to dof_frictionloss for the next step, N m
  damping: Float64Array // written to dof_damping
  external: Float64Array // the external torque the friction budget used (with the quirk)
  frictionForce: Float64Array // the efc friction force it subtracted (quirk: dof <joint id>'s)
  stribeck: Float64Array // exp(-|dq/dtheta_s|^alpha)
}

/** numpy's pairwise sum for a contiguous float64 array (pairwise_sum_DOUBLE, n <= 128): eight
 *  running sums combined as ((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7)), then the tail in order. */
export function npSum(a: ArrayLike<number>): number {
  const n = a.length
  if (n < 8) {
    let s = 0
    for (let i = 0; i < n; i++) s += a[i]
    return s
  }
  if (n > 128) throw new Error('npSum: only n <= 128 is ported')
  const r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]
  let i = 8
  for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[i + j]
  let s = r[0] + r[1] + (r[2] + r[3]) + (r[4] + r[5] + (r[6] + r[7]))
  for (; i < n; i++) s += a[i]
  return s
}

export class BamController {
  readonly c: BamConstants
  readonly idx: BamIndex
  readonly n: number
  /** Firmware targets, rad (what the policy's targets set). */
  readonly qTarget: Float64Array
  /** Python's EncoderController: the encoder reads servo + backlash (as_trained). */
  backlashQpos: Int32Array | null = null
  vin: number
  vinDropGain: number | null
  vinMin: number | null
  maxCurrent: number | null
  private prevTorque: Float64Array
  readonly tel: BamTelemetry
  private readonly frictionType: number

  constructor(mj: Mujoco, c: BamConstants, idx: BamIndex, vin: number) {
    this.c = c
    this.idx = idx
    this.n = idx.act.length
    this.qTarget = new Float64Array(this.n)
    this.prevTorque = new Float64Array(this.n)
    this.vin = vin
    this.vinDropGain = c.vin_drop_gain || null // MicroduckSim passes `cfg.vin_drop_gain or None`
    this.vinMin = c.vin_min
    this.maxCurrent = c.max_current
    this.frictionType = mj.mjtConstraint.mjCNSTR_FRICTION_DOF.value
    const z = () => new Float64Array(this.n)
    this.tel = { vinEff: vin, load: 0, duty: z(), volts: z(), torque: z(), frictionloss: z(), damping: z(), external: z(), frictionForce: z(), stribeck: z() }
  }

  /** MujocoController.__init__'s model edit: armature on the servo dofs, then mj_setConst. */
  install(mj: Mujoco, model: MjModel, data: MjData): void {
    const arm = model.dof_armature as Float64Array
    for (const d of this.idx.dof) arm[d] = this.c.armature
    mj.mj_setConst(model, data)
  }

  /** MujocoController.reset: targets = the joints' current qpos, no sag memory. */
  reset(data: MjData): void {
    const q = data.qpos as Float64Array
    this.idx.qpos.forEach((a, i) => (this.qTarget[i] = q[a]))
    this.prevTorque = new Float64Array(this.n)
    this.tel.vinEff = this.vin
    this.tel.load = 0
  }

  /** MujocoController.update (with EncoderController's backlash shift): one physics step. */
  update(model: MjModel, data: MjData): void {
    const c = this.c
    const p = c.params
    const { act, dof, qpos: qadr, jointIds } = this.idx
    const tel = this.tel
    // re-read every view: they detach when the WASM heap grows
    const qpos = data.qpos as Float64Array
    const qvel = data.qvel as Float64Array

    // supply sag from the previous step's torques
    let vinEff = this.vin
    let load = 0
    if (this.vinDropGain !== null) {
      const abs = new Float64Array(this.n)
      for (let i = 0; i < this.n; i++) abs[i] = Math.abs(this.prevTorque[i])
      load = npSum(abs)
      vinEff = this.vin - this.vinDropGain * load
      if (this.vinMin !== null) vinEff = Math.max(vinEff, this.vinMin)
    }
    tel.vinEff = vinEff
    tel.load = load

    const kp = c.kp_fw
    const eg = c.error_gain
    const torque = new Float64Array(this.n)
    const bl = this.backlashQpos
    for (let i = 0; i < this.n; i++) {
      const q = qpos[qadr[i]]
      const dq = qvel[dof[i]]
      // EncoderController: q_target - qpos[backlash], then BAM's (q_target - q)
      const qt = bl ? this.qTarget[i] - qpos[bl[i]] : this.qTarget[i]
      let duty = (qt - q) * kp * eg
      if (this.maxCurrent !== null) {
        const backEmf = c.kt * dq
        const span = (c.R * this.maxCurrent) / vinEff
        const centre = backEmf / vinEff
        duty = Math.min(Math.max(duty, centre - span), centre + span)
      }
      duty = Math.min(Math.max(duty, -c.max_pwm), c.max_pwm)
      const volts = vinEff * duty
      let t = (c.kt * volts) / c.R
      t -= (c.kt2 * dq) / c.R
      torque[i] = t
      tel.duty[i] = duty
      tel.volts[i] = volts
    }
    if (this.vinDropGain !== null) this.prevTorque = Float64Array.from(torque)
    const ctrl = data.ctrl as Float64Array
    for (let i = 0; i < this.n; i++) ctrl[act[i]] = torque[i]
    tel.torque.set(torque)

    // the friction budget
    const bias = data.qfrc_bias as Float64Array
    const cons = data.qfrc_constraint as Float64Array
    const qact = data.qfrc_actuator as Float64Array
    const nefc = data.nefc
    const efcType = data.efc_type as Int32Array
    const efcId = data.efc_id as Int32Array
    const efcForce = data.efc_force as Float64Array
    const fl = model.dof_frictionloss as Float64Array
    const damp = model.dof_damping as Float64Array
    for (let i = 0; i < this.n; i++) {
      const d = dof[i]
      let ext = -bias[d] + cons[d]
      // the quirk: rows whose efc_id equals the JOINT id (BAM's selector), summed
      let fric = 0
      for (let r = 0; r < nefc; r++) if (efcType[r] === this.frictionType && efcId[r] === jointIds[i]) fric += efcForce[r]
      ext -= fric
      const mot = qact[d]
      const dq = qvel[d]
      // Model.compute_frictions, M6 (load-dependent, Stribeck, directional, quadratic)
      const gt = Math.abs(ext * p.load_friction_external - mot * p.load_friction_motor)
      const gts = Math.abs(ext * p.load_friction_external_stribeck - mot * p.load_friction_motor_stribeck)
      const sc = Math.exp(-(Math.abs(dq / p.dtheta_stribeck) ** p.alpha))
      let f = p.friction_base
      f += gt
      f += sc * p.friction_stribeck
      f += gts * sc
      const enable = Math.sign(ext) !== Math.sign(mot) ? 1 : 0
      const ae = Math.abs(ext)
      const am = Math.abs(mot)
      const dirMotor = ae < am ? 1 : 0
      const dirExternal = ae > am ? 1 : 0
      const g2m = p.load_friction_external_quad * (ae * ae)
      const g2e = p.load_friction_motor_quad * (am * am)
      f += sc * (dirMotor * g2m + dirExternal * g2e) * enable
      fl[d] = f
      damp[d] = p.friction_viscous
      tel.frictionloss[i] = f
      tel.damping[i] = p.friction_viscous
      tel.external[i] = ext
      tel.frictionForce[i] = fric
      tel.stribeck[i] = sc
    }
  }
}
