// src/sim/microduckSim.ts (+ bam.ts, pcg64.ts) against MicroduckSim. The fixtures are written by
// `web_export.py --fixtures` into web/fixtures/micro/ (gitignored), so this skips without them.
//   0. the PCG64 draws, and each scene's BAM-converted model arrays vs Python's
//   1. teacher-forced BAM: Python's state put in before every physics step; BAM's ctrl,
//      dof_frictionloss and dof_damping compared, then mj_step from it compared (qpos)
//   2. action-forced loop: our sensing and loop, Python's actions; obs / command / policy / qpos per step
//   3. closed loop: our sensing + the TS policy; first step past 1e-4, max over 50 steps
// RFS_PARITY_OUT=<file.json> writes every measured difference.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

import type { MjModel } from '@mujoco/mujoco'
import { beforeAll, describe, expect, it } from 'vitest'

import { Mlp, type PolicyHeader } from '../src/policy/mlp'
import { type ByteReader, type LoadedDuck, loadDuck, loadPolicyFiles, loadScene, manifest } from '../src/sim/assets'
import type { MicroMeta } from '../src/sim/meta'
import { MicroduckSim, type MicroOptions, type PolicyFn, type SceneKey, type Slot } from '../src/sim/microduckSim'
import { getMujoco, loadModel, type Mujoco } from '../src/sim/mujoco'
import { Pcg64 } from '../src/sim/pcg64'

const ASSETS = resolve(import.meta.dirname, '../public/assets')
const FIXTURES = resolve(import.meta.dirname, '../fixtures')
const FX = join(FIXTURES, 'micro')
const HAVE = !!manifest.ducks.micro && existsSync(join(FX, 'rollout.json')) && existsSync(join(ASSETS, 'micro', manifest.ducks.micro.entry))

interface Step {
  k: number
  t: number
  policy: string
  command: number[]
  obs: number[]
  action: number[]
  target: number[]
  ctrl: number[]
  torque: number[] | null
  qpos: number[]
  qvel: number[]
  contacts: number[]
  fallen: boolean
}
interface Phys {
  n: number
  ctrl: number[]
  qpos: number[]
  qvel: number[]
  q_target?: number[]
  frictionloss?: number[]
  damping?: number[]
}
interface ModelArrays {
  nq: number
  opt: { timestep: number; integrator: number; iterations: number; ls_iterations: number }
  init: { qpos: number[]; qvel: number[] }
  [k: string]: unknown
}
interface Run {
  protocol: string
  decimation: number
  events: [number, string][]
  model: ModelArrays
  steps: Step[]
  physics: Phys[]
}

const fsReader: ByteReader = async (path, onBytes) => {
  const b = new Uint8Array(readFileSync(join(ASSETS, path)))
  onBytes(b.length)
  return b
}
const readRun = (name: string) => JSON.parse(readFileSync(join(FX, `${name}.json`), 'utf8')) as Run

function maxAbs(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length)
  let m = 0
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]))
  return m
}
const flat = (x: unknown): number[] => (Array.isArray(x) ? (x as unknown[]).flatMap(flat) : [x as number])

const out: Record<string, unknown> = {}

describe.skipIf(!HAVE)('Microduck control loop: TS vs MicroduckSim', () => {
  let mj: Mujoco
  let duck: LoadedDuck
  let meta: MicroMeta
  const nets: Partial<Record<string, PolicyFn>> = {}
  const models = new Map<SceneKey, MjModel>()

  const scenePath = (s: SceneKey) => meta.control.scenes[s]
  const model = async (s: SceneKey) => {
    if (!models.has(s)) {
      await loadScene(mj, 'micro', scenePath(s), { read: fsReader })
      models.set(s, loadModel(mj, duck.root, scenePath(s)))
    }
    return models.get(s)!
  }
  const policy = async (name: string): Promise<PolicyFn> => {
    if (!nets[name]) {
      const { header, blob } = await loadPolicyFiles('micro', name, fsReader)
      const mlp = new Mlp(header as PolicyHeader, blob)
      nets[name] = (obs) => mlp.forward(obs)
    }
    return nets[name]!
  }
  const sim = async (scene: SceneKey, slots: Partial<Record<Slot, string>>, opts: Partial<MicroOptions> = {}) => {
    const p: Partial<Record<Slot, PolicyFn>> = {}
    for (const [k, v] of Object.entries({ walking: 'velstand', ...slots })) p[k as Slot] = await policy(v)
    return new MicroduckSim(mj, await model(scene), meta, scene, p, opts)
  }
  /** Python's command schedule for the walk fixtures: 0 until `stand`, then vx. */
  const walk = (vx: number, stand: number) => (t: number, c: Float64Array) => {
    c.fill(0)
    if (t >= stand) c[0] = vx
  }

  beforeAll(async () => {
    mj = await getMujoco()
    duck = await loadDuck(mj, 'micro', { read: fsReader })
    meta = duck.meta as unknown as MicroMeta
  })

  it('draws the same command delays as numpy (PCG64, integers(3, 7))', () => {
    const r = meta.control.delay_rng
    const g = new Pcg64(r)
    const draws = r.first_draws.map(() => g.integers(r.low, r.high_exclusive))
    expect(draws).toEqual(r.first_draws)
  })

  it('builds the BAM-converted model of every scene as Python does', async () => {
    const fx = JSON.parse(readFileSync(join(FX, 'models.json'), 'utf8')) as { models: Record<string, ModelArrays> }
    const cases: [string, SceneKey, Partial<MicroOptions>][] = [
      ['default', 'default', {}],
      ['backlash', 'backlash', { backlash: true }],
      ['ball', 'ball', {}],
      ['rollers', 'rollers', {}],
      ['no_bam', 'default', { bam: false }],
      ['vin_6.5', 'default', { vin: 6.5 }],
      ['as_trained', 'backlash', { mode: 'as_trained' }],
    ]
    const res: Record<string, Record<string, number>> = {}
    for (const [key, scene, opts] of cases) {
      const s = await sim(scene, {}, opts)
      const want = fx.models[key]
      const m = s.model as unknown as Record<string, ArrayLike<number>>
      const diff: Record<string, number> = {}
      for (const f of ['actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange', 'actuator_acc0', 'dof_damping', 'dof_frictionloss', 'dof_solref', 'dof_solimp', 'dof_armature', 'dof_M0', 'dof_invweight0', 'body_invweight0']) {
        const ours = Array.from(m[f])
        const theirs = flat(want[f])
        // gainprm / biasprm are exported as their first 3 columns
        const cols = theirs.length / s.model.nu
        const sel = f.startsWith('actuator_gain') || f.startsWith('actuator_bias') ? ours.filter((_, i) => i % (ours.length / s.model.nu) < cols) : ours
        diff[f] = maxAbs(sel, theirs)
      }
      for (const f of ['actuator_biastype', 'actuator_ctrllimited', 'actuator_ctrlspec']) expect(Array.from(m[f]), `${key} ${f}`).toEqual(flat(want[f]))
      expect(s.model.opt.integrator, key).toBe(want.opt.integrator)
      expect(s.model.opt.iterations, key).toBe(want.opt.iterations)
      expect(s.model.opt.ls_iterations, key).toBe(want.opt.ls_iterations)
      diff.init_qpos = maxAbs(s.data.qpos as Float64Array, want.init.qpos)
      res[key] = diff
      s.dispose()
      for (const [f, v] of Object.entries(diff)) expect(v, `${key} ${f}`).toBeLessThan(1e-12)
    }
    out.models = res
  })

  it('teacher-forced: BAM ctrl, frictionloss, damping and the next qpos per physics step', async () => {
    const fx = readRun('rollout')
    const s = await sim('default', {})
    const d = s.data
    const phys = fx.physics
    // from the same init (checked above), every physics step gets Python's firmware target; BAM and
    // mj_step run on our own state (BAM reads qfrc_* and efc_* that the previous mj_step left, so
    // forcing qpos alone would mix two steps' quantities); outputs compared after each step
    let maxCtrl = 0
    let maxFl = 0
    let maxDamp = 0
    let maxQ = 0
    let ctrlAt = -1
    for (let n = 0; n < phys.length; n++) {
      s.bam!.qTarget.set(phys[n].q_target!)
      s.bam!.update(s.model, d)
      const ctrl = d.ctrl as Float64Array
      const dc = maxAbs(ctrl, phys[n].ctrl)
      if (dc > maxCtrl) {
        maxCtrl = dc
        ctrlAt = n
      }
      maxFl = Math.max(maxFl, maxAbs(s.bam!.tel.frictionloss, phys[n].frictionloss!))
      maxDamp = Math.max(maxDamp, maxAbs(s.bam!.tel.damping, phys[n].damping!))
      mj.mj_step(s.model, d)
      maxQ = Math.max(maxQ, maxAbs(d.qpos as Float64Array, phys[n].qpos))
    }
    out.teacher_forced = { physics_steps: phys.length, ctrl: maxCtrl, ctrl_at: ctrlAt, frictionloss: maxFl, damping: maxDamp, qpos_after_step: maxQ }
    s.dispose()
    expect(maxCtrl).toBeLessThan(1e-9)
    expect(maxFl).toBeLessThan(1e-9)
    expect(maxDamp).toBe(0)
  })

  const loopCompare = async (name: string, scene: SceneKey, slots: Partial<Record<Slot, string>>, opts: Partial<MicroOptions>, setup: (s: MicroduckSim, fx: Run) => void, forced: boolean) => {
    const fx = readRun(name)
    const s = await sim(scene, slots, opts)
    setup(s, fx)
    s.setEvents(fx.events)
    if (forced) s.actionOverride = (k) => Float32Array.from(fx.steps[k].action)
    const per: { k: number; obs: number; action: number; qpos: number; command: number; policy: boolean }[] = []
    const phys: number[] = []
    s.onPhysics = () => {
      const p = fx.physics[s.counter - 1]
      if (p) phys.push(maxAbs(s.data.qpos as Float64Array, p.qpos))
    }
    for (const st of fx.steps) {
      const snap = s.controlStep()
      per.push({
        k: st.k,
        obs: maxAbs(snap.obs, st.obs),
        action: maxAbs(snap.action, st.action),
        qpos: maxAbs(snap.qpos, st.qpos),
        command: maxAbs(snap.command, st.command),
        policy: snap.policy === st.policy,
      })
    }
    s.dispose()
    const firstOver = (f: (p: (typeof per)[number]) => number, tol: number) => per.find((p) => f(p) > tol)?.k ?? null
    const mx = (f: (p: (typeof per)[number]) => number, n = per.length) => Math.max(...per.slice(0, n).map(f))
    return {
      steps: per.length,
      policy_all_match: per.every((p) => p.policy),
      first_obs_over_1e4: firstOver((p) => p.obs, 1e-4),
      first_qpos_over_1e4: firstOver((p) => p.qpos, 1e-4),
      max_obs_50: mx((p) => p.obs, 50),
      max_action_50: mx((p) => p.action, 50),
      max_qpos_50: mx((p) => p.qpos, 50),
      max_obs: mx((p) => p.obs),
      max_qpos: mx((p) => p.qpos),
      max_command: mx((p) => p.command),
      physics_qpos_max: phys.length ? Math.max(...phys) : null,
      first_physics_over_1e9: (() => {
        const i = phys.findIndex((x) => x > 1e-9)
        return i < 0 ? null : i + 1
      })(),
    }
  }

  const walkSetup = (vx: number, stand: number) => (s: MicroduckSim) => {
    s.schedule = walk(vx, stand)
    s.reset()
  }

  it('action-forced loop (reference walk): obs, command, policy, qpos per control step', async () => {
    const r = await loopCompare('rollout', 'default', {}, {}, walkSetup(0.3, 1.0), true)
    out.reference_action_forced = r
    expect(r.policy_all_match).toBe(true)
    expect(r.max_command).toBe(0)
    expect(r.max_obs_50).toBeLessThan(1e-4)
  })

  it('closed loop (reference walk, TS policy): first step past 1e-4, max over 50 steps', async () => {
    const r = await loopCompare('rollout', 'default', {}, {}, walkSetup(0.3, 1.0), false)
    out.reference_closed_loop = r
    expect(r.max_action_50).toBeLessThan(1e-3)
  })

  it('as_trained on the ground-contact robot (backlash, implicitfast, command delay): action-forced', async () => {
    const r = await loopCompare('as_trained', 'backlash', {}, { mode: 'as_trained' }, walkSetup(0.3, 0.5), true)
    out.as_trained_action_forced = r
    expect(r.policy_all_match).toBe(true)
    expect(r.max_obs_50).toBeLessThan(1e-3)
  })

  it('kick_left in the ball scene (ball pre-placed): action-forced', async () => {
    const r = await loopCompare(
      'kick',
      'ball',
      { kick_left: 'ball_kick_left' },
      {},
      (s) => {
        s.reset()
        s.preplaceBall('left')
      },
      true,
    )
    out.kick_action_forced = r
    expect(r.policy_all_match).toBe(true)
  })

  it('roulade held (chain 1): action-forced', async () => {
    const r = await loopCompare('roulade', 'default', { roulade: 'roulade' }, { chain: 1 }, (s) => s.reset(), true)
    out.roulade_action_forced = r
    expect(r.policy_all_match).toBe(true)
  })

  it('writes the differences', () => {
    const f = process.env.RFS_PARITY_OUT
    if (f) writeFileSync(f, JSON.stringify(out, null, 2))
    console.log(JSON.stringify(out, null, 2))
  })
})
