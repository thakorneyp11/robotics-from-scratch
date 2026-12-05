// src/sim/openDuckSim.ts against the Python port: fixtures/open/rollout.json is a DuckSim walk
// (default Config: stand 1 s, then vx 0.15 m/s) with the state each control step sensed and what it
// did. Written by `web_export.py --fixtures` into web/fixtures/ (gitignored), so this skips without it.
//   1. teacher-forced: our physics under DuckSim's own ctrl, qpos compared at every control step
//   2. closed loop: our sensing + TS policy from the same start; obs and action compared per step
// RFS_PARITY_OUT=<file.json> also writes the per-step differences.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

import { beforeAll, describe, expect, it } from 'vitest'

import { Mlp, type PolicyHeader } from '../src/policy/mlp'
import { type ByteReader, type LoadedDuck, loadDuck, loadPolicyFiles, manifest } from '../src/sim/assets'
import { getMujoco, loadModel, type Mujoco } from '../src/sim/mujoco'
import { OpenDuckSim, SIM_DT } from '../src/sim/openDuckSim'

const ASSETS = resolve(import.meta.dirname, '../public/assets')
const FIXTURES = resolve(import.meta.dirname, '../fixtures')
const FIXTURE = join(FIXTURES, 'open', 'rollout.json')
const HAVE = !!manifest.ducks.open && existsSync(FIXTURE) && existsSync(join(ASSETS, 'open', manifest.ducks.open.entry))

interface Step {
  k: number
  t: number
  phase_i: number
  command: number[]
  obs: number[]
  action: number[]
  ctrl: number[]
  qpos: number[]
  qvel: number[]
  contacts: number[]
}
interface Rollout {
  sim_dt: number
  decimation: number
  init: { qpos: number[]; qvel: number[]; ctrl: number[]; time: number }
  steps: Step[]
}

const fsReader: ByteReader = async (path, onBytes) => {
  const b = new Uint8Array(readFileSync(join(ASSETS, path)))
  onBytes(b.length)
  return b
}

function maxAbs(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length)
  let m = 0
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]))
  return m
}

const out: Record<string, unknown> = {}

describe.skipIf(!HAVE)('Open Duck control loop: TS vs DuckSim', () => {
  let mj: Mujoco
  let duck: LoadedDuck
  let mlp: Mlp
  const fx = HAVE ? (JSON.parse(readFileSync(FIXTURE, 'utf8')) as Rollout) : null!

  beforeAll(async () => {
    mj = await getMujoco()
    duck = await loadDuck(mj, 'open', { read: fsReader })
    const { header, blob } = await loadPolicyFiles('open', duck.meta.policies.find((p) => p.walk)!.name, fsReader)
    mlp = new Mlp(header as PolicyHeader, blob)
  })

  const fresh = (policy: Mlp | null) => new OpenDuckSim(mj, loadModel(mj, duck.root, duck.entry), duck.meta, policy)
  const command = (sim: OpenDuckSim, s: Step) => sim.command.set(s.command)

  it('starts from the same state', () => {
    expect(fx.sim_dt).toBe(SIM_DT)
    const sim = fresh(null)
    const d = sim.data
    const diff = {
      qpos: maxAbs(d.qpos as Float64Array, fx.init.qpos),
      qvel: maxAbs(d.qvel as Float64Array, fx.init.qvel),
      ctrl: maxAbs(d.ctrl as Float64Array, fx.init.ctrl),
      time: Math.abs(d.time - fx.init.time),
    }
    console.log('init max |TS - Python|', diff)
    out.init = diff
    expect(Math.max(...Object.values(diff))).toBeLessThan(1e-12)
    sim.dispose()
    sim.model.delete()
  })

  it('teacher-forced: same ctrl -> same qpos at every control step', () => {
    const sim = fresh(null)
    const per: number[] = []
    // the first `decimation` physics steps run on home ctrl; then each control step writes the
    // fixture's ctrl, exactly where DuckSim wrote it
    for (const s of fx.steps) {
      for (let i = 0; i < fx.decimation; i++) {
        sim.applyUserTargets()
        const snap = sim.physicsStep()
        if (i < fx.decimation - 1) expect(snap).toBeNull()
      }
      per.push(maxAbs(sim.last!.qpos, s.qpos))
      sim.userTargets.set(s.ctrl)
      ;(sim.data.ctrl as Float64Array).set(s.ctrl)
    }
    const worst = Math.max(...per)
    const at = per.indexOf(worst)
    console.log(`teacher-forced: max |qpos TS - Python| ${worst.toExponential(2)} (step ${at} of ${per.length}); at step 0 ${per[0].toExponential(2)}`)
    out.teacher_forced = { max: worst, at, n: per.length, per_step: per }
    expect(worst).toBeLessThan(1e-12)
    sim.dispose()
    sim.model.delete()
  })

  it('closed loop: TS policy from the same start, same command schedule', () => {
    const sim = fresh(mlp)
    const obsD: number[] = []
    const actD: number[] = []
    const qD: number[] = []
    const firstSlice: string[] = []
    const slices = duck.meta.observation
    for (const s of fx.steps) {
      command(sim, s)
      const snap = sim.controlStep()
      expect(snap.k).toBe(s.k)
      expect(snap.t).toBeCloseTo(s.t, 12)
      obsD.push(maxAbs(snap.obs, s.obs))
      actD.push(maxAbs(snap.action, s.action))
      qD.push(maxAbs(snap.qpos, s.qpos))
      if (firstSlice.length === 0 && obsD[obsD.length - 1] > 1e-4) {
        for (const sl of slices) {
          const d = maxAbs(snap.obs.subarray(sl.start, sl.start + sl.len), s.obs.slice(sl.start, sl.start + sl.len))
          if (d > 1e-4) firstSlice.push(`${sl.name} ${d.toExponential(2)}`)
        }
      }
    }
    const tol = 1e-4
    const firstObs = obsD.findIndex((x) => x > tol)
    const firstAct = actD.findIndex((x) => x > tol)
    const max50 = { obs: Math.max(...obsD.slice(0, 50)), action: Math.max(...actD.slice(0, 50)), qpos: Math.max(...qD.slice(0, 50)) }
    const maxAll = { obs: Math.max(...obsD), action: Math.max(...actD), qpos: Math.max(...qD) }
    console.log(
      `closed loop over ${fx.steps.length} control steps: first step with |obs diff| > ${tol}: ${firstObs}` +
        (firstSlice.length ? ` (${firstSlice.join(', ')})` : '') +
        `; first with |action diff| > ${tol}: ${firstAct}\n` +
        `  max over steps 0-49: obs ${max50.obs.toExponential(2)}, action ${max50.action.toExponential(2)}, qpos ${max50.qpos.toExponential(2)}\n` +
        `  max over all steps:  obs ${maxAll.obs.toExponential(2)}, action ${maxAll.action.toExponential(2)}, qpos ${maxAll.qpos.toExponential(2)}`,
    )
    out.closed_loop = { tol, first_obs: firstObs, first_action: firstAct, first_slices: firstSlice, max50, maxAll, obs: obsD, action: actD, qpos: qD }
    // a port bug shows in the first few steps; float32 drift (TS MLP vs onnxruntime, ~4e-7) grows later
    expect(firstObs === -1 || firstObs > 2).toBe(true)
    expect(max50.action).toBeLessThan(1e-5) // the MLP test's tolerance
    sim.dispose()
    sim.model.delete()
  })

  it.runIf(!!process.env.RFS_PARITY_OUT)('writes the parity record', () => {
    writeFileSync(process.env.RFS_PARITY_OUT!, JSON.stringify(out))
  })
})
