// Spike: MuJoCo WASM loads Open Duck, the bindings the lab needs are live, and it stands.
// Loads the scene the way the app does (src/sim/assets.ts: assets.json, sha256-checked) from
// public/assets/ (gitignored; web_export.py writes it), so it skips without it.
// RFS_SPIKE_OUT=<file.json> also writes the probe table, step timing and rollout qpos.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

import { beforeAll, describe, expect, it } from 'vitest'

import { type ByteReader, type LoadedDuck, loadDuck, manifest } from '../src/sim/assets'
import { getMujoco, loadModel, type Mujoco } from '../src/sim/mujoco'
import { initOpenDuck, stepHome } from '../src/sim/openDuck'

const ASSETS = resolve(import.meta.dirname, '../public/assets')
const HAVE_SCENE = !!manifest.ducks.open && existsSync(join(ASSETS, 'open', manifest.ducks.open.entry))
const out: Record<string, unknown> = {}

const fsReader: ByteReader = async (path, onBytes) => {
  const b = new Uint8Array(readFileSync(join(ASSETS, path)))
  onBytes(b.length)
  return b
}

type Row = { binding: string; exists: boolean; kind: string; note: string }

describe.skipIf(!HAVE_SCENE)('MuJoCo WASM + Open Duck', () => {
  let mj: Mujoco
  let duck: LoadedDuck
  let progress = { received: 0, total: 0 }

  beforeAll(async () => {
    mj = await getMujoco()
    duck = await loadDuck(mj, 'open', { read: fsReader, onProgress: (p) => (progress = p) })
  })

  const fresh = () => initOpenDuck(mj, loadModel(mj, duck.root, duck.entry))

  it('loads every manifest file, sha256-checked, with progress to the total', () => {
    const d = manifest.ducks.open
    const total = [...d.files, d.meta].reduce((s, e) => s + e.bytes, 0)
    expect(progress).toEqual({ received: total, total })
    expect(duck.meta.joints.length).toBe(14)
  })

  it('loads the scene with its STL meshes', () => {
    const { model, data } = fresh()
    expect(model.nq).toBe(21)
    expect(model.nu).toBe(14)
    expect(model.nmesh).toBe(28)
    expect((model.mesh_vert as Float32Array).length).toBeGreaterThan(0)
    data.delete()
    model.delete()
  })

  it('probes the bindings the lab needs', () => {
    const { model, data, homeCtrl } = fresh()
    const rows: Row[] = []
    const kind = (v: unknown) => (v == null ? String(v) : ((v as object).constructor?.name ?? typeof v))
    const add = (binding: string, v: unknown, note: string) =>
      rows.push({ binding, exists: v !== undefined, kind: kind(v), note })

    // model arrays: write through one access, read through a fresh one
    for (const k of ['dof_frictionloss', 'dof_damping', 'dof_armature'] as const) {
      const a = model[k] as Float64Array
      const old = a[6]
      a[6] = old + 0.125
      const persisted = (model[k] as Float64Array)[6] === old + 0.125
      a[6] = old
      add(`model.${k}`, a, `len ${a.length} (nv ${model.nv}); write persists: ${persisted}`)
    }
    // armature reaches the mass matrix after mj_forward
    {
      const arm = model.dof_armature as Float64Array
      const qM = () => Array.from(data.M as Float64Array) // 4.x: qM is gone, M is the CSR mass matrix
      mj.mj_forward(model, data)
      const before = qM()
      const old = arm[6]
      arm[6] = old + 0.1
      mj.mj_forward(model, data)
      const after = qM()
      arm[6] = old
      mj.mj_forward(model, data)
      const changed = before.some((x, i) => x !== after[i])
      add('dof_armature -> M', arm, `mj_forward after write changes data.M: ${changed}`)
    }
    add('mujoco.mj_setConst', mj.mj_setConst, `typeof ${typeof mj.mj_setConst}`)
    mj.mj_setConst(model, data)
    add('mujoco.mj_forward', mj.mj_forward, `typeof ${typeof mj.mj_forward}`)

    // opt.timestep: does a write persist and drive data.time?
    {
      const opt = model.opt
      const t0 = data.time
      opt.timestep = 0.005
      mj.mj_step(model, data)
      const dt = data.time - t0
      const sameHandle = model.opt === opt
      model.opt.timestep = 0.002
      add('model.opt.timestep', opt.timestep, `write 0.005 -> data.time += ${dt.toFixed(4)}; opt same handle each access: ${sameHandle}`)
    }

    // data arrays: hold a view, step, see it change (live) — after feet are on the floor
    stepHome(mj, { model, data, homeCtrl }, 200)
    for (const k of ['qfrc_bias', 'qfrc_constraint', 'qfrc_actuator', 'sensordata'] as const) {
      const v = data[k] as Float64Array
      const snap = Array.from(v)
      ;(data.ctrl as Float64Array).set(homeCtrl.map((c) => c + 0.05 * Math.random()))
      mj.mj_step(model, data)
      const live = v.length > 0 && v.some((x, i) => x !== snap[i])
      add(`data.${k}`, v, `len ${v.length}; held view changes after mj_step: ${live}`)
    }
    // inputs: a write through a held view is what mj_step reads
    for (const [k, idx] of [['ctrl', 3], ['xfrc_applied', 6 + 2]] as const) {
      const held = data[k] as Float64Array
      const old = held[idx]
      held[idx] = old + 0.5
      const seen = (data[k] as Float64Array)[idx] === old + 0.5
      held[idx] = old
      add(`data.${k}`, held, `len ${held.length}; write via held view seen by fresh access: ${seen}`)
    }
    {
      // ctrl drives the actuators: a held ctrl write changes qfrc_actuator
      const before = Array.from(data.qfrc_actuator as Float64Array)
      const ctrl = data.ctrl as Float64Array
      ctrl[3] += 0.3
      mj.mj_forward(model, data)
      const after = data.qfrc_actuator as Float64Array
      rows.find((r) => r.binding === 'data.ctrl')!.note += `; changes qfrc_actuator: ${before.some((x, i) => x !== after[i])}`
      ctrl.set(homeCtrl)
    }
    mj.mj_step(model, data)
    const nefc = data.nefc
    add('data.nefc', nefc, `= ${nefc} after 200 home steps`)
    for (const k of ['efc_type', 'efc_id', 'efc_force'] as const) {
      const v = data[k] as Int32Array | Float64Array
      add(`data.${k}`, v, `len ${v.length} (== nefc: ${v.length === nefc})`)
    }
    {
      const cv = data.contact
      const pairs: string[] = []
      for (let i = 0; i < cv.size(); i++) {
        const c = cv.get(i)
        if (!c) continue
        pairs.push(`${c.geom1}-${c.geom2}`)
        c.delete()
      }
      add('data.contact', cv, `ncon ${data.ncon}, size() ${cv.size()}; get(i).geom1/geom2: ${pairs.join(' ')}`)
      cv.delete()
    }
    {
      const kq = model.key_qpos as Float64Array
      const kc = model.key_ctrl as Float64Array
      add('model.key_qpos', kq, `len ${kq.length} (nkey ${model.nkey} x nq ${model.nq})`)
      add('model.key_ctrl', kc, `len ${kc.length} (nkey ${model.nkey} x nu ${model.nu})`)
    }
    {
      const id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY.value, 'foot_assembly')
      const acc = model.body('foot_assembly')
      add('mujoco.mj_name2id', mj.mj_name2id, `BODY 'foot_assembly' -> ${id}`)
      add("model.body('name')", acc, `.id ${acc.id}, matches name2id: ${acc.id === id}`)
      acc.delete()
    }
    // memory growth: does a held view survive allocating more WASM memory?
    {
      const held = data.qpos as Float64Array
      const extra = Array.from({ length: 8 }, () => new mj.MjData(model))
      const survived = held.length === model.nq
      for (const d of extra) d.delete()
      add('held view after 8 x new MjData', held, `qpos view still length nq: ${survived} (len ${held.length})`)
    }

    console.table(rows)
    out.probes = rows
    expect(rows.every((r) => r.exists)).toBe(true)
    data.delete()
    model.delete()
  })

  it('times mj_step (median of 2000)', () => {
    const s = fresh()
    stepHome(mj, s, 100)
    const times = new Float64Array(2000)
    for (let i = 0; i < times.length; i++) {
      const t = performance.now()
      mj.mj_step(s.model, s.data)
      times[i] = performance.now() - t
    }
    times.sort()
    const median = times[1000]
    const p90 = times[1800]
    console.log(`mj_step: median ${(median * 1000).toFixed(1)} us, p90 ${(p90 * 1000).toFixed(1)} us`)
    out.step_us = { median: median * 1000, p90: p90 * 1000 }
    expect(median).toBeLessThan(2) // ms; real time needs < 2 ms per 2 ms step
    s.data.delete()
    s.model.delete()
  })

  it('stands for 2 s with ctrl held at home', () => {
    const s = fresh()
    const snap = () => Array.from(s.data.qpos as Float64Array)
    const record: Record<string, number[]> = { init: snap() }
    stepHome(mj, s, 1)
    record.step1 = snap()
    stepHome(mj, s, 49)
    record.t0_1 = snap()
    stepHome(mj, s, 950)
    record.t2_0 = snap()
    const [, , z, qw, qx, qy, qz] = record.t2_0
    const upZ = 1 - 2 * (qx * qx + qy * qy) // body z-axis . world z
    console.log(`t=${s.data.time.toFixed(3)} s  base z ${z.toFixed(4)} m  up.z ${upZ.toFixed(4)}  qw ${qw.toFixed(4)} qz ${qz.toFixed(4)}`)
    out.rollout = { time: s.data.time, qpos: record }
    expect(z).toBeGreaterThan(0.1)
    expect(upZ).toBeGreaterThan(0.95)
    s.data.delete()
    s.model.delete()
  })

  it.runIf(!!process.env.RFS_SPIKE_OUT)('writes the spike record', () => {
    writeFileSync(process.env.RFS_SPIKE_OUT!, JSON.stringify(out, null, 1))
  })
})
