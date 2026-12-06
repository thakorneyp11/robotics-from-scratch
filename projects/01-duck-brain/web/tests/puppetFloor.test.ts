// Puppet on the floor (src/lab/Puppet.tsx): the Microduck, policy off, base free, joints at HOME and
// the targets set once, as the page does it. HOME falls there; the pose meta.json's
// puppet.floor_targets carries (floor_pose.py, held to MicroduckSim by
// tests/test_floor_pose.py) stands for 10 s, upright by velstand's test (microUtil UP_TILT, UP_Z).
// Needs the exported assets (web_export.py), else it skips.
import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

import { beforeAll, describe, expect, it } from 'vitest'

import { UP_TILT, UP_Z } from '../src/lab/microUtil'
import { type ByteReader, type LoadedDuck, loadDuck, manifest } from '../src/sim/assets'
import type { MicroMeta } from '../src/sim/meta'
import { MicroduckSim } from '../src/sim/microduckSim'
import { getMujoco, loadModel, type Mujoco } from '../src/sim/mujoco'

const ASSETS = resolve(import.meta.dirname, '../public/assets')
const HAVE = !!manifest.ducks.micro && existsSync(join(ASSETS, 'micro', manifest.ducks.micro.entry))
const STAND_S = 10

const fsReader: ByteReader = async (path, onBytes) => {
  const b = new Uint8Array(readFileSync(join(ASSETS, path)))
  onBytes(b.length)
  return b
}

describe.skipIf(!HAVE)('Puppet on the floor: the Microduck holds its floor targets', () => {
  let mj: Mujoco
  let duck: LoadedDuck
  let meta: MicroMeta

  beforeAll(async () => {
    mj = await getMujoco()
    duck = await loadDuck(mj, 'micro', { read: fsReader })
    meta = duck.meta as unknown as MicroMeta
  })

  /** Puppet's floor start, then STAND_S s of physics steps: the first upright failure, if any. */
  const hold = (targets: number[]) => {
    const model = loadModel(mj, duck.root, duck.entry)
    const sim = new MicroduckSim(mj, model, meta, 'default', {}, { policy: false, baseHold: true })
    sim.reset({ baseHold: false }) // Puppet's "on the floor": Runner.reset({ baseHold: false })
    sim.userTargets.set(targets)
    sim.applyUserTargets()
    let failAt: number | null = null
    let maxTilt = 0
    while (sim.time < STAND_S - 1e-9 && failAt === null) {
      const s = sim.physicsStep()
      if (!s) continue
      maxTilt = Math.max(maxTilt, s.tilt)
      if (s.tilt >= UP_TILT || s.qpos[2] <= UP_Z) failAt = s.t
    }
    sim.dispose()
    model.delete()
    return { failAt, maxTilt }
  }

  it('meta.json carries a 14-servo floor pose with its source', () => {
    expect(meta.puppet?.floor_targets).toHaveLength(meta.joints.length)
    expect(meta.puppet?.source).toMatch(/floor_pose\.py/)
  })

  it('falls from HOME, the reason the floor pose exists', () => {
    expect(hold(meta.joints.map((j) => j.home)).failAt).not.toBeNull()
  })

  it(`stands ${STAND_S} s at puppet.floor_targets`, () => {
    const r = hold(meta.puppet!.floor_targets)
    expect(r.failAt).toBeNull()
    expect(r.maxTilt).toBeLessThan(UP_TILT)
  })
})
