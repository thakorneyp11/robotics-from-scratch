// meta.json describes a duck's default scene; its other scenes (the Microduck's backlash, ball and
// rollers) number joints and bodies differently (backlash hinges, skate bodies). This rebases the
// joint and body ids of meta onto another compiled scene: joints by name, a jointed body by its
// joint, an unjointed body by name. Bodies the scene doesn't have are dropped.
import type { MjModel } from '@mujoco/mujoco'

import type { DuckMeta } from './meta'
import type { Mujoco } from './mujoco'

export function metaForModel<M extends DuckMeta>(mj: Mujoco, model: MjModel, meta: M): M {
  const J = mj.mjtObj.mjOBJ_JOINT.value
  const B = mj.mjtObj.mjOBJ_BODY.value
  const qadr = model.jnt_qposadr as Int32Array
  const dadr = model.jnt_dofadr as Int32Array
  const jbody = model.jnt_bodyid as Int32Array
  const joints = meta.joints.map((j) => {
    const id = mj.mj_name2id(model, J, j.name)
    if (id < 0) throw new Error(`scene has no joint ${j.name}`)
    return { ...j, id, qposadr: qadr[id], dofadr: dadr[id], body_id: jbody[id] }
  })
  const byOld = new Map<number, number>()
  for (const b of meta.bodies) {
    const viaJoint = b.joint ? joints.find((j) => j.name === b.joint) : undefined
    const id = viaJoint ? viaJoint.body_id : mj.mj_name2id(model, B, b.name)
    if (id >= 0) byOld.set(b.id, id)
  }
  const map = (id: number) => byOld.get(id) ?? -1
  const bodies = meta.bodies
    .filter((b) => byOld.has(b.id))
    .map((b) => ({ ...b, id: map(b.id), parent: b.parent === 0 ? 0 : map(b.parent), root: map(b.root) }))
  return {
    ...meta,
    joints,
    bodies,
    imu: { ...meta.imu, body_id: map(meta.imu.body_id) },
    feet: meta.feet.map((f) => ({ ...f, body_id: map(f.body_id) })),
  }
}
