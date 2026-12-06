// Open Duck Mini v2: the same initial state as the Python port (projects/01-duck-brain/ducks/open_duck.py).
import type { MjData, MjModel } from '@mujoco/mujoco'

import type { Mujoco } from './mujoco'

export const SIM_DT = 0.002 // 10 x mj_step(2 ms) per 50 Hz control step

export interface DuckState {
  model: MjModel
  data: MjData
  homeCtrl: Float64Array
}

/** DuckSim.__init__: timestep, one mj_step from the XML default pose (MJInferBase does it),
 *  then qpos = keyframe 'home' qpos and ctrl = home ctrl. qvel is left as that step made it.
 *  No mj_forward here: the walk loop senses one physics step stale, as the Python port does.
 *  Callers that only draw the pose (Dissect) run mj_forward themselves. */
export function initOpenDuck(mj: Mujoco, model: MjModel): DuckState {
  model.opt.timestep = SIM_DT
  const data = new mj.MjData(model)
  mj.mj_step(model, data)

  const home = mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY.value, 'home')
  if (home < 0) throw new Error("keyframe 'home' not found")
  const nq = model.nq
  const nu = model.nu
  const keyQpos = model.key_qpos as Float64Array
  const keyCtrl = model.key_ctrl as Float64Array
  const homeCtrl = keyCtrl.slice(home * nu, (home + 1) * nu)
  ;(data.qpos as Float64Array).set(keyQpos.subarray(home * nq, (home + 1) * nq))
  ;(data.ctrl as Float64Array).set(homeCtrl)
  return { model, data, homeCtrl }
}

/** Hold ctrl at home and advance `n` physics steps. */
export function stepHome(mj: Mujoco, s: DuckState, n: number): void {
  const ctrl = s.data.ctrl as Float64Array
  for (let i = 0; i < n; i++) {
    ctrl.set(s.homeCtrl)
    mj.mj_step(s.model, s.data)
  }
}
