// What the lab's live modes need from a duck's control loop, shared by Open Duck (openDuckSim.ts)
// and the Microduck (microduckSim.ts): a physics step that returns the control step's snapshot
// when one completes, and snapshots with the same core fields, so panels (and a later compare
// page) can put the two ducks side by side.
import type { MjData } from '@mujoco/mujoco'

import type { Forward } from '@/policy/mlp'

import type { Perturb, PerturbState } from './spring'

/** One control step, the fields both ducks have. */
export interface LoopSnapshot {
  k: number // control step index since reset
  t: number // sim time of the control step
  command: Float64Array
  gyro: Float64Array // 3, rad/s, as the observation read it
  contacts: Float64Array // 2: [left, right] foot-floor contact in the sim
  obs: Float64Array
  forward: Forward | null // normalised obs + every layer's activations (null: policy off)
  action: Float64Array // 14 (zeros when the policy is off)
  target: Float64Array // the joint targets the action asked for
  ctrl: Float64Array // what went to the servos (Open Duck: data.ctrl; Microduck: BAM's q_target)
  actuatorForce: Float64Array // 14, N m, after the control period's physics steps
  jointPos: Float64Array // 14, as the encoders read them
  qpos: Float64Array // nq, the state the observation was built from
  qvel: Float64Array // nv
  upZ: number // the trunk's up axis, world z component
  fallen: boolean
}

/** A sim the Runner can drive. */
export interface LabSim<S extends LoopSnapshot = LoopSnapshot, O = unknown> {
  readonly dt: number // physics step, s
  readonly data: MjData
  readonly decimation: number
  readonly time: number
  readonly k: number
  last: S | null
  perturb: Perturb | null
  readonly perturbState: PerturbState | null
  physicsStep(): S | null
  reset(opts?: Partial<O>): void
}
