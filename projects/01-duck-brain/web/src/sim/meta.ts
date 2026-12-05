// meta.json, as web_export.py writes it: everything the UI shows, read from the compiled model,
// the Python ports and the pinned vendor sources. Only the fields the UI reads are typed here.

export type Vec3 = [number, number, number]
export type Quat = [number, number, number, number] // MuJoCo order: w, x, y, z

export interface SimActuator {
  kp: number
  bias: Vec3
  forcerange: [number, number]
  forcelimited: boolean
  ctrlrange: [number, number]
  damping: number
  armature: number
  frictionloss: number
}

export interface JointMeta {
  name: string
  type: string // 'hinge'
  id: number
  qposadr: number
  dofadr: number
  actuator: number
  body: string
  body_id: number
  range: [number, number] // rad
  limited: boolean
  axis: Vec3 // in the body frame
  pos: Vec3 // anchor, in the body frame
  home: number // rad
  servo: { model: string; bus_id: number; firmware_kp: number; firmware_kd?: number }
  sim_actuator: SimActuator
  refs: Record<string, string> // file:line in the pinned vendor sources
}

export interface BodyMeta {
  id: number
  name: string
  parent: number
  root: number
  joint: string | null
  free: boolean
  label: string
  group: string | null // parts-list group; null = not a selectable part (no visual geoms)
  mass: number // kg
  visual_geoms: number
}

export interface SiteMeta {
  name: string
  body: string
  body_id: number
  pos: Vec3
  quat: Quat
}

export interface ImuMeta extends SiteMeta {
  site: string
  sensors: string[]
  real: string
  real_ref: string
  sim_ref: string
  label: string
}

export interface FootMeta {
  geom: string
  body: string
  body_id: number
  pos: Vec3
  size: Vec3
  side: 'left' | 'right'
  switch_pin?: string
}

export interface SensorMeta {
  name: string
  type: string
  objtype: string
  objname: string | null
  adr: number
  dim: number
}

export interface ObsSlice {
  name: string
  start: number
  len: number
  scale: number
  source: string
}

/** Open Duck's control-loop constants, as web_export.py reads them from ducks/open_duck.py. */
export interface ControlMeta {
  accel_offset_x: number
  contact_bodies: string[]
  dof_vel_scale: number
  floor_body: string
  init: string
  loop: string
  max_ctrl_step: number
  max_motor_velocity: number
  phase_order: string
  phase_period_steps: number
  upvector_sensor: string
}

export interface DuckMeta {
  duck: string
  label: string
  entry: string
  control_hz: number
  sim_dt: number
  decimation: number
  action_scale: number
  sensors_text: string[]
  actuator_text: string
  visual_groups: number[]
  bodies: BodyMeta[]
  joints: JointMeta[]
  sensors: SensorMeta[]
  sites: SiteMeta[]
  imu: ImuMeta
  feet: FootMeta[]
  feet_label: string
  feet_sensed: string | null // e.g. 'foot switches'; null when the policy reads no foot sensor
  feet_real_ref?: string
  observation: ObsSlice[]
  command: { name: string; unit: string; range: [number, number] | null; ref?: string }[]
  attribution: string
  licence: string
  refs: Record<string, string>
  numbers: Record<string, number | number[]>
  total_mass: number
  control: ControlMeta // Open Duck only
  home_qpos: number[]
  policies: { name: string; file: string; input: number; params: number; walk?: boolean }[]
}
