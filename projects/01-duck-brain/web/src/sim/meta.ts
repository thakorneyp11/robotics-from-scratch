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
  bam_actuator?: { forcerange: [number, number]; armature: number; frictionloss: string } // Microduck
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

/** One Microduck skill as skills.py runs it (web_export.py skill_presets). */
export interface SkillPreset {
  key: string
  title: string
  files: string[] // policy names, in order of appearance
  nets: Record<string, string> // Skills.current_policy label -> policy name
  scene: 'default' | 'ball' | 'rollers'
  walking: string // the walking slot's policy
  sessions: Record<string, string> // standing / sitstand / ground_pick / kick_* / roulade -> policy
  action_scale: number
  ground_pick_period: number
  behavior_s: Record<string, number>
  sit_rise_s: number | null
  chains: number[]
  keys: string[] // the Skills keys this skill uses (sit, ground_pick, kick_left, ...)
  ball: 'left' | 'right' | null // pre-placed at the start (skills.py)
  timing: string[]
  command_text: string[]
  used_slots: number[]
  criterion: string
  readme_row: string
  readme_command: string
  readme_measured: string
}

export interface MicroExperiment {
  exp: string
  name: string
  config: Record<string, unknown>
  readme: string // key into readme quotes
}

export interface MicroControlMeta {
  loop: string
  init: string
  trunk_z0: number
  trunk_z0_roller: number
  wheel_frictionloss: number
  ball: { offset_x: number; offset_abs_y: number; radius: number }
  home_f32: number[]
  sim_dt: number
  decimation: number
  base_hz: number
  switch_threshold: number
  behavior_s: Record<string, number>
  ground_pick_period: number
  end_phase: number
  nominal_v: number
  volt_clamp: [number, number]
  modes: Record<string, Record<string, unknown>>
  foot_geoms: string[]
  bam: import('./bam').BamConstants
  delay_rng: import('./pcg64').Pcg64State & { low: number; high_exclusive: number; first_draws: number[] }
  scenes: Record<string, string>
}

export interface MicroMeta extends Omit<DuckMeta, 'control'> {
  control: MicroControlMeta
  head_imu: SiteMeta & { site: string; real: string; real_ref: string; label: string }
  skills: { manifest: { policies: { file: string; kind: string; duration_s?: number; chain?: boolean; action_scale?: number }[] }; facts: Record<string, unknown>; presets: SkillPreset[] }
  experiments: MicroExperiment[]
  protocol: { stand_s: number; seconds: number; speeds: number[]; measure_from_s: number; seeds: number; shove_magnitudes: number[]; shove_times: number[] }
  readme: Record<string, string>
  policy_licence: string
}

/** Puppet mode's floor default (web_export.py from floor_pose.py): targets the duck holds,
 *  policy off, on the floor; `source` names the script and its criteria. */
export interface PuppetMeta {
  floor_targets: number[]
  source: string
}

export interface DuckMeta {
  puppet?: PuppetMeta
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
