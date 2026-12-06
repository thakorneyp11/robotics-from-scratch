// Small non-component helpers shared by the live modes (kept out of .tsx files for fast refresh).
import type { DuckMeta } from '@/sim/meta'
import { SIM_DT } from '@/sim/openDuckSim' // Open Duck's 2 ms: the default step

/** Buttons ≥ 44 px on narrow screens (touch targets), compact on desktop. */
export const TOUCH = 'max-[899px]:min-h-11 max-[899px]:min-w-11'

/** Open Duck's walk protocol, as experiments.py runs it (STAND = 1.0 s, VX = 0.15 m/s): its
 *  meta.json has no protocol block (the Microduck's carries meta.protocol). */
export const OPEN_PROTOCOL = { stand_s: 1.0, vx: 0.15 }

export const SPEEDS = [
  { id: 1, label: '1×' },
  { id: 0.25, label: '0.25×' },
  { id: 0.1, label: '0.1×' },
]

/** 1/(dt·decimation) Hz, as the README writes it: 50, 41.7, 31.25 (Open Duck); 66.7, 40, 33.3 (Microduck). */
export function hzLabel(decimation: number, dt: number = SIM_DT): string {
  const hz = 1 / (dt * decimation)
  const four = Number(hz.toPrecision(4))
  return String(Math.abs(four - hz) < 1e-9 ? four : Number(hz.toPrecision(3)))
}

export function human(name: string): string {
  return name.replace(/_/g, ' ')
}

const AXES = ['x', 'y', 'z']

export const OBS_SHORT: Record<string, string> = {
  gyro: 'gyro',
  accel: 'accel',
  command: 'command',
  dof_pos: 'q − q₀',
  dof_vel: '0.05·q̇',
  last_action: 'action t−1',
  last_last_action: 'action t−2',
  last_last_last_action: 'action t−3',
  motor_targets: 'targets',
  contacts: 'feet',
  phase: 'phase',
  projected_gravity: 'gravity',
}

/** The short label of an observation slice (the Microduck's speeds are unscaled). */
export function obsShort(meta: DuckMeta, name: string): string {
  if (name === 'dof_vel' && meta.duck === 'micro') return 'q̇'
  return OBS_SHORT[name] ?? name
}

/** A name for every observation number: slice + element (axis, command, joint, foot, cos/sin). */
export function obsNames(meta: DuckMeta): string[] {
  const names: string[] = []
  for (const sl of meta.observation) {
    for (let i = 0; i < sl.len; i++) {
      let el: string
      if (sl.name === 'gyro' || sl.name === 'accel' || sl.name === 'projected_gravity') el = AXES[i]
      else if (sl.name === 'command') el = meta.command[i]?.name ?? String(i)
      else if (sl.name === 'contacts') el = i ? 'right' : 'left'
      else if (sl.name === 'phase') el = i ? 'sin' : 'cos'
      else el = human(meta.joints[i]?.name ?? String(i))
      names.push(`${obsShort(meta, sl.name)} · ${el}`)
    }
  }
  return names
}
