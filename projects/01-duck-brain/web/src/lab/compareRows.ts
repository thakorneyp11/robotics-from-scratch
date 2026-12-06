// The compare page's static rows, built from each duck's meta.json (and the loaded walk policy's
// header) only: the same rows as the README's "Two ducks" table, never typed here. Kept out of
// the .tsx for fast refresh.
import type { Activation, Mlp } from '@/policy/mlp'
import type { DuckMeta, MicroMeta } from '@/sim/meta'

import { num } from './format'

export interface Cell {
  main: string
  sub?: string // a second, muted line
}

export interface CompareRow {
  key: string
  label: string
  open: Cell
  micro: Cell
}

/** The walk policy the compare page runs for each duck. */
export interface DuckRun {
  meta: DuckMeta
  policy: string // policy name
  mlp: Mlp
  physics?: string // the Microduck's physics mode, as its experiment names it
}

const ACT_TEXT: Record<Activation, string> = { silu: 'SiLU', elu: 'ELU', none: 'linear' }

function thousands(n: number): string {
  return n.toLocaleString('en-US')
}

function hardware(m: DuckMeta): Cell {
  const servo = m.joints[0]?.servo.model ?? '—'
  return { main: `${m.numbers.n_joints} joints, ${servo} servos`, sub: `${m.total_mass.toFixed(3)} kg in the MJCF` }
}

function senses(m: DuckMeta): Cell {
  const clock = m.observation.some((o) => o.name === 'phase')
  const extras = [m.feet_sensed ? `${m.numbers.n_feet} ${m.feet_sensed}` : 'no foot switches', clock ? 'a gait phase clock' : 'no clock']
  return { main: `${m.imu.real}: ${m.sensors_text.join(' · ')}`, sub: extras.join(' · ') }
}

function observation(m: DuckMeta): Cell {
  const n = m.observation.reduce((s, o) => s + o.len, 0)
  return { main: `${n} numbers`, sub: m.observation.map((o) => `${o.name.replace(/_/g, ' ')} ${o.len}`).join(' · ') }
}

function network(r: DuckRun): Cell {
  const widths = (r.meta.numbers.walk_policy_widths as number[]) ?? []
  const p = r.meta.policies.find((x) => x.name === r.policy) as (DuckMeta['policies'][number] & { output?: { kind: string; n: number } }) | undefined
  const act = ACT_TEXT[r.mlp.header.layers[0]?.activation ?? 'none']
  const out = p?.output
  const outText = out?.kind === 'tanh_first' ? `tanh on the first ${out.n} outputs` : out?.kind === 'raw' ? 'outputs used raw (no tanh, no clip)' : (out?.kind ?? '—')
  return { main: `${widths.join(' → ')}, ${act}`, sub: `${r.policy} · ${outText} · ${p ? thousands(p.params) : '—'} weights + biases` }
}

function actuator(m: DuckMeta): Cell {
  const target = `target = home + ${m.action_scale}·action`
  if (m.duck === 'micro') {
    const c = (m as unknown as MicroMeta).control
    return { main: m.actuator_text, sub: `BAM ≤ ${num(c.bam.force_limit, 3)} N·m at ${c.nominal_v} V · ${target}` }
  }
  const a = m.joints[0]?.sim_actuator
  return { main: m.actuator_text, sub: a ? `kp ${a.kp} N·m/rad, ±${a.forcerange[1]} N·m · ${target}` : target }
}

function rate(m: DuckMeta): Cell {
  return { main: `${m.control_hz} Hz`, sub: `${m.decimation} physics steps of ${num(m.sim_dt * 1000, 3)} ms per control step` }
}

/** The README table's rows, in its order, from meta.json. */
export function staticRows(open: DuckRun, micro: DuckRun): CompareRow[] {
  const both = (key: string, label: string, f: (r: DuckRun) => Cell): CompareRow => ({ key, label, open: f(open), micro: f(micro) })
  return [
    both('hardware', 'Hardware (sim model)', (r) => hardware(r.meta)),
    both('senses', 'What the policy senses', (r) => senses(r.meta)),
    both('observation', 'Observation', (r) => observation(r.meta)),
    both('network', 'Network', network),
    both('actuator', 'Actuator in sim', (r) => actuator(r.meta)),
    both('rate', 'Control rate', (r) => rate(r.meta)),
  ]
}
