// The Microduck's SENSE, POLICY and ACT panels (OBSERVATION is loop.tsx's ObsPanel): every value is
// the last control step's MicroSnapshot (src/sim/microduckSim.ts), BAM's numbers included.
import type { Activation } from '@/policy/mlp'
import { cn } from '@/lib/utils'
import type { DuckMeta, MicroMeta } from '@/sim/meta'
import type { MicroSnapshot } from '@/sim/microduckSim'

import { Panel, SignedBar } from './controls'
import { deg, num } from './format'
import { human } from './labUtil'
import { HeatCanvas } from './loop'
import { Caps } from './ui'

const AXES = ['x', 'y', 'z']
const ACT_SCALE = 2 // colour scale of activations and raw outputs

function fixed(x: number, d = 2): string {
  const s = x.toFixed(d)
  return s.startsWith('-') ? `−${s.slice(1)}` : ` ${s}`
}

function Vec3({ label, unit, v, scale }: { label: string; unit: string; v: ArrayLike<number> | null; scale: number }) {
  return (
    <div className="grid grid-cols-[4.4rem_repeat(3,1fr)] items-center gap-x-2 py-0.5">
      <span className="text-[12px] text-foreground">
        {label} <span className="font-mono text-[10px] text-muted-foreground">{unit}</span>
      </span>
      {AXES.map((ax, i) => (
        <div key={ax} className="min-w-0">
          <div className="flex items-baseline justify-between font-mono text-[11px]">
            <span className="text-muted-foreground">{ax}</span>
            <span className="text-foreground tabular-nums">{v ? fixed(v[i]) : '—'}</span>
          </div>
          <SignedBar v={v?.[i] ?? 0} scale={scale} className="mt-0.5" />
        </div>
      ))}
    </div>
  )
}

/** Gravity in the trunk frame, seen from the side (x forward, z up) or the front (y left, z up):
 *  an arrow straight down when the duck is upright. */
function GravityDial({ g, plane }: { g: ArrayLike<number> | null; plane: 'side' | 'front' }) {
  const r = 17
  const h = plane === 'side' ? (g?.[0] ?? 0) : -(g?.[1] ?? 0) // screen right: +x (side) / -y (front, the duck's right)
  const v = -(g?.[2] ?? -1) // screen down: -z
  const n = Math.hypot(h, v) || 1
  const x = (h / n) * (r - 3)
  const y = (v / n) * (r - 3)
  return (
    <div className="flex flex-col items-center gap-0.5">
      <svg width={2 * r + 2} height={2 * r + 2} viewBox={`${-r - 1} ${-r - 1} ${2 * r + 2} ${2 * r + 2}`} aria-label={`projected gravity, ${plane} view`}>
        <circle r={r} className="fill-none stroke-border" />
        <line x1={-r} x2={r} y1={0} y2={0} className="stroke-border" />
        <line x1={0} y1={0} x2={x} y2={y} className="stroke-primary" strokeWidth={2} />
        <circle cx={x} cy={y} r={2.5} className="fill-primary" />
      </svg>
      <span className="font-mono text-[10px] text-muted-foreground">{plane}</span>
    </div>
  )
}

export function MicroSensePanel({ snap, meta, lit, raw }: { snap: MicroSnapshot | null; meta: MicroMeta; lit?: boolean; raw: boolean }) {
  return (
    <Panel title="1 · Sense" lit={lit} testId="panel-sense" aside={<span className="font-mono text-[10px] text-muted-foreground">{meta.imu.label}</span>}>
      <Vec3 label="gyro" unit="rad/s" v={snap?.gyro ?? null} scale={4} />
      <div className="mt-1 grid grid-cols-[1fr_auto_auto] items-center gap-x-3">
        <Vec3 label={raw ? 'accel dir' : 'gravity'} unit="unit" v={snap?.gravity ?? null} scale={1} />
        <GravityDial g={snap?.gravity ?? null} plane="side" />
        <GravityDial g={snap?.gravity ?? null} plane="front" />
      </div>
      <p className="mt-0.5 font-mono text-[10px] text-muted-foreground">
        {raw ? '−accel / |accel| (--raw-accelerometer): gravity plus the trunk’s own acceleration' : 'gravity in the trunk frame, from the trunk’s orientation'} · tilt{' '}
        <span className="text-foreground tabular-nums">{snap ? `${snap.tilt.toFixed(1)}°` : '—'}</span>
      </p>
      <div className="mt-2 flex items-center gap-3">
        <Caps>feet</Caps>
        {['left', 'right'].map((side, i) => {
          const on = (snap?.contacts[i] ?? 0) > 0
          return (
            <span key={side} className="flex items-center gap-1.5 font-mono text-[11px]" data-testid={`contact-${side}`}>
              <span className={cn('inline-block size-2.5 border border-border', on ? 'bg-foreground' : 'bg-transparent')} />
              <span className={on ? 'text-foreground' : 'text-muted-foreground'}>{side}</span>
            </span>
          )
        })}
        <span className="ml-auto font-mono text-[10px] text-muted-foreground">sim only · not seen by the policy</span>
      </div>
      <p className="mt-1 font-mono text-[10px] text-muted-foreground">{meta.head_imu.label}</p>
    </Panel>
  )
}

export function MicroPolicyPanel({ snap, meta, lit, net, activation }: { snap: MicroSnapshot | null; meta: DuckMeta; lit?: boolean; net: string | null; activation: Activation | null }) {
  const widths = (meta.numbers.walk_policy_widths as number[]) ?? []
  const f = snap?.forward ?? null
  const layers = f?.layers ?? []
  const out = widths[widths.length - 1] ?? meta.joints.length
  const act = activation ? activation.toUpperCase() : '—'
  return (
    <Panel title={`3 · Policy · ${widths.join(' → ')}`} lit={lit} testId="panel-policy" aside={<span className="font-mono text-[10px] text-muted-foreground">{act} · colour ±{ACT_SCALE}</span>}>
      <div className="mb-1.5 font-mono text-[11px] text-muted-foreground" data-testid="running-net">
        running <span className="text-foreground">{net ?? '—'}</span>
        {snap && <> · slot {snap.policy}</>}
      </div>
      <div className="space-y-1.5">
        {widths.slice(1, -1).map((n, li) => (
          <div key={li} className="grid grid-cols-[2.6rem_1fr] items-start gap-x-2">
            <span className="font-mono text-[10.5px] leading-none text-muted-foreground">{n}</span>
            <HeatCanvas values={layers[li] ?? null} cols={32} label={`layer ${li + 1}: ${n} activations`} />
          </div>
        ))}
        <div className="grid grid-cols-[2.6rem_1fr] items-start gap-x-2">
          <span className="font-mono text-[10.5px] leading-none text-muted-foreground">{out}</span>
          <div>
            <HeatCanvas values={layers[widths.length - 2] ?? null} cols={out} rowH={10} label={`${out} raw outputs`} />
            <div className="mt-1 font-mono text-[10px] text-muted-foreground">raw outputs: no tanh, no clip → {out} actions</div>
          </div>
        </div>
      </div>
    </Panel>
  )
}

export function MicroActPanel({
  snap,
  meta,
  lit,
  scale,
  vin,
  ghost,
  onGhost,
}: {
  snap: MicroSnapshot | null
  meta: MicroMeta
  lit?: boolean
  scale: string
  vin: number
  ghost: boolean
  onGhost: (on: boolean) => void
}) {
  const bam = snap?.bam ?? null
  const c = meta.control.bam
  const cols = 'grid grid-cols-[minmax(0,1fr)_2.6rem_3.1rem_3.1rem_2.6rem_2.6rem] items-center gap-x-2'
  return (
    <Panel
      title={`4 · Act · target = HOME + ${scale}·a`}
      lit={lit}
      testId="panel-act"
      aside={
        <button type="button" onClick={() => onGhost(!ghost)} aria-pressed={ghost} className={cn('font-mono text-[10.5px] uppercase tracking-[var(--rfs-tracking)]', ghost ? 'text-primary' : 'text-muted-foreground hover:text-foreground')}>
          ghost {ghost ? 'on' : 'off'}
        </button>
      }
    >
      <div className={cn(cols, 'pb-1 font-mono text-[10px] text-muted-foreground')}>
        <span>joint</span>
        <span className="text-center">action</span>
        <span className="text-right">target</span>
        <span className="text-right">angle</span>
        <span className="text-center">duty</span>
        <span className="text-center">torque</span>
      </div>
      {meta.joints.map((j, i) => {
        const a = snap?.action[i] ?? 0
        const tau = bam ? bam.torque[i] : (snap?.actuatorForce[i] ?? 0)
        const lim = bam ? c.force_limit : j.sim_actuator.forcerange[1]
        const duty = bam ? bam.duty[i] : 0
        return (
          <div key={j.name} className={cn(cols, 'py-[1.5px]')} title={`${human(j.name)}: action ${num(a, 3)}, torque ${num(tau, 3)} of ±${num(lim, 4)} N·m${bam ? `, duty ${(duty * 100).toFixed(1)} %` : ''}`}>
            <span className="truncate text-[12px] text-foreground">{human(j.name)}</span>
            <SignedBar v={a} scale={ACT_SCALE} />
            <span className="text-right font-mono text-[11px] text-foreground tabular-nums">{snap ? deg(snap.ctrl[i]) : '—'}</span>
            <span className="text-right font-mono text-[11px] text-muted-foreground tabular-nums">{snap ? deg(snap.jointPos[i]) : '—'}</span>
            {bam ? <SignedBar v={duty} scale={c.max_pwm} tone={Math.abs(duty) >= c.max_pwm ? 'bad' : 'auto'} /> : <span className="text-center font-mono text-[10px] text-muted-foreground">—</span>}
            <SignedBar v={tau} scale={lim} tone={Math.abs(tau) >= 0.999 * lim ? 'bad' : 'auto'} />
          </div>
        )
      })}
      <p className="mt-1.5 font-mono text-[10px] leading-relaxed text-muted-foreground" data-testid="act-foot">
        {bam ? (
          <>
            supply after sag <span className="text-foreground tabular-nums">{bam.vinEff.toFixed(2)} V</span> of {vin} V · duty bar ±{c.max_pwm * 100} % PWM · torque bar = BAM’s motor torque vs ±{num(c.force_limit, 4)} N·m
          </>
        ) : (
          <>no BAM: MuJoCo’s position actuators · torque bar ±{meta.joints[0]?.sim_actuator.forcerange[1]} N·m</>
        )}
        {' '}· action bar ±{ACT_SCALE}
      </p>
    </Panel>
  )
}
