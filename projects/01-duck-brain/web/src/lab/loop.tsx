// The four panels of Walk mode, in the order of one control step: SENSE -> OBSERVATION -> POLICY
// -> ACT. Every value drawn is the last control step's snapshot (src/sim/openDuckSim.ts).
import { useEffect, useMemo, useRef, useState } from 'react'

import { diverging } from '@/lib/ramp'
import { rfsColor } from '@/lib/theme'
import { cn } from '@/lib/utils'
import type { LoopSnapshot } from '@/sim/labSim'
import type { DuckMeta } from '@/sim/meta'
import { ACCEL_OFFSET_X, ACTION_SCALE, MAX_MOTOR_VELOCITY, PHASE_PERIOD, SIM_DT, type Snapshot } from '@/sim/openDuckSim'

import { Panel, SignedBar } from './controls'
import { deg, num } from './format'
import { human, obsNames, obsShort, TOUCH } from './labUtil'
import { Caps } from './ui'

const AXES = ['x', 'y', 'z']
const OBS_SCALE = 3 // colour scale of the normalised observation: +/-3 (clipped)
const ACT_SCALE = 2 // colour scale of hidden activations and raw outputs

function fixed(x: number, d = 3): string {
  const s = x.toFixed(d)
  return s.startsWith('-') ? `−${s.slice(1)}` : ` ${s}`
}

// --- SENSE ----------------------------------------------------------------------------------
function PhaseDial({ phase, i }: { phase: Float64Array; i: number }) {
  const r = 15
  const a = Math.atan2(phase[1], phase[0])
  return (
    <div className="flex items-center gap-2">
      <svg width={2 * r + 4} height={2 * r + 4} viewBox={`${-r - 2} ${-r - 2} ${2 * r + 4} ${2 * r + 4}`} aria-label="gait phase">
        <circle r={r} fill="none" stroke="var(--rfs-line)" />
        <line x1={0} y1={0} x2={0} y2={-r} stroke="var(--rfs-dim)" />
        <line x1={0} y1={0} x2={r * Math.sin(a)} y2={-r * Math.cos(a)} stroke="var(--rfs-accent)" strokeWidth={2} />
      </svg>
      <div className="font-mono text-[11px] leading-tight text-muted-foreground">
        <div>
          <span className="text-foreground">{i.toFixed(i % 1 ? 1 : 0)}</span> / {PHASE_PERIOD}
        </div>
        <div>phase</div>
      </div>
    </div>
  )
}

function Vec3Row({ label, unit, v, scale }: { label: string; unit: string; v: Float64Array; scale: number }) {
  return (
    <div className="grid grid-cols-[3.4rem_repeat(3,1fr)] items-center gap-x-2 py-0.5">
      <span className="text-[12px] text-foreground">
        {label} <span className="font-mono text-[10px] text-muted-foreground">{unit}</span>
      </span>
      {AXES.map((ax, i) => (
        <div key={ax} className="min-w-0">
          <div className="flex items-baseline justify-between font-mono text-[11px]">
            <span className="text-muted-foreground">{ax}</span>
            <span className="text-foreground tabular-nums">{fixed(v[i], 2)}</span>
          </div>
          <SignedBar v={v[i]} scale={scale} className="mt-0.5" />
        </div>
      ))}
    </div>
  )
}

export function SensePanel({ snap, lit, accelOffset }: { snap: Snapshot | null; lit?: boolean; accelOffset: boolean }) {
  const z3 = new Float64Array(3)
  return (
    <Panel title="1 · Sense" lit={lit} testId="panel-sense" aside={<span className="font-mono text-[11px] text-muted-foreground">read one {SIM_DT * 1000} ms step stale, as the sim script does</span>}>
      <Vec3Row label="gyro" unit="rad/s" v={snap?.gyro ?? z3} scale={4} />
      <Vec3Row label="accel" unit="m/s²" v={snap?.accel ?? z3} scale={15} />
      <div className="mt-2 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          {(['left', 'right'] as const).map((side, i) => {
            const on = (snap?.contacts[i] ?? 0) > 0
            return (
              <div key={side} className="flex items-center gap-1.5">
                <div data-testid={`contact-${side}`} data-on={on || undefined} className={cn('size-3.5 border', on ? 'border-primary bg-primary' : 'border-border bg-card')} />
                <span className="font-mono text-[11px] text-muted-foreground">{side[0].toUpperCase()}</span>
              </div>
            )
          })}
          <Caps className="ml-1">foot switches</Caps>
        </div>
        <PhaseDial phase={snap?.phase ?? new Float64Array([1, 0])} i={snap?.phaseI ?? 0} />
      </div>
      <p className="mt-1 font-mono text-[10px] text-muted-foreground">{accelOffset ? `obs accel x = sensor + ${ACCEL_OFFSET_X}` : 'obs accel x = sensor (offset off)'}</p>
    </Panel>
  )
}

// --- OBSERVATION ----------------------------------------------------------------------------
export function ObsPanel({ snap, meta, lit, zeroHistory }: { snap: LoopSnapshot | null; meta: DuckMeta; lit?: boolean; zeroHistory: boolean }) {
  const names = useMemo(() => obsNames(meta), [meta])
  const [hover, setHover] = useState<number | null>(null)
  const obs = snap?.obs
  const norm = snap?.forward?.norm
  const h = hover ?? null
  return (
    <Panel title={`2 · Observation · ${meta.observation.reduce((s, o) => s + o.len, 0)} numbers`} lit={lit} testId="panel-obs" aside={<span className="font-mono text-[10px] text-muted-foreground">colour: normalised, ±{OBS_SCALE}</span>}>
      <div className="space-y-[3px]" onPointerLeave={() => setHover(null)}>
        {meta.observation.map((sl) => {
          const zeroed = zeroHistory && sl.name.endsWith('action')
          return (
            <div key={sl.name} className="grid grid-cols-[5.6rem_1fr] items-center gap-x-2">
              <span className={cn('truncate font-mono text-[10.5px]', zeroed ? 'text-primary' : 'text-muted-foreground')}>
                {obsShort(meta, sl.name)}
                {zeroed && ' · 0'}
              </span>
              <div className="flex gap-px">
                {Array.from({ length: 14 }, (_, j) => {
                  if (j >= sl.len) return <div key={j} className="h-2.5 flex-1" />
                  const idx = sl.start + j
                  const v = norm ? norm[idx] : (obs?.[idx] ?? 0)
                  return (
                    <div
                      key={j}
                      data-obs={idx}
                      onPointerEnter={() => setHover(idx)}
                      className={cn('h-2.5 flex-1', h === idx && 'outline outline-1 outline-foreground')}
                      style={{ background: diverging(v, OBS_SCALE) }}
                    />
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
      <div className="mt-1.5 h-4 truncate font-mono text-[11px] text-muted-foreground" data-testid="obs-readout">
        {h !== null && obs ? (
          <>
            [{h}] {names[h]} = <span className="text-foreground">{num(obs[h], 4)}</span>
            {norm && <> · normalised {num(norm[h], 3)}</>}
          </>
        ) : (
          'hover a cell: its name and value'
        )}
      </div>
    </Panel>
  )
}

// --- POLICY ---------------------------------------------------------------------------------
export function HeatCanvas({ values, cols, rowH = 4, dropFrom, label }: { values: Float32Array | null; cols: number; rowH?: number; dropFrom?: number; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [w, setW] = useState(0)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const ro = new ResizeObserver(() => setW(c.clientWidth))
    ro.observe(c)
    return () => ro.disconnect()
  }, [])
  const n = values?.length ?? 0
  const rows = Math.max(1, Math.ceil(n / cols))
  const h = rows * rowH
  useEffect(() => {
    const c = ref.current
    if (!c || !w) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    c.width = Math.round(w * dpr)
    c.height = Math.round(h * dpr)
    const g = c.getContext('2d')!
    g.setTransform(dpr, 0, 0, dpr, 0, 0)
    g.fillStyle = rfsColor('bg')
    g.fillRect(0, 0, w, h)
    if (!values) return
    const cw = w / cols
    for (let i = 0; i < values.length; i++) {
      const r = Math.floor(i / cols)
      const col = i % cols
      g.globalAlpha = dropFrom !== undefined && i >= dropFrom ? 0.3 : 1
      g.fillStyle = diverging(values[i], ACT_SCALE)
      g.fillRect(col * cw, r * rowH, Math.max(1, cw - 1), rowH - 1)
    }
    g.globalAlpha = 1
    if (dropFrom !== undefined) {
      g.strokeStyle = rfsColor('fg')
      g.beginPath()
      g.moveTo(dropFrom * cw - 0.5, 0)
      g.lineTo(dropFrom * cw - 0.5, h)
      g.stroke()
    }
  }, [values, w, h, cols, rowH, dropFrom])
  return <canvas ref={ref} aria-label={label} className="block w-full" style={{ height: h }} />
}

export function PolicyPanel({ snap, meta, lit, on }: { snap: Snapshot | null; meta: DuckMeta; lit?: boolean; on: boolean }) {
  const widths = (meta.numbers.walk_policy_widths as number[]) ?? []
  const f = snap?.forward ?? null
  const layers = f?.layers ?? []
  const out = widths[widths.length - 1] ?? 28
  const nAct = meta.joints.length
  return (
    <Panel title={`3 · Policy · ${widths.join(' → ')}`} lit={lit} testId="panel-policy" aside={<span className="font-mono text-[10px] text-muted-foreground">SiLU · colour ±{ACT_SCALE}</span>}>
      {!on && <p className="text-[12px] text-muted-foreground">policy off</p>}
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
            <HeatCanvas values={layers[widths.length - 2] ?? null} cols={out} rowH={10} dropFrom={nAct} label={`${out} outputs; the last ${out - nAct} are dropped`} />
            <div className="mt-1 grid grid-cols-2 font-mono text-[10px] text-muted-foreground">
              <span>tanh → {nAct} actions</span>
              <span className="pl-1">{out - nAct} dropped (spread)</span>
            </div>
          </div>
        </div>
      </div>
    </Panel>
  )
}

// --- ACT ------------------------------------------------------------------------------------
export function ActPanel({
  snap,
  meta,
  lit,
  ghost,
  onGhost,
}: {
  snap: Snapshot | null
  meta: DuckMeta
  lit?: boolean
  ghost: boolean
  onGhost: (on: boolean) => void
}) {
  return (
    <Panel
      title={`4 · Act · target = home + ${ACTION_SCALE}·a`}
      lit={lit}
      testId="panel-act"
      aside={
        <button type="button" onClick={() => onGhost(!ghost)} aria-pressed={ghost} className={cn('font-mono text-[10.5px] uppercase tracking-[var(--rfs-tracking)]', ghost ? 'text-primary' : 'text-muted-foreground hover:text-foreground', TOUCH)}>
          ghost {ghost ? 'on' : 'off'}
        </button>
      }
    >
      <div className="grid grid-cols-[minmax(0,1fr)_3.2rem_3.4rem_3.4rem_3.4rem] items-center gap-x-2 pb-1 font-mono text-[10px] text-muted-foreground">
        <span>joint</span>
        <span className="text-center">action</span>
        <span className="text-right">target</span>
        <span className="text-right">angle</span>
        <span className="text-center">torque</span>
      </div>
      {meta.joints.map((j, i) => {
        const a = snap?.action[i] ?? 0
        const tau = snap?.actuatorForce[i] ?? 0
        const lim = j.sim_actuator.forcerange[1]
        const sat = Math.abs(tau) >= 0.999 * lim
        return (
          <div key={j.name} className="grid grid-cols-[minmax(0,1fr)_3.2rem_3.4rem_3.4rem_3.4rem] items-center gap-x-2 py-[1.5px]" title={`${human(j.name)}: torque ${num(tau, 3)} of ±${lim} N·m`}>
            <span className="truncate text-[12px] text-foreground">{human(j.name)}</span>
            <SignedBar v={a} scale={1} />
            <span className="text-right font-mono text-[11px] text-foreground tabular-nums">{snap ? deg(snap.ctrl[i]) : '—'}</span>
            <span className="text-right font-mono text-[11px] text-muted-foreground tabular-nums">{snap ? deg(snap.jointPos[i]) : '—'}</span>
            <SignedBar v={tau} scale={lim} tone={sat ? 'bad' : 'auto'} />
          </div>
        )
      })}
      <p className="mt-1.5 font-mono text-[10px] text-muted-foreground">
        target clipped to ±{MAX_MOTOR_VELOCITY} rad/s × the control period · torque bar = ±{meta.joints[0]?.sim_actuator.forcerange[1]} N·m limit
      </p>
    </Panel>
  )
}
