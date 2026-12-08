// The phone layout (under 900 px wide): the 3D view stays pinned at the top, and one section at a
// time fills the space below it, picked from a tab strip, so a control and the duck it moves are on
// screen together. The page itself never scrolls; a section that runs long scrolls inside its panel.
// Desktop keeps its side-by-side layout: every page renders these pieces only when narrow.
import { Pause, Play, RotateCcw, StepForward } from 'lucide-react'
import { useEffect, useRef } from 'react'

import { CreditStrip } from '@/components/Brand'
import { cn } from '@/lib/utils'

import { SPEEDS } from './labUtil'
import { LAND_TABS } from './mobileUtil'

export interface MobileTab {
  id: string
  label: string
  content: React.ReactNode
}

/** The tab strip plus the chosen section; the credit line ends every section. */
export function MobileTabs({ tabs, tab, onTab, testId }: { tabs: MobileTab[]; tab: string; onTab: (id: string) => void; testId?: string }) {
  const cur = tabs.find((t) => t.id === tab) ?? tabs[0]
  const panel = useRef<HTMLDivElement>(null)
  useEffect(() => {
    panel.current?.scrollTo({ top: 0 })
  }, [cur.id])
  return (
    <div className={cn('flex min-h-0 flex-1 flex-col border-t border-border', LAND_TABS)} data-testid={testId ?? 'mobile-tabs'}>
      <div role="tablist" aria-label="Section" className="flex h-11 shrink-0 overflow-x-auto border-b border-border [scrollbar-width:none]">
        {tabs.map((t) => {
          const on = t.id === cur.id
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={on}
              data-tab={t.id}
              onClick={() => onTab(t.id)}
              className={cn('flex-[1_0_auto] border-b-2 px-3 text-[13.5px] whitespace-nowrap', on ? 'border-b-primary bg-card text-foreground' : 'border-b-transparent text-muted-foreground')}
            >
              {t.label}
            </button>
          )
        })}
      </div>
      <div ref={panel} role="tabpanel" className="flex min-h-0 flex-1 flex-col overflow-y-auto overscroll-contain" data-testid={`panel-${cur.id}`}>
        <div className="flex-1">{cur.content}</div>
        <CreditStrip />
      </div>
    </div>
  )
}

const OVER = 'flex size-10 items-center justify-center border border-border bg-background/70 font-mono text-[12px] text-foreground disabled:opacity-40 [&_svg]:size-4'

/** Pause, step, speed (tap to cycle) and reset, laid over the view's corner on a phone. */
export function ViewTransport({
  paused,
  onPause,
  speed,
  onSpeed,
  onStep,
  onReset,
  className,
}: {
  paused: boolean
  onPause: (p: boolean) => void
  speed: number
  onSpeed: (s: number) => void
  onStep?: () => void
  onReset?: () => void
  className?: string
}) {
  const i = SPEEDS.findIndex((s) => s.id === speed)
  const next = SPEEDS[(i + 1) % SPEEDS.length]
  return (
    <div className={cn('absolute right-2 bottom-2 flex gap-1', className)} data-testid="view-transport">
      <button type="button" aria-label={paused ? 'Play' : 'Pause'} onClick={() => onPause(!paused)} className={OVER} data-testid="pause">
        {paused ? <Play /> : <Pause />}
      </button>
      {onStep && (
        <button type="button" aria-label="Step one control step" onClick={onStep} disabled={!paused} className={OVER} data-testid="step">
          <StepForward />
        </button>
      )}
      <button type="button" aria-label={`Sim speed ${SPEEDS[Math.max(0, i)].label}, tap for ${next.label}`} onClick={() => onSpeed(next.id)} className={cn(OVER, 'w-14')} data-testid="speed-cycle">
        {SPEEDS[Math.max(0, i)].label}
      </button>
      {onReset && (
        <button type="button" aria-label="Reset" onClick={onReset} className={OVER} data-testid="reset">
          <RotateCcw />
        </button>
      )}
    </div>
  )
}

/** A two-axis thumb pad for the walk command: up/down = forward speed, left/right = turn rate.
 *  The knob stays where it is let go (the duck keeps walking); "zero" brings it home. */
export function DrivePad({
  vx,
  wz,
  vxRange,
  wzRange,
  onChange,
}: {
  vx: number
  wz: number
  vxRange: [number, number]
  wzRange: [number, number]
  onChange: (vx: number, wz: number) => void
}) {
  const pad = useRef<HTMLDivElement>(null)
  // value -> [-1, 1] knob offset: the positive half maps to range[1], the negative half to range[0]
  const unit = (v: number, [lo, hi]: [number, number]) => (v >= 0 ? (hi > 0 ? v / hi : 0) : lo < 0 ? -v / lo : 0)
  const value = (u: number, [lo, hi]: [number, number]) => Math.round((u >= 0 ? u * hi : -u * lo) * 1000) / 1000 || 0 // no −0
  const x = -unit(wz, wzRange) // turn left (wz > 0) sits left
  const y = -unit(vx, vxRange) // forward (vx > 0) sits up
  const move = (e: React.PointerEvent) => {
    const r = pad.current!.getBoundingClientRect()
    const half = r.width / 2
    const cx = Math.max(-1, Math.min(1, (e.clientX - r.left - half) / (half - 18)))
    const cy = Math.max(-1, Math.min(1, (e.clientY - r.top - half) / (half - 18)))
    onChange(value(-cy, vxRange), value(-cx, wzRange))
  }
  return (
    <div
      ref={pad}
      role="slider"
      aria-label="Drive: up and down set forward speed, left and right set the turn rate"
      aria-valuetext={`vx ${vx} m/s, wz ${wz} rad/s`}
      data-testid="drive-pad"
      onPointerDown={(e) => {
        e.currentTarget.setPointerCapture(e.pointerId)
        move(e)
      }}
      onPointerMove={(e) => {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) move(e)
      }}
      className="relative size-36 shrink-0 touch-none border border-border bg-[linear-gradient(var(--border),var(--border))_center/1px_100%_no-repeat,linear-gradient(var(--border),var(--border))_center/100%_1px_no-repeat]"
    >
      <span className="pointer-events-none absolute top-1 left-1/2 -translate-x-1/2 font-mono text-[10px] text-muted-foreground">fwd</span>
      <span className="pointer-events-none absolute bottom-1 left-1/2 -translate-x-1/2 font-mono text-[10px] text-muted-foreground">back</span>
      <span className="pointer-events-none absolute top-1/2 left-1 -translate-y-1/2 font-mono text-[10px] text-muted-foreground">left</span>
      <span className="pointer-events-none absolute top-1/2 right-1 -translate-y-1/2 font-mono text-[10px] text-muted-foreground">right</span>
      <span
        className="pointer-events-none absolute size-8 -translate-x-1/2 -translate-y-1/2 bg-primary"
        style={{ left: `calc(50% + ${x} * (50% - 18px))`, top: `calc(50% + ${y} * (50% - 18px))` }}
      />
    </div>
  )
}
