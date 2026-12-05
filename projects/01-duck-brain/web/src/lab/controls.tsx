// Shared controls for the live modes: a segmented choice, the transport (pause, speed, step,
// reset), a switch row, and a panel section with the lit-panel ACCENT bar (compose.accent_bar).
import { Pause, Play, RotateCcw, StepForward } from 'lucide-react'

import { Switch } from '@/components/ui/switch'
import { cn } from '@/lib/utils'

import { SPEEDS, TOUCH } from './labUtil'
import { Caps } from './ui'

export function Seg<T extends string | number>({
  value,
  options,
  onChange,
  label,
  className,
}: {
  value: T
  options: { id: T; label: React.ReactNode; title?: string }[]
  onChange: (v: T) => void
  label: string
  className?: string
}) {
  return (
    <div role="radiogroup" aria-label={label} className={cn('flex border border-border', className)}>
      {options.map((o) => {
        const on = o.id === value
        return (
          <button
            key={String(o.id)}
            type="button"
            role="radio"
            aria-checked={on}
            title={o.title}
            onClick={() => onChange(o.id)}
            className={cn(
              'flex-1 border-r border-border px-2 py-1 font-mono text-[12px] last:border-r-0',
              on ? 'bg-card text-foreground shadow-[inset_0_-2px_0_var(--rfs-accent)]' : 'text-muted-foreground hover:text-foreground',
              TOUCH,
            )}
          >
            {o.label}
          </button>
        )
      })}
    </div>
  )
}

export function IconButton({
  onClick,
  label,
  children,
  disabled,
  className,
  testId,
}: {
  onClick: () => void
  label: string
  children: React.ReactNode
  disabled?: boolean
  className?: string
  testId?: string
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      data-testid={testId}
      onClick={onClick}
      disabled={disabled}
      className={cn(
        'flex h-7 items-center justify-center gap-1.5 border border-border px-2 font-mono text-[12px] text-foreground hover:bg-card disabled:pointer-events-none disabled:opacity-40',
        TOUCH,
        className,
      )}
    >
      {children}
    </button>
  )
}

export function Transport({
  paused,
  onPause,
  speed,
  onSpeed,
  onStep,
  onReset,
  stepLabel = 'Step one control step',
}: {
  paused: boolean
  onPause: (p: boolean) => void
  speed: number
  onSpeed: (s: number) => void
  onStep?: () => void
  onReset: () => void
  stepLabel?: string
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <IconButton label={paused ? 'Play' : 'Pause'} onClick={() => onPause(!paused)} testId="pause" className="w-9">
        {paused ? <Play /> : <Pause />}
      </IconButton>
      {onStep && (
        <IconButton label={stepLabel} onClick={onStep} disabled={!paused} testId="step">
          <StepForward />
          <span className="max-[1100px]:hidden">step</span>
        </IconButton>
      )}
      <Seg label="Sim speed" value={speed} options={SPEEDS} onChange={onSpeed} className="w-44" />
      <IconButton label="Reset" onClick={onReset} testId="reset">
        <RotateCcw />
        <span>reset</span>
      </IconButton>
    </div>
  )
}

export function SwitchRow({
  label,
  checked,
  onChange,
  hint,
  testId,
}: {
  label: React.ReactNode
  checked: boolean
  onChange: (on: boolean) => void
  hint?: React.ReactNode
  testId?: string
}) {
  return (
    <label className={cn('flex cursor-pointer items-start justify-between gap-3 py-1', TOUCH)}>
      <span>
        <span className="block text-[13px] text-foreground">{label}</span>
        {hint && <span className="block text-[11px] leading-snug text-muted-foreground">{hint}</span>}
      </span>
      <Switch size="sm" className="mt-1" checked={checked} onCheckedChange={onChange} data-testid={testId} />
    </label>
  )
}

/** A loop panel: caps title, 1 px hairline below; when lit, an ACCENT bar on its left edge. */
export function Panel({
  title,
  aside,
  lit = false,
  children,
  className,
  testId,
}: {
  title: string
  aside?: React.ReactNode
  lit?: boolean
  children: React.ReactNode
  className?: string
  testId?: string
}) {
  return (
    <section
      data-testid={testId}
      data-lit={lit || undefined}
      className={cn('border-b border-l-2 border-border px-4 py-2.5 transition-colors', lit ? 'border-l-primary bg-card' : 'border-l-transparent', className)}
    >
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
        <Caps className={cn('leading-tight', lit && 'text-foreground')}>{title}</Caps>
        {aside}
      </div>
      {children}
    </section>
  )
}

/** A centred bar for a signed value: |v| / scale of the half-width, ACCENT or FG by sign. */
export function SignedBar({ v, scale, className, tone = 'auto' }: { v: number; scale: number; className?: string; tone?: 'auto' | 'accent' | 'bad' }) {
  const u = Math.max(-1, Math.min(1, v / scale))
  const colour = tone === 'bad' ? 'bg-destructive' : tone === 'accent' || u >= 0 ? 'bg-primary' : 'bg-foreground'
  return (
    <div className={cn('relative h-1.5 bg-card', className)}>
      <div className="absolute top-[-2px] bottom-[-2px] left-1/2 w-px bg-border" />
      <div className={cn('absolute top-0 bottom-0', colour)} style={u >= 0 ? { left: '50%', width: `${u * 50}%` } : { right: '50%', width: `${-u * 50}%` }} />
    </div>
  )
}
