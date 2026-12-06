// Small building blocks of the instrument-panel look: caps labels, sections split by hairlines,
// key/value rows, the left accent bar of the lit item.
import { cn } from '@/lib/utils'

/** Uppercase, letter-spaced mono label (common/theme.py `label(..., caps=True)`). */
export function Caps({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <span className={cn('font-mono text-[11px] uppercase leading-none tracking-[var(--rfs-tracking)] text-muted-foreground', className)}>
      {children}
    </span>
  )
}

/** A panel section: caps title, content, 1 px LINE hairline below. */
export function Section({ title, aside, children, className }: { title: string; aside?: React.ReactNode; children: React.ReactNode; className?: string }) {
  return (
    <section className={cn('border-b border-border px-4 py-3', className)}>
      <div className="mb-2.5 flex items-baseline justify-between gap-2">
        <Caps>{title}</Caps>
        {aside}
      </div>
      {children}
    </section>
  )
}

/** One key/value row: caps key, value in mono (live numbers) or sans. */
export function Row({ k, children, mono = true }: { k: string; children: React.ReactNode; mono?: boolean }) {
  return (
    <div className="grid grid-cols-[7.5rem_1fr] items-baseline gap-x-3 py-[3px]">
      <Caps>{k}</Caps>
      <span className={cn('text-[13px] text-foreground', mono && 'font-mono')}>{children}</span>
    </div>
  )
}

/** A "soon" tag for parts of the lab that are not built yet. */
export function Soon() {
  return <Caps className="text-[10px]">soon</Caps>
}
