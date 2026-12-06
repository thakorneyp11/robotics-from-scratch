// Every selectable part, grouped as web_export.py groups them (by the joint that moves each part).
import { cn } from '@/lib/utils'
import type { DuckMeta } from '@/sim/meta'

import { Section } from './ui'

const ORDER = ['Head & neck', 'Left leg', 'Right leg', 'Trunk']

export function PartsList({
  meta,
  selected,
  hovered,
  onSelect,
  onHover,
}: {
  meta: DuckMeta
  selected: number | null
  hovered: number | null
  onSelect: (id: number | null) => void
  onHover: (id: number | null) => void
}) {
  const parts = meta.bodies.filter((b) => b.group)
  const groups = [...new Set(parts.map((b) => b.group!))].sort((a, b) => ORDER.indexOf(a) - ORDER.indexOf(b))
  const busId = new Map(meta.joints.map((j) => [j.body_id, j.servo.bus_id]))

  return (
    <Section title="Parts" aside={<span className="font-mono text-[11px] text-muted-foreground">{parts.length}</span>}>
      <div className="grid grid-cols-2 gap-x-4 gap-y-3">
        {groups.map((g) => (
          <div key={g}>
            <div className="mb-1 text-xs text-muted-foreground">{g}</div>
            <ul>
              {parts
                .filter((b) => b.group === g)
                .map((b) => {
                  const sel = b.id === selected
                  return (
                    <li key={b.id}>
                      <button
                        type="button"
                        data-part={b.name}
                        onClick={() => onSelect(sel ? null : b.id)}
                        onPointerEnter={() => onHover(b.id)}
                        onPointerLeave={() => onHover(null)}
                        className={cn(
                          'flex w-full items-baseline justify-between gap-2 border-l-2 py-[3px] pr-1 pl-2 text-left text-[13px] transition-colors',
                          sel ? 'border-l-primary bg-card text-foreground' : 'border-l-transparent text-foreground/80 hover:bg-card hover:text-foreground',
                          !sel && b.id === hovered && 'bg-card text-foreground',
                        )}
                      >
                        <span>{b.label}</span>
                        {busId.has(b.id) && <span className="font-mono text-[11px] text-muted-foreground">{busId.get(b.id)}</span>}
                      </button>
                    </li>
                  )
                })}
            </ul>
          </div>
        ))}
      </div>
      <p className="mt-2.5 font-mono text-[11px] text-muted-foreground">number = servo bus ID</p>
    </Section>
  )
}
