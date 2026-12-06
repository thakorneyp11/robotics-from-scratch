// The owner's credit: the "TS" monogram (square tile, theme colours through CSS variables) and
// the one-line credit strip every page ends with. The facts and glyphs come from common/brand.py
// via the generated common/web/brand.ts, so nothing here is typed by hand.
import { cn } from '@/lib/utils'

import { MARK_GLYPHS, MARK_HORIZON, MARK_VIEWBOX, OWNER } from '../../../../../common/web/brand'

export { OWNER }

export function BrandMark({ className }: { className?: string }) {
  const h = MARK_HORIZON
  return (
    <svg viewBox={MARK_VIEWBOX} className={cn('shrink-0 text-foreground', className)} role="img" aria-label={`${OWNER.handle} monogram`} data-testid="brand-mark">
      <rect x="0.5" y="0.5" width="63" height="63" className="fill-card stroke-border" />
      <g fill="currentColor">
        {MARK_GLYPHS.map(([d, t]) => (
          <path key={t} d={d} transform={t} />
        ))}
      </g>
      <line x1={h.x1} x2={h.x2} y1={h.y} y2={h.y} className="stroke-primary" strokeWidth={h.width} />
    </svg>
  )
}

const link = 'text-muted-foreground underline-offset-2 hover:text-foreground hover:underline'

/** The page's last line: who built it, with links. In the page flow, so it never covers a view. */
export function CreditStrip() {
  return (
    <footer className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 border-t border-border px-4 py-1.5 font-mono text-[11px] text-muted-foreground" data-testid="credit">
      <span>Built by</span>
      <a href={OWNER.site} target="_blank" rel="noopener" className={cn(link, 'text-foreground')}>
        {OWNER.handle}
      </a>
      <span aria-hidden>·</span>
      <a href={OWNER.site} target="_blank" rel="noopener" className={link}>
        {OWNER.siteLabel}
      </a>
      <span aria-hidden>·</span>
      <a href={OWNER.github} target="_blank" rel="noopener" className={link}>
        GitHub
      </a>
      <span aria-hidden>·</span>
      <a href={OWNER.linkedin} target="_blank" rel="noopener" className={link}>
        LinkedIn
      </a>
    </footer>
  )
}
