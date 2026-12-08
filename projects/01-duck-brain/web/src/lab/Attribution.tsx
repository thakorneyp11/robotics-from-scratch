// The Microduck's credit line, pinned to the corner of every view's stage so it stays visible at
// every size: the meshes' licence line exactly as meta.json carries it, and the policies' licence.
// On a phone it moves to the left corner, clear of the transport buttons.
import { cn } from '@/lib/utils'
import type { MicroMeta } from '@/sim/meta'

export function Attribution({ meta, className }: { meta: MicroMeta; className?: string }) {
  return (
    <p
      className={cn(
        'pointer-events-none absolute right-2 bottom-1.5 max-w-[calc(100%-1rem)] text-right font-mono text-[10px] leading-tight text-muted-foreground',
        'max-[899px]:right-auto max-[899px]:left-2 max-[899px]:max-w-[calc(100%-13rem)] max-[899px]:text-left',
        className,
      )}
      data-testid="attribution"
    >
      {meta.attribution} · policies {meta.policy_licence}
    </p>
  )
}
