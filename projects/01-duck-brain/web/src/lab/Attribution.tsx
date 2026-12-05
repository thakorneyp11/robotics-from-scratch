// The Microduck's credit line, pinned to the corner of every view's stage so it stays visible at
// every size: the meshes' licence line exactly as meta.json carries it, and the policies' licence.
import type { MicroMeta } from '@/sim/meta'

export function Attribution({ meta }: { meta: MicroMeta }) {
  return (
    <p className="pointer-events-none absolute right-2 bottom-1.5 max-w-[calc(100%-1rem)] text-right font-mono text-[10px] leading-tight text-muted-foreground" data-testid="attribution">
      {meta.attribution} · policies {meta.policy_licence}
    </p>
  )
}
