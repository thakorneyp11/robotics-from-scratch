// The loading state: MuJoCo's WASM first, then the duck's files with real progress (bytes received
// of the manifest's total), each checked against its sha256 as it lands.
import { bytes } from './format'
import { Caps } from './ui'
import type { DuckLoad } from './useDuck'

export function Loading({ label, state }: { label: string; state: Exclude<DuckLoad, { status: 'ready' }> }) {
  if (state.status === 'error') {
    return (
      <div className="flex flex-1 items-center justify-center p-6">
        <div className="max-w-md">
          <Caps className="text-destructive">could not load {label}</Caps>
          <p className="mt-2 font-mono text-xs break-words text-muted-foreground">{state.error}</p>
        </div>
      </div>
    )
  }
  const p = state.progress
  const wasm = state.phase === 'wasm'
  const frac = p.total ? p.received / p.total : 0
  return (
    <div className="flex flex-1 items-center justify-center p-6" data-testid="loading">
      <div className="w-full max-w-sm">
        <Caps>loading {label}</Caps>
        <div className="mt-3 h-px w-full bg-border">
          <div className="h-px bg-primary transition-[width] duration-150" style={{ width: `${(wasm ? 0 : frac) * 100}%` }} />
        </div>
        <div className="mt-2 flex justify-between font-mono text-[11px] text-muted-foreground">
          <span>{wasm ? 'starting MuJoCo (WASM)' : 'scene, meshes, meta · sha256-checked'}</span>
          <span className="text-foreground">
            {bytes(wasm ? 0 : p.received)} / {bytes(p.total)}
          </span>
        </div>
      </div>
    </div>
  )
}
