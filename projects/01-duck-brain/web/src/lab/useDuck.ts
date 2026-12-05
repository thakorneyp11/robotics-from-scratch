// Load MuJoCo (WASM) and one duck's verified assets once per page; components subscribe to the
// progress (useSyncExternalStore). React StrictMode mounts twice: the second mount joins the load.
import { useCallback, useSyncExternalStore } from 'react'

import { type DuckName, type LoadedDuck, loadDuck, manifest, type Progress } from '@/sim/assets'
import { getMujoco, type Mujoco } from '@/sim/mujoco'

export type DuckLoad =
  | { status: 'loading'; phase: 'wasm' | 'assets'; progress: Progress }
  | { status: 'ready'; mj: Mujoco; duck: LoadedDuck }
  | { status: 'error'; error: string }

interface Job {
  state: DuckLoad
  listeners: Set<() => void>
}

const jobs = new Map<DuckName, Job>()

/** Bytes the page downloads to open `duck`: its default scene's files and meta.json, from
 *  assets.json (other scenes load on demand). */
export function totalBytes(duck: DuckName): number {
  const d = manifest.ducks[duck]
  if (!d) return 0
  const own = new Set(d.scene_files[d.entry])
  return d.files.filter((e) => own.has(e.path)).reduce((s, e) => s + e.bytes, d.meta.bytes)
}

function job(duck: DuckName): Job {
  const existing = jobs.get(duck)
  if (existing) return existing
  const j: Job = { state: { status: 'loading', phase: 'wasm', progress: { received: 0, total: totalBytes(duck) } }, listeners: new Set() }
  jobs.set(duck, j)
  const set = (s: DuckLoad) => {
    if (j.state.status !== 'loading') return // settled: late progress from other files is moot
    j.state = s
    for (const l of j.listeners) l()
  }
  ;(async () => {
    const mj = await getMujoco()
    const loaded = await loadDuck(mj, duck, {
      onProgress: (progress) => set({ status: 'loading', phase: 'assets', progress }),
    })
    set({ status: 'ready', mj, duck: loaded })
  })().catch((e: unknown) => {
    // the job keeps its error (a page reload retries): dropping it would restart on every render
    set({ status: 'error', error: e instanceof Error ? e.message : String(e) })
  })
  return j
}

export function useDuck(duck: DuckName): DuckLoad {
  const subscribe = useCallback(
    (onChange: () => void) => {
      const j = job(duck)
      j.listeners.add(onChange)
      return () => {
        j.listeners.delete(onChange)
      }
    },
    [duck],
  )
  const snapshot = useCallback(() => job(duck).state, [duck])
  return useSyncExternalStore(subscribe, snapshot)
}
