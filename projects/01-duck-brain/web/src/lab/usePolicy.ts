// The walk policy (sha256-checked header + float32 blob -> Mlp), loaded once per page.
import { useEffect, useState } from 'react'

import { Mlp, type PolicyHeader } from '@/policy/mlp'
import { type DuckName, loadPolicyFiles } from '@/sim/assets'
import type { DuckMeta } from '@/sim/meta'

const cache = new Map<string, Promise<Mlp>>()

/** One policy by name, fetched and checked once per page. */
export function loadMlp(duck: DuckName, name: string): Promise<Mlp> {
  const key = `${duck}/${name}`
  let p = cache.get(key)
  if (!p) {
    p = loadPolicyFiles(duck, name).then(({ header, blob }) => new Mlp(header as PolicyHeader, blob))
    p.catch(() => cache.delete(key)) // a failed fetch can be retried
    cache.set(key, p)
  }
  return p
}

export type PolicyLoad = { status: 'loading' } | { status: 'ready'; mlp: Mlp } | { status: 'error'; error: string }

export function usePolicy(duck: DuckName, meta: DuckMeta): PolicyLoad {
  const name = meta.policies.find((p) => p.walk)?.name ?? null
  const [state, setState] = useState<PolicyLoad>({ status: 'loading' })
  useEffect(() => {
    if (!name) return
    const p = loadMlp(duck, name)
    let live = true
    p.then(
      (mlp) => live && setState({ status: 'ready', mlp }),
      (e: unknown) => live && setState({ status: 'error', error: e instanceof Error ? e.message : String(e) }),
    )
    return () => {
      live = false
    }
  }, [duck, name])
  if (!name) return { status: 'error', error: `meta.json lists no walk policy for '${duck}'` }
  return state
}
