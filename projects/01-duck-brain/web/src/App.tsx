// Duck Lab: the app shell. Routes on location.hash: #<duck>-<mode> (e.g. #open-dissect);
// #spike opens the MuJoCo WASM spike in dev builds only.
import { lazy, Suspense, useEffect, useState } from 'react'

import { cn } from '@/lib/utils'
import { type DuckName, manifest } from '@/sim/assets'

import { Loading } from './lab/Loading'
import { Caps, Soon } from './lab/ui'
import { totalBytes, useDuck } from './lab/useDuck'

// lazy: MuJoCo WASM and three.js load with the first view, in their own chunk
const Dissect = lazy(() => import('./lab/Dissect').then((m) => ({ default: m.Dissect })))
const Spike = lazy(() => import('./spike/Spike'))

type Mode = 'dissect' | 'puppet' | 'walk'
const MODES: { id: Mode; label: string; ready: boolean }[] = [
  { id: 'dissect', label: 'Dissect', ready: true },
  { id: 'puppet', label: 'Puppet', ready: false },
  { id: 'walk', label: 'Walk', ready: false },
]
const DUCKS: { id: DuckName; ready: boolean }[] = [
  { id: 'open', ready: true },
  { id: 'micro', ready: false },
]

type Route = { kind: 'lab'; duck: DuckName; mode: Mode } | { kind: 'spike' }
const DEFAULT: Route = { kind: 'lab', duck: 'open', mode: 'dissect' }

function parse(hash: string): Route {
  if (hash === '#spike' && import.meta.env.DEV) return { kind: 'spike' }
  const m = /^#(open|micro)-(dissect|puppet|walk)$/.exec(hash)
  if (!m) return DEFAULT
  const duck = m[1] as DuckName
  const mode = m[2] as Mode
  const ok = DUCKS.find((d) => d.id === duck)?.ready && MODES.find((x) => x.id === mode)?.ready
  return ok ? { kind: 'lab', duck, mode } : DEFAULT
}

function useRoute(): [Route, (r: Route) => void] {
  const [route, setRoute] = useState(() => parse(window.location.hash))
  useEffect(() => {
    const on = () => setRoute(parse(window.location.hash))
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  const go = (r: Route) => {
    window.location.hash = r.kind === 'spike' ? 'spike' : `${r.duck}-${r.mode}`
  }
  return [route, go]
}

function Header({ route, go }: { route: Route; go: (r: Route) => void }) {
  const cur = route.kind === 'lab' ? route : null
  return (
    <header className="flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-border px-4 py-2.5">
      <div className="flex items-baseline gap-3">
        <h1 className="text-base font-semibold text-foreground">Duck Lab</h1>
        <Caps>01 · duck-brain</Caps>
      </div>
      <nav aria-label="Duck" className="flex border border-border">
        {DUCKS.map((d) => {
          const active = cur?.duck === d.id
          return (
            <button
              key={d.id}
              type="button"
              disabled={!d.ready}
              aria-pressed={active}
              onClick={() => cur && go({ ...cur, duck: d.id })}
              className={cn(
                'flex items-baseline gap-2 border-r border-border px-3 py-1.5 text-[13px] last:border-r-0',
                active ? 'bg-card text-foreground' : 'text-muted-foreground',
                !d.ready && 'cursor-not-allowed',
              )}
            >
              {manifest.ducks[d.id]?.label ?? d.id}
              {!d.ready && <Soon />}
            </button>
          )
        })}
      </nav>
      <nav aria-label="Mode" className="flex gap-5 min-[900px]:ml-auto">
        {MODES.map((m) => {
          const active = cur?.mode === m.id
          return (
            <button
              key={m.id}
              type="button"
              disabled={!m.ready}
              aria-current={active ? 'page' : undefined}
              onClick={() => cur && go({ ...cur, mode: m.id })}
              className={cn(
                '-mb-[11px] flex items-baseline gap-1.5 border-b-2 pb-2 text-[13px]',
                active ? 'border-b-foreground text-foreground' : 'border-b-transparent text-muted-foreground',
                !m.ready && 'cursor-not-allowed',
              )}
            >
              {m.label}
              {!m.ready && <Soon />}
            </button>
          )
        })}
      </nav>
    </header>
  )
}

function Lab({ duck }: { duck: DuckName }) {
  const state = useDuck(duck)
  const label = manifest.ducks[duck]?.label ?? duck
  if (state.status !== 'ready') return <Loading label={label} state={state} />
  // the assets are in; only the view's code chunk is still on its way
  const total = totalBytes(duck)
  return (
    <Suspense fallback={<Loading label={label} state={{ status: 'loading', phase: 'assets', progress: { received: total, total } }} />}>
      <Dissect mj={state.mj} duck={state.duck} />
    </Suspense>
  )
}

export default function App() {
  const [route, go] = useRoute()
  return (
    <div className="flex min-h-svh flex-col min-[900px]:h-svh">
      <Header route={route} go={go} />
      {route.kind === 'spike' ? (
        <div className="min-h-0 flex-1">
          <Suspense fallback={<p className="p-4 font-mono text-xs text-muted-foreground">loading mujoco…</p>}>
            <Spike />
          </Suspense>
        </div>
      ) : (
        <Lab duck={route.duck} />
      )}
    </div>
  )
}
