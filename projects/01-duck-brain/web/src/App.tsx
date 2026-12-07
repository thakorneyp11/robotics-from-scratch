// Duck Lab: the app shell. Routes on location.hash: #<duck>-<mode> (e.g. #micro-dissect), #compare
// (both ducks side by side); no hash lands on the Microduck's Dissect with a one-line intro;
// #spike opens the MuJoCo WASM spike in dev builds only. Every page ends with the owner's credit.
import { ChevronDown } from 'lucide-react'
import { lazy, Suspense, useEffect, useState } from 'react'

import { BrandMark, CreditStrip, OWNER } from '@/components/Brand'
import { cn } from '@/lib/utils'
import { type DuckName, manifest } from '@/sim/assets'

import { Loading } from './lab/Loading'
import { useNarrow } from './lab/mobileUtil'
import { Caps, Soon } from './lab/ui'
import { totalBytes, useDuck } from './lab/useDuck'

// lazy: MuJoCo WASM and three.js load with the first view, in their own chunk
const Dissect = lazy(() => import('./lab/Dissect').then((m) => ({ default: m.Dissect })))
const Puppet = lazy(() => import('./lab/Puppet').then((m) => ({ default: m.Puppet })))
const Walk = lazy(() => import('./lab/Walk').then((m) => ({ default: m.Walk })))
const MicroWalk = lazy(() => import('./lab/MicroWalk').then((m) => ({ default: m.MicroWalk })))
const Compare = lazy(() => import('./lab/Compare').then((m) => ({ default: m.Compare })))
const Spike = lazy(() => import('./spike/Spike'))

type Mode = 'dissect' | 'puppet' | 'walk'
// which ducks each mode is built for
const MODES: { id: Mode; label: string; ducks: DuckName[] }[] = [
  { id: 'dissect', label: 'Dissect', ducks: ['open', 'micro'] },
  { id: 'puppet', label: 'Puppet', ducks: ['open', 'micro'] },
  { id: 'walk', label: 'Walk', ducks: ['open', 'micro'] },
]
// the switcher's order: the Pollen Microduck first (the landing duck), then Open Duck Mini v2
const DUCKS: { id: DuckName; ready: boolean }[] = [
  { id: 'micro', ready: true },
  { id: 'open', ready: true },
]

type Route = { kind: 'lab'; duck: DuckName; mode: Mode; intro?: boolean } | { kind: 'compare' } | { kind: 'spike' }
const LANDING: Route = { kind: 'lab', duck: 'micro', mode: 'dissect', intro: true }

function parse(hash: string): Route {
  if (hash === '#spike' && import.meta.env.DEV) return { kind: 'spike' }
  if (hash === '#compare') return { kind: 'compare' }
  const m = /^#(open|micro)-(dissect|puppet|walk)$/.exec(hash)
  if (!m) return LANDING // no hash (or an unknown one)
  const duck = m[1] as DuckName
  const mode = m[2] as Mode
  const ok = DUCKS.find((d) => d.id === duck)?.ready && MODES.find((x) => x.id === mode)?.ducks.includes(duck)
  return ok ? { kind: 'lab', duck, mode } : LANDING
}

function useRoute(): [Route, (r: Route) => void] {
  const [route, setRoute] = useState(() => parse(window.location.hash))
  useEffect(() => {
    const on = () => setRoute(parse(window.location.hash))
    window.addEventListener('hashchange', on)
    return () => window.removeEventListener('hashchange', on)
  }, [])
  const go = (r: Route) => {
    window.location.hash = r.kind === 'lab' ? `${r.duck}-${r.mode}` : r.kind
  }
  return [route, go]
}

function Header({ route, go }: { route: Route; go: (r: Route) => void }) {
  const cur = route.kind === 'lab' ? route : null
  const compare = route.kind === 'compare'
  const narrow = useNarrow()
  if (narrow) return <PhoneHeader cur={cur} compare={compare} go={go} />
  const tab = (active: boolean) =>
    cn('flex items-baseline gap-2 border-r border-border px-3 py-1.5 text-[13px] last:border-r-0 max-[899px]:min-h-11 max-[899px]:items-center', active ? 'bg-card text-foreground' : 'text-muted-foreground hover:text-foreground')
  return (
    <header className="flex flex-wrap items-center gap-x-6 gap-y-2 border-b border-border px-4 py-2.5">
      <div className="flex items-center gap-3">
        <a href={OWNER.site} target="_blank" rel="noopener" aria-label={`${OWNER.name}, ${OWNER.siteLabel}`} className="block">
          <BrandMark className="size-6" />
        </a>
        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
          <h1 className="text-base font-semibold text-foreground">Duck Lab</h1>
          <Caps>01 · duck-brain</Caps>
        </div>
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
              data-duck={d.id}
              onClick={() => go({ kind: 'lab', duck: d.id, mode: cur?.mode ?? 'dissect' })}
              className={cn(tab(active), !d.ready && 'cursor-not-allowed')}
            >
              {manifest.ducks[d.id]?.label ?? d.id}
              {!d.ready && <Soon />}
            </button>
          )
        })}
        <button type="button" aria-pressed={compare} data-duck="compare" onClick={() => go({ kind: 'compare' })} className={tab(compare)}>
          Compare
        </button>
      </nav>
      {!compare && (
        <nav aria-label="Mode" className="flex gap-5 min-[900px]:ml-auto">
          {MODES.map((m) => {
            const active = cur?.mode === m.id
            const ready = m.ducks.includes(cur?.duck ?? 'micro')
            return (
              <button
                key={m.id}
                type="button"
                disabled={!ready}
                aria-current={active ? 'page' : undefined}
                data-mode={m.id}
                onClick={() => go({ kind: 'lab', duck: cur?.duck ?? 'micro', mode: m.id })}
                className={cn(
                  '-mb-[11px] flex items-baseline gap-1.5 border-b-2 pb-2 text-[13px] max-[899px]:min-h-11 max-[899px]:items-center',
                  active ? 'border-b-foreground text-foreground' : 'border-b-transparent text-muted-foreground',
                  !ready && 'cursor-not-allowed',
                )}
              >
                {m.label}
                {!ready && <Soon />}
              </button>
            )
          })}
        </nav>
      )}
    </header>
  )
}

/** The phone's one 44 px bar: the TS mark, the duck (a native picker), then the four modes. */
function PhoneHeader({ cur, compare, go }: { cur: Extract<Route, { kind: 'lab' }> | null; compare: boolean; go: (r: Route) => void }) {
  const duck = cur?.duck ?? 'micro'
  const mode = (m: Mode | 'compare') =>
    cn('-mb-px flex h-11 items-center border-b-2 px-[7px] text-[13px]', (m === 'compare' ? compare : cur?.mode === m) ? 'border-b-foreground text-foreground' : 'border-b-transparent text-muted-foreground')
  return (
    <header className="flex h-11 shrink-0 items-center gap-2 border-b border-border pl-3" data-testid="phone-header">
      <a href={OWNER.site} target="_blank" rel="noopener" aria-label={`${OWNER.name}, ${OWNER.siteLabel}`} className="block shrink-0">
        <BrandMark className="size-6" />
      </a>
      <h1 className="sr-only">Duck Lab</h1>
      {!compare && (
        <span className="relative shrink-0">
        <select
          aria-label="Duck"
          value={duck}
          data-duck-select
          onChange={(e) => go({ kind: 'lab', duck: e.target.value as DuckName, mode: cur?.mode ?? 'dissect' })}
          className="h-8 appearance-none rounded-none border border-border bg-background py-0 pr-6 pl-2 text-[13px] text-foreground"
        >
          {DUCKS.map((d) => (
            <option key={d.id} value={d.id} disabled={!d.ready}>
              {d.id === 'micro' ? 'Microduck' : 'Open Duck'}
            </option>
          ))}
        </select>
        <ChevronDown aria-hidden className="pointer-events-none absolute top-1/2 right-1.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
        </span>
      )}
      <nav aria-label="Mode" className="ml-auto flex h-11 pr-1.5">
        {MODES.map((m) => (
          <button key={m.id} type="button" aria-current={cur?.mode === m.id ? 'page' : undefined} data-mode={m.id} onClick={() => go({ kind: 'lab', duck, mode: m.id })} className={mode(m.id)}>
            {m.label}
          </button>
        ))}
        <button type="button" aria-current={compare ? 'page' : undefined} data-duck="compare" onClick={() => go({ kind: 'compare' })} className={mode('compare')}>
          Compare
        </button>
      </nav>
    </header>
  )
}

function Lab({ duck, mode, intro }: { duck: DuckName; mode: Mode; intro: boolean }) {
  const state = useDuck(duck)
  const label = manifest.ducks[duck]?.label ?? duck
  if (state.status !== 'ready') return <Loading label={label} state={state} />
  // the assets are in; only the view's code chunk is still on its way
  const total = totalBytes(duck)
  return (
    <Suspense fallback={<Loading label={label} state={{ status: 'loading', phase: 'assets', progress: { received: total, total } }} />}>
      {mode === 'walk' ? (
        duck === 'micro' ? (
          <MicroWalk key="micro-walk" mj={state.mj} duck={state.duck} />
        ) : (
          <Walk key="walk" mj={state.mj} duck={state.duck} />
        )
      ) : mode === 'puppet' ? (
        <Puppet key="puppet" mj={state.mj} duck={state.duck} />
      ) : (
        <Dissect key="dissect" mj={state.mj} duck={state.duck} intro={intro} />
      )}
    </Suspense>
  )
}

export default function App() {
  const [route, go] = useRoute()
  const narrow = useNarrow()
  return (
    // phone: exactly one screen tall; each page pins its view and scrolls its own panel
    <div className={cn('flex flex-col', narrow ? 'h-svh overflow-hidden' : 'min-h-svh min-[900px]:h-svh')}>
      <Header route={route} go={go} />
      {route.kind === 'spike' ? (
        <div className="min-h-0 flex-1">
          <Suspense fallback={<p className="p-4 font-mono text-xs text-muted-foreground">loading mujoco…</p>}>
            <Spike />
          </Suspense>
        </div>
      ) : route.kind === 'compare' ? (
        <Suspense fallback={<p className="p-4 font-mono text-xs text-muted-foreground">loading…</p>}>
          <Compare />
        </Suspense>
      ) : (
        <Lab duck={route.duck} mode={route.mode} intro={!!route.intro} />
      )}
      {/* phone: the credit line ends each section panel instead */}
      {!narrow && <CreditStrip />}
    </div>
  )
}
