// Compare: both ducks side by side, each in its own live viewport, on the README's "Two ducks"
// protocol (stand, then each duck's working command), with one clock, one transport and one shove
// for both. Under the viewports, the README table's rows built from each duck's meta.json, and
// live rows from the two running sims.
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Play } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { cn } from '@/lib/utils'
import type { Mlp } from '@/policy/mlp'
import { type LoadedDuck, loadScene, sceneBytes } from '@/sim/assets'
import type { MicroMeta } from '@/sim/meta'
import { MicroduckSim, sceneOf } from '@/sim/microduckSim'
import { loadModel, type Mujoco } from '@/sim/mujoco'
import { OpenDuckSim } from '@/sim/openDuckSim'
import { metaForModel } from '@/sim/remap'
import { LiveView } from '@/view/liveView'
import { Stage } from '@/view/stage'

import { Attribution } from './Attribution'
import { type Cell, type CompareRow, type DuckRun, staticRows } from './compareRows'
import { IconButton, Seg, Transport } from './controls'
import { num } from './format'
import './labHook'
import { OPEN_PROTOCOL } from './labUtil'
import { Loading } from './Loading'
import { MobileTabs } from './mobile'
import { LAND_ROW, LAND_VIEW, useNarrow } from './mobileUtil'
import { DOWN_TILT, optionsFor, presetSchedule, UP_TILT, UP_Z } from './microUtil'
import { Runner, yawOf } from './runner'
import { Caps } from './ui'
import { useDuck } from './useDuck'
import { loadMlp, usePolicy } from './usePolicy'

const MAX_SIM_PER_FRAME = 0.12 // s of sim per frame at most, for both: behind real time, both drop it
const PUBLISH_MS = 100

type Key = 'open' | 'micro'

/** Falls, by the Microduck lab's tags (microUtil: past DOWN_TILT down; under UP_TILT and above UP_Z up). */
interface Falls {
  down: boolean
  downAt: number | null
  upAt: number | null
  falls: number
  maxTilt: number
}
const freshFalls = (): Falls => ({ down: false, downAt: null, upAt: null, falls: 0, maxTilt: 0 })

interface Side {
  t: number
  fwd: number | null
  heading: number | null
  vx: number // the command now
  stopped: boolean // Open Duck's sim stops at up-vector z < 0
  falls: Falls
}

export function Compare() {
  const open = useDuck('open')
  const micro = useDuck('micro')
  if (open.status !== 'ready') return <Loading label="Open Duck Mini v2" state={open} />
  if (micro.status !== 'ready') return <Loading label="Pollen Microduck" state={micro} />
  return <ComparePolicies mj={open.mj} open={open.duck} micro={micro.duck} />
}

function ComparePolicies({ mj, open, micro }: { mj: Mujoco; open: LoadedDuck; micro: LoadedDuck }) {
  const mmeta = micro.meta as unknown as MicroMeta
  const preset = mmeta.skills.presets[0] // the walk-and-stand skill: velstand, as Walk starts it
  const openPolicy = usePolicy('open', open.meta)
  const [microMlp, setMicroMlp] = useState<{ mlp: Mlp } | { error: string } | null>(null)
  useEffect(() => {
    let live = true
    const c = mmeta.control
    const path = c.scenes[sceneOf(optionsFor(c, preset, mmeta.experiments[0]), c, 'default')]
    void (async () => {
      try {
        if (sceneBytes('micro', path) > 0) await loadScene(mj, 'micro', path)
        const mlp = await loadMlp('micro', preset.walking)
        if (live) setMicroMlp({ mlp })
      } catch (e) {
        if (live) setMicroMlp({ error: e instanceof Error ? e.message : String(e) })
      }
    })()
    return () => {
      live = false
    }
  }, [mj, mmeta, preset])
  const err = openPolicy.status === 'error' ? openPolicy.error : microMlp && 'error' in microMlp ? microMlp.error : null
  if (err) return <p className="p-4 font-mono text-xs text-destructive">{err}</p>
  if (openPolicy.status !== 'ready' || !microMlp || !('mlp' in microMlp)) return <p className="p-4 font-mono text-xs text-muted-foreground">loading the two policies…</p>
  return <CompareLab mj={mj} open={open} micro={micro} openMlp={openPolicy.mlp} microMlp={microMlp.mlp} />
}

interface Built {
  runners: { open: Runner<OpenDuckSim>; micro: Runner<MicroduckSim> }
  views: { open: LiveView; micro: LiveView }
  falls: Record<Key, Falls>
  clock: { t: number; t0: Record<Key, number> }
}

function CompareLab({ mj, open, micro, openMlp, microMlp }: { mj: Mujoco; open: LoadedDuck; micro: LoadedDuck; openMlp: Mlp; microMlp: Mlp }) {
  const mmeta = micro.meta as unknown as MicroMeta
  const proto = mmeta.protocol
  // the protocol, fixed for the page: Open Duck's from experiments.py, the Microduck's from
  // meta.protocol (its working command is the last of its speeds); velstand in the lab's
  // reference physics (infer_policy.py), as Walk starts it
  const cfg = useMemo(
    () => ({
      preset: mmeta.skills.presets[0],
      exp: mmeta.experiments[0],
      vx: { open: OPEN_PROTOCOL.vx, micro: mmeta.protocol.speeds[mmeta.protocol.speeds.length - 1] } as Record<Key, number>,
      stand: { open: OPEN_PROTOCOL.stand_s, micro: mmeta.protocol.stand_s } as Record<Key, number>,
    }),
    [mmeta],
  )
  const { preset, exp, vx, stand } = cfg
  const shoves = proto.shove_magnitudes
  const hostOpen = useRef<HTMLDivElement>(null)
  const hostMicro = useRef<HTMLDivElement>(null)
  const builtRef = useRef<Built | null>(null)
  const [paused, setPausedState] = useState(true)
  const [speed, setSpeed] = useState(1)
  const [shove, setShove] = useState(shoves[Math.min(4, shoves.length - 1)])
  const [sides, setSides] = useState<Record<Key, Side> | null>(null)
  const narrow = useNarrow()
  const [tab, setTab] = useState('run') // phone: the section below the two views
  const live = useRef({ paused, speed })
  useEffect(() => {
    live.current = { paused, speed }
  })

  const sideOf = useCallback((b: Built, k: Key): Side => {
    const r = b.runners[k]
    return {
      t: r.sim.time - b.clock.t0[k],
      fwd: r.meanForward(2),
      heading: r.headingChange(),
      vx: r.sim.last?.command[0] ?? 0,
      stopped: r.fell,
      falls: { ...b.falls[k] },
    }
  }, [])
  const publish = useCallback(() => {
    const b = builtRef.current
    if (b) setSides({ open: sideOf(b, 'open'), micro: sideOf(b, 'micro') })
  }, [sideOf])

  useEffect(() => {
    const eo = hostOpen.current
    const em = hostMicro.current
    if (!eo || !em) return
    // Open Duck: DuckSim, its published walk policy, stops at a fall (only the soles collide)
    const mo = loadModel(mj, open.root, open.entry)
    const so = new OpenDuckSim(mj, mo, open.meta, openMlp, {})
    so.setCommand(presetSchedule(cfg.stand.open, cfg.vx.open))
    const ro = new Runner(so)
    // Microduck: velstand in the lab's reference physics; it gets back up, so no stop on a fall
    const c = mmeta.control
    const opts = optionsFor(c, cfg.preset, cfg.exp)
    const scene = sceneOf(opts, c, 'default')
    const mm = loadModel(mj, micro.root, c.scenes[scene])
    const sm = new MicroduckSim(mj, mm, mmeta, scene, { walking: (obs) => microMlp.forward(obs) }, opts)
    sm.schedule = presetSchedule(cfg.stand.micro, cfg.vx.micro)
    sm.reset(opts) // the schedule's t = 0 command, as Walk's restart does
    const rm = new Runner<MicroduckSim>(sm)
    rm.stopOnFall = false
    const fj = mj.mj_name2id(mm, mj.mjtObj.mjOBJ_JOINT.value, 'trunk_base_freejoint')
    rm.baseAt = (mm.jnt_qposadr as Int32Array)[fj]
    rm.baseVelAt = (mm.jnt_dofadr as Int32Array)[fj]

    const falls: Record<Key, Falls> = { open: freshFalls(), micro: freshFalls() }
    const track = (k: Key, baseAt: number) => (s: { t: number; upZ: number; qpos: Float64Array }) => {
      const f = falls[k]
      const tilt = (Math.acos(Math.min(1, Math.max(-1, s.upZ))) * 180) / Math.PI
      f.maxTilt = Math.max(f.maxTilt, tilt)
      if (!f.down && tilt > DOWN_TILT) {
        f.down = true
        f.downAt = s.t - b.clock.t0[k]
        f.upAt = null
        f.falls += 1
      } else if (f.down && tilt < UP_TILT && s.qpos[baseAt + 2] > UP_Z) {
        f.down = false
        f.upAt = s.t - b.clock.t0[k]
      }
    }
    ro.onSnapshot = track('open', ro.baseAt)
    rm.onSnapshot = track('micro', rm.baseAt)

    const so3 = new Stage(eo)
    const sm3 = new Stage(em)
    const vo = new LiveView(so3, mj, mo, open.meta, {
      onPerturb: (p) => {
        so.perturb = p
      },
    })
    const vm = new LiveView(sm3, mj, mm, metaForModel(mj, mm, micro.meta), {
      onPerturb: (p) => {
        sm.perturb = p
      },
    })
    const b: Built = { runners: { open: ro, micro: rm }, views: { open: vo, micro: vm }, falls, clock: { t: 0, t0: { open: so.time, micro: sm.time } } }
    builtRef.current = b

    // one clock: each frame adds wall time x speed to a shared sim-time target and steps both
    // sims up to it, so a shove lands on both at the same sim time (within one physics step)
    const stepTo = (r: Runner<OpenDuckSim> | Runner<MicroduckSim>, k: Key) => {
      const target = b.clock.t0[k] + b.clock.t
      while (!r.fell && r.sim.time < target - 1e-9) r.step()
    }
    let lastPub = 0
    so3.start((dt) => {
      if (!document.hidden && !live.current.paused) {
        b.clock.t += Math.min(dt * live.current.speed, MAX_SIM_PER_FRAME)
        stepTo(ro, 'open')
        stepTo(rm, 'micro')
      }
      vo.sync(so.data, dt, so.perturbState)
      const now = performance.now()
      if (now - lastPub > PUBLISH_MS) {
        lastPub = now
        publish()
      }
    })
    sm3.start((dt) => vm.sync(sm.data, dt, sm.perturbState))
    publish()
    return () => {
      builtRef.current = null
      vo.dispose()
      vm.dispose()
      so3.dispose()
      sm3.dispose()
      so.dispose()
      sm.dispose()
      mo.delete()
      mm.delete()
    }
  }, [mj, open, micro, mmeta, openMlp, microMlp, cfg, publish])

  const reset = useCallback(() => {
    const b = builtRef.current
    if (!b) return
    b.runners.open.reset()
    b.runners.micro.reset()
    b.clock.t = 0
    b.clock.t0 = { open: b.runners.open.sim.time, micro: b.runners.micro.sim.time }
    b.falls.open = freshFalls()
    b.falls.micro = freshFalls()
    b.views.open.resetCamera()
    b.views.micro.resetCamera()
    publish()
  }, [publish])

  const setPaused = (p: boolean) => {
    live.current.paused = p
    setPausedState(p)
  }
  const start = () => {
    reset()
    setPaused(false)
  }

  /** The same shove for both, relative to each duck's heading. */
  const doShove = (angle: number) => {
    const b = builtRef.current
    if (!b) return
    for (const k of ['open', 'micro'] as const) {
      const r = b.runners[k]
      if (r.fell) continue
      const yaw = yawOf(r.sim.data.qpos as Float64Array, r.baseAt + 3)
      r.sim.kick(shove * Math.cos(yaw + angle), shove * Math.sin(yaw + angle))
    }
  }

  // the headless checks read both sims from here
  useEffect(() => {
    window.__lab = {
      status: 'ready',
      mode: 'compare',
      sides: () => {
        const b = builtRef.current
        return b ? { open: sideOf(b, 'open'), micro: sideOf(b, 'micro'), clock: b.clock.t } : null
      },
      track: (k: Key) => builtRef.current?.runners[k].track.map((p) => [p.t, p.x, p.y, p.yaw, p.fwd]) ?? [],
    }
  })

  const rows = useMemo(
    () =>
      staticRows(
        { meta: open.meta, policy: open.meta.policies.find((p) => p.walk)?.name ?? '—', mlp: openMlp },
        { meta: micro.meta, policy: preset.walking, mlp: microMlp, physics: exp.name } satisfies DuckRun,
      ),
    [open.meta, micro.meta, openMlp, microMlp, preset.walking, exp.name],
  )
  const liveRows = liveRowsOf(sides, vx, stand, DOWN_TILT)
  const labels: Record<Key, string> = { open: open.meta.label, micro: micro.meta.label }
  const subtitles: Record<Key, string> = {
    open: `${open.meta.policies.find((p) => p.walk)?.name ?? ''} · stops at a fall`,
    micro: `${preset.walking} · ${exp.name} physics`,
  }

  const controls = (
    <>
      <IconButton label="Start the protocol for both" onClick={start} testId="compare-start" className="border-primary text-primary">
        <Play />
        <span>
          stand {stand.micro} s → walk {vx.open} / {vx.micro} m/s
        </span>
      </IconButton>
      <Transport paused={paused} onPause={setPaused} speed={speed} onSpeed={setSpeed} onReset={reset} />
      <div className="flex flex-wrap items-center gap-2">
        <Caps>shove both · m/s</Caps>
        <Seg label="Shove size" value={shove} onChange={setShove} options={shoves.map((m) => ({ id: m, label: `${m}` }))} />
        <div className="flex gap-1">
          <IconButton label="Shove both forward" onClick={() => doShove(0)} testId="shove-forward">
            <ArrowUp />
          </IconButton>
          <IconButton label="Shove both to their left" onClick={() => doShove(Math.PI / 2)} testId="shove-left">
            <ArrowLeft />
          </IconButton>
          <IconButton label="Shove both backward" onClick={() => doShove(Math.PI)} testId="shove-back">
            <ArrowDown />
          </IconButton>
          <IconButton label="Shove both to their right" onClick={() => doShove(-Math.PI / 2)} testId="shove-right">
            <ArrowRight />
          </IconButton>
        </div>
      </div>
    </>
  )
  const footnote = (
    <p className="px-4 py-3 text-[12px] leading-relaxed text-muted-foreground">
      Live rows are one run in this browser: forward speed is the base velocity along its heading, averaged over the last 2 s of sim time. The README's walk test averages net forward
      distance over 12 s and 5 starts, so the two are not the same number. Each duck walks at its own working command: from a standstill the shipped Microduck policy doesn't step at{' '}
      {proto.speeds[0]} m/s.
    </p>
  )
  const phoneTabs = [
    { id: 'run', label: 'Run', content: <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5 px-3 py-3">{controls}</div> },
    {
      id: 'live',
      label: 'Live',
      content: (
        <>
          <RowGroup title="Live · this run" rows={liveRows} mono />
          {footnote}
        </>
      ),
    },
    { id: 'specs', label: 'Specs', content: <RowGroup title="From each duck's meta.json" rows={rows} /> },
  ]

  return (
    <div className={cn('min-h-0 flex-1', narrow ? cn('flex flex-col', LAND_ROW) : 'min-[900px]:overflow-y-auto')} data-testid="compare">
      {!narrow && <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-border px-4 py-2">{controls}</div>}

      {/* phone: the two ducks side by side, pinned above the sections */}
      <div className={cn('grid shrink-0 grid-cols-2 divide-x divide-border', narrow && LAND_VIEW)}>
        {(['open', 'micro'] as const).map((k) => {
          const s = sides?.[k]
          return (
            <div key={k} className="relative h-[40svh] min-h-[200px] overflow-hidden min-[900px]:h-[44svh] min-[900px]:min-h-[300px] [@media(max-height:500px)_and_(orientation:landscape)]:!h-auto [@media(max-height:500px)_and_(orientation:landscape)]:!min-h-0">
              <div ref={k === 'open' ? hostOpen : hostMicro} className="absolute inset-0" data-testid={`view-${k}`} />
              <div className="pointer-events-none absolute top-2.5 left-4 space-y-1 max-[899px]:left-2.5">
                <div className="text-[13px] font-semibold text-foreground">{narrow ? SHORT[k] : labels[k]}</div>
                {!narrow && <Caps>{subtitles[k]}</Caps>}
                <div className="font-mono text-[11px] text-muted-foreground tabular-nums">
                  t {(s?.t ?? 0).toFixed(2)} s · vx <span className="text-foreground">{num(s?.vx ?? 0, 3)}</span> m/s
                </div>
                {s?.stopped && <Caps className="text-destructive">fell · sim stopped</Caps>}
              </div>
              {k === 'micro' && <Attribution meta={mmeta} className="max-[899px]:max-w-[calc(100%-1rem)]" />}
            </div>
          )
        })}
      </div>

      {narrow ? (
        <MobileTabs tab={tab} onTab={setTab} tabs={phoneTabs} />
      ) : (
      <section className="border-t border-border" aria-label="Comparison" data-testid="compare-table">
        <div className="hidden border-b border-border px-4 py-2 min-[900px]:grid min-[900px]:grid-cols-[13rem_1fr_1fr] min-[900px]:gap-x-6">
          <span />
          <Caps>{labels.open}</Caps>
          <Caps>{labels.micro}</Caps>
        </div>
        <RowGroup title="Live · this run" rows={liveRows} mono />
        <RowGroup title="From each duck's meta.json" rows={rows} />
        {footnote}
      </section>
      )}
    </div>
  )
}

function liveRowsOf(sides: Record<Key, Side> | null, vx: Record<Key, number>, stand: Record<Key, number>, downTilt: number): CompareRow[] {
  const cell = (k: Key, f: (s: Side) => Cell): Cell => (sides ? f(sides[k]) : { main: '—' })
  const row = (key: string, label: string, f: (s: Side, k: Key) => Cell): CompareRow => ({ key, label, open: cell('open', (s) => f(s, 'open')), micro: cell('micro', (s) => f(s, 'micro')) })
  const deg = (d: number | null) => (d === null ? '—' : `${d.toFixed(1).replace('-', '−')}°`)
  return [
    row('cmd', 'Command', (s, k) => ({ main: `vx ${num(s.vx, 3)} m/s`, sub: `0 for ${stand[k]} s, then ${vx[k]} m/s · t ${s.t.toFixed(2)} s` })),
    row('fwd', 'Forward speed, 2 s mean', (s, k) => ({
      main: s.fwd === null ? '—' : `${num(s.fwd, 3)} m/s`,
      sub: s.fwd === null ? undefined : `${Math.round((s.fwd / vx[k]) * 100)} % of ${vx[k]} m/s`,
    })),
    row('heading', 'Heading change', (s) => ({ main: deg(s.heading), sub: 'since the start' })),
    row('fell', 'Fell / got up', (s, k) => {
      const f = s.falls
      if (k === 'open' && s.stopped) return { main: `fell at ${(f.downAt ?? s.t).toFixed(2)} s`, sub: 'up-vector z < 0 stops the sim: only the soles collide, so it cannot get up' }
      if (!f.falls) return { main: 'no', sub: `max tilt ${f.maxTilt.toFixed(1)}° (down: past ${downTilt}°)` }
      const up = f.down ? 'still down' : `up at ${f.upAt?.toFixed(2)} s`
      const sub =
        k === 'open'
          ? `down: tilt past ${downTilt}°; only the soles collide, so it can't get up in this sim`
          : `down: tilt past ${downTilt}°; up: under ${UP_TILT}° with the trunk above ${UP_Z} m (velstand's own test)`
      return { main: `${f.falls === 1 ? 'fell' : `fell ${f.falls}×`}, last at ${f.downAt?.toFixed(2)} s · ${up}`, sub }
    }),
  ]
}

const SHORT: Record<Key, string> = { open: 'Open Duck', micro: 'Microduck' } // the stacked cells' tags

function RowGroup({ title, rows, mono }: { title: string; rows: CompareRow[]; mono?: boolean }) {
  return (
    <div>
      <div className="border-b border-border bg-card px-4 py-1.5">
        <Caps>{title}</Caps>
      </div>
      {rows.map((r) => (
        <div key={r.key} className="grid gap-x-6 gap-y-1.5 border-b border-border px-4 py-2.5 min-[900px]:grid-cols-[13rem_1fr_1fr]" data-row={r.key}>
          <span className="text-[13px] text-foreground">{r.label}</span>
          <CellView duck={SHORT.open} cell={r.open} mono={mono} testId={`${r.key}-open`} />
          <CellView duck={SHORT.micro} cell={r.micro} mono={mono} testId={`${r.key}-micro`} />
        </div>
      ))}
    </div>
  )
}

function CellView({ duck, cell, mono, testId }: { duck: string; cell: Cell; mono?: boolean; testId: string }) {
  return (
    <div className="min-w-0 max-[899px]:grid max-[899px]:grid-cols-[6.5rem_1fr] max-[899px]:gap-x-3" data-testid={testId}>
      <Caps className="pt-0.5 text-[10px] min-[900px]:hidden">{duck}</Caps>
      <div className="min-w-0">
        <div className={cn('text-[13px] text-foreground', mono && 'font-mono tabular-nums')}>{cell.main}</div>
        {cell.sub && <div className="mt-0.5 font-mono text-[11px] leading-snug text-muted-foreground">{cell.sub}</div>}
      </div>
    </div>
  )
}
