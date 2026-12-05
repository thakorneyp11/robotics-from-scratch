// Puppet mode: no policy. Each slider is one servo's target; MuJoCo's position actuators chase it
// (kp 13.37 N·m/rad, torque-limited), so the scope shows how far and how late the joint follows.
// "On a stand" pins the base in the air so the legs swing free: a UI aid, not robot physics.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Slider } from '@/components/ui/slider'
import { cn } from '@/lib/utils'
import type { LoadedDuck } from '@/sim/assets'
import type { DuckMeta } from '@/sim/meta'
import { loadModel, type Mujoco } from '@/sim/mujoco'
import { OpenDuckSim, SIM_DT } from '@/sim/openDuckSim'
import { LiveView } from '@/view/liveView'
import { Stage } from '@/view/stage'

import { IconButton, Seg, SignedBar, Transport } from './controls'
import { deg } from './format'
import './labHook'
import { human, TOUCH } from './labUtil'
import { Runner } from './runner'
import { Scope } from './Scope'
import { Caps, Section } from './ui'

const ORDER = ['Head & neck', 'Left leg', 'Right leg']
const SCOPE_S = 4 // seconds of history in the scope
const RING = Math.round(SCOPE_S / SIM_DT) // samples per joint, one per physics step
const STAND_LIFT = 0.07 // m above the home base height: the feet hang clear of the floor
const STEP_DEG = 10 // the step test's size
const STEP_RAD = (STEP_DEG * Math.PI) / 180
const STEP_TIMEOUT_S = 1.0
const GHOST_MIN = (1 * Math.PI) / 180 // rad

interface StepTest {
  joint: number
  t0: number
  q0: number
  target: number
  result: number | null // seconds to 90 %, or null while running
  failed: boolean
  stand: boolean
}

/** One ring buffer per joint: sim time, angle and target at every physics step. */
class History {
  readonly t = new Float64Array(RING)
  readonly q: Float64Array[]
  readonly u: Float64Array[]
  n = 0 // samples written in total
  constructor(joints: number) {
    this.q = Array.from({ length: joints }, () => new Float64Array(RING))
    this.u = Array.from({ length: joints }, () => new Float64Array(RING))
  }
  clear(): void {
    this.n = 0
  }
  /** The last SCOPE_S seconds of joint j, oldest first. */
  series(j: number): { t: Float64Array; q: Float64Array; u: Float64Array } {
    const len = Math.min(this.n, RING)
    const t = new Float64Array(len)
    const q = new Float64Array(len)
    const u = new Float64Array(len)
    for (let i = 0; i < len; i++) {
      const k = (this.n - len + i) % RING
      t[i] = this.t[k]
      q[i] = this.q[j][k]
      u[i] = this.u[j][k]
    }
    return { t, q, u }
  }
}

function groupOf(meta: DuckMeta, bodyId: number): string {
  return meta.bodies.find((b) => b.id === bodyId)?.group ?? ''
}

/** What the panel draws: published from the frame loop (at most every 50 ms) and on actions. */
interface Frame {
  time: number
  fell: boolean
  q: Float64Array // the 14 joint angles
  tau: Float64Array // the 14 actuator forces
  series: { t: Float64Array; q: Float64Array; u: Float64Array } | null
  test: StepTest | null
}

export function Puppet({ mj, duck }: { mj: Mujoco; duck: LoadedDuck }) {
  const meta = duck.meta
  const host = useRef<HTMLDivElement>(null)
  const runnerRef = useRef<Runner | null>(null)
  const viewRef = useRef<LiveView | null>(null)
  const histRef = useRef<History | null>(null)
  const testRef = useRef<StepTest | null>(null)
  const [frame, setFrame] = useState<Frame | null>(null)
  const [targets, setTargets] = useState<number[]>(() => meta.joints.map((j) => j.home))
  const [selected, setSelected] = useState<number | null>(null)
  const [stand, setStand] = useState(true)
  const [ghost, setGhost] = useState(true)
  const [paused, setPausedState] = useState(false)
  const [speed, setSpeedState] = useState(1)
  const live = useRef({ ghost, selected })
  useEffect(() => {
    live.current = { ghost, selected }
  })
  const qposadr = useMemo(() => meta.joints.map((j) => j.qposadr), [meta])

  /** Pin the base in the air above where it is now, upright (On a stand). */
  const lift = useCallback(
    (sim: OpenDuckSim) => {
      const q = sim.data.qpos as Float64Array
      sim.heldBase.set([q[0], q[1], meta.home_qpos[2] + STAND_LIFT, 1, 0, 0, 0])
    },
    [meta],
  )

  const frameOf = useCallback(
    (r: Runner): Frame => {
      const q = r.sim.data.qpos as Float64Array
      const sel = live.current.selected
      const h = histRef.current
      return {
        time: r.sim.time,
        fell: r.fell,
        q: Float64Array.from(qposadr, (a) => q[a]),
        tau: Float64Array.from(r.sim.data.actuator_force as Float64Array),
        series: sel !== null && h ? h.series(sel) : null,
        test: testRef.current ? { ...testRef.current } : null,
      }
    },
    [qposadr],
  )

  const publish = useCallback(() => {
    const r = runnerRef.current
    if (r) setFrame(frameOf(r))
  }, [frameOf])

  useEffect(() => {
    const el = host.current
    if (!el) return
    const model = loadModel(mj, duck.root, duck.entry)
    const sim = new OpenDuckSim(mj, model, meta, null, { policy: false, baseHold: true })
    lift(sim)
    const runner = new Runner(sim)
    const hist = new History(meta.joints.length)
    sim.onPhysics = () => {
      const q = sim.data.qpos as Float64Array
      const ctrl = sim.data.ctrl as Float64Array
      const k = hist.n % RING
      hist.t[k] = sim.time
      for (let j = 0; j < qposadr.length; j++) {
        hist.q[j][k] = q[qposadr[j]]
        hist.u[j][k] = ctrl[j]
      }
      hist.n++
      const test = testRef.current
      if (test && test.result === null && !test.failed) {
        if (Math.abs(ctrl[test.joint] - test.target) > 1e-12) test.failed = true // the target moved: not a step
        else {
          const frac = (q[qposadr[test.joint]] - test.q0) / (test.target - test.q0)
          if (frac >= 0.9) test.result = sim.time - test.t0
          else if (sim.time - test.t0 > STEP_TIMEOUT_S) test.failed = true
        }
      }
    }
    const st = new Stage(el)
    const view = new LiveView(st, mj, model, meta, {
      margin: 1.15,
      onPick: (body) => {
        const j = body === null ? -1 : meta.joints.findIndex((x) => x.body_id === body)
        setSelected(j >= 0 ? j : null)
      },
    })
    runnerRef.current = runner
    viewRef.current = view
    histRef.current = hist
    let lastPub = 0
    st.start((dt) => {
      if (!document.hidden) runner.advance(dt)
      view.sync(sim.data, dt, null)
      // the ghost only where it says something: targets and angles more than GHOST_MIN apart
      const q = sim.data.qpos as Float64Array
      let apart = 0
      for (let j = 0; j < qposadr.length; j++) apart = Math.max(apart, Math.abs(sim.userTargets[j] - q[qposadr[j]]))
      view.setGhost(live.current.ghost && apart > GHOST_MIN, sim.data, qposadr, sim.userTargets)
      const now = performance.now()
      if (now - lastPub > 50) {
        lastPub = now
        setFrame(frameOf(runner))
      }
    })
    return () => {
      runnerRef.current = null
      viewRef.current = null
      histRef.current = null
      view.dispose()
      st.dispose()
      sim.dispose()
      model.delete()
    }
  }, [mj, duck, meta, qposadr, lift, frameOf])

  const ready = frame !== null
  useEffect(() => {
    viewRef.current?.setSelected(selected === null ? null : meta.joints[selected].body_id)
  }, [selected, meta, ready])

  const setPaused = (p: boolean) => {
    setPausedState(p)
    const r = runnerRef.current
    if (r) r.paused = p
  }
  const setSpeed = (v: number) => {
    setSpeedState(v)
    const r = runnerRef.current
    if (r) r.speed = v
  }

  const setTarget = (j: number, v: number) => {
    runnerRef.current?.sim.setUserTarget(j, v) // reaches the servo at the next physics step, not the next control step
    setTargets((t) => t.map((x, i) => (i === j ? v : x)))
  }

  const reset = (opts: { stand?: boolean; home?: boolean } = {}) => {
    const r = runnerRef.current
    if (!r) return
    const keep = opts.home ? meta.joints.map((j) => j.home) : targets
    r.reset({ baseHold: opts.stand ?? stand })
    lift(r.sim)
    r.sim.userTargets.set(keep)
    r.sim.applyUserTargets()
    histRef.current?.clear()
    testRef.current = null
    if (opts.home) setTargets(keep)
    viewRef.current?.resetCamera()
    publish()
  }

  const changeStand = (on: boolean) => {
    setStand(on)
    reset({ stand: on })
  }

  const stepTest = () => {
    const s = runnerRef.current?.sim
    if (selected === null || !s) return
    const j = selected
    const [lo, hi] = meta.joints[j].range
    const cur = targets[j]
    const target = cur + STEP_RAD <= hi ? cur + STEP_RAD : Math.max(lo, cur - STEP_RAD)
    setTarget(j, target)
    const q = s.data.qpos as Float64Array
    testRef.current = { joint: j, t0: s.time, q0: q[qposadr[j]], target, result: null, failed: false, stand }
    if (paused) setPaused(false)
  }

  useEffect(() => {
    window.__lab = {
      status: 'ready',
      mode: 'puppet',
      selected: selected === null ? null : meta.joints[selected].name,
      time: () => runnerRef.current?.sim.time ?? 0,
      fell: () => runnerRef.current?.fell ?? false,
      stepTest: () => testRef.current,
    }
  })

  const fell = frame?.fell ?? false
  const sel = selected === null ? null : meta.joints[selected]
  const series = sel ? (frame?.series ?? null) : null
  const tau = sel && frame ? frame.tau[selected!] : 0
  const lim = sel ? sel.sim_actuator.forcerange[1] : 1
  const test = frame?.test ?? null
  const groups = ORDER.map((g) => ({ g, joints: meta.joints.map((j, i) => ({ j, i })).filter(({ j }) => groupOf(meta, j.body_id) === g) }))

  return (
    <div className="flex min-h-0 flex-1 flex-col min-[900px]:flex-row">
      <div className="relative h-[48svh] shrink-0 overflow-hidden min-[900px]:h-auto min-[900px]:flex-[60]">
        <div ref={host} className="absolute inset-0" />
        <div className="pointer-events-none absolute top-2.5 left-4 max-w-[calc(100%-13rem)] space-y-1">
          <Caps>{stand ? 'on a stand · base pinned in the air (UI aid, not robot physics)' : 'on the floor · free base'}</Caps>
          <div className="font-mono text-[11px] text-muted-foreground">
            policy off · t {(frame?.time ?? 0).toFixed(2)} s · click a part to pick its joint
          </div>
        </div>
        <div className="absolute top-1.5 right-2 flex items-center gap-3">
          <button type="button" aria-pressed={ghost} onClick={() => setGhost(!ghost)} className={cn('font-mono text-[11px] uppercase tracking-[var(--rfs-tracking)]', ghost ? 'text-primary' : 'text-muted-foreground hover:text-foreground', TOUCH)}>
            ghost {ghost ? 'on' : 'off'}
          </button>
          <button type="button" className={cn('font-mono text-[11px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)} onClick={() => viewRef.current?.resetCamera()}>
            Reset view
          </button>
        </div>
        {fell && (
          <div className="absolute inset-x-0 top-1/3 flex justify-center" data-testid="fell">
            <div className="flex items-center gap-4 border-l-2 border-l-destructive bg-background px-4 py-2">
              <div>
                <Caps className="text-destructive">fell</Caps>
                <div className="font-mono text-[12px] text-muted-foreground">IMU up-vector z &lt; 0 · only the soles collide, so it stops here</div>
              </div>
              <IconButton label="Reset, targets back to home" onClick={() => reset({ home: true })} testId="fell-reset">
                reset to home
              </IconButton>
            </div>
          </div>
        )}
        {ghost && (
          <p className="pointer-events-none absolute bottom-2 left-4 font-mono text-[11px] text-muted-foreground">
            <span className="text-primary">ghost</span> = the duck at its targets (forward kinematics), shown while they differ by over {Math.round((GHOST_MIN * 180) / Math.PI)}°
          </p>
        )}
      </div>

      <aside className="min-h-0 border-t border-border min-[900px]:flex-[40] min-[900px]:overflow-y-auto min-[900px]:border-t-0 min-[900px]:border-l">
        <Section title={sel ? `Scope · ${human(sel.name)}` : 'Scope'} aside={sel && <span className="font-mono text-[11px] text-muted-foreground">last {SCOPE_S} s · 2 ms samples</span>}>
          {sel && series ? (
            <div data-testid="scope">
              <Scope t={series.t} actual={series.q} target={series.u} window={SCOPE_S} />
              <div className="mt-2 grid grid-cols-[4.5rem_1fr_8.5rem] items-center gap-x-2">
                <Caps>torque</Caps>
                <SignedBar v={tau} scale={lim} tone={Math.abs(tau) >= 0.999 * lim ? 'bad' : 'auto'} />
                <span className="text-right font-mono text-[11px] text-foreground tabular-nums">
                  {tau.toFixed(2).replace('-', '−')} <span className="text-muted-foreground">/ ±{lim} N·m</span>
                </span>
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
                <IconButton label={`Step the target by ${STEP_DEG}° and time the response`} onClick={stepTest} testId="step-test">
                  step test {STEP_DEG}°
                </IconButton>
                <span className="font-mono text-[11px] text-muted-foreground" data-testid="lag">
                  {test && test.joint === selected
                    ? test.result !== null
                      ? <>90 % of the step in <span className="text-foreground">{Math.round(test.result * 1000)} ms</span> ({test.stand ? 'on a stand' : 'on the floor'}, measured)</>
                      : test.failed
                        ? 'no reading: the target moved, or it took over 1 s'
                        : 'measuring…'
                    : `time to 90 % of a ${STEP_DEG}° target step`}
                </span>
              </div>
            </div>
          ) : (
            <p className="text-[13px] text-muted-foreground">Pick a joint (move its slider or click the part) to see its target and angle over time.</p>
          )}
        </Section>

        <Section title="Run">
          <Transport paused={paused} onPause={setPaused} speed={speed} onSpeed={setSpeed} onStep={() => runnerRef.current?.stepControl()} onReset={() => reset()} />
          <div className="mt-2.5 flex flex-wrap items-center gap-2">
            <Seg
              label="Base"
              value={stand ? 'stand' : 'floor'}
              onChange={(v) => changeStand(v === 'stand')}
              options={[
                { id: 'stand', label: 'on a stand' },
                { id: 'floor', label: 'on the floor' },
              ]}
              className="w-56"
            />
            <IconButton label="All targets back to home" onClick={() => reset({ home: true })} testId="home">
              home
            </IconButton>
          </div>
        </Section>

        <Section title="Servo targets" aside={<span className="font-mono text-[11px] text-muted-foreground">target · angle</span>}>
          <div className="space-y-3">
            {groups.map(({ g, joints }) => (
              <div key={g}>
                <div className="mb-1 text-xs text-muted-foreground">{g}</div>
                {joints.map(({ j, i }) => {
                  const on = i === selected
                  const q = frame ? frame.q[i] : j.home
                  return (
                    <div key={j.name} className={cn('grid grid-cols-[6.4rem_1fr_3.4rem_3.4rem] items-center gap-x-2 border-l-2 py-[3px] pl-2 max-[899px]:py-2.5', on ? 'border-l-primary bg-card' : 'border-l-transparent')}>
                      <button type="button" onClick={() => setSelected(i)} className="truncate text-left text-[12.5px] text-foreground">
                        {human(j.name)}
                      </button>
                      <Slider
                        value={[targets[i]]}
                        min={j.range[0]}
                        max={j.range[1]}
                        step={(j.range[1] - j.range[0]) / 200}
                        onValueChange={(v) => setTarget(i, v[0])}
                        onFocus={() => setSelected(i)}
                        onPointerDown={() => setSelected(i)}
                        aria-label={`${human(j.name)} target`}
                        data-joint={j.name}
                      />
                      <span className="text-right font-mono text-[11px] text-foreground tabular-nums">{deg(targets[i])}</span>
                      <span className="text-right font-mono text-[11px] text-muted-foreground tabular-nums">{deg(q)}</span>
                    </div>
                  )
                })}
              </div>
            ))}
          </div>
          <p className="mt-2.5 font-mono text-[11px] text-muted-foreground">range = the joint's range in the MJCF · start = keyframe home</p>
        </Section>
        <p className="px-4 py-3 font-mono text-[10px] leading-relaxed text-muted-foreground">{meta.attribution}</p>
      </aside>
    </div>
  )
}
