// Puppet mode: no policy. Each slider is one servo's target. Open Duck: MuJoCo's position actuators
// chase it (kp 13.37 N·m/rad, torque-limited). Microduck: BAM's XL330 model does (firmware P loop ->
// PWM duty -> volts after the supply sag -> DC motor torque, friction rewritten every step), and its
// panel shows those numbers for the picked joint. The scope shows how far and how late the joint
// follows. "On a stand" pins the base in the air so the legs swing free: a UI aid, not robot physics.
// The default targets depend on the base: HOME on the stand; on the floor, the pose meta.json's
// puppet.floor_targets gives (floor_pose.py: HOME falls there with the policy off), else HOME.
import { RotateCcw } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Slider } from '@/components/ui/slider'
import { cn } from '@/lib/utils'
import type { LoadedDuck } from '@/sim/assets'
import type { DuckMeta, MicroMeta } from '@/sim/meta'
import { MicroduckSim } from '@/sim/microduckSim'
import { loadModel, type Mujoco } from '@/sim/mujoco'
import { OpenDuckSim } from '@/sim/openDuckSim'
import { LiveView } from '@/view/liveView'
import { Stage } from '@/view/stage'

import { Attribution } from './Attribution'
import { IconButton, Seg, SignedBar, Transport } from './controls'
import { deg, num } from './format'
import './labHook'
import { human, TOUCH } from './labUtil'
import { Runner } from './runner'
import { Scope } from './Scope'
import { MobileTabs, ViewTransport } from './mobile'
import { LAND_ROW, LAND_VIEW, useNarrow, VIEW_H } from './mobileUtil'
import { Caps, Row, Section } from './ui'

const ORDER = ['Head & neck', 'Left leg', 'Right leg']
const SCOPE_S = 4 // seconds of history in the scope
const STAND_LIFT = 0.07 // m above the home base height: the feet hang clear of the floor
const STEP_DEG = 10 // the step test's size
const STEP_RAD = (STEP_DEG * Math.PI) / 180
const STEP_TIMEOUT_S = 1.0
const GHOST_MIN = (1 * Math.PI) / 180 // rad

type PuppetSim = OpenDuckSim | MicroduckSim
type PuppetRunner = Runner<PuppetSim>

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
  readonly ring: number
  readonly t: Float64Array
  readonly q: Float64Array[]
  readonly u: Float64Array[]
  n = 0 // samples written in total
  constructor(joints: number, ring: number) {
    this.ring = ring
    this.t = new Float64Array(ring)
    this.q = Array.from({ length: joints }, () => new Float64Array(ring))
    this.u = Array.from({ length: joints }, () => new Float64Array(ring))
  }
  clear(): void {
    this.n = 0
  }
  /** The last SCOPE_S seconds of joint j, oldest first. */
  series(j: number): { t: Float64Array; q: Float64Array; u: Float64Array } {
    const len = Math.min(this.n, this.ring)
    const t = new Float64Array(len)
    const q = new Float64Array(len)
    const u = new Float64Array(len)
    for (let i = 0; i < len; i++) {
      const k = (this.n - len + i) % this.ring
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

/** BAM's numbers for one servo, from the latest physics step. */
interface BamJoint {
  duty: number
  vinEff: number
  volts: number
  torque: number // the DC motor's torque, before MuJoCo's ±forcerange clamp
  frictionloss: number
  damping: number
}

/** What the panel draws: published from the frame loop (at most every 50 ms) and on actions. */
interface Frame {
  time: number
  fell: boolean
  q: Float64Array // the 14 joint angles
  tau: Float64Array // the 14 actuator forces
  series: { t: Float64Array; q: Float64Array; u: Float64Array } | null
  test: StepTest | null
  bam: BamJoint | null
}

/** The firmware target of servo j: BAM's q_target (Microduck) or the position actuator's ctrl. */
function servoTarget(sim: PuppetSim, j: number): number {
  if (sim instanceof MicroduckSim && sim.bam) return sim.bam.qTarget[j]
  return (sim.data.ctrl as Float64Array)[j]
}

export function Puppet({ mj, duck }: { mj: Mujoco; duck: LoadedDuck }) {
  const meta = duck.meta
  const micro = duck.duck === 'micro'
  const mmeta = micro ? (meta as unknown as MicroMeta) : null
  const dt = mmeta ? mmeta.control.sim_dt : meta.sim_dt
  const host = useRef<HTMLDivElement>(null)
  const runnerRef = useRef<PuppetRunner | null>(null)
  const simRef = useRef<PuppetSim | null>(null)
  const viewRef = useRef<LiveView | null>(null)
  const histRef = useRef<History | null>(null)
  const testRef = useRef<StepTest | null>(null)
  const [frame, setFrame] = useState<Frame | null>(null)
  const home = useMemo(() => meta.joints.map((j) => j.home), [meta])
  const floorPose = meta.puppet?.floor_targets ?? null
  /** The targets a base starts from, and that "default targets" goes back to. */
  const defaultsFor = useCallback((onStand: boolean) => (onStand || !floorPose ? home : floorPose), [home, floorPose])
  const [targets, setTargets] = useState<number[]>(() => meta.joints.map((j) => j.home))
  const [selected, setSelected] = useState<number | null>(null)
  const [stand, setStand] = useState(true)
  const [ghost, setGhost] = useState(true)
  const [paused, setPausedState] = useState(false)
  const [speed, setSpeedState] = useState(1)
  const narrow = useNarrow()
  const [tab, setTab] = useState('joints') // phone: the section below the view
  // phone: the joint group whose sliders show. Picking a joint (on the duck or by its slider)
  // brings its group up; a group tapped after that pick wins until the next pick.
  const [jpick, setJpick] = useState<{ g: string; sel: number | null }>({ g: ORDER[0], sel: null })
  const selGroup = selected === null ? null : groupOf(meta, meta.joints[selected].body_id)
  const jgroup = jpick.sel === selected || selGroup === null || !ORDER.includes(selGroup) ? jpick.g : selGroup
  const setJgroup = (g: string) => setJpick({ g, sel: selected })
  const live = useRef({ ghost, selected })
  useEffect(() => {
    live.current = { ghost, selected }
  })
  const qposadr = useMemo(() => meta.joints.map((j) => j.qposadr), [meta])
  const homeZ = mmeta ? mmeta.control.trunk_z0 : meta.home_qpos[2]

  /** Pin the base in the air above where it is now, upright (On a stand). */
  const lift = useCallback(
    (sim: PuppetSim) => {
      const q = sim.data.qpos as Float64Array
      sim.heldBase.set([q[0], q[1], homeZ + STAND_LIFT, 1, 0, 0, 0])
    },
    [homeZ],
  )

  const frameOf = useCallback(
    (r: PuppetRunner, sim: PuppetSim): Frame => {
      const q = sim.data.qpos as Float64Array
      const sel = live.current.selected
      const h = histRef.current
      let bam: BamJoint | null = null
      if (sim instanceof MicroduckSim && sim.bam && sel !== null) {
        const t = sim.bam.tel
        bam = { duty: t.duty[sel], vinEff: t.vinEff, volts: t.volts[sel], torque: t.torque[sel], frictionloss: t.frictionloss[sel], damping: t.damping[sel] }
      }
      return {
        time: sim.time,
        fell: r.fell,
        q: Float64Array.from(qposadr, (a) => q[a]),
        tau: Float64Array.from((sim.data.actuator_force as Float64Array).subarray(0, qposadr.length)),
        series: sel !== null && h ? h.series(sel) : null,
        test: testRef.current ? { ...testRef.current } : null,
        bam,
      }
    },
    [qposadr],
  )

  const publish = useCallback(() => {
    const r = runnerRef.current
    const s = simRef.current
    if (r && s) setFrame(frameOf(r, s))
  }, [frameOf])

  useEffect(() => {
    const el = host.current
    if (!el) return
    const model = loadModel(mj, duck.root, duck.entry)
    const sim: PuppetSim = mmeta ? new MicroduckSim(mj, model, mmeta, 'default', {}, { policy: false, baseHold: true }) : new OpenDuckSim(mj, model, meta, null, { policy: false, baseHold: true })
    lift(sim)
    const runner: PuppetRunner = new Runner<PuppetSim>(sim)
    runner.stopOnFall = !micro // the Microduck's servos keep working on the floor; Open Duck's only collide at the soles
    const hist = new History(meta.joints.length, Math.round(SCOPE_S / dt))
    sim.onPhysics = () => {
      const q = sim.data.qpos as Float64Array
      const k = hist.n % hist.ring
      hist.t[k] = sim.time
      for (let j = 0; j < qposadr.length; j++) {
        hist.q[j][k] = q[qposadr[j]]
        hist.u[j][k] = servoTarget(sim, j)
      }
      hist.n++
      const test = testRef.current
      if (test && test.result === null && !test.failed) {
        if (Math.abs(servoTarget(sim, test.joint) - test.target) > 1e-12) test.failed = true // the target moved: not a step
        else {
          const frac = (q[qposadr[test.joint]] - test.q0) / (test.target - test.q0)
          if (frac >= 0.9) test.result = sim.time - test.t0
          else if (sim.time - test.t0 > STEP_TIMEOUT_S) test.failed = true
        }
      }
    }
    const st = new Stage(el)
    const view = new LiveView(st, mj, model, meta, {
      margin: micro ? 1.45 : 1.15, // the Microduck's tall head reached the top-left readout at 1.15
      onPick: (body) => {
        const j = body === null ? -1 : meta.joints.findIndex((x) => x.body_id === body)
        setSelected(j >= 0 ? j : null)
      },
    })
    runnerRef.current = runner
    simRef.current = sim
    viewRef.current = view
    histRef.current = hist
    let lastPub = 0
    st.start((dtWall) => {
      if (!document.hidden) runner.advance(dtWall)
      view.sync(sim.data, dtWall, null)
      // the ghost only where it says something: targets and angles more than GHOST_MIN apart
      const q = sim.data.qpos as Float64Array
      let apart = 0
      for (let j = 0; j < qposadr.length; j++) apart = Math.max(apart, Math.abs(sim.userTargets[j] - q[qposadr[j]]))
      view.setGhost(live.current.ghost && apart > GHOST_MIN, sim.data, qposadr, sim.userTargets)
      const now = performance.now()
      if (now - lastPub > 50) {
        lastPub = now
        setFrame(frameOf(runner, sim))
      }
    })
    return () => {
      runnerRef.current = null
      simRef.current = null
      viewRef.current = null
      histRef.current = null
      view.dispose()
      st.dispose()
      sim.dispose()
      model.delete()
    }
  }, [mj, duck, meta, mmeta, micro, dt, qposadr, lift, frameOf])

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
    simRef.current?.setUserTarget(j, v) // reaches the servo at the next physics step, not the next control step
    setTargets((t) => t.map((x, i) => (i === j ? v : x)))
  }

  /** Restart the sim (joints at HOME, as MicroduckSim / OpenDuckSim reset), with the current
   *  targets or, with `defaults`, the base's default targets. */
  const reset = (opts: { stand?: boolean; defaults?: boolean } = {}) => {
    const r = runnerRef.current
    const s = simRef.current
    if (!r || !s) return
    const onStand = opts.stand ?? stand
    const keep = opts.defaults ? defaultsFor(onStand) : targets
    r.reset({ baseHold: onStand })
    lift(s)
    s.userTargets.set(keep)
    s.applyUserTargets()
    histRef.current?.clear()
    testRef.current = null
    if (opts.defaults) setTargets([...keep])
    viewRef.current?.resetCamera()
    publish()
  }

  const changeStand = (on: boolean) => {
    // untouched targets follow the base's default; a pose the user set is kept (to see it on the floor)
    const untouched = defaultsFor(stand).every((v, i) => Math.abs(v - targets[i]) < 1e-9)
    setStand(on)
    reset({ stand: on, defaults: untouched })
  }

  /** Every servo target back to the base's default, live: the sim keeps running (not a reset). */
  const defaultTargets = () => {
    const s = simRef.current
    const d = defaultsFor(stand)
    if (s) {
      s.userTargets.set(d)
      s.applyUserTargets()
    }
    setTargets([...d])
  }

  const stepTest = () => {
    const s = simRef.current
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
      duck: duck.duck,
      selected: selected === null ? null : meta.joints[selected].name,
      time: () => simRef.current?.time ?? 0,
      fell: () => runnerRef.current?.fell ?? false,
      stepTest: () => testRef.current,
      bam: () => frame?.bam ?? null,
      stand,
      targets: () => Array.from(simRef.current?.userTargets ?? []),
      defaults: () => defaultsFor(stand),
      // the trunk's tilt from vertical (deg) and height (m): the free joint is qpos[0..6] in Puppet's scenes
      upright: () => {
        const q = simRef.current?.data.qpos as Float64Array | undefined
        if (!q) return null
        const [qx, qy] = [q[4], q[5]]
        return { tilt: (Math.acos(Math.min(1, Math.max(-1, 1 - 2 * (qx * qx + qy * qy)))) * 180) / Math.PI, z: q[2] }
      },
    }
  })

  const fell = frame?.fell ?? false
  const sel = selected === null ? null : meta.joints[selected]
  const series = sel ? (frame?.series ?? null) : null
  const tau = sel && frame ? frame.tau[selected!] : 0
  const lim = sel ? (sel.bam_actuator?.forcerange[1] ?? sel.sim_actuator.forcerange[1]) : 1
  const test = frame?.test ?? null
  const groups = ORDER.map((g) => ({ g, joints: meta.joints.map((j, i) => ({ j, i })).filter(({ j }) => groupOf(meta, j.body_id) === g) }))
  const bam = frame?.bam ?? null
  const defaults = defaultsFor(stand)
  const homeName = mmeta ? 'HOME (infer_policy.py DEFAULT_POSE)' : 'keyframe home'
  const defaultName = !stand && floorPose ? `the floor pose (${meta.puppet!.source})` : homeName

  const scopeSection = (
    <Section title={sel ? `Scope · ${human(sel.name)}` : 'Scope'} aside={sel && <span className="font-mono text-[11px] text-muted-foreground">last {SCOPE_S} s · {dt * 1000} ms samples</span>}>
      {sel && series ? (
        <div data-testid="scope">
          <Scope t={series.t} actual={series.q} target={series.u} window={SCOPE_S} />
          <div className="mt-2 grid grid-cols-[4.5rem_1fr_8.5rem] items-center gap-x-2">
            <Caps>torque</Caps>
            <SignedBar v={tau} scale={lim} tone={Math.abs(tau) >= 0.999 * lim ? 'bad' : 'auto'} />
            <span className="text-right font-mono text-[11px] text-foreground tabular-nums">
              {tau.toFixed(2).replace('-', '−')} <span className="text-muted-foreground">/ ±{num(lim, 3)} N·m</span>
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
  )

  // phone: one group's sliders at a time, each with its own reset (double-click is mouse only)
  const jointsTab = (
    <div className="px-3 py-2" data-testid="joints-tab">
      <Seg label="Joint group" value={jgroup} onChange={setJgroup} options={ORDER.map((g) => ({ id: g, label: g === 'Head & neck' ? 'Head' : g }))} className="mb-1" />
      {groups
        .find((x) => x.g === jgroup)
        ?.joints.map(({ j, i }) => {
          const on = i === selected
          const q = frame ? frame.q[i] : j.home
          return (
            <div key={j.name} className={cn('grid min-h-12 grid-cols-[6.4rem_1fr_3.6rem_2.5rem] items-center gap-x-2 border-b border-l-2 border-b-border pl-2', on ? 'border-l-primary bg-card' : 'border-l-transparent')}>
              <button type="button" onClick={() => setSelected(i)} className="truncate text-left text-[13px] text-foreground">
                {human(j.name)}
              </button>
              <Slider
                value={[targets[i]]}
                min={j.range[0]}
                max={j.range[1]}
                step={(j.range[1] - j.range[0]) / 200}
                onValueChange={(v) => setTarget(i, v[0])}
                onPointerDown={() => setSelected(i)}
                aria-label={`${human(j.name)} target`}
                data-joint={j.name}
              />
              <span className="text-right font-mono text-[12px] leading-tight text-foreground tabular-nums">
                {deg(targets[i])}
                <span className="block text-[11px] text-muted-foreground">{deg(q)}</span>
              </span>
              <IconButton label={`${human(j.name)} back to its default`} onClick={() => setTarget(i, defaults[i])} className="size-10 px-0">
                <RotateCcw />
              </IconButton>
            </div>
          )
        })}
      <div className="mt-2 flex items-center justify-between gap-2">
        <span className="font-mono text-[11px] text-muted-foreground">target · angle</span>
        <IconButton label={`Every target back to its default (${defaultName}); the sim keeps running`} onClick={defaultTargets} testId="default-targets">
          all defaults
        </IconButton>
      </div>
    </div>
  )

  const runTab = (
    <Section title="Run">
      <Seg
        label="Base"
        value={stand ? 'stand' : 'floor'}
        onChange={(v) => changeStand(v === 'stand')}
        options={[
          { id: 'stand', label: 'on a stand' },
          { id: 'floor', label: 'on the floor' },
        ]}
      />
      <p className="mt-1.5 text-[12px] leading-snug text-muted-foreground">{stand ? 'The base is pinned in the air so the legs swing free: a UI aid, not robot physics.' : 'Free base on the floor, policy off.'}</p>
      <div className="mt-3 flex items-start justify-between gap-3">
        <span className="text-[13px] text-foreground">
          Ghost
          <span className="block text-[12px] leading-snug text-muted-foreground">the duck at its targets (forward kinematics), shown while they differ by over {Math.round((GHOST_MIN * 180) / Math.PI)}°</span>
        </span>
        <IconButton label={ghost ? 'Hide the ghost' : 'Show the ghost'} onClick={() => setGhost(!ghost)} className={cn('px-3', ghost && 'border-primary text-primary')}>
          {ghost ? 'on' : 'off'}
        </IconButton>
      </div>
      <p className="mt-3 font-mono text-[11px] text-muted-foreground" data-testid="defaults-caption">
        range = the joint's range in the MJCF · default = {defaultName}
      </p>
      {!mmeta && <p className="mt-2 font-mono text-[10px] leading-relaxed text-muted-foreground">{meta.attribution}</p>}
    </Section>
  )

  const phoneTabs = [
    { id: 'joints', label: 'Joints', content: jointsTab },
    { id: 'run', label: 'Run', content: runTab },
    { id: 'scope', label: 'Scope', content: scopeSection },
    ...(mmeta ? [{ id: 'servo', label: 'Servo', content: <BamPanel meta={mmeta} joint={sel?.name ?? null} bam={bam} /> }] : []),
  ]

  const readout = (
    <>
      <Caps>{stand ? 'on a stand · base pinned in the air (UI aid, not robot physics)' : 'on the floor · free base'}</Caps>
      <div className="font-mono text-[11px] text-muted-foreground">
        policy off · t {(frame?.time ?? 0).toFixed(2)} s · click a part to pick its joint
      </div>
    </>
  )

  return (
    <div className={cn('flex min-h-0 flex-1 flex-col min-[900px]:flex-row', LAND_ROW)}>
      {/* narrow screens: the readout sits above the view, never over the duck's head */}
      {narrow ? null : (
        <div className="space-y-1 border-b border-border px-4 py-2 min-[900px]:hidden" data-testid="readout-strip">
          {readout}
        </div>
      )}
      <div className={cn('relative h-[48svh] shrink-0 overflow-hidden min-[900px]:h-auto min-[900px]:flex-[60]', VIEW_H, LAND_VIEW)}>
        <div ref={host} className="absolute inset-0" />
        <div className="pointer-events-none absolute top-2.5 left-4 hidden max-w-[calc(100%-13rem)] space-y-1 min-[900px]:block">{readout}</div>
        {narrow && (
          <div className="pointer-events-none absolute top-2 left-3 max-w-[calc(100%-8rem)] font-mono text-[11px] leading-snug text-muted-foreground" data-testid="readout">
            <Caps>{stand ? 'on a stand' : 'on the floor'}</Caps> · t {(frame?.time ?? 0).toFixed(2)} s
            {sel && (
              <div>
                <span className="text-foreground">{human(sel.name)}</span> {deg(targets[selected!])} → {deg(frame ? frame.q[selected!] : sel.home)}
              </div>
            )}
          </div>
        )}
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
              <IconButton label="Reset, with the default targets" onClick={() => reset({ defaults: true })} testId="fell-reset">
                reset · default targets
              </IconButton>
            </div>
          </div>
        )}
        {ghost && !narrow && (
          <p className={cn('pointer-events-none absolute bottom-2 left-4 font-mono text-[11px] text-muted-foreground max-[899px]:bottom-7', micro && 'bottom-7 max-[899px]:bottom-10')}>
            <span className="text-primary">ghost</span> = the duck at its targets (forward kinematics), shown while they differ by over {Math.round((GHOST_MIN * 180) / Math.PI)}°
          </p>
        )}
        {mmeta && <Attribution meta={mmeta} />}
        {narrow && <ViewTransport paused={paused} onPause={setPaused} speed={speed} onSpeed={setSpeed} onStep={() => runnerRef.current?.stepControl()} onReset={() => reset()} />}
      </div>

      {narrow ? (
        <MobileTabs tab={tab} onTab={setTab} tabs={phoneTabs} />
      ) : (
      <aside className="min-h-0 border-t border-border min-[900px]:flex-[40] min-[900px]:overflow-y-auto min-[900px]:border-t-0 min-[900px]:border-l">
        {scopeSection}

        {mmeta && <BamPanel meta={mmeta} joint={sel?.name ?? null} bam={bam} />}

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
          </div>
        </Section>

        <Section
          title="Servo targets"
          aside={
            <IconButton label={`Every target back to its default (${defaultName}); the sim keeps running`} onClick={defaultTargets} testId="default-targets">
              default targets
            </IconButton>
          }
        >
          <div className="mb-1 flex justify-end font-mono text-[11px] text-muted-foreground">target · angle</div>
          <div className="space-y-3">
            {groups.map(({ g, joints }) => (
              <div key={g}>
                <div className="mb-1 text-xs text-muted-foreground">{g}</div>
                {joints.map(({ j, i }) => {
                  const on = i === selected
                  const q = frame ? frame.q[i] : j.home
                  return (
                    <div
                      key={j.name}
                      onDoubleClick={() => setTarget(i, defaults[i])}
                      title="double-click: this target back to its default"
                      className={cn('grid grid-cols-[6.4rem_1fr_3.4rem_3.4rem] items-center gap-x-2 border-l-2 py-[3px] pl-2 max-[899px]:py-2.5', on ? 'border-l-primary bg-card' : 'border-l-transparent')}
                    >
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
          <p className="mt-2.5 font-mono text-[11px] text-muted-foreground" data-testid="defaults-caption">
            range = the joint's range in the MJCF · double-click a row for its default · default = {defaultName}
          </p>
        </Section>
        {!mmeta && <p className="px-4 py-3 font-mono text-[10px] leading-relaxed text-muted-foreground">{meta.attribution}</p>}
      </aside>
      )}
    </div>
  )
}

/** The picked servo as BAM computes it this physics step (bam/actuator.py, model.py). */
function BamPanel({ meta, joint, bam }: { meta: MicroMeta; joint: string | null; bam: BamJoint | null }) {
  const c = meta.control.bam
  return (
    <Section title={joint ? `BAM servo model · ${human(joint)}` : 'BAM servo model'} aside={<span className="font-mono text-[10px] text-muted-foreground">{c.params_source} @ {c.rev}</span>}>
      {bam ? (
        <div data-testid="bam-panel">
          <div className="grid grid-cols-[6.2rem_1fr_6.4rem] items-center gap-x-2 py-[3px]">
            <Caps>PWM duty</Caps>
            <SignedBar v={bam.duty} scale={c.max_pwm} tone={Math.abs(bam.duty) >= c.max_pwm ? 'bad' : 'auto'} />
            <span className="text-right font-mono text-[11px] text-foreground tabular-nums">{(bam.duty * 100).toFixed(1).replace('-', '−')} %</span>
          </div>
          <div className="grid grid-cols-[6.2rem_1fr_6.4rem] items-center gap-x-2 py-[3px]">
            <Caps>volts</Caps>
            <SignedBar v={bam.volts} scale={c.vin} />
            <span className="text-right font-mono text-[11px] text-foreground tabular-nums">{bam.volts.toFixed(2).replace('-', '−')} V</span>
          </div>
          <div className="grid grid-cols-[6.2rem_1fr_6.4rem] items-center gap-x-2 py-[3px]">
            <Caps>motor torque</Caps>
            <SignedBar v={bam.torque} scale={c.force_limit} tone={Math.abs(bam.torque) >= c.force_limit ? 'bad' : 'auto'} />
            <span className="text-right font-mono text-[11px] text-foreground tabular-nums">
              {bam.torque.toFixed(3).replace('-', '−')} <span className="text-muted-foreground">N·m</span>
            </span>
          </div>
          <Row k="supply after sag">
            {bam.vinEff.toFixed(2)} V <span className="text-muted-foreground">of {c.vin} V</span>
          </Row>
          <Row k="friction torque">{num(bam.frictionloss, 3)} N·m</Row>
          <Row k="viscous">{num(bam.damping, 3)} N·m·s/rad</Row>
          <p className="mt-1.5 font-mono text-[10px] leading-relaxed text-muted-foreground">
            duty = (target − q)·{c.kp_fw}·{num(c.error_gain, 4)}, clipped ±{c.max_pwm} · V = supply·duty · τ = kt·V/R − kt²·q̇/R (kt {num(c.kt, 4)}, R {num(c.R, 4)} Ω), clamped by MuJoCo to ±{num(c.force_limit, 4)} N·m at {c.vin} V · supply = {c.vin} − {c.vin_drop_gain}·Σ|τ| of the last step, ≥ {c.vin_min} V
          </p>
        </div>
      ) : (
        <p className="text-[13px] text-muted-foreground">Pick a joint to see its PWM duty, voltage after the supply sag, torque and friction, every {meta.control.sim_dt * 1000} ms physics step.</p>
      )}
    </Section>
  )
}
