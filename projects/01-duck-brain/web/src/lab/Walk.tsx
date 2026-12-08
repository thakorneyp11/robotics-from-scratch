// Walk mode: the published policy walking Open Duck in real time, with its whole control loop on
// screen (sense -> observation -> policy -> act), a command to steer it, shoves, a spring to drag
// it, and the README's experiments as switches. Physics and policy: src/sim/openDuckSim.ts.
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import type { Mlp } from '@/policy/mlp'
import { cn } from '@/lib/utils'
import type { LoadedDuck } from '@/sim/assets'
import { loadModel, type Mujoco } from '@/sim/mujoco'
import { ACCEL_OFFSET_X, ACTION_SCALE, BASE_DECIMATION, N_ACT, OpenDuckSim, type PhaseClock, SIM_DT, type Snapshot } from '@/sim/openDuckSim'
import { LiveView } from '@/view/liveView'
import { Stage } from '@/view/stage'

import { IconButton, Panel, Seg, SwitchRow, Transport } from './controls'
import { num } from './format'
import './labHook'
import { hzLabel, OPEN_PROTOCOL, TOUCH } from './labUtil'
import { ActPanel, ObsPanel, PolicyPanel, SensePanel } from './loop'
import { DrivePad, MobileTabs, ViewTransport } from './mobile'
import { INSIDE_SHORT, LAND_ROW, LAND_VIEW, useNarrow, VIEW_H } from './mobileUtil'
import { Runner, yawOf } from './runner'
import { Caps } from './ui'
import { usePolicy } from './usePolicy'

// the README protocol (experiments.py: STAND = 1.0 s, VX = 0.15 m/s)
const PRESET_STAND_S = OPEN_PROTOCOL.stand_s
const PRESET_VX = OPEN_PROTOCOL.vx
const SHOVES = [0.3, 0.6, 1.0] // m/s, inside training_eval's 0.3-1.0
const RATES = [10, 12, 16] // decimation at 2 ms: 50, 41.7, 31.25 Hz
const KEY_VX = 0.05
const KEY_WZ = 0.25

interface Experiments {
  accelOffset: boolean
  zeroHistory: boolean
  decimation: number
  clock: PhaseClock
}
const BASELINE: Experiments = { accelOffset: true, zeroHistory: false, decimation: BASE_DECIMATION, clock: 'step' }

/** What the README measured for the current settings, quoted from its text (5 seeds, 16 s, 0.15 m/s).
 *  Only rows the README has; null otherwise. */
function readmeRate(e: Experiments): string | null {
  if (e.decimation === 10) return 'README: baseline 0.0959 m/s, 0/5 falls'
  if (e.decimation === 12) return e.clock === 'step' ? 'README: measured 0.0562 m/s (−41 %)' : 'README: measured 0.0918 m/s (−4 %)'
  if (e.decimation === 16) return e.clock === 'step' ? 'README: measured 0.0196 m/s (−80 %)' : 'README (expert check): the corrected clock still walks at 0.093 m/s'
  return null
}

const STEPS = [
  { name: 'Sense', text: 'read the gyro, the accelerometer, 14 joint angles and speeds and the two foot switches, one physics step stale' },
  { name: 'Observation', text: 'stack them with the command, the last three actions, the last targets and the phase clock' },
  { name: 'Policy', text: `normalise, then three dense + SiLU layers and a dense output; tanh on the first ${N_ACT}` },
  { name: 'Act', text: `target = home + ${ACTION_SCALE}·action, clipped, written to ctrl; the position servos chase it for the next physics steps` },
]

export function Walk({ mj, duck }: { mj: Mujoco; duck: LoadedDuck }) {
  const policy = usePolicy('open', duck.meta)
  if (policy.status === 'error') return <p className="p-4 font-mono text-xs text-destructive">{policy.error}</p>
  if (policy.status !== 'ready') return <p className="p-4 font-mono text-xs text-muted-foreground">loading the policy…</p>
  return <WalkLab mj={mj} duck={duck} mlp={policy.mlp} />
}

/** What the panels draw: published from the frame loop (at most every 50 ms) and on actions. */
interface Frame {
  snap: Snapshot | null
  fell: boolean
  time: number
  fwd: number | null
  heading: number | null
  realtime: number
  decimation: number
}

function frameOf(r: Runner): Frame {
  return {
    snap: r.sim.last,
    fell: r.fell,
    time: r.sim.time,
    fwd: r.meanForward(2),
    heading: r.headingChange(),
    realtime: r.stats.realtime,
    decimation: r.sim.decimation,
  }
}

function presetSchedule(t: number, c: Float64Array): void {
  c.fill(0)
  c[0] = t >= PRESET_STAND_S ? PRESET_VX : 0
}

function WalkLab({ mj, duck, mlp }: { mj: Mujoco; duck: LoadedDuck; mlp: Mlp }) {
  const meta = duck.meta
  const host = useRef<HTMLDivElement>(null)
  const runnerRef = useRef<Runner | null>(null)
  const viewRef = useRef<LiveView | null>(null)
  const [frame, setFrame] = useState<Frame | null>(null)
  const [paused, setPausedState] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [follow, setFollow] = useState(true)
  const [ghost, setGhost] = useState(false)
  const [exp, setExp] = useState<Experiments>(BASELINE)
  const [preset, setPreset] = useState(true)
  const [cmd, setCmd] = useState<number[]>(() => new Array(7).fill(0))
  const [shove, setShove] = useState(SHOVES[1])
  const [stage, setStage] = useState<number | null>(null)
  const [compact, setCompact] = useState(true)
  const narrow = useNarrow()
  const [tab, setTab] = useState('drive') // phone: the section below the view
  const [inside, setInside] = useState(0) // phone: the loop stage the Inside tab shows
  const live = useRef({ ghost, follow, paused, speed, preset, cmd })
  useEffect(() => {
    live.current = { ghost, follow, paused, speed, preset, cmd }
  })
  const qposadr = useMemo(() => meta.joints.map((j) => j.qposadr), [meta])

  const publish = useCallback(() => {
    const r = runnerRef.current
    if (r) setFrame(frameOf(r))
  }, [])

  // the sim, the stage and the frame loop: created once per duck/policy
  useEffect(() => {
    const el = host.current
    if (!el) return
    const model = loadModel(mj, duck.root, duck.entry)
    const sim = new OpenDuckSim(mj, model, meta, mlp, {})
    const runner = new Runner(sim)
    const now0 = live.current
    runner.paused = now0.paused
    runner.speed = now0.speed
    sim.setCommand(now0.preset ? presetSchedule : null, now0.cmd)
    const st = new Stage(el)
    const view = new LiveView(st, mj, model, meta, {
      onPerturb: (p) => {
        sim.perturb = p
      },
    })
    runnerRef.current = runner
    viewRef.current = view
    let lastK = -1
    let lastPub = 0
    st.start((dt) => {
      if (!document.hidden) runner.advance(dt)
      view.setFollow(live.current.follow)
      view.sync(sim.data, dt, sim.perturbState)
      view.setGhost(live.current.ghost && !!sim.last, sim.data, qposadr, sim.last?.ctrl)
      const now = performance.now()
      if ((sim.k !== lastK || runner.fell) && now - lastPub > 50) {
        lastK = sim.k
        lastPub = now
        setFrame(frameOf(runner))
      }
    })
    return () => {
      runnerRef.current = null
      viewRef.current = null
      view.dispose()
      st.dispose()
      sim.dispose()
      model.delete()
    }
  }, [mj, duck, meta, mlp, qposadr])

  // command: the README preset (a schedule in sim time) or the sliders / keys
  useEffect(() => {
    const s = runnerRef.current?.sim
    if (!s) return
    s.setCommand(preset ? presetSchedule : null, preset ? undefined : cmd)
  }, [preset, cmd])

  useEffect(() => {
    const r = runnerRef.current
    if (r) r.speed = speed
  }, [speed])

  const setPaused = useCallback((p: boolean | ((was: boolean) => boolean)) => {
    setPausedState((was) => {
      const next = typeof p === 'function' ? p(was) : p
      const r = runnerRef.current
      if (r) r.paused = next
      if (!next) setStage(null)
      return next
    })
  }, [])

  const reset = (e: Experiments = exp) => {
    const r = runnerRef.current
    if (!r) return
    r.reset({ accelOffset: e.accelOffset, zeroHistory: e.zeroHistory, decimation: e.decimation, phaseClock: e.clock })
    viewRef.current?.resetCamera()
    publish()
  }

  const changeExp = (patch: Partial<Experiments>) => {
    const next = { ...exp, ...patch }
    setExp(next)
    reset(next) // a changed experiment restarts the walk with it
  }

  const runPreset = () => {
    setPreset(true)
    const s = runnerRef.current?.sim
    s?.setCommand(presetSchedule)
    reset()
  }

  const snap = frame?.snap ?? null
  const shownCmd = preset ? (snap ? Array.from(snap.command) : new Array(7).fill(0)) : cmd

  const setCommands = (pairs: [number, number][]) => {
    const next = [...shownCmd]
    for (const [i, v] of pairs) next[i] = v
    setPreset(false)
    setCmd(next)
  }
  const setCommand = (i: number, v: number) => setCommands([[i, v]])

  const zeroCommand = () => {
    setPreset(false)
    setCmd(new Array(7).fill(0))
  }

  const doShove = (angle: number) => {
    const s = runnerRef.current?.sim
    if (!s) return
    const yaw = yawOf(s.data.qpos as Float64Array)
    s.kick(shove * Math.cos(yaw + angle), shove * Math.sin(yaw + angle))
  }

  const stepOnce = () => {
    runnerRef.current?.stepControl()
    publish()
  }

  const nextStage = () => {
    if (stage === null) return setStage(0)
    if (stage < STEPS.length - 1) return setStage(stage + 1)
    stepOnce()
    setStage(0)
  }

  // keyboard: W/S or up/down = forward speed, A/D or left/right = turn, X = stop, Space = pause
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      // sliders and text fields own the arrow keys; a focused button owns Space (it would click)
      if (t?.closest('input, textarea, select, [role=slider]')) return
      if (e.key === ' ' && t?.closest('button, [role=radio], [role=switch]')) return
      const r = meta.command
      const clamp = (i: number, v: number) => Math.min(r[i].range?.[1] ?? v, Math.max(r[i].range?.[0] ?? v, v))
      const k = e.key.toLowerCase()
      const nudge = (i: number, d: number) => shownCmd.map((v, j) => (j === i ? clamp(i, Math.round((v + d) * 100) / 100) : v))
      let next: number[] | null = null
      if (k === 'w' || k === 'arrowup') next = nudge(0, KEY_VX)
      else if (k === 's' || k === 'arrowdown') next = nudge(0, -KEY_VX)
      else if (k === 'a' || k === 'arrowleft') next = nudge(2, KEY_WZ)
      else if (k === 'd' || k === 'arrowright') next = nudge(2, -KEY_WZ)
      else if (k === 'x') next = shownCmd.map((v, i) => (i < 3 ? 0 : v))
      else if (k === ' ') {
        e.preventDefault()
        setPaused((p) => !p)
        return
      }
      if (!next) return
      e.preventDefault()
      setPreset(false)
      setCmd(next)
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [meta, shownCmd, setPaused])

  // the headless checks read the sim from here
  useEffect(() => {
    window.__lab = {
      status: 'ready',
      mode: 'walk',
      time: () => runnerRef.current?.sim.time ?? 0,
      fell: () => runnerRef.current?.fell ?? false,
      meanForward: () => runnerRef.current?.meanForward(2) ?? null,
      heading: () => runnerRef.current?.headingChange() ?? null,
      track: () => runnerRef.current?.track.map((p) => [p.t, p.x, p.y, p.yaw, p.fwd]) ?? [],
      stats: () => runnerRef.current?.stats ?? null,
      options: () => runnerRef.current?.sim.opts ?? null,
      camera: () => viewRef.current?.cameraState() ?? null,
      command: () => Array.from(runnerRef.current?.sim.last?.command ?? []),
    }
  })

  const fell = frame?.fell ?? false
  const fwd = frame?.fwd ?? null
  const heading = frame?.heading ?? null
  const rate = readmeRate(exp)
  const decimation = frame?.decimation ?? exp.decimation

  const commandPanel = (
    <Panel title="Command" aside={<span className="font-mono text-[10px] text-muted-foreground">training ranges</span>}>
      <div className="mb-2 flex gap-1.5">
        <IconButton label="Stand 1 s, then walk 0.15 m/s (the README protocol)" onClick={runPreset} testId="preset" className={cn('min-w-0 flex-1', preset && 'border-primary text-primary')}>
          stand {PRESET_STAND_S} s → walk {PRESET_VX} m/s
        </IconButton>
        <IconButton label="Command back to zero: no twist, head at its default (the sim keeps running)" onClick={zeroCommand} testId="zero-command">
          zero command
        </IconButton>
      </div>
      {meta.command.slice(0, 3).map((c, i) => (
        <CommandSlider key={c.name} name={c.name} unit={c.unit} range={c.range} value={shownCmd[i]} onChange={(v) => setCommand(i, v)} />
      ))}
      {!compact && meta.command.slice(3).map((c, j) => (
        <CommandSlider key={c.name} name={c.name} unit={c.unit} range={c.range} value={shownCmd[j + 3]} onChange={(v) => setCommand(j + 3, v)} />
      ))}
      <button type="button" onClick={() => setCompact(!compact)} className={cn('mt-1 font-mono text-[10.5px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)}>
        {compact ? 'show head commands' : 'hide head commands'}
      </button>
    </Panel>
  )
  const shovePanel = (
    <Panel title="Shove">
      <Seg label="Shove size" value={shove} onChange={setShove} options={SHOVES.map((m) => ({ id: m, label: `${m} m/s` }))} className="mb-2" />
      <div className="grid grid-cols-3 gap-1">
        <span />
        <IconButton label="Shove forward" onClick={() => doShove(0)} testId="shove-forward">
          <ArrowUp />
        </IconButton>
        <span />
        <IconButton label="Shove to its left" onClick={() => doShove(Math.PI / 2)}>
          <ArrowLeft />
        </IconButton>
        <IconButton label="Shove backward" onClick={() => doShove(Math.PI)}>
          <ArrowDown />
        </IconButton>
        <IconButton label="Shove to its right" onClick={() => doShove(-Math.PI / 2)}>
          <ArrowRight />
        </IconButton>
      </div>
      <p className="mt-2 text-[11px] leading-snug text-muted-foreground">
        Adds the speed to the base's velocity, as the README's shove test and training do (here relative to its heading; theirs use world-frame directions). Or drag the duck: a spring pulls the grabbed point (MuJoCo-viewer style).
      </p>
    </Panel>
  )
  const expPanel = (
    <Panel title="Experiments" aside={<span className="font-mono text-[10px] text-muted-foreground">a change restarts</span>}>
      <SwitchRow
        label={`Accelerometer x offset +${ACCEL_OFFSET_X}`}
        checked={exp.accelOffset}
        onChange={(on) => changeExp({ accelOffset: on })}
        testId="exp-accel"
        hint={exp.accelOffset ? 'as mujoco_infer.py adds it; training and the robot add 0. README: off walks 0.1101 m/s (+15 %)' : 'as training and the robot. README: measured 0.1101 m/s vs 0.0959 with it (+15 %)'}
      />
      <SwitchRow
        label="Zero the last-3-action history"
        checked={exp.zeroHistory}
        onChange={(on) => changeExp({ zeroHistory: on })}
        testId="exp-history"
        hint={`${3 * N_ACT} observation numbers set to 0. README: measured 0.0147 m/s (−85 %)`}
      />
      <div className="mt-1.5 space-y-1.5">
        <Seg label="Control rate" value={exp.decimation} onChange={(d) => changeExp({ decimation: d })} options={RATES.map((d) => ({ id: d, label: `${hzLabel(d)} Hz` }))} />
        <Caps>phase clock</Caps>
        <Seg
          label="Phase clock"
          value={exp.clock}
          onChange={(c) => changeExp({ clock: c })}
          options={[
            { id: 'step', label: 'per step', title: 'the phase advances 1 tick per control step (both vendor loops)' },
            { id: 'real', label: 'real time', title: 'the phase advances decimation/10 ticks per step' },
          ]}
        />
        {rate && <p className="text-[11px] leading-snug text-muted-foreground">{rate}</p>}
      </div>
      <p className="mt-1 text-[10.5px] leading-snug text-muted-foreground">README runs: 5 seeds, 16 s, 0.15 m/s command.</p>
    </Panel>
  )
  const loopPanels = [
    <SensePanel key="sense" snap={snap} lit={stage === 0} accelOffset={exp.accelOffset} />,
    <ObsPanel key="obs" snap={snap} meta={meta} lit={stage === 1} zeroHistory={exp.zeroHistory} />,
    <PolicyPanel key="policy" snap={snap} meta={meta} lit={stage === 2} on />,
    <ActPanel key="act" snap={snap} meta={meta} lit={stage === 3} ghost={ghost} onGhost={setGhost} />,
  ]
  const credit = <p className={cn('px-4 py-3 font-mono text-[10px] leading-relaxed text-muted-foreground', TOUCH)}>{meta.attribution}</p>

  // phone: Drive puts forward speed and turn rate on one thumb pad; side speed and the head stay sliders
  const range = (i: number): [number, number] => meta.command[i].range ?? [-1, 1]
  const driveTab = (
    <div className="px-3 py-2.5" data-testid="drive-tab">
      <div className="mb-2.5 flex gap-1.5">
        <IconButton label="Stand 1 s, then walk 0.15 m/s (the README protocol)" onClick={runPreset} testId="preset" className={cn('min-w-0 flex-1', preset && 'border-primary text-primary')}>
          stand {PRESET_STAND_S} s → walk {PRESET_VX} m/s
        </IconButton>
        <IconButton label="Command back to zero: no twist, head at its default (the sim keeps running)" onClick={zeroCommand} testId="zero-command">
          zero
        </IconButton>
      </div>
      <div className="flex items-center gap-3">
        <DrivePad vx={shownCmd[0]} wz={shownCmd[2]} vxRange={range(0)} wzRange={range(2)} onChange={(vx, wz) => setCommands([[0, vx], [2, wz]])} />
        <div className="min-w-0 flex-1 font-mono text-[12px] leading-relaxed text-muted-foreground">
          <div>
            {meta.command[0].name} <span className="text-foreground tabular-nums">{num(shownCmd[0], 3)}</span> {meta.command[0].unit}
          </div>
          <div>
            {meta.command[2].name} <span className="text-foreground tabular-nums">{num(shownCmd[2], 3)}</span> {meta.command[2].unit}
          </div>
          <p className="mt-1.5 font-sans leading-snug">Up and down for speed, left and right to turn. The knob stays where you let go; zero stops.</p>
        </div>
      </div>
      <div className="mt-2">
        <CommandSlider name={meta.command[1].name} unit={meta.command[1].unit} range={meta.command[1].range} value={shownCmd[1]} onChange={(v) => setCommand(1, v)} />
        {!compact &&
          meta.command.slice(3).map((c, j) => <CommandSlider key={c.name} name={c.name} unit={c.unit} range={c.range} value={shownCmd[j + 3]} onChange={(v) => setCommand(j + 3, v)} />)}
        <button type="button" onClick={() => setCompact(!compact)} className={cn('mt-1 font-mono text-[10.5px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)}>
          {compact ? 'show head commands' : 'hide head commands'}
        </button>
      </div>
    </div>
  )
  // phone: one loop stage at a time; the walk-through pauses the sim and lights each stage in turn
  const shown = stage ?? inside
  const insideTab = (
    <div data-testid="inside-tab">
      <div className="flex gap-1 px-3 pt-2.5">
        {STEPS.map((st, i) => (
          <button
            key={st.name}
            type="button"
            aria-pressed={i === shown}
            onClick={() => {
              setInside(i)
              if (stage !== null) setStage(i)
            }}
            className={cn('h-9 flex-1 border font-mono text-[12px]', i === shown ? 'border-foreground text-foreground' : 'border-border text-muted-foreground')}
          >
            {i + 1} {INSIDE_SHORT[i]}
          </button>
        ))}
      </div>
      <div className="flex flex-wrap items-center gap-2 px-3 py-2">
        <IconButton
          label="Pause and walk through one control step"
          onClick={() => {
            if (!paused) setPaused(true)
            nextStage()
          }}
          testId="walkthrough"
        >
          {stage === null ? 'walk through one step' : stage < STEPS.length - 1 ? `next: ${STEPS[stage + 1].name}` : 'next: run the step'}
        </IconButton>
        {stage !== null && (
          <p className="basis-full font-mono text-[11px] text-muted-foreground" data-testid="stage-text">
            <span className="text-primary">
              {stage + 1} · {STEPS[stage].name}
            </span>{' '}
            {STEPS[stage].text}
            {stage === 3 && `, ${decimation} × ${SIM_DT * 1000} ms`}
          </p>
        )}
      </div>
      {loopPanels[shown]}
    </div>
  )
  const phoneTabs = [
    { id: 'drive', label: 'Drive', content: driveTab },
    { id: 'shove', label: 'Shove', content: shovePanel },
    { id: 'inside', label: 'Inside', content: insideTab },
    { id: 'tests', label: 'Tests', content: <>{expPanel}{credit}</> },
  ]

  return (
    <div className={cn('flex min-h-0 flex-1 flex-col min-[900px]:flex-row', LAND_ROW)}>
      <div className={cn('flex min-w-0 flex-col min-[900px]:min-h-0 min-[900px]:flex-[62]', LAND_VIEW)}>
        <div className={cn('relative h-[50svh] shrink-0 overflow-hidden min-[900px]:h-auto min-[900px]:min-h-[260px] min-[900px]:flex-1', VIEW_H, '[@media(max-height:500px)_and_(orientation:landscape)]:!h-auto [@media(max-height:500px)_and_(orientation:landscape)]:flex-1')}>
          <div ref={host} className="absolute inset-0" />
          <div className="pointer-events-none absolute top-2.5 left-4 max-w-[calc(100%-13rem)] space-y-1 font-mono text-[12px] text-foreground" data-testid="readout">
            <div>
              <Caps>{narrow ? 'fwd' : 'forward, 2 s mean'}</Caps> <span className="tabular-nums" data-testid="speed">{fwd === null ? '—' : `${num(fwd, 3)} m/s`}</span>
            </div>
            <div>
              <Caps>{narrow ? 'turn' : 'heading change'}</Caps> <span className="tabular-nums">{heading === null ? '—' : `${heading.toFixed(1).replace('-', '−')}°`}</span>
            </div>
            <div className="text-muted-foreground max-[899px]:hidden">
              t {(frame?.time ?? 0).toFixed(2)} s · {hzLabel(exp.decimation)} Hz{frame && frame.realtime > 0 && !paused ? ` · ${frame.realtime.toFixed(2)}× real time` : ''}
            </div>
            <div className="text-muted-foreground min-[900px]:hidden">
              t {(frame?.time ?? 0).toFixed(2)} s{frame && frame.realtime > 0 && !paused ? ` · ${frame.realtime.toFixed(2)}×` : ''}
            </div>
          </div>
          <div className="absolute top-1.5 right-2 flex items-center gap-3">
            <label className={cn('flex cursor-pointer items-center gap-1.5', TOUCH)}>
              <Caps>follow</Caps>
              <Switch size="sm" checked={follow} onCheckedChange={setFollow} data-testid="follow" />
            </label>
            <button type="button" className={cn('font-mono text-[11px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)} onClick={() => viewRef.current?.resetCamera()}>
              Reset view
            </button>
          </div>
          {fell && (
            <div className="absolute inset-x-0 top-1/3 flex justify-center" data-testid="fell">
              <div className="flex items-center gap-4 border-l-2 border-l-destructive bg-background px-4 py-2">
                <div>
                  <Caps className="text-destructive">fell</Caps>
                  <div className="font-mono text-[12px] text-muted-foreground">IMU up-vector z &lt; 0 at t {frame?.time.toFixed(2)} s · only the soles collide, so it stops here</div>
                </div>
                <IconButton label="Reset" onClick={() => reset()}>
                  reset
                </IconButton>
              </div>
            </div>
          )}
          <p className="pointer-events-none absolute bottom-2 left-4 hidden font-mono text-[11px] text-muted-foreground min-[900px]:block">
            drag the duck to pull it · W S / ↑ ↓ speed · A D / ← → turn · X stop · Space pause
          </p>
          {narrow && <ViewTransport paused={paused} onPause={setPaused} speed={speed} onSpeed={setSpeed} onStep={stepOnce} onReset={() => reset()} />}
        </div>

        {!narrow && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-border px-4 py-2">
          <Transport paused={paused} onPause={setPaused} speed={speed} onSpeed={setSpeed} onStep={stepOnce} onReset={() => reset()} />
          <IconButton label="Walk through one control step" onClick={nextStage} disabled={!paused} testId="walkthrough">
            {stage === null ? 'walk through one step' : stage < STEPS.length - 1 ? `next: ${STEPS[stage + 1].name}` : 'next: run the step'}
          </IconButton>
          {stage !== null && (
            <p className="basis-full font-mono text-[11px] text-muted-foreground" data-testid="stage-text">
              <span className="text-primary">
                {stage + 1} · {STEPS[stage].name}
              </span>{' '}
              {STEPS[stage].text}
              {stage === 3 && `, ${decimation} × ${SIM_DT * 1000} ms`}
            </p>
          )}
        </div>
        )}

        {!narrow && (
        <div className="grid border-t border-border min-[900px]:grid-cols-3 min-[900px]:divide-x min-[900px]:divide-border max-[899px]:divide-y max-[899px]:divide-border">
          {commandPanel}
          {shovePanel}
          {expPanel}
        </div>
        )}
      </div>

      {narrow ? (
        <MobileTabs tab={tab} onTab={setTab} tabs={phoneTabs} />
      ) : (
      <aside className="min-h-0 border-t border-border min-[900px]:flex-[38] min-[900px]:overflow-y-auto min-[900px]:border-t-0 min-[900px]:border-l">
        {loopPanels}
        {credit}
      </aside>
      )}
    </div>
  )
}

function CommandSlider({ name, unit, range, value, onChange }: { name: string; unit: string; range: [number, number] | null; value: number; onChange: (v: number) => void }) {
  const [lo, hi] = range ?? [-1, 1]
  const step = (hi - lo) / 100
  return (
    <div className="grid grid-cols-[4.6rem_1fr_4.4rem] items-center gap-x-2 py-1" onDoubleClick={() => onChange(0)} title="double-click: back to 0">
      <span className="truncate text-[12px] text-foreground">{name}</span>
      <Slider value={[value]} min={lo} max={hi} step={step} onValueChange={(v) => onChange(Math.round(v[0] * 1000) / 1000)} aria-label={name} data-command={name} />
      <span className="text-right font-mono text-[11px] text-foreground tabular-nums">
        {num(value, 3)} <span className="text-muted-foreground">{unit}</span>
      </span>
    </div>
  )
}
