// Walk mode for the Microduck: Pollen's policies running its whole loop in real time (sense ->
// 61-number observation -> ELU network -> HOME + scale·action -> BAM's XL330 model), with a
// 13-D command, shoves, a spring to drag it, the README's experiments (one at a time) and the
// skills from skills.py, each with its README Skills-table cells and its trigger. velstand gets
// up after a fall, so the run never stops: a "down" tag marks the time on the ground.
// Physics, Skills state machine and policies: src/sim/microduckSim.ts.
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { cn } from '@/lib/utils'
import type { Mlp } from '@/policy/mlp'
import { type LoadedDuck, loadScene, type Progress, sceneBytes } from '@/sim/assets'
import type { MicroExperiment, MicroMeta, SkillPreset } from '@/sim/meta'
import { MicroduckSim, type MicroOptions, type PolicyFn, resolve, sceneOf, type SceneKey, type SkillKey, type Slot } from '@/sim/microduckSim'
import { loadModel, type Mujoco } from '@/sim/mujoco'
import { metaForModel } from '@/sim/remap'
import { LiveView } from '@/view/liveView'
import { Stage } from '@/view/stage'

import { Attribution } from './Attribution'
import { IconButton, Panel, Seg, Transport } from './controls'
import { bytes, num } from './format'
import './labHook'
import { hzLabel, TOUCH } from './labUtil'
import { ObsPanel } from './loop'
import { MicroActPanel, MicroPolicyPanel, MicroSensePanel } from './microLoop'
import { DrivePad, MobileTabs, ViewTransport } from './mobile'
import { INSIDE_SHORT, LAND_ROW, LAND_VIEW, useNarrow, VIEW_H } from './mobileUtil'
import { BALL_WINDOW_S, DOWN_TILT, joystickSchedule, needsBacklash, optionsFor, presetSchedule, ROLLER_VX_ACCEL, uiBounds, UP_TILT, UP_Z } from './microUtil'
import { Runner, yawOf } from './runner'
import { Caps } from './ui'
import { loadMlp } from './usePolicy'

const KEY_VX = 0.05
const KEY_WZ = 0.25
const LOG_MAX = 6000

/** What happened since the last restart, kept per control step (and per physics step for the roll). */
interface Events {
  down: boolean
  downAt: number | null
  upAt: number | null // the last time it got up again (velstand's definition)
  falls: number
  maxTilt: number
  kickAt: number | null
  ballStart: [number, number] | null
  ballNow: number | null // m from where the ball was at the kick
  ballWindow: number | null // the same, BALL_WINDOW_S after the kick
  rollAt: number | null
  rollChain: number
  // skills.py's forward rotation: the trunk's up axis swung over in the vertical plane of the
  // heading at t = 0, unwrapped, per control step (a full forward roll is +360)
  rollDeg: number
  rollMax: number
  yaw0: number | null
  rotPrev: number | null
  prevBehavior: string | null
  log: [number, number, number][] // t, tilt, trunk z
}
function freshEvents(): Events {
  return { down: false, downAt: null, upAt: null, falls: 0, maxTilt: 0, kickAt: null, ballStart: null, ballNow: null, ballWindow: null, rollAt: null, rollChain: 0, rollDeg: 0, rollMax: 0, yaw0: null, rotPrev: null, prevBehavior: null, log: [] }
}

interface Frame {
  snap: ReturnType<MicroduckSim['physicsStep']>
  time: number
  fwd: number | null
  heading: number | null
  realtime: number
  msPerFrame: number
  joystick: number[]
  ev: Events // log left empty
}

interface Built {
  key: string
  runner: Runner<MicroduckSim>
  view: LiveView
  mlps: Record<string, Mlp>
}

function frameOf(r: Runner<MicroduckSim>, ev: Events): Frame {
  return {
    snap: r.sim.last,
    time: r.sim.time,
    fwd: r.meanForward(2),
    heading: r.headingChange(),
    realtime: r.stats.realtime,
    msPerFrame: r.stats.msPerFrame,
    joystick: Array.from(r.sim.joystick),
    ev: { ...ev, log: [] },
  }
}

const KEY_LABEL: Record<string, string> = { sit: 'sit / stand', ground_pick: 'pick', kick_left: 'kick', kick_right: 'kick', roulade: 'roll' }

export function MicroWalk({ mj, duck }: { mj: Mujoco; duck: LoadedDuck }) {
  const meta = duck.meta as unknown as MicroMeta
  const c = meta.control
  const presets = meta.skills.presets
  const exps = meta.experiments
  const proto = meta.protocol
  const host = useRef<HTMLDivElement>(null)
  const builtRef = useRef<Built | null>(null)
  const evRef = useRef<Events>(freshEvents())
  const [built, setBuilt] = useState<{ key: string; mlps: Record<string, Mlp> } | null>(null)
  const [progress, setProgress] = useState<(Progress & { what: string }) | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [frame, setFrame] = useState<Frame | null>(null)
  const [presetKey, setPresetKey] = useState(presets[0].key)
  const [expIdx, setExpIdx] = useState(0)
  const [paused, setPausedState] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [follow, setFollow] = useState(true)
  const [ghost, setGhost] = useState(false)
  const [usePreset, setUsePreset] = useState(true)
  const [cmd, setCmd] = useState<number[]>(() => new Array(13).fill(0))
  const [shove, setShove] = useState(proto.shove_magnitudes[proto.shove_magnitudes.length - 2] ?? 1)
  const [poseOpen, setPoseOpen] = useState(false)
  const [stage, setStage] = useState<number | null>(null)
  const narrow = useNarrow()
  const [tab, setTab] = useState('drive') // phone: the section below the view
  const [inside, setInside] = useState(0) // phone: the loop stage the Inside tab shows

  const preset = presets.find((p) => p.key === presetKey) ?? presets[0]
  const exp = exps[expIdx]
  const opts = useMemo(() => optionsFor(c, preset, exp), [c, preset, exp])
  const scene: SceneKey = useMemo(() => sceneOf(opts, c, preset.scene), [opts, c, preset.scene])
  const buildKey = `${scene}/${preset.key}`
  const rollers = preset.scene === 'rollers'
  const bounds = useMemo(() => uiBounds(rollers), [rollers])

  const live = useRef({ ghost, follow, opts, preset, usePreset, cmd })
  useEffect(() => {
    live.current = { ghost, follow, opts, preset, usePreset, cmd }
  })

  const publish = useCallback(() => {
    const b = builtRef.current
    if (b) setFrame(frameOf(b.runner, evRef.current))
  }, [])

  /** Every restart: the command source, the full option set, the ball, fresh event trackers. */
  const restart = useCallback(
    (o: MicroOptions, p: SkillPreset, presetCmd: boolean) => {
      const b = builtRef.current
      if (!b) return
      const sim = b.runner.sim
      sim.schedule = presetCmd && p.scene !== 'rollers' ? presetSchedule(proto.stand_s, proto.speeds[proto.speeds.length - 1]) : joystickSchedule(() => live.current.cmd, p.scene === 'rollers' ? ROLLER_VX_ACCEL : null)
      sim.joystick.fill(0)
      b.runner.reset(o)
      if (p.ball) sim.preplaceBall(p.ball)
      evRef.current = freshEvents()
      b.view.resetCamera()
    },
    [proto],
  )

  // the scene, the policies, the sim and the view: built per (scene, skill)
  useEffect(() => {
    const el = host.current
    if (!el) return
    let cancelled = false
    let dispose: (() => void) | null = null
    const key = buildKey
    const p = live.current.preset
    void (async () => {
      try {
        const path = c.scenes[scene]
        if (sceneBytes('micro', path) > 0) await loadScene(mj, 'micro', path, { onProgress: (pr) => !cancelled && setProgress({ ...pr, what: path }) })
        const slots: Partial<Record<Slot, string>> = { walking: p.walking, ...(p.sessions as Partial<Record<Slot, string>>) }
        const mlps: Record<string, Mlp> = {}
        for (const name of new Set(Object.values(slots))) if (name) mlps[name] = await loadMlp('micro', name)
        if (cancelled) return
        const policies: Partial<Record<Slot, PolicyFn>> = {}
        for (const [slot, name] of Object.entries(slots)) {
          const net = mlps[name!]
          policies[slot as Slot] = (obs) => net.forward(obs)
        }
        const model = loadModel(mj, duck.root, path)
        const o = live.current.opts
        const sim = new MicroduckSim(mj, model, meta, scene, policies, o)
        const runner = new Runner<MicroduckSim>(sim)
        runner.stopOnFall = false // velstand gets up again
        const fj = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT.value, 'trunk_base_freejoint')
        runner.baseAt = (model.jnt_qposadr as Int32Array)[fj]
        runner.baseVelAt = (model.jnt_dofadr as Int32Array)[fj]
        const vmeta = metaForModel(mj, model, duck.meta)
        const qposadr = vmeta.joints.map((j) => j.qposadr)
        const st = new Stage(el)
        const view = new LiveView(st, mj, model, vmeta, {
          onPerturb: (pp) => {
            sim.perturb = pp
          },
          alsoGeoms: scene === 'ball' ? ['ball_geom'] : [],
        })
        runner.onSnapshot = (s) => {
          const ev = evRef.current
          const bq = runner.baseAt
          const z = s.qpos[bq + 2]
          const [qw, qx, qy, qz] = [s.qpos[bq + 3], s.qpos[bq + 4], s.qpos[bq + 5], s.qpos[bq + 6]]
          if (ev.yaw0 === null) ev.yaw0 = yawOf(s.qpos, bq + 3)
          const up = [2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)] // trunk z axis, world
          const raw = Math.atan2(up[0] * Math.cos(ev.yaw0) + up[1] * Math.sin(ev.yaw0), up[2])
          let d = ev.rotPrev === null ? raw : raw - ev.rotPrev
          d -= 2 * Math.PI * Math.round(d / (2 * Math.PI))
          ev.rollDeg = ev.rotPrev === null ? (raw * 180) / Math.PI : ev.rollDeg + (d * 180) / Math.PI
          ev.rotPrev = raw
          ev.rollMax = Math.max(ev.rollMax, ev.rollDeg)
          ev.maxTilt = Math.max(ev.maxTilt, s.tilt)
          if (!ev.down && s.tilt > DOWN_TILT) {
            ev.down = true
            ev.downAt = s.t
            ev.falls += 1
          } else if (ev.down && s.tilt < UP_TILT && z > UP_Z) {
            ev.down = false
            ev.upAt = s.t
          }
          const beh = s.skill.behavior
          const started = beh !== null && beh !== ev.prevBehavior
          ev.prevBehavior = beh
          if (started && beh.startsWith('kick') && s.ball) {
            ev.kickAt = s.t
            ev.ballStart = [s.ball[0], s.ball[1]]
          }
          if (ev.kickAt !== null && ev.ballStart && s.ball) {
            ev.ballNow = Math.hypot(s.ball[0] - ev.ballStart[0], s.ball[1] - ev.ballStart[1])
            if (s.t - ev.kickAt <= BALL_WINDOW_S + 1e-9) ev.ballWindow = ev.ballNow
          }
          if (started && beh === 'roulade') {
            ev.rollAt = s.t
            ev.rollChain = sim.opts.chain
          }
          if (ev.log.length >= LOG_MAX) ev.log.shift()
          ev.log.push([s.t, s.tilt, z])
        }
        const b: Built = { key, runner, view, mlps }
        builtRef.current = b
        const now = live.current
        restart(now.opts, now.preset, now.usePreset)
        let lastK = -1
        let lastPub = 0
        st.start((dt) => {
          if (!document.hidden) runner.advance(dt)
          view.setFollow(live.current.follow)
          view.sync(sim.data, dt, sim.perturbState)
          view.setGhost(live.current.ghost && !!sim.last, sim.data, qposadr, sim.last?.ctrl)
          const t = performance.now()
          if (sim.k !== lastK && t - lastPub > 50) {
            lastK = sim.k
            lastPub = t
            setFrame(frameOf(runner, evRef.current))
          }
        })
        dispose = () => {
          if (builtRef.current === b) builtRef.current = null
          view.dispose()
          st.dispose()
          sim.dispose()
          model.delete()
        }
        setProgress(null)
        setError(null)
        setBuilt({ key, mlps })
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e))
      }
    })()
    return () => {
      cancelled = true
      dispose?.()
    }
  }, [mj, duck, meta, c, scene, buildKey, restart])

  const ready = built?.key === buildKey

  useEffect(() => {
    const b = builtRef.current
    if (b) b.runner.speed = speed
  }, [speed, built])

  const setPaused = useCallback((p: boolean | ((was: boolean) => boolean)) => {
    setPausedState((was) => {
      const next = typeof p === 'function' ? p(was) : p
      const b = builtRef.current
      if (b) b.runner.paused = next
      if (!next) setStage(null)
      return next
    })
  }, [])

  useEffect(() => {
    const b = builtRef.current
    if (b) b.runner.paused = paused
  }, [paused, built])

  const restartNow = (o = opts, p = preset, pc = usePreset) => {
    restart(o, p, pc)
    publish()
  }

  const pickSkill = (key: string) => {
    const p = presets.find((x) => x.key === key)
    if (!p || p.key === preset.key) return
    if (p.scene !== 'default' && needsBacklash(c, exp)) setExpIdx(0) // backlash exists for the default scene only
    const zero = new Array(13).fill(0)
    live.current.cmd = zero
    setCmd(zero)
    setUsePreset(p.keys.length === 0 && p.scene !== 'rollers') // the walkers start on the README protocol; skills on a zero command
    setPresetKey(key) // a new skill rebuilds (its nets, maybe its scene)
  }

  const pickExp = (i: number) => {
    if (i === expIdx) return
    setExpIdx(i)
    const o = optionsFor(c, preset, exps[i])
    const b = builtRef.current
    if (b && sceneOf(o, c, preset.scene) === b.runner.sim.scene) restartNow(o) // else the scene rebuilds
  }

  const nextStage = () => {
    if (stage === null) return setStage(0)
    if (stage < STEPS.length - 1) return setStage(stage + 1)
    stepOnce()
    setStage(0)
  }

  const runPreset = () => {
    setUsePreset(true)
    restartNow(opts, preset, true)
  }

  const shownCmd = usePreset && !rollers ? (frame?.joystick ?? new Array(13).fill(0)) : cmd
  const setCommands = (pairs: [number, number][]) => {
    const next = [...shownCmd]
    for (const [i, v] of pairs) next[i] = v
    live.current.cmd = next
    setCmd(next)
    if (usePreset) {
      setUsePreset(false)
      const b = builtRef.current
      if (b) b.runner.sim.schedule = joystickSchedule(() => live.current.cmd, rollers ? ROLLER_VX_ACCEL : null)
    }
  }

  const setCommand = (i: number, v: number) => setCommands([[i, v]])

  /** The command every skill starts on (pickSkill): all zero, from the sliders; the run goes on. */
  const zeroCommand = () => {
    const zero = new Array(13).fill(0)
    live.current.cmd = zero
    setCmd(zero)
    if (usePreset) {
      setUsePreset(false)
      const b = builtRef.current
      if (b) b.runner.sim.schedule = joystickSchedule(() => live.current.cmd, rollers ? ROLLER_VX_ACCEL : null)
    }
  }

  const trigger = (key: string, chain = 0) => {
    const b = builtRef.current
    if (!b) return
    b.runner.sim.opts.chain = chain // read when the key is handled: 0 = one press, 1 = button held
    b.runner.sim.key(key as SkillKey)
  }

  const doShove = (angle: number) => {
    const b = builtRef.current
    if (!b) return
    const s = b.runner.sim
    const yaw = yawOf(s.data.qpos as Float64Array, b.runner.baseAt + 3)
    s.kick(shove * Math.cos(yaw + angle), shove * Math.sin(yaw + angle))
  }

  const stepOnce = () => {
    builtRef.current?.runner.stepControl()
    publish()
  }

  const snap = frame?.snap ?? null
  const ev = frame?.ev ?? null
  const runningNet = snap ? (preset.nets[snap.policy] ?? (snap.policy === 'walking' ? preset.walking : null)) : preset.walking
  const mlp = runningNet ? (built?.mlps[runningNet] ?? null) : null
  const res = useMemo(() => resolve(opts, c), [opts, c])
  // robotd's voltage compensation scales the action by nominal / pack voltage (clamped)
  const scaleText = num(res.voltageAdapt ? (res.actionScale * c.nominal_v) / Math.min(Math.max(opts.vin, c.volt_clamp[0]), c.volt_clamp[1]) : res.actionScale, 4)
  const widths = (meta.numbers.walk_policy_widths as number[]) ?? []
  const obsText = meta.observation.map((o) => `${o.name.replace(/_/g, ' ')} ${o.len}`).join(' + ')
  const STEPS = [
    { name: 'Sense', text: `read the gyro, the trunk’s orientation (as projected gravity), ${meta.joints.length} joint angles and speeds: the state the last mj_step left, no mj_forward` },
    { name: 'Observation', text: `${obsText} = ${widths[0]} float32 numbers` },
    { name: 'Policy', text: `the running net (${runningNet ?? '—'}): ${mlp?.header.layers[0]?.activation.toUpperCase() ?? ''} layers ${widths.join(' → ')}; raw outputs, no tanh, no clip` },
    { name: 'Act', text: `target = HOME + ${scaleText}·action → BAM: firmware P loop → PWM duty → volts after the supply sag → motor torque, rewritten every physics step` },
  ]

  // keyboard: W/S or up/down = vx, A/D or left/right = yaw rate, X = stop, Space = pause
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null
      if (t?.closest('input, textarea, select, [role=slider]')) return
      if (e.key === ' ' && t?.closest('button, [role=radio], [role=switch]')) return
      const k = e.key.toLowerCase()
      const clamp = (i: number, v: number) => Math.min(bounds[i][1], Math.max(bounds[i][0], v))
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
      live.current.cmd = next
      setCmd(next)
      if (usePreset) {
        setUsePreset(false)
        const b = builtRef.current
        if (b) b.runner.sim.schedule = joystickSchedule(() => live.current.cmd, rollers ? ROLLER_VX_ACCEL : null)
      }
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [bounds, shownCmd, setPaused, usePreset, rollers])

  // the headless checks read the sim from here
  useEffect(() => {
    window.__lab = {
      status: 'ready',
      mode: 'walk',
      duck: 'micro',
      ready: () => builtRef.current?.key === buildKey,
      scene: () => builtRef.current?.runner.sim.scene ?? null,
      time: () => builtRef.current?.runner.sim.time ?? 0,
      fell: () => evRef.current.down,
      events: () => ({ ...evRef.current, log: undefined }),
      log: () => evRef.current.log,
      skill: () => builtRef.current?.runner.sim.last?.skill ?? null,
      meanForward: () => builtRef.current?.runner.meanForward(2) ?? null,
      track: () => builtRef.current?.runner.track.map((p) => [p.t, p.x, p.y, p.yaw, p.fwd]) ?? [],
      stats: () => builtRef.current?.runner.stats ?? null,
      options: () => builtRef.current?.runner.sim.opts ?? null,
      command: () => Array.from(builtRef.current?.runner.sim.joystick ?? []),
    }
  })

  const fwd = frame?.fwd ?? null
  const heading = frame?.heading ?? null
  const decimation = opts.decimation
  const groups = useMemo(() => {
    const g: { exp: string; items: { e: MicroExperiment; i: number }[] }[] = []
    exps.forEach((e, i) => {
      const last = g[g.length - 1]
      if (last && last.exp === e.exp) last.items.push({ e, i })
      else g.push({ exp: e.exp, items: [{ e, i }] })
    })
    return g
  }, [exps])

  const skillPanel = <SkillPanel presets={presets} preset={preset} onPick={pickSkill} onTrigger={trigger} snap={snap} disabled={!ready} />
  const commandPanel = (
    <Panel title="Command" aside={<span className="font-mono text-[10px] text-muted-foreground">UI bounds</span>}>
      <div className="mb-2 flex gap-1.5">
        {!rollers && (
          <IconButton
            label={`Stand ${proto.stand_s} s, then walk ${proto.speeds[proto.speeds.length - 1]} m/s (the README protocol)`}
            onClick={runPreset}
            testId="preset"
            className={cn('min-w-0 flex-1', usePreset && 'border-primary text-primary')}
          >
            stand {proto.stand_s} s → walk {proto.speeds[proto.speeds.length - 1]} m/s
          </IconButton>
        )}
        <IconButton label="Command back to zero: no twist, head and body at their defaults (the sim keeps running)" onClick={zeroCommand} testId="zero-command" className={cn(rollers && 'flex-1')}>
          zero command
        </IconButton>
      </div>
      {meta.command.slice(0, 3).map((m, i) => (
        <CommandSlider key={m.name} name={m.name} unit={m.unit} range={bounds[i]} value={shownCmd[i]} onChange={(v) => setCommand(i, v)} />
      ))}
      {poseOpen &&
        meta.command.slice(3).map((m, j) => <CommandSlider key={m.name} name={m.name} unit={m.unit} range={bounds[j + 3]} value={shownCmd[j + 3]} onChange={(v) => setCommand(j + 3, v)} />)}
      <button type="button" onClick={() => setPoseOpen(!poseOpen)} className={cn('mt-1 font-mono text-[10.5px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)}>
        {poseOpen ? 'hide head + body pose' : `show head + body pose (${meta.command.length - 3})`}
      </button>
      <p className="mt-1 text-[11px] leading-snug text-muted-foreground">
        {preset.command_text[1]}
        {rollers && ' vx slews towards the slider (see the skill’s timing).'} Slider ranges are the lab’s own: meta.json gives none.
      </p>
      <div className="mt-1.5 font-mono text-[10.5px] text-muted-foreground" data-testid="policy-command">
        policy sees vx {snap ? num(snap.command[0], 3) : '—'} · vy {snap ? num(snap.command[1], 3) : '—'} · wz {snap ? num(snap.command[2], 3) : '—'}
      </div>
    </Panel>
  )
  const shovePanel = (
    <Panel title="Shove" aside={<span className="font-mono text-[10px] text-muted-foreground">m/s · experiments.py</span>}>
      <Seg label="Shove size" value={shove} onChange={setShove} options={proto.shove_magnitudes.map((m) => ({ id: m, label: String(m) }))} className="mb-2" />
      <div className="grid grid-cols-4 gap-1">
        <IconButton label="Shove forward" onClick={() => doShove(0)} testId="shove-forward">
          <ArrowUp />
        </IconButton>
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
      <p className="mt-2 text-[11px] leading-snug text-muted-foreground">README: {meta.readme.gets_up}</p>
    </Panel>
  )
  const expPanel = <ExperimentsPanel groups={groups} expIdx={expIdx} onPick={pickExp} meta={meta} preset={preset} />
  const loopPanels = [
    <MicroSensePanel key="sense" snap={snap} meta={meta} lit={stage === 0} raw={opts.rawAccelerometer} />,
    <ObsPanel key="obs" snap={snap} meta={duck.meta} lit={stage === 1} zeroHistory={opts.zeroLastAction} />,
    <MicroPolicyPanel key="policy" snap={snap} meta={duck.meta} lit={stage === 2} net={runningNet} activation={mlp?.header.layers[0]?.activation ?? null} />,
    <MicroActPanel key="act" snap={snap} meta={meta} lit={stage === 3} scale={scaleText} vin={opts.vin} ghost={ghost} onGhost={setGhost} />,
  ]
  const credit = (
    <p className={cn('px-4 py-3 font-mono text-[10px] leading-relaxed text-muted-foreground', TOUCH)}>
          physics {frame ? `${frame.msPerFrame.toFixed(1)} ms per frame` : '—'} · {meta.attribution} · policies {meta.policy_licence}
        </p>
  )

  // phone: Drive puts vx and the yaw rate on one thumb pad; vy and the head + body pose stay sliders
  const driveTab = (
    <div className="px-3 py-2.5" data-testid="drive-tab">
      <div className="mb-2.5 flex gap-1.5">
        {!rollers && (
          <IconButton
            label={`Stand ${proto.stand_s} s, then walk ${proto.speeds[proto.speeds.length - 1]} m/s (the README protocol)`}
            onClick={runPreset}
            testId="preset"
            className={cn('min-w-0 flex-1', usePreset && 'border-primary text-primary')}
          >
            stand {proto.stand_s} s → walk {proto.speeds[proto.speeds.length - 1]} m/s
          </IconButton>
        )}
        <IconButton label="Command back to zero: no twist, head and body at their defaults (the sim keeps running)" onClick={zeroCommand} testId="zero-command" className={cn(rollers && 'flex-1')}>
          zero
        </IconButton>
      </div>
      <div className="flex items-center gap-3">
        <DrivePad vx={shownCmd[0]} wz={shownCmd[2]} vxRange={bounds[0]} wzRange={bounds[2]} onChange={(vx, wz) => setCommands([[0, vx], [2, wz]])} />
        <div className="min-w-0 flex-1 font-mono text-[12px] leading-relaxed text-muted-foreground">
          <div>
            {meta.command[0].name} <span className="text-foreground tabular-nums">{num(shownCmd[0], 3)}</span> {meta.command[0].unit}
          </div>
          <div>
            {meta.command[2].name} <span className="text-foreground tabular-nums">{num(shownCmd[2], 3)}</span> {meta.command[2].unit}
          </div>
          <div data-testid="policy-command">
            policy sees vx {snap ? num(snap.command[0], 3) : '—'} · wz {snap ? num(snap.command[2], 3) : '—'}
          </div>
          <p className="mt-1.5 font-sans leading-snug">Up and down for speed, left and right to turn. The knob stays where you let go; zero stops.</p>
        </div>
      </div>
      <div className="mt-2">
        <CommandSlider name={meta.command[1].name} unit={meta.command[1].unit} range={bounds[1]} value={shownCmd[1]} onChange={(v) => setCommand(1, v)} />
        {poseOpen &&
          meta.command.slice(3).map((m, j) => <CommandSlider key={m.name} name={m.name} unit={m.unit} range={bounds[j + 3]} value={shownCmd[j + 3]} onChange={(v) => setCommand(j + 3, v)} />)}
        <button type="button" onClick={() => setPoseOpen(!poseOpen)} className={cn('mt-1 font-mono text-[10.5px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)}>
          {poseOpen ? 'hide head + body pose' : `show head + body pose (${meta.command.length - 3})`}
        </button>
        <p className="mt-1 text-[11px] leading-snug text-muted-foreground">
          {preset.command_text[1]}
          {rollers && ' vx slews towards the pad (see the skill’s timing).'} Ranges are the lab’s own: meta.json gives none.
        </p>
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
            {stage === 3 && `, ${decimation} × ${c.sim_dt * 1000} ms`}
          </p>
        )}
      </div>
      {loopPanels[shown]}
    </div>
  )
  const phoneTabs = [
    { id: 'drive', label: 'Drive', content: driveTab },
    { id: 'skills', label: 'Skills', content: skillPanel },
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
              t {(frame?.time ?? 0).toFixed(2)} s · {hzLabel(decimation, c.sim_dt)} Hz{frame && frame.realtime > 0 && !paused ? ` · ${frame.realtime.toFixed(2)}× real time` : ''}
            </div>
            <div className="text-muted-foreground min-[900px]:hidden">
              t {(frame?.time ?? 0).toFixed(2)} s{frame && frame.realtime > 0 && !paused ? ` · ${frame.realtime.toFixed(2)}×` : ''}
            </div>
            {ev?.down && (
              <div className="flex items-baseline gap-2" data-testid="down">
                <Caps className="text-destructive">down</Caps>
                <span className="text-muted-foreground">tilt {snap ? snap.tilt.toFixed(0) : '—'}° · since t {ev.downAt?.toFixed(2)} s</span>
              </div>
            )}
            {ev && !ev.down && ev.upAt !== null && (
              <div className="text-muted-foreground" data-testid="up-again">
                up again at t {ev.upAt.toFixed(2)} s (velstand’s upright test)
              </div>
            )}
            {scene === 'ball' && (
              <div data-testid="ball-readout">
                <Caps>ball</Caps>{' '}
                {ev?.kickAt != null ? (
                  <span className="tabular-nums">
                    {num(ev.ballNow ?? 0, 3)} m from the kick{ev.ballWindow !== null && frame && frame.time - ev.kickAt >= BALL_WINDOW_S ? ` · ${num(ev.ballWindow, 3)} m at ${BALL_WINDOW_S} s` : ''}
                  </span>
                ) : (
                  <span className="text-muted-foreground">not kicked yet</span>
                )}
              </div>
            )}
            {preset.keys.includes('roulade') && ev?.rollAt != null && (
              <div data-testid="roll-readout">
                <Caps>forward rotation</Caps> <span className="tabular-nums">{ev.rollDeg.toFixed(0).replace('-', '−')}°</span>
                <span className="text-muted-foreground">
                  {' '}
                  · peak {ev.rollMax.toFixed(0)}° · {ev.rollChain ? 'held' : 'one press'} at t {ev.rollAt.toFixed(2)} s
                </span>
              </div>
            )}
          </div>
          <div className="absolute top-1.5 right-2 flex items-center gap-3">
            <label className={cn('flex cursor-pointer items-center gap-1.5', TOUCH)}>
              <Caps>follow</Caps>
              <Switch size="sm" checked={follow} onCheckedChange={setFollow} data-testid="follow" />
            </label>
            <button type="button" className={cn('font-mono text-[11px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)} onClick={() => builtRef.current?.view.resetCamera()}>
              Reset view
            </button>
          </div>
          {(!ready || error) && (
            <div className="absolute inset-0 flex items-center justify-center bg-background/80" data-testid="scene-loading">
              <div className="border-l-2 border-l-primary bg-background px-4 py-2 font-mono text-[12px]">
                {error ? (
                  <span className="text-destructive">{error}</span>
                ) : progress ? (
                  <>
                    loading {progress.what} · {bytes(progress.received)} of {bytes(progress.total)}
                  </>
                ) : (
                  <>loading {preset.files.join(' + ')}…</>
                )}
              </div>
            </div>
          )}
          <p className="pointer-events-none absolute bottom-6 left-4 hidden font-mono text-[11px] text-muted-foreground min-[900px]:block">drag the duck to pull it · W S / ↑ ↓ vx · A D / ← → turn · X stop · Space pause</p>
          <Attribution meta={meta} />
          {narrow && <ViewTransport paused={paused} onPause={setPaused} speed={speed} onSpeed={setSpeed} onStep={stepOnce} onReset={() => restartNow()} />}
        </div>

        {!narrow && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-border px-4 py-2">
          <Transport paused={paused} onPause={setPaused} speed={speed} onSpeed={setSpeed} onStep={stepOnce} onReset={() => restartNow()} />
          <IconButton label="Walk through one control step" onClick={nextStage} disabled={!paused} testId="walkthrough">
            {stage === null ? 'walk through one step' : stage < STEPS.length - 1 ? `next: ${STEPS[stage + 1].name}` : 'next: run the step'}
          </IconButton>
          {stage !== null && (
            <p className="basis-full font-mono text-[11px] text-muted-foreground" data-testid="stage-text">
              <span className="text-primary">
                {stage + 1} · {STEPS[stage].name}
              </span>{' '}
              {STEPS[stage].text}
              {stage === 3 && `, ${decimation} × ${c.sim_dt * 1000} ms`}
            </p>
          )}
        </div>
        )}

        {!narrow && (
        <div className="grid border-t border-border min-[900px]:h-[44svh] min-[900px]:grid-cols-3 min-[900px]:grid-rows-[minmax(0,1fr)] min-[900px]:divide-x min-[900px]:divide-border max-[899px]:divide-y max-[899px]:divide-border [&>*]:min-[900px]:overflow-y-auto">
          {skillPanel}
          {commandPanel}
          <div className="max-[899px]:divide-y max-[899px]:divide-border">
            {shovePanel}
            {expPanel}
          </div>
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

function CommandSlider({ name, unit, range, value, onChange }: { name: string; unit: string; range: [number, number]; value: number; onChange: (v: number) => void }) {
  const [lo, hi] = range
  return (
    <div className="grid grid-cols-[5.2rem_1fr_4.4rem] items-center gap-x-2 py-1" onDoubleClick={() => onChange(0)} title="double-click: back to 0">
      <span className="truncate text-[12px] text-foreground">{name}</span>
      <Slider value={[value]} min={lo} max={hi} step={(hi - lo) / 100} onValueChange={(v) => onChange(Math.round(v[0] * 1000) / 1000)} aria-label={name} data-command={name} />
      <span className="text-right font-mono text-[11px] text-foreground tabular-nums">
        {num(value, 3)} <span className="text-muted-foreground">{unit}</span>
      </span>
    </div>
  )
}

// Short chip labels, so the chip grid reads at a glance; the full title is the chip's tooltip and
// the line under the grid. A preset with no entry shows its full title.
const CHIP: Record<string, string> = {
  walk: 'Walk',
  alpha: 'Alpha walk',
  sit: 'Sit',
  pick: 'Pick',
  kick_left: 'Kick L',
  kick_right: 'Kick R',
  roulade: 'Roulade',
  roller: 'Skates',
  crouch: 'Crouch',
}

function SkillPanel({
  presets,
  preset,
  onPick,
  onTrigger,
  snap,
  disabled,
}: {
  presets: SkillPreset[]
  preset: SkillPreset
  onPick: (key: string) => void
  onTrigger: (key: string, chain?: number) => void
  snap: Frame['snap']
  disabled: boolean
}) {
  const sk = snap?.skill ?? null
  return (
    <Panel title="Skill" aside={<span className="font-mono text-[10px] text-muted-foreground">skills.py · README Skills table</span>} testId="panel-skill">
      <div role="radiogroup" aria-label="Skill" className="grid grid-cols-3 border-t border-l border-border">
        {presets.map((p) => {
          const on = p.key === preset.key
          return (
            <button
              key={p.key}
              type="button"
              role="radio"
              aria-checked={on}
              title={p.title}
              data-skill={p.key}
              onClick={() => onPick(p.key)}
              className={cn('truncate border-r border-b border-l-2 border-border border-l-transparent px-1.5 py-1 text-left text-[11.5px] leading-tight', TOUCH, on ? 'border-l-primary bg-card text-foreground' : 'text-muted-foreground hover:text-foreground')}
            >
              {CHIP[p.key] ?? p.title}
            </button>
          )
        })}
      </div>
      <p className="mt-2 truncate text-[12px] text-foreground" data-testid="skill-title">
        {preset.title}
      </p>
      {/* the selected skill's buttons sit right under the chips, above any explanation */}
      <div className="mt-1.5 flex min-h-7 flex-wrap items-center gap-1.5" data-testid="skill-triggers">
        {preset.keys.length > 0 ? (
          preset.keys.flatMap((k) =>
            k === 'roulade'
              ? preset.chains.map((ch) => (
                  <IconButton key={`${k}${ch}`} label={ch ? 'Roulade, button held (a second window chains)' : 'Roulade, one press'} onClick={() => onTrigger(k, ch)} disabled={disabled} testId={`trigger-${k}-${ch ? 'hold' : 'press'}`} className="border-primary text-primary">
                    {ch ? 'roll · hold' : 'roll · press'}
                  </IconButton>
                ))
              : [
                  <IconButton key={k} label={`Trigger ${k.replace('_', ' ')}`} onClick={() => onTrigger(k)} disabled={disabled} testId={`trigger-${k}`} className="border-primary text-primary">
                    {preset.key === 'crouch' && k === 'ground_pick' ? 'crouch' : KEY_LABEL[k]}
                  </IconButton>,
                ],
          )
        ) : (
          <span className="text-[11.5px] text-muted-foreground">no button: steer it from Command</span>
        )}
      </div>
      <p className="mt-1.5 truncate font-mono text-[10.5px] text-muted-foreground" data-testid="skill-state">
        {sk ? (
          <>
            policy slot <span className="text-foreground">{sk.policy}</span>
            {sk.behavior && ` · ${sk.behavior} ${sk.timeLeft.toFixed(2)} s left${sk.chainsLeft ? ` · ${sk.chainsLeft} chain left` : ''}`}
            {sk.groundPick && ` · phase ${sk.groundPickPhase.toFixed(2)}`}
            {sk.sitMode && ' · seated'}
            {sk.sitRiseLeft !== null && ` · rising ${sk.sitRiseLeft.toFixed(2)} s`}
          </>
        ) : (
          '—'
        )}
      </p>
      <p className="mt-0.5 line-clamp-2 text-[11.5px] leading-snug text-foreground" title={`README measured: ${preset.readme_measured}`} data-testid="skill-line">
        <span className="font-mono text-[10px] text-muted-foreground uppercase">README measured:</span> {preset.readme_measured}
      </p>
      <details className="group mt-1" data-testid="skill-details">
        <summary className={cn('cursor-pointer list-none font-mono text-[10.5px] uppercase tracking-[var(--rfs-tracking)] text-muted-foreground hover:text-foreground', TOUCH)}>
          <span className="group-open:hidden">+ details</span>
          <span className="hidden group-open:inline">− details</span>
        </summary>
        <div className="mt-1 space-y-1 text-[11.5px] leading-snug" data-testid="skill-card">
          <Caps>{preset.readme_row}</Caps>
          <p className="text-muted-foreground">
            <span className="font-mono text-[10px] uppercase">README command:</span> {preset.readme_command}
          </p>
          <p className="text-foreground">
            <span className="font-mono text-[10px] text-muted-foreground uppercase">README measured:</span> {preset.readme_measured}
          </p>
          <p className="font-mono text-[10.5px] text-muted-foreground">nets: {preset.files.join(' · ')}</p>
          <p className="font-mono text-[10.5px] text-muted-foreground">{preset.timing.join(' · ')}</p>
          <p className="font-mono text-[10.5px] text-muted-foreground">skills.py check: {preset.criterion}</p>
        </div>
      </details>
    </Panel>
  )
}

function ExperimentsPanel({ groups, expIdx, onPick, meta, preset }: { groups: { exp: string; items: { e: MicroExperiment; i: number }[] }[]; expIdx: number; onPick: (i: number) => void; meta: MicroMeta; preset: SkillPreset }) {
  const sel = meta.experiments[expIdx]
  const quote = meta.readme[sel.readme]
  return (
    <Panel title="Experiments" aside={<span className="font-mono text-[10px] text-muted-foreground">one at a time · a change restarts</span>} testId="panel-exp">
      <div className="space-y-1">
        {groups.map((g) => (
          <div key={g.exp} className="grid grid-cols-[2rem_1fr] items-start gap-x-2">
            <span className="pt-1 font-mono text-[10px] text-muted-foreground">{g.exp}</span>
            <div className="flex flex-wrap gap-1">
              {g.items.map(({ e, i }) => {
                const on = i === expIdx
                const off = preset.scene !== 'default' && needsBacklash(meta.control, e)
                return (
                  <button
                    key={i}
                    type="button"
                    role="radio"
                    aria-checked={on}
                    disabled={off}
                    title={off ? `needs the backlash robot; the ${preset.scene} scene has none` : e.name}
                    data-exp={e.name}
                    onClick={() => onPick(i)}
                    className={cn('border border-l-2 border-border px-1.5 py-0.5 text-[11.5px]', TOUCH, on ? 'border-l-primary bg-card text-foreground' : 'border-l-border text-muted-foreground hover:text-foreground', off && 'cursor-not-allowed opacity-40')}
                  >
                    {e.name}
                  </button>
                )
              })}
            </div>
          </div>
        ))}
      </div>
      <p className="mt-2 text-[11px] leading-snug text-muted-foreground" data-testid="exp-quote">
        {quote ? `README: ${quote}` : null}
      </p>
      {sel.config.mode === 'as_trained' && (
        <p className="mt-1 text-[11px] leading-snug text-muted-foreground">The README measured as_trained on velstand’s training robot and its colliding geoms; the lab runs the ground-contact robot with backlash, so this is that setup without the extra collisions.</p>
      )}
      <p className="mt-1 text-[10.5px] leading-snug text-muted-foreground">
        README runs: {meta.protocol.seeds} seeds, {meta.protocol.seconds} s, stand {meta.protocol.stand_s} s, speed from t {meta.protocol.measure_from_s} s.
      </p>
    </Panel>
  )
}
