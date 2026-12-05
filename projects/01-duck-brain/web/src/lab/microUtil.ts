// Helpers for the Microduck's Walk mode (kept out of .tsx files for fast refresh): the full option
// set a skill + experiment runs with, the command schedules, and the lab's UI bounds.
import type { MicroControlMeta, MicroExperiment, SkillPreset } from '@/sim/meta'
import { defaultOptions, type MicroOptions, optionsFromConfig } from '@/sim/microduckSim'

/** The slider ranges. meta.json has no command ranges (the policies' sampler isn't quoted), so
 *  these are the lab's own bounds, labelled as such on screen. Index = command slot. */
export function uiBounds(rollers: boolean): [number, number][] {
  const vx = rollers ? 0.8 : 0.4
  return [
    [-vx, vx], // vx, m/s
    [-0.3, 0.3], // vy, m/s
    [-1, 1], // yaw rate, rad/s
    [-0.5, 0.5], // neck pitch, rad
    [-0.5, 0.5], // head pitch
    [-0.5, 0.5], // head yaw
    [-0.5, 0.5], // head roll
    [-0.03, 0.03], // body x, m
    [-0.03, 0.03], // body y
    [-0.03, 0.03], // body z
    [-0.3, 0.3], // body roll, rad
    [-0.3, 0.3], // body pitch
    [-0.3, 0.3], // body yaw
  ]
}

// velstand's upright test (experiments.py:128 RECOVERED_TILT, RECOVERED_Z; README "gets_up"), and
// the shove table's "past 70 deg" column (experiments.py shove_table): the lab's "down" tag.
export const DOWN_TILT = 70
export const UP_TILT = 25
export const UP_Z = 0.09

// skills.py: the roller's joystick vx is slew-limited at 1 m/s^2 (robotd); see the roller card
export const ROLLER_VX_ACCEL = 1.0

// the kick row's window: README "rolls 2.93 / 2.82 m in 4.5 s" (skills.py runs t + 4.5 s)
export const BALL_WINDOW_S = 4.5

/** Every option, from defaults: the skill's Config (skills.py) and then the experiment's kwargs.
 *  Always the full set, because MicroduckSim.reset merges into the previous options. */
export function optionsFor(c: MicroControlMeta, preset: SkillPreset, exp: MicroExperiment): MicroOptions {
  const refScale = (c.modes.reference as { action_scale: number }).action_scale
  return {
    ...defaultOptions(c),
    groundPickPeriod: preset.ground_pick_period,
    behaviorS: { ...preset.behavior_s },
    sitRiseS: preset.sit_rise_s,
    chain: 0,
    // an explicit scale beats the mode's: only the roller's 0.8 is set, so as_deployed keeps its 0.9
    actionScale: preset.action_scale !== refScale ? preset.action_scale : null,
    ...optionsFromConfig(exp.config, c),
  }
}

/** Experiments the skill's scene can run: backlash (and as_trained, which turns it on) exist
 *  only for the default scene. */
export function needsBacklash(c: MicroControlMeta, exp: MicroExperiment): boolean {
  const cfg = exp.config
  if (cfg.backlash === true) return true
  const mode = cfg.mode as string | undefined
  return !!mode && (c.modes[mode] as { backlash: boolean }).backlash
}

/** The README protocol: zero until `stand` s, then vx (experiments.py). */
export function presetSchedule(stand: number, vx: number) {
  return (t: number, c: Float64Array): void => {
    c.fill(0)
    if (t >= stand) c[0] = vx
  }
}

const SLEW_TICK = 0.02 // skills.schedule's table step, s

/** The sliders' joystick; with `vxAccel`, vx is slew-limited towards the slider as skills.schedule
 *  does it: per 20 ms tick i (t = i·dt), prev += clip(target − prev, ±accel·dt), from 0 at t = 0.
 *  Called at every control step (twice at t = 0: reset and the first step; idempotent). */
export function joystickSchedule(target: () => number[], vxAccel: number | null) {
  let prev = 0
  let done = 0 // ticks applied
  return (t: number, c: Float64Array): void => {
    const want = target()
    c.set(want)
    if (!vxAccel) return
    if (t === 0) {
      prev = 0
      done = 0
    }
    const step = vxAccel * SLEW_TICK
    for (const tick = Math.round(t / SLEW_TICK); done <= tick; done++) prev += Math.min(step, Math.max(-step, want[0] - prev))
    c[0] = prev
  }
}
