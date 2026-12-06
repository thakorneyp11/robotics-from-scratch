// Spike (dev only, #spike): Open Duck Mini v2 in MuJoCo WASM, ctrl held at home, stepped in real
// time, drawn with three.js.
import type { MjModel } from '@mujoco/mujoco'
import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { rfsColor } from '@/lib/theme'
import { loadDuck } from '@/sim/assets'
import { getMujoco, loadModel, type Mujoco } from '@/sim/mujoco'
import { type DuckState, initOpenDuck, SIM_DT, stepHome } from '@/sim/openDuck'
import { BodyTree } from '@/view/bodies'
import { Stage } from '@/view/stage'

const MAX_STEPS_PER_FRAME = 50 // 100 ms of sim time: a stalled tab slows down instead of spiralling

export interface SpikeStats {
  status: 'loading' | 'running' | 'error'
  error?: string
  simTime: number
  baseZ: number
  upZ: number
  stepUsBench: number
  stepsPerFrame: number
}

declare global {
  interface Window {
    __spike?: SpikeStats // read by the headless screenshot check
  }
}

/** Mean µs per mj_step over one 2000-step batch on a scratch MjData. A single timer pair:
 *  browsers coarsen performance.now() (about 0.1 ms without cross-origin isolation),
 *  so per-frame timing of a few steps only measures the clock's quantum. */
function benchStep(mj: Mujoco, model: MjModel): number {
  const s = initOpenDuck(mj, model)
  stepHome(mj, s, 100)
  const n = 2000
  const t = performance.now()
  stepHome(mj, s, n)
  const us = ((performance.now() - t) / n) * 1000
  s.data.delete()
  return us
}

export default function Spike() {
  const host = useRef<HTMLDivElement>(null)
  const resetRef = useRef<() => void>(() => {})
  const [paused, setPaused] = useState(false)
  const pausedRef = useRef(false) // read by the render loop
  const [stats, setStats] = useState<SpikeStats>({
    status: 'loading', simTime: 0, baseZ: 0, upZ: 0, stepUsBench: NaN, stepsPerFrame: 0,
  })

  useEffect(() => {
    const el = host.current
    if (!el) return
    let cancelled = false
    let cleanup = () => {}

    ;(async () => {
      const mj = await getMujoco()
      const duck = await loadDuck(mj, 'open')
      if (cancelled) return
      const model = loadModel(mj, duck.root, duck.entry)
      const stepUsBench = benchStep(mj, model)
      let duckState: DuckState = initOpenDuck(mj, model)

      const stage = new Stage(el)
      stage.camera.position.set(0.75, -0.95, 0.5)
      stage.controls.target.set(0, 0, 0.12)
      const colours = { dark: rfsColor('dim'), light: rfsColor('fg'), selected: rfsColor('accent') }
      const view = new BodyTree(mj, model, colours, duck.meta.visual_groups)
      stage.scene.add(view.root)

      resetRef.current = () => {
        duckState.data.delete()
        duckState = initOpenDuck(mj, model)
      }

      let acc = 0
      let frame = 0
      stage.start((dt) => {
        acc += dt
        let n = Math.min(Math.floor(acc / SIM_DT), MAX_STEPS_PER_FRAME)
        if (pausedRef.current) n = 0
        acc = pausedRef.current ? 0 : acc - Math.floor(acc / SIM_DT) * SIM_DT
        if (n > 0) stepHome(mj, duckState, n)
        view.sync(duckState.data)

        if (++frame % 10 === 0) {
          const q = duckState.data.qpos as Float64Array
          const s: SpikeStats = {
            status: 'running',
            simTime: duckState.data.time,
            baseZ: q[2],
            upZ: 1 - 2 * (q[4] * q[4] + q[5] * q[5]),
            stepUsBench,
            stepsPerFrame: n,
          }
          window.__spike = s
          setStats(s)
        }
      })

      cleanup = () => {
        view.dispose()
        stage.dispose()
        duckState.data.delete()
        model.delete()
      }
      if (cancelled) cleanup()
    })().catch((e: unknown) => {
      const s: SpikeStats = { status: 'error', error: String(e), simTime: 0, baseZ: 0, upZ: 0, stepUsBench: NaN, stepsPerFrame: 0 }
      window.__spike = s
      setStats(s)
    })

    return () => {
      cancelled = true
      cleanup()
    }
  }, [])

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-6 border-b border-border px-4 py-2 font-mono text-xs text-muted-foreground">
        <span className="uppercase tracking-widest">spike · open duck · wasm</span>
        {stats.status === 'error' ? (
          <span className="text-destructive">{stats.error}</span>
        ) : (
          <>
            <span>t <span className="text-foreground">{stats.simTime.toFixed(2)} s</span></span>
            <span>base z <span className="text-foreground">{stats.baseZ.toFixed(3)} m</span></span>
            <span>up.z <span className="text-foreground">{stats.upZ.toFixed(3)}</span></span>
            <span>mj_step (2000-step bench) <span className="text-foreground">{stats.stepUsBench.toFixed(1)} µs</span></span>
            <span>steps/frame <span className="text-foreground">{stats.stepsPerFrame}</span></span>
          </>
        )}
        <span className="ml-auto flex gap-2">
          <Button size="sm" variant="outline" onClick={() => {
              pausedRef.current = !pausedRef.current
              setPaused(pausedRef.current)
            }}
          >
            {paused ? 'Run' : 'Pause'}
          </Button>
          <Button size="sm" variant="outline" onClick={() => resetRef.current()}>
            Reset
          </Button>
        </span>
      </div>
      <div ref={host} className="relative min-h-0 flex-1" />
    </div>
  )
}
