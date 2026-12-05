// Spike: Open Duck Mini v2 in MuJoCo WASM, ctrl held at home, stepped in real time, drawn with three.js.
import type { MjModel } from '@mujoco/mujoco'
import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'

import { Button } from '@/components/ui/button'
import { rfsColor } from '@/lib/theme'
import { fetchScene, getMujoco, loadModel, type Mujoco, writeScene } from '@/sim/mujoco'
import { type DuckState, initOpenDuck, OPEN_DUCK_ROOT, OPEN_DUCK_SCENE, SIM_DT, stepHome } from '@/sim/openDuck'

import { buildGeoms } from './geoms'

const SCENE_URL = `${import.meta.env.BASE_URL}assets/open`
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
  const pausedRef = useRef(false) // read by the rAF loop
  const [stats, setStats] = useState<SpikeStats>({
    status: 'loading', simTime: 0, baseZ: 0, upZ: 0, stepUsBench: NaN, stepsPerFrame: 0,
  })

  useEffect(() => {
    const el = host.current
    if (!el) return
    let cancelled = false
    let raf = 0
    let cleanup = () => {}

    ;(async () => {
      const mj = await getMujoco()
      const files = await fetchScene(SCENE_URL)
      if (cancelled) return
      writeScene(mj, OPEN_DUCK_ROOT, files)
      const model = loadModel(mj, OPEN_DUCK_ROOT, OPEN_DUCK_SCENE)
      const stepUsBench = benchStep(mj, model)
      let duck: DuckState = initOpenDuck(mj, model)

      const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
      renderer.setPixelRatio(window.devicePixelRatio)
      renderer.setSize(el.clientWidth, el.clientHeight)
      el.appendChild(renderer.domElement)

      const scene = new THREE.Scene()
      scene.background = new THREE.Color(rfsColor('bg'))
      const light = new THREE.Color(rfsColor('fg'))
      scene.add(new THREE.HemisphereLight(light, new THREE.Color(rfsColor('bg')), 1.6))
      const sun = new THREE.DirectionalLight(light, 1.8)
      sun.position.set(0.6, -0.8, 1.6)
      scene.add(sun)

      const camera = new THREE.PerspectiveCamera(35, el.clientWidth / el.clientHeight, 0.05, 50)
      camera.up.set(0, 0, 1) // MuJoCo is Z-up
      camera.position.set(0.75, -0.95, 0.5)
      const controls = new OrbitControls(camera, renderer.domElement)
      controls.target.set(0, 0, 0.12)
      controls.update()

      const view = buildGeoms(mj, model, {
        body: rfsColor('fg'),
        floor: rfsColor('bg'),
        floorLine: rfsColor('floor-line'),
      })
      scene.add(view.group)

      resetRef.current = () => {
        duck.data.delete()
        duck = initOpenDuck(mj, model)
      }

      const onResize = () => {
        renderer.setSize(el.clientWidth, el.clientHeight)
        camera.aspect = el.clientWidth / el.clientHeight
        camera.updateProjectionMatrix()
      }
      window.addEventListener('resize', onResize)

      let acc = 0
      let last = performance.now()
      let frame = 0
      const tick = (now: number) => {
        raf = requestAnimationFrame(tick)
        acc += Math.min((now - last) / 1000, 0.1)
        last = now
        let n = Math.min(Math.floor(acc / SIM_DT), MAX_STEPS_PER_FRAME)
        if (pausedRef.current) n = 0
        acc = pausedRef.current ? 0 : acc - Math.floor(acc / SIM_DT) * SIM_DT
        if (n > 0) stepHome(mj, duck, n)
        view.sync(duck.data)
        renderer.render(scene, camera)

        if (++frame % 10 === 0) {
          const q = duck.data.qpos as Float64Array
          const s: SpikeStats = {
            status: 'running',
            simTime: duck.data.time,
            baseZ: q[2],
            upZ: 1 - 2 * (q[4] * q[4] + q[5] * q[5]),
            stepUsBench,
            stepsPerFrame: n,
          }
          window.__spike = s
          setStats(s)
        }
      }
      raf = requestAnimationFrame(tick)

      cleanup = () => {
        cancelAnimationFrame(raf)
        window.removeEventListener('resize', onResize)
        controls.dispose()
        view.dispose()
        renderer.dispose()
        renderer.domElement.remove()
        duck.data.delete()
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
      <div ref={host} className="min-h-0 flex-1" />
    </div>
  )
}
