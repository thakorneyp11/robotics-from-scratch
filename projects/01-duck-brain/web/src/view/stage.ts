// The 3D stage every Duck Lab view shares: renderer, Z-up camera with orbit controls, soft
// lights, and the floor (BG plane + FLOOR_LINE hairline grid, as common/scene.py draws it).
// Sized by a ResizeObserver on its host element, so it follows the panel layout, not the window.
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'

import { rfsColor } from '@/lib/theme'

export class Stage {
  readonly renderer: THREE.WebGLRenderer
  readonly scene = new THREE.Scene()
  readonly camera: THREE.PerspectiveCamera
  readonly controls: OrbitControls
  readonly host: HTMLElement
  private readonly owned: { dispose(): void }[] = []
  private readonly resize: ResizeObserver
  private onFrame: ((dt: number) => void) | null = null
  private raf = 0
  private last = 0
  width = 1
  height = 1
  onResize: (() => void) | null = null

  constructor(host: HTMLElement) {
    this.host = host
    this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.domElement.style.display = 'block'
    this.renderer.domElement.style.touchAction = 'none'
    host.appendChild(this.renderer.domElement)

    const bg = new THREE.Color(rfsColor('bg'))
    const fg = new THREE.Color(rfsColor('fg'))
    this.scene.background = bg
    // soft: a sky/ground hemisphere and one key light from the front-left, above
    this.scene.add(new THREE.HemisphereLight(fg, bg, 2.2))
    const key = new THREE.DirectionalLight(fg, 1.6)
    key.position.set(1.2, 0.9, 2.0)
    this.scene.add(key)
    const rim = new THREE.DirectionalLight(fg, 0.5)
    rim.position.set(-1.5, -0.6, 0.8)
    this.scene.add(rim)

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.MeshBasicMaterial({ color: bg }))
    const grid = new THREE.GridHelper(8, 80, new THREE.Color(rfsColor('floor-line')), new THREE.Color(rfsColor('floor-line')))
    grid.rotation.x = Math.PI / 2 // GridHelper lies in XZ; MuJoCo is Z-up
    grid.position.z = 1e-4 // above the plane: no z-fighting
    floor.add(grid)
    this.scene.add(floor)
    this.owned.push(floor.geometry, floor.material, grid.geometry, grid.material as THREE.Material)

    this.camera = new THREE.PerspectiveCamera(30, 1, 0.02, 30)
    this.camera.up.set(0, 0, 1) // MuJoCo is Z-up
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.12
    this.controls.maxPolarAngle = Math.PI * 0.495 // stay above the floor
    this.controls.minDistance = 0.15
    this.controls.maxDistance = 4

    this.resize = new ResizeObserver(() => this.fit())
    this.resize.observe(host)
    this.fit()
  }

  private fit(): void {
    const w = Math.max(1, this.host.clientWidth)
    const h = Math.max(1, this.host.clientHeight)
    if (w === this.width && h === this.height) return
    this.width = w
    this.height = h
    this.renderer.setSize(w, h)
    this.camera.aspect = w / h
    this.camera.updateProjectionMatrix()
    this.onResize?.()
  }

  /** Start the render loop; `frame(dt)` runs before each render. */
  start(frame: (dt: number) => void): void {
    this.onFrame = frame
    this.last = performance.now()
    const tick = (now: number) => {
      this.raf = requestAnimationFrame(tick)
      const dt = Math.min((now - this.last) / 1000, 0.1)
      this.last = now
      this.controls.update()
      this.onFrame?.(dt)
      this.renderer.render(this.scene, this.camera)
    }
    this.raf = requestAnimationFrame(tick)
  }

  /** Screen position (CSS px, relative to the host) of a world point; null if behind the camera. */
  project(p: THREE.Vector3): { x: number; y: number } | null {
    const v = p.clone().project(this.camera)
    if (v.z > 1) return null
    return { x: ((v.x + 1) / 2) * this.width, y: ((1 - v.y) / 2) * this.height }
  }

  dispose(): void {
    cancelAnimationFrame(this.raf)
    this.resize.disconnect()
    this.controls.dispose()
    for (const o of this.owned) o.dispose()
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}
