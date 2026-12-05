// Dissect mode's 3D view: the duck at its home pose (physics paused), exploded along its
// kinematic tree on demand, with hover / click picking per body, sensor glyphs and labels.
import type { MjData, MjModel } from '@mujoco/mujoco'
import * as THREE from 'three'

import { rfsColor } from '@/lib/theme'
import type { DuckMeta } from '@/sim/meta'
import type { Mujoco } from '@/sim/mujoco'

import { BodyTree } from './bodies'
import { LabelLayer, type LabelSpec } from './labels'
import { type OverlayKind, Overlays } from './overlays'
import type { Stage } from './stage'

export interface DissectCallbacks {
  onHover(body: number | null): void
  onSelect(body: number | null): void
}

export type OverlayState = Record<OverlayKind | 'labels', boolean>

const VIEW_DIR = new THREE.Vector3(0.78, -0.55, 0.34).normalize() // 3/4 front-left, slightly above
const CLICK_PX = 5 // pointer travel below this is a click, above it an orbit drag
const NARROW_PX = 640 // below this width only the IMU, feet and selected-joint labels show
const LABEL_TOP = 44 // px kept clear for the corner caption and the Reset view button
const NARROW_FRAME = 1.35 // narrow views frame the duck looser: a gutter for each label column

function humanJoint(name: string): string {
  return name.replace(/_/g, ' ')
}

export class DissectView {
  private readonly stage: Stage
  private readonly tree: BodyTree
  private readonly overlays: Overlays
  private readonly labels: LabelLayer
  private readonly cb: DissectCallbacks
  private readonly ray = new THREE.Raycaster()
  private readonly pickable = new Set<number>()
  private readonly colours: { light: string; selected: string }
  private readonly micro: boolean
  private readonly feetSensed: boolean
  private target = 0 // explode target, 0..1
  private hover: number | null = null
  private selected: number | null = null
  private overlayState: OverlayState = { imu: true, axes: true, feet: true, labels: true }
  private autoFrame = true
  private frame0 = { centre: new THREE.Vector3(), radius: 0.2 }
  private frame1 = { centre: new THREE.Vector3(), radius: 0.3 }
  private down: { x: number; y: number } | null = null
  private pointer: { x: number; y: number } | null = null
  private pointerMoved = false
  private settled = false
  private readonly listeners: [string, EventListener][] = []

  constructor(
    stage: Stage,
    labelHost: HTMLElement,
    mj: Mujoco,
    model: MjModel,
    data: MjData,
    meta: DuckMeta,
    cb: DissectCallbacks,
  ) {
    this.stage = stage
    this.cb = cb
    this.micro = meta.duck === 'micro'
    this.feetSensed = !!meta.feet_sensed
    this.colours = { light: rfsColor('fg'), selected: rfsColor('accent') }
    this.tree = new BodyTree(mj, model, { dark: rfsColor('dim'), light: rfsColor('fg'), selected: rfsColor('accent') }, meta.visual_groups)
    stage.scene.add(this.tree.root)
    this.tree.sync(data)
    this.tree.computeExplode()
    for (const b of meta.bodies) if (b.group) this.pickable.add(b.id)

    // framing: the bounding sphere assembled and fully exploded
    const sphere = (k: number) => {
      this.tree.setExplode(k)
      const s = this.tree.bounds().getBoundingSphere(new THREE.Sphere())
      return { centre: s.center.clone(), radius: s.radius }
    }
    this.frame1 = sphere(1)
    this.frame0 = sphere(0)

    this.overlays = new Overlays(this.tree, meta, { fg: rfsColor('fg'), muted: rfsColor('muted'), accent: rfsColor('accent') })
    this.labels = new LabelLayer(labelHost)
    this.refreshLabels()

    const el = stage.renderer.domElement
    const on = (type: string, fn: EventListener) => {
      el.addEventListener(type, fn)
      this.listeners.push([type, fn])
    }
    on('pointerdown', (e) => {
      const p = e as PointerEvent
      this.down = { x: p.offsetX, y: p.offsetY }
    })
    on('pointerup', (e) => {
      const p = e as PointerEvent
      if (this.down && Math.hypot(p.offsetX - this.down.x, p.offsetY - this.down.y) < CLICK_PX) {
        this.cb.onSelect(this.pick(p.offsetX, p.offsetY))
      }
      this.down = null
    })
    on('pointermove', (e) => {
      const p = e as PointerEvent
      this.pointer = { x: p.offsetX, y: p.offsetY }
      this.pointerMoved = true
    })
    on('pointerleave', () => {
      this.pointer = null
      this.pointerMoved = true
    })
    const onStart = () => {
      this.autoFrame = false
    }
    stage.controls.addEventListener('start', onStart)
    this.listeners.push(['controls-start', onStart as EventListener])

    this.placeCamera(0, true)
    stage.onResize = () => {
      if (this.autoFrame) this.placeCamera(this.tree.explode, true)
      this.refreshLabels()
    }
    stage.start((dt) => this.frame(dt))
  }

  /** Point the camera at the duck from the default 3/4 front view, framed for explode k. */
  private placeCamera(k: number, snap: boolean): void {
    const c = this.frame0.centre.clone().lerp(this.frame1.centre, k)
    const r = this.frame0.radius + (this.frame1.radius - this.frame0.radius) * k
    const cam = this.stage.camera
    const vfov = THREE.MathUtils.degToRad(cam.fov)
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * cam.aspect)
    const loose = this.stage.width < NARROW_PX && this.overlayState.labels ? NARROW_FRAME : 1
    const dist = (r * 1.08 * loose) / Math.sin(Math.min(vfov, hfov) / 2)
    const pos = c.clone().addScaledVector(VIEW_DIR, dist)
    if (snap) {
      cam.position.copy(pos)
      this.stage.controls.target.copy(c)
    } else {
      cam.position.lerp(pos, 0.2)
      this.stage.controls.target.lerp(c, 0.2)
    }
  }

  resetCamera(): void {
    this.autoFrame = true
    this.placeCamera(this.target, true)
  }

  private pick(x: number, y: number): number | null {
    const ndc = new THREE.Vector2((x / this.stage.width) * 2 - 1, -(y / this.stage.height) * 2 + 1)
    this.ray.setFromCamera(ndc, this.stage.camera)
    for (const hit of this.ray.intersectObjects(this.tree.meshes(), false)) {
      const b = hit.object.userData.body as number
      if (this.pickable.has(b) && hit.object.parent?.visible !== false) return b
    }
    return null
  }

  private frame(dt: number): void {
    const k = this.tree.explode
    if (Math.abs(this.target - k) > 1e-4) {
      this.tree.setExplode(k + (this.target - k) * (1 - Math.exp(-dt * 9)))
      this.settled = false
    } else if (k !== this.target) {
      this.tree.setExplode(this.target)
    } else {
      this.settled = true
    }
    if (this.autoFrame) this.placeCamera(this.tree.explode, false)

    // hover: re-pick only when the pointer or the parts moved (the Microduck's meshes are large)
    const moved = this.pointerMoved || !this.settled
    this.pointerMoved = false
    const h = moved ? (this.pointer && !this.down ? this.pick(this.pointer.x, this.pointer.y) : null) : this.hover
    if (h !== this.hover) {
      this.setHover(h)
      this.stage.renderer.domElement.style.cursor = h !== null ? 'pointer' : ''
      this.cb.onHover(h)
    }

    if (this.overlayState.labels) {
      this.stage.scene.updateMatrixWorld()
      const pts = new Map<string, { x: number; y: number } | null>()
      for (const a of this.overlays.anchors) {
        pts.set(a.id, this.stage.project(a.obj.getWorldPosition(new THREE.Vector3())))
      }
      this.labels.layout(pts, this.stage.width, this.stage.height, this.screenSpan())
    }
  }

  /** The duck's horizontal extent on screen: its bounding box's eight corners, projected. */
  private screenSpan(): { minX: number; maxX: number } {
    const b = this.tree.bounds()
    let minX = Infinity
    let maxX = -Infinity
    for (let i = 0; i < 8; i++) {
      const c = new THREE.Vector3(i & 1 ? b.max.x : b.min.x, i & 2 ? b.max.y : b.min.y, i & 4 ? b.max.z : b.min.z)
      const p = this.stage.project(c)
      if (!p) continue
      minX = Math.min(minX, p.x)
      maxX = Math.max(maxX, p.x)
    }
    return { minX, maxX }
  }

  /** True once the explode animation has reached its target. */
  get idle(): boolean {
    return this.settled
  }

  setExplode(k: number): void {
    this.target = Math.min(1, Math.max(0, k))
  }

  /** Highlight body `h` (from the 3D pointer or from the parts list). */
  setHover(h: number | null): void {
    if (h === this.hover) return
    if (this.hover !== null && this.hover !== this.selected) this.tree.setState(this.hover, 'idle', this.colours)
    if (h !== null && h !== this.selected) this.tree.setState(h, 'hover', this.colours)
    this.hover = h
  }

  setSelected(body: number | null): void {
    if (this.selected !== null) this.tree.setState(this.selected, this.selected === this.hover ? 'hover' : 'idle', this.colours)
    this.selected = body
    if (body !== null) this.tree.setState(body, 'selected', this.colours)
    this.overlays.setSelected(body)
    this.refreshLabels()
  }

  setOverlays(s: OverlayState): void {
    this.overlayState = s
    for (const kind of ['imu', 'axes', 'feet'] as const) this.overlays.setVisible(kind, s[kind])
    this.refreshLabels()
  }

  private refreshLabels(): void {
    const s = this.overlayState
    const narrow = this.stage.width < NARROW_PX
    // short names on the view; the side panel's "What it senses" carries the detail
    this.labels.setBounds({ top: LABEL_TOP, bottom: this.micro ? (narrow ? 34 : 22) : 10 })
    const specs: LabelSpec[] = []
    if (s.labels) {
      for (const a of this.overlays.anchors) {
        const sel = a.body === this.selected
        if (a.kind === 'imu' && s.imu) specs.push({ id: a.id, text: a.id === 'imu' ? 'IMU' : narrow ? 'Head IMU' : 'Head IMU · not observed', tone: 'fg', leader: true })
        if (a.kind === 'axis' && s.imu && !narrow) specs.push({ id: a.id, text: a.text, tone: 'muted', leader: false })
        if (a.kind === 'foot' && s.feet) specs.push({ id: a.id, text: this.footText(a.id, narrow), tone: 'fg', leader: true })
        if (a.kind === 'joint' && s.axes && (!narrow || sel)) {
          specs.push({ id: a.id, text: humanJoint(a.text), tone: sel ? 'accent' : 'muted', leader: true })
        }
      }
    }
    this.labels.set(specs)
    if (!s.labels) this.labels.layout(new Map(), this.stage.width, this.stage.height)
  }

  /** "Foot switch · L" where the policy reads one, "Foot contact L · sim only" where it doesn't. */
  private footText(id: string, narrow: boolean): string {
    const side = id.endsWith('left') ? 'L' : 'R'
    if (narrow) return `Foot ${side}`
    return this.feetSensed ? `Foot switch · ${side}` : `Foot contact ${side} · sim only`
  }

  dispose(): void {
    this.stage.onResize = null
    const el = this.stage.renderer.domElement
    for (const [type, fn] of this.listeners) {
      if (type === 'controls-start') this.stage.controls.removeEventListener('start', fn as () => void)
      else el.removeEventListener(type, fn)
    }
    this.labels.dispose()
    this.overlays.dispose()
    this.tree.dispose()
  }
}
