// The 3D view of a running sim (Puppet and Walk): the duck posed from MjData every frame, an
// optional translucent ACCENT ghost at the target pose (forward kinematics on a second MjData),
// a camera that can follow the base, click-to-pick a part, and MuJoCo-viewer-style perturbation:
// drag on the duck to pull the grabbed point with a spring (the sim applies it via xfrc_applied);
// the held part is drawn in ACCENT while it is pulled.
import type { MjData, MjModel } from '@mujoco/mujoco'
import * as THREE from 'three'

import { rfsColor } from '@/lib/theme'
import type { DuckMeta } from '@/sim/meta'
import type { Mujoco } from '@/sim/mujoco'
import type { Perturb, PerturbState } from '@/sim/openDuckSim'

import { BodyTree } from './bodies'
import type { Stage } from './stage'

const VIEW_DIR = new THREE.Vector3(0.78, -0.55, 0.34).normalize() // 3/4 front-left, slightly above (as Dissect)
const CLICK_PX = 5
const FOLLOW_RATE = 3 // 1/s: how fast the camera catches up with the base

export interface LiveViewOptions {
  /** A click (no drag) on a part, or on empty space (null). */
  onPick?: (body: number | null) => void
  /** Drag on the duck = spring perturbation; called with the new perturbation or null on release. */
  onPerturb?: (p: Perturb | null) => void
  /** Framing: the duck's bounding sphere x this (1 = tight). */
  margin?: number
  /** Geom names drawn whatever their group (the ball of the kick scene). */
  alsoGeoms?: string[]
}

export class LiveView {
  readonly stage: Stage
  private readonly mj: Mujoco
  private readonly model: MjModel
  private readonly tree: BodyTree
  private readonly ghostTree: BodyTree
  private readonly ghostData: MjData
  private readonly opts: LiveViewOptions
  private readonly ray = new THREE.Raycaster()
  private readonly colours: { light: string; selected: string }
  private readonly line: THREE.Line
  private readonly dot: THREE.Mesh
  private readonly owned: { dispose(): void }[] = []
  private readonly listeners: [string, EventListener][] = []
  private readonly pickable = new Set<number>()
  private selected: number | null = null
  private follow = true
  private readonly base = new THREE.Vector3()
  private down: { x: number; y: number } | null = null
  private drag: { perturb: Perturb; plane: THREE.Plane } | null = null
  private framed = false

  constructor(stage: Stage, mj: Mujoco, model: MjModel, meta: DuckMeta, opts: LiveViewOptions = {}) {
    this.stage = stage
    this.mj = mj
    this.model = model
    this.opts = opts
    this.colours = { light: rfsColor('fg'), selected: rfsColor('accent') }
    const colours = { dark: rfsColor('dim'), light: rfsColor('fg'), selected: rfsColor('accent') }
    const floor = meta.bodies.filter((b) => b.group === null && !b.free).map((b) => b.id)
    const also = (opts.alsoGeoms ?? []).map((n) => mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM.value, n)).filter((g) => g >= 0)
    this.tree = new BodyTree(mj, model, colours, meta.visual_groups, floor, also)
    stage.scene.add(this.tree.root)
    this.ghostTree = new BodyTree(mj, model, colours, meta.visual_groups, floor)
    this.ghostTree.paint(rfsColor('accent'), 0.28)
    this.ghostTree.root.visible = false
    stage.scene.add(this.ghostTree.root)
    this.ghostData = new mj.MjData(model)
    for (const b of meta.bodies) if (b.group) this.pickable.add(b.id)

    // the drag line: grab point -> cursor target, drawn on top
    const lineMat = new THREE.LineBasicMaterial({ color: rfsColor('accent'), depthTest: false, transparent: true })
    this.line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), lineMat)
    this.line.renderOrder = 20
    this.line.visible = false
    this.line.frustumCulled = false
    const dotMat = new THREE.MeshBasicMaterial({ color: rfsColor('accent'), depthTest: false, transparent: true })
    this.dot = new THREE.Mesh(new THREE.SphereGeometry(0.005, 12, 8), dotMat)
    this.dot.renderOrder = 20
    this.dot.visible = false
    stage.scene.add(this.line, this.dot)
    this.owned.push(this.line.geometry, lineMat, this.dot.geometry, dotMat)

    const el = stage.renderer.domElement
    // capture: these run before OrbitControls' own listeners, so a grab can stop the orbit
    const on = (type: string, fn: EventListener) => {
      el.addEventListener(type, fn, { capture: true })
      this.listeners.push([type, fn])
    }
    on('pointerdown', (e) => this.pointerDown(e as PointerEvent))
    on('pointermove', (e) => this.pointerMove(e as PointerEvent))
    on('pointerup', (e) => this.pointerUp(e as PointerEvent))
    on('pointercancel', () => this.endDrag())
    on('pointerleave', () => this.endDrag())
    this.margin = opts.margin ?? 1.6
  }

  private margin: number

  private ndc(x: number, y: number): THREE.Vector2 {
    return new THREE.Vector2((x / this.stage.width) * 2 - 1, -(y / this.stage.height) * 2 + 1)
  }

  private hit(x: number, y: number): THREE.Intersection | null {
    this.ray.setFromCamera(this.ndc(x, y), this.stage.camera)
    for (const h of this.ray.intersectObjects(this.tree.meshes(), false)) {
      if (this.pickable.has(h.object.userData.body as number)) return h
    }
    return null
  }

  private pointerDown(e: PointerEvent): void {
    if (e.button !== 0) return
    this.down = { x: e.offsetX, y: e.offsetY }
    if (!this.opts.onPerturb) return
    const h = this.hit(e.offsetX, e.offsetY)
    if (!h) return
    const body = h.object.userData.body as number
    const node = this.tree.node(body)
    if (!node) return
    node.updateMatrixWorld()
    const local = h.point.clone().applyMatrix4(node.matrixWorld.clone().invert())
    const normal = this.stage.camera.getWorldDirection(new THREE.Vector3())
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, h.point)
    const perturb: Perturb = { body, local: [local.x, local.y, local.z], target: [h.point.x, h.point.y, h.point.z] }
    this.drag = { perturb, plane }
    this.tree.setState(body, 'selected', this.colours) // the held part lights up while it is pulled
    e.stopImmediatePropagation() // no orbit while pulling
    this.stage.controls.enabled = false
    this.stage.renderer.domElement.setPointerCapture(e.pointerId)
    this.stage.renderer.domElement.style.cursor = 'grabbing'
    this.opts.onPerturb(perturb)
  }

  private pointerMove(e: PointerEvent): void {
    if (this.drag) {
      this.ray.setFromCamera(this.ndc(e.offsetX, e.offsetY), this.stage.camera)
      const p = this.ray.ray.intersectPlane(this.drag.plane, new THREE.Vector3())
      if (p) this.drag.perturb.target = [p.x, p.y, Math.max(p.z, 0)]
      return
    }
    if (this.opts.onPerturb && !this.down) {
      this.stage.renderer.domElement.style.cursor = this.hit(e.offsetX, e.offsetY) ? 'grab' : ''
    }
  }

  private pointerUp(e: PointerEvent): void {
    const wasDrag = !!this.drag
    this.endDrag()
    if (this.down && !wasDrag && Math.hypot(e.offsetX - this.down.x, e.offsetY - this.down.y) < CLICK_PX && this.opts.onPick) {
      const h = this.hit(e.offsetX, e.offsetY)
      this.opts.onPick(h ? (h.object.userData.body as number) : null)
    }
    this.down = null
  }

  private endDrag(): void {
    if (!this.drag) return
    const body = this.drag.perturb.body
    this.drag = null
    if (body !== this.selected) this.tree.setState(body, 'idle', this.colours)
    this.stage.controls.enabled = true
    this.stage.renderer.domElement.style.cursor = ''
    this.opts.onPerturb?.(null)
  }

  get dragging(): boolean {
    return !!this.drag
  }

  /** Frame the duck at the next sync (after the sim's new state is drawn). */
  resetCamera(): void {
    this.framed = false
  }

  /** Frame the duck from the default 3/4 view: its bounding sphere x `margin`, as Dissect frames. */
  private frameNow(): void {
    const cam = this.stage.camera
    const s = this.tree.bounds().getBoundingSphere(new THREE.Sphere())
    const c = s.center.clone()
    const vfov = THREE.MathUtils.degToRad(cam.fov)
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * cam.aspect)
    const dist = (s.radius * this.margin) / Math.sin(Math.min(vfov, hfov) / 2)
    cam.position.copy(c).addScaledVector(VIEW_DIR, dist)
    this.stage.controls.target.copy(c)
  }

  /** Camera position and orbit target, world (for the headless checks). */
  cameraState(): { position: number[]; target: number[]; base: number[]; screen: { x: number; y: number } | null } {
    return {
      position: this.stage.camera.position.toArray(),
      target: this.stage.controls.target.toArray(),
      base: this.base.toArray(),
      screen: this.stage.project(this.base), // the base on screen, CSS px in the canvas
    }
  }

  setFollow(on: boolean): void {
    this.follow = on
  }

  /** Pose the duck from `data`; follow the base; draw the drag spring from the sim's state. */
  sync(data: MjData, dt: number, spring: PerturbState | null): void {
    this.tree.sync(data)
    const xpos = data.xpos as Float64Array
    this.base.set(xpos[3], xpos[4], xpos[5]) // body 1: the free-floating base
    if (!this.framed) {
      this.framed = true
      this.frameNow()
    } else if (this.follow) {
      const want = new THREE.Vector3(this.base.x, this.base.y, this.stage.controls.target.z)
      const delta = want.sub(this.stage.controls.target).multiplyScalar(1 - Math.exp(-dt * FOLLOW_RATE))
      this.stage.controls.target.add(delta)
      this.stage.camera.position.add(delta)
    }
    const showSpring = !!(this.drag && spring)
    this.line.visible = showSpring
    this.dot.visible = showSpring
    if (showSpring) {
      const t = this.drag!.perturb.target
      const pos = this.line.geometry.getAttribute('position') as THREE.BufferAttribute
      pos.setXYZ(0, spring!.point[0], spring!.point[1], spring!.point[2])
      pos.setXYZ(1, t[0], t[1], t[2])
      pos.needsUpdate = true
      this.line.geometry.computeBoundingSphere()
      this.dot.position.set(t[0], t[1], t[2])
    }
  }

  /** Show the ghost at `targets` (joint angles in meta.joints order) on the live base pose. */
  setGhost(visible: boolean, data?: MjData, qposadr?: ArrayLike<number>, targets?: ArrayLike<number>): void {
    this.ghostTree.root.visible = visible
    if (!visible || !data || !qposadr || !targets) return
    const src = data.qpos as Float64Array
    const gq = this.ghostData.qpos as Float64Array // re-read: views detach when the heap grows
    gq.set(src)
    for (let i = 0; i < targets.length; i++) gq[qposadr[i]] = targets[i]
    this.mj.mj_kinematics(this.model, this.ghostData)
    this.ghostTree.sync(this.ghostData)
  }

  setSelected(body: number | null): void {
    if (this.selected !== null) this.tree.setState(this.selected, 'idle', this.colours)
    this.selected = body
    if (body !== null) this.tree.setState(body, 'selected', this.colours)
  }

  dispose(): void {
    const el = this.stage.renderer.domElement
    for (const [type, fn] of this.listeners) el.removeEventListener(type, fn, { capture: true })
    this.stage.controls.enabled = true
    for (const o of this.owned) o.dispose()
    this.line.removeFromParent()
    this.dot.removeFromParent()
    this.tree.dispose()
    this.ghostTree.dispose()
    this.ghostData.delete()
  }
}
