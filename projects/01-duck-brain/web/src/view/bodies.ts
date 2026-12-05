// three.js bodies for an MjModel: one Group per MuJoCo body, posed from xpos / xquat, holding that
// body's visual geoms in its own frame (geom_pos / geom_quat). Per-body groups are what the
// explode view and picking need; overlays (sensor glyphs) attach to the same groups, so they
// move with their body.
import type { MjData, MjModel } from '@mujoco/mujoco'
import * as THREE from 'three'

import type { Mujoco } from '@/sim/mujoco'

export interface BodyColours {
  dark: string // the darkest part colour (theme DIM)
  light: string // the lightest part colour (theme FG)
  selected: string // the selected body (theme ACCENT)
}

export type BodyState = 'idle' | 'hover' | 'selected'

interface BodyNode {
  id: number
  node: THREE.Group
  home: THREE.Matrix4 // body world pose at the last sync
  dir: THREE.Vector3 // explode offset at k = 1, accumulated down the tree
  parts: { mat: THREE.MeshStandardMaterial; base: THREE.Color }[]
}

function meshGeometry(model: MjModel, meshId: number): THREE.BufferGeometry {
  const vert = model.mesh_vert as Float32Array
  const face = model.mesh_face as Int32Array
  const va = (model.mesh_vertadr as Int32Array)[meshId]
  const vn = (model.mesh_vertnum as Int32Array)[meshId]
  const fa = (model.mesh_faceadr as Int32Array)[meshId]
  const fn = (model.mesh_facenum as Int32Array)[meshId]
  const g = new THREE.BufferGeometry()
  // slice() copies out of WASM memory: views detach when the heap grows
  g.setAttribute('position', new THREE.BufferAttribute(vert.slice(3 * va, 3 * (va + vn)), 3))
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(face.subarray(3 * fa, 3 * (fa + fn))), 1))
  g.computeVertexNormals()
  g.computeBoundingSphere()
  return g
}

function primitive(mj: Mujoco, type: number, s: [number, number, number]): THREE.BufferGeometry | null {
  const G = mj.mjtGeom
  switch (type) {
    case G.mjGEOM_BOX.value:
      return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]) // geom_size is half-extents
    case G.mjGEOM_SPHERE.value:
      return new THREE.SphereGeometry(s[0], 24, 16)
    case G.mjGEOM_ELLIPSOID.value:
      return new THREE.SphereGeometry(1, 24, 16).scale(s[0], s[1], s[2])
    case G.mjGEOM_CAPSULE.value:
      return new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16).rotateX(Math.PI / 2) // three: Y axis, MuJoCo: Z
    case G.mjGEOM_CYLINDER.value:
      return new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24).rotateX(Math.PI / 2)
    default:
      return null
  }
}

/** MuJoCo quaternion (w, x, y, z) at index i of a flat array -> THREE.Quaternion (x, y, z, w). */
export function mjQuat(a: ArrayLike<number>, i = 0): THREE.Quaternion {
  return new THREE.Quaternion(a[4 * i + 1], a[4 * i + 2], a[4 * i + 3], a[4 * i])
}

export class BodyTree {
  readonly root = new THREE.Group()
  private readonly bodies = new Map<number, BodyNode>()
  private readonly owned = new Set<{ dispose(): void }>()
  private readonly pickable: THREE.Mesh[] = []
  private readonly model: MjModel
  private k = 0
  private lift = 0 // raise the whole robot so exploded parts stay above the floor

  /** Builds every body except the world body and bodies listed in `skip`; geoms in a group
   *  outside `visualGroups` are not drawn, except the geoms in `also` (e.g. the kick ball). */
  constructor(mj: Mujoco, model: MjModel, colours: BodyColours, visualGroups: number[], skip: number[] = [], also: number[] = []) {
    this.model = model
    const dark = new THREE.Color(colours.dark)
    const light = new THREE.Color(colours.light)
    const type = model.geom_type as Int32Array
    const grp = model.geom_group as Int32Array
    const size = model.geom_size as Float64Array
    const gpos = model.geom_pos as Float64Array
    const gquat = model.geom_quat as Float64Array
    const gbody = model.geom_bodyid as Int32Array
    const dataid = model.geom_dataid as Int32Array
    const matid = model.geom_matid as Int32Array
    const matRgba = model.mat_rgba as Float32Array
    const geomRgba = model.geom_rgba as Float32Array
    const meshCache = new Map<number, THREE.BufferGeometry>()

    for (let b = 1; b < model.nbody; b++) {
      if (skip.includes(b)) continue
      const node = new THREE.Group()
      node.matrixAutoUpdate = false
      node.userData.body = b
      this.root.add(node)
      this.bodies.set(b, { id: b, node, home: new THREE.Matrix4(), dir: new THREE.Vector3(), parts: [] })
    }

    for (let i = 0; i < model.ngeom; i++) {
      const bn = this.bodies.get(gbody[i])
      if (!bn || !(visualGroups.includes(grp[i]) || also.includes(i))) continue
      let geom: THREE.BufferGeometry | null
      if (type[i] === mj.mjtGeom.mjGEOM_MESH.value) {
        const id = dataid[i]
        geom = meshCache.get(id) ?? meshGeometry(model, id)
        meshCache.set(id, geom)
      } else {
        geom = primitive(mj, type[i], [size[3 * i], size[3 * i + 1], size[3 * i + 2]])
        if (geom) this.owned.add(geom)
      }
      if (!geom) continue
      // the vendor's own colour, kept only as lightness: dark servos stay dark, shells light
      const rgba = matid[i] >= 0 ? matRgba.subarray(4 * matid[i], 4 * matid[i] + 4) : geomRgba.subarray(4 * i, 4 * i + 4)
      const lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
      const base = dark.clone().lerp(light, 0.12 + 0.7 * lum)
      const mat = new THREE.MeshStandardMaterial({ color: base.clone(), roughness: 0.9, metalness: 0, flatShading: true })
      this.owned.add(mat)
      const mesh = new THREE.Mesh(geom, mat)
      mesh.position.set(gpos[3 * i], gpos[3 * i + 1], gpos[3 * i + 2])
      mesh.quaternion.copy(mjQuat(gquat, i))
      mesh.userData.body = gbody[i]
      bn.node.add(mesh)
      bn.parts.push({ mat, base })
      this.pickable.push(mesh)
    }
    for (const g of meshCache.values()) this.owned.add(g)
  }

  /** The group of body `id` (overlays attach here, in the body's own frame). */
  node(id: number): THREE.Group | undefined {
    return this.bodies.get(id)?.node
  }

  meshes(): THREE.Mesh[] {
    return this.pickable
  }

  /** Read every body's world pose from `data` (after mj_forward / mj_step). */
  sync(data: MjData): void {
    const xpos = data.xpos as Float64Array // re-read every call: held views detach on heap growth
    const xquat = data.xquat as Float64Array
    const one = new THREE.Vector3(1, 1, 1)
    for (const bn of this.bodies.values()) {
      const b = bn.id
      bn.home.compose(new THREE.Vector3(xpos[3 * b], xpos[3 * b + 1], xpos[3 * b + 2]), mjQuat(xquat, b), one)
    }
    this.apply()
  }

  /** Explode directions from the current pose: each body moves away from its parent by
   *  (its world position - its parent's), accumulated down the kinematic tree. Bodies whose
   *  parent is the world (the floating base, the floor) stay put. */
  computeExplode(): void {
    const parent = this.model.body_parentid as Int32Array
    const pos = (bn: BodyNode) => new THREE.Vector3().setFromMatrixPosition(bn.home)
    let drop = 0
    for (const bn of [...this.bodies.values()].sort((a, b) => a.id - b.id)) {
      const p = this.bodies.get(parent[bn.id])
      if (parent[bn.id] === 0 || !p) {
        bn.dir.set(0, 0, 0)
        continue
      }
      bn.dir.copy(p.dir).add(pos(bn).sub(pos(p))) // parents have lower ids in MuJoCo
      if (bn.parts.length) drop = Math.max(drop, -bn.dir.z)
    }
    this.lift = drop
    this.apply()
  }

  /** k = 0: assembled; k = 1: every link displaced by its full length again. */
  setExplode(k: number): void {
    this.k = k
    this.apply()
  }

  get explode(): number {
    return this.k
  }

  /** Where body `id` is drawn now: its pose plus the explode offset. */
  offsetOf(id: number): THREE.Vector3 {
    const bn = this.bodies.get(id)
    if (!bn) return new THREE.Vector3()
    return bn.dir.clone().multiplyScalar(this.k).add(new THREE.Vector3(0, 0, this.k * this.lift))
  }

  private apply(): void {
    const t = new THREE.Matrix4()
    for (const bn of this.bodies.values()) {
      const o = this.offsetOf(bn.id)
      bn.node.matrix.copy(t.makeTranslation(o.x, o.y, o.z).multiply(bn.home))
      bn.node.matrixWorldNeedsUpdate = true
    }
  }

  setState(id: number, state: BodyState, colours: { light: string; selected: string }): void {
    const bn = this.bodies.get(id)
    if (!bn) return
    const light = new THREE.Color(colours.light)
    const sel = new THREE.Color(colours.selected)
    for (const { mat, base } of bn.parts) {
      if (state === 'selected') mat.color.copy(base).lerp(sel, 0.85)
      else if (state === 'hover') mat.color.copy(base).lerp(light, 0.55)
      else mat.color.copy(base)
    }
  }

  /** Every part one translucent colour, drawn without writing depth (the target-pose ghost). */
  paint(colour: string, opacity: number): void {
    const c = new THREE.Color(colour)
    for (const bn of this.bodies.values()) {
      for (const p of bn.parts) {
        p.base.copy(c)
        p.mat.color.copy(c)
        p.mat.transparent = true
        p.mat.opacity = opacity
        p.mat.depthWrite = false
      }
    }
    for (const m of this.pickable) m.renderOrder = 5
  }

  /** World-space bounding box of the drawn bodies (with the explode offset). */
  bounds(): THREE.Box3 {
    this.root.updateMatrixWorld(true)
    const box = new THREE.Box3()
    for (const m of this.pickable) box.expandByObject(m)
    return box
  }

  dispose(): void {
    for (const o of this.owned) o.dispose()
    this.root.removeFromParent()
  }
}
