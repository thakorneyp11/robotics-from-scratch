// three.js bodies for an MjModel: one Mesh per geom, posed each frame from geom_xpos / geom_xmat.
import type { MjData, MjModel } from '@mujoco/mujoco'
import * as THREE from 'three'

import type { Mujoco } from '@/sim/mujoco'

export interface GeomColours {
  body: string // robot surfaces
  floor: string // floor plane
  floorLine: string // floor grid lines
}

export interface GeomView {
  group: THREE.Group
  /** Copy every geom's world pose from `data` (call after mj_step / mj_forward). */
  sync(data: MjData): void
  dispose(): void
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
  return g
}

/** Build the scene's geoms. Groups above `maxGroup` (Open Duck: 3 = collision feet) are skipped. */
export function buildGeoms(mj: Mujoco, model: MjModel, colours: GeomColours, maxGroup = 2): GeomView {
  const G = mj.mjtGeom
  const group = new THREE.Group()
  const owned: { dispose(): void }[] = []
  const posed: { mesh: THREE.Object3D; id: number }[] = []
  const meshCache = new Map<number, THREE.BufferGeometry>()

  const bodyMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(colours.body),
    roughness: 0.85,
    metalness: 0,
    flatShading: true,
  })
  owned.push(bodyMat)

  const type = model.geom_type as Int32Array
  const grp = model.geom_group as Int32Array
  const size = model.geom_size as Float64Array
  const dataid = model.geom_dataid as Int32Array

  for (let i = 0; i < model.ngeom; i++) {
    if (grp[i] > maxGroup) continue
    const [sx, sy, sz] = [size[3 * i], size[3 * i + 1], size[3 * i + 2]]
    let geom: THREE.BufferGeometry | null = null
    switch (type[i]) {
      case G.mjGEOM_PLANE.value: {
        // size 0 means infinite: draw a large floor and a hairline grid on it
        const floor = new THREE.Mesh(
          new THREE.PlaneGeometry(40, 40),
          new THREE.MeshBasicMaterial({ color: new THREE.Color(colours.floor) }),
        )
        const grid = new THREE.GridHelper(40, 400, new THREE.Color(colours.floorLine), new THREE.Color(colours.floorLine))
        grid.rotation.x = Math.PI / 2 // GridHelper lies in XZ; MuJoCo is Z-up
        grid.position.z = 1e-3 // above the plane: no z-fighting
        floor.add(grid)
        owned.push(floor.geometry, floor.material as THREE.Material, grid.geometry, grid.material as THREE.Material)
        floor.matrixAutoUpdate = false
        group.add(floor)
        posed.push({ mesh: floor, id: i })
        continue
      }
      case G.mjGEOM_MESH.value: {
        const id = dataid[i]
        geom = meshCache.get(id) ?? meshGeometry(model, id)
        meshCache.set(id, geom)
        break
      }
      case G.mjGEOM_BOX.value:
        geom = new THREE.BoxGeometry(2 * sx, 2 * sy, 2 * sz) // geom_size is half-extents
        break
      case G.mjGEOM_SPHERE.value:
        geom = new THREE.SphereGeometry(sx, 24, 16)
        break
      case G.mjGEOM_ELLIPSOID.value:
        geom = new THREE.SphereGeometry(1, 24, 16).scale(sx, sy, sz)
        break
      case G.mjGEOM_CAPSULE.value:
        geom = new THREE.CapsuleGeometry(sx, 2 * sy, 8, 16).rotateX(Math.PI / 2) // three: Y axis, MuJoCo: Z
        break
      case G.mjGEOM_CYLINDER.value:
        geom = new THREE.CylinderGeometry(sx, sx, 2 * sy, 24).rotateX(Math.PI / 2)
        break
      default:
        continue
    }
    if (type[i] !== G.mjGEOM_MESH.value) owned.push(geom) // mesh geometries are shared, disposed via meshCache
    const mesh = new THREE.Mesh(geom, bodyMat)
    mesh.matrixAutoUpdate = false
    group.add(mesh)
    posed.push({ mesh, id: i })
  }
  for (const g of meshCache.values()) owned.push(g)

  return {
    group,
    sync(data) {
      const xpos = data.geom_xpos as Float64Array // re-read every frame: held views detach on heap growth
      const xmat = data.geom_xmat as Float64Array
      for (const { mesh, id } of posed) {
        const p = 3 * id
        const r = 9 * id
        // geom_xmat is row-major 3x3; Matrix4.set takes row-major arguments
        mesh.matrix.set(
          xmat[r], xmat[r + 1], xmat[r + 2], xpos[p],
          xmat[r + 3], xmat[r + 4], xmat[r + 5], xpos[p + 1],
          xmat[r + 6], xmat[r + 7], xmat[r + 8], xpos[p + 2],
          0, 0, 0, 1,
        ) // prettier-ignore
        mesh.matrixWorldNeedsUpdate = true
      }
    },
    dispose() {
      for (const o of new Set(owned)) o.dispose()
    },
  }
}
