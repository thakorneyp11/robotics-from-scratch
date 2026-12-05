// Sensor glyphs drawn over the duck: IMU axes at the IMU site, each joint's axis (a line and a
// ring at its anchor), and a marker at each sole. Every glyph is a child of its body's group,
// placed in that body's frame from meta.json, so it follows the explode view. Glyphs draw on top
// of the meshes (no depth test): joint anchors sit inside the parts.
import * as THREE from 'three'

import type { DuckMeta, Vec3 } from '@/sim/meta'

import { type BodyTree, mjQuat } from './bodies'

export interface OverlayColours {
  fg: string
  muted: string
  accent: string
}

export interface LabelAnchor {
  id: string
  kind: 'imu' | 'joint' | 'foot' | 'axis'
  text: string
  body: number
  obj: THREE.Object3D // world position = the point the leader line ends at
}

export type OverlayKind = 'imu' | 'axes' | 'feet'

const IMU_LEN = 0.05 // m, drawn arrow length
const AXIS_HALF = 0.028 // m, half length of a joint-axis line
const RING_R = 0.011 // m, joint ring radius
const FOOT_R = 0.007 // m, sole marker radius

function onTop<T extends THREE.Material>(m: T): T {
  m.depthTest = false
  m.depthWrite = false
  m.transparent = true
  return m
}

function line(points: THREE.Vector3[], mat: THREE.LineBasicMaterial): THREE.Line {
  const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), mat)
  l.renderOrder = 10
  return l
}

function ring(r: number, mat: THREE.LineBasicMaterial): THREE.LineLoop {
  const pts = Array.from({ length: 40 }, (_, i) => {
    const a = (i / 40) * Math.PI * 2
    return new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0)
  })
  const l = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), mat)
  l.renderOrder = 10
  return l
}

const v3 = (a: Vec3) => new THREE.Vector3(a[0], a[1], a[2])

export class Overlays {
  readonly groups: Record<OverlayKind, THREE.Group[]> = { imu: [], axes: [], feet: [] }
  readonly anchors: LabelAnchor[] = []
  private readonly owned = new Set<{ dispose(): void }>()
  private readonly axisMats = new Map<number, THREE.LineBasicMaterial>() // body id -> joint glyph material
  private readonly colours: OverlayColours

  constructor(tree: BodyTree, meta: DuckMeta, colours: OverlayColours) {
    this.colours = colours
    const fg = onTop(new THREE.LineBasicMaterial({ color: new THREE.Color(colours.fg) }))
    const fgMesh = onTop(new THREE.MeshBasicMaterial({ color: new THREE.Color(colours.fg) }))
    this.owned.add(fg).add(fgMesh)
    const add = (kind: OverlayKind, body: number, g: THREE.Group) => {
      const node = tree.node(body)
      if (!node) return
      node.add(g)
      this.groups[kind].push(g)
    }

    // IMU: three arrows along the site's own axes
    {
      const g = new THREE.Group()
      g.position.copy(v3(meta.imu.pos))
      g.quaternion.copy(mjQuat(meta.imu.quat))
      const cone = new THREE.ConeGeometry(0.0035, 0.01, 12)
      this.owned.add(cone)
      const dirs: [string, THREE.Vector3][] = [
        ['x', new THREE.Vector3(1, 0, 0)],
        ['y', new THREE.Vector3(0, 1, 0)],
        ['z', new THREE.Vector3(0, 0, 1)],
      ]
      for (const [name, d] of dirs) {
        const l = line([new THREE.Vector3(), d.clone().multiplyScalar(IMU_LEN)], fg)
        this.owned.add(l.geometry)
        const tip = new THREE.Mesh(cone, fgMesh)
        tip.renderOrder = 10
        tip.position.copy(d.clone().multiplyScalar(IMU_LEN))
        tip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d) // cone points along +Y
        const end = new THREE.Object3D()
        end.position.copy(d.clone().multiplyScalar(IMU_LEN + 0.012))
        g.add(l, tip, end)
        this.anchors.push({ id: `imu-${name}`, kind: 'axis', text: name, body: meta.imu.body_id, obj: end })
      }
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.004, 12, 8), fgMesh)
      dot.renderOrder = 10
      this.owned.add(dot.geometry)
      g.add(dot)
      add('imu', meta.imu.body_id, g)
      this.anchors.push({ id: 'imu', kind: 'imu', text: meta.imu.label, body: meta.imu.body_id, obj: g })
    }

    // a second IMU the policy doesn't read (the Microduck's head IMU): a marker only
    const head = (meta as { head_imu?: { pos: Vec3; body_id: number; label: string } }).head_imu
    if (head) {
      const g = new THREE.Group()
      g.position.copy(v3(head.pos))
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.004, 12, 8), fgMesh)
      dot.renderOrder = 10
      const r = ring(0.008, fg)
      this.owned.add(dot.geometry).add(r.geometry)
      g.add(dot, r)
      add('imu', head.body_id, g)
      this.anchors.push({ id: 'head-imu', kind: 'imu', text: head.label, body: head.body_id, obj: g })
    }

    // joints: a line along the axis through the anchor, and a ring around it
    for (const j of meta.joints) {
      const mat = onTop(new THREE.LineBasicMaterial({ color: new THREE.Color(colours.muted) }))
      this.owned.add(mat)
      this.axisMats.set(j.body_id, mat)
      const g = new THREE.Group()
      g.position.copy(v3(j.pos))
      g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), v3(j.axis).normalize())
      const l = line([new THREE.Vector3(0, 0, -AXIS_HALF), new THREE.Vector3(0, 0, AXIS_HALF)], mat)
      const r = ring(RING_R, mat)
      this.owned.add(l.geometry).add(r.geometry)
      g.add(l, r)
      add('axes', j.body_id, g)
      this.anchors.push({ id: `joint-${j.name}`, kind: 'joint', text: j.name, body: j.body_id, obj: g })
    }

    // feet: a marker at each sole
    for (const f of meta.feet) {
      const g = new THREE.Group()
      g.position.copy(v3(f.pos))
      const dot = new THREE.Mesh(new THREE.SphereGeometry(FOOT_R * 0.55, 12, 8), fgMesh)
      dot.renderOrder = 10
      const r = ring(FOOT_R * 1.6, fg)
      this.owned.add(dot.geometry).add(r.geometry)
      g.add(dot, r)
      add('feet', f.body_id, g)
      const text = f.switch_pin ? `${meta.feet_label} · ${f.switch_pin}` : `${meta.feet_label} · ${f.side}`
      this.anchors.push({ id: `foot-${f.side}`, kind: 'foot', text, body: f.body_id, obj: g })
    }
  }

  setVisible(kind: OverlayKind, on: boolean): void {
    for (const g of this.groups[kind]) g.visible = on
  }

  /** The selected part's joint glyph turns ACCENT; the rest stay MUTED. */
  setSelected(body: number | null): void {
    for (const [b, mat] of this.axisMats) mat.color.set(b === body ? this.colours.accent : this.colours.muted)
  }

  dispose(): void {
    for (const o of this.owned) o.dispose()
    for (const gs of Object.values(this.groups)) for (const g of gs) g.removeFromParent()
  }
}
