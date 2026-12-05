// The diverging ramp for live heatmaps: FG (negative) - PANEL (zero) - ACCENT (positive), built
// from the CSS tokens at runtime (common/theme.py's rfs_seq is PANEL -> ACCENT; this mirrors it
// to FG for negative values). A lookup table of CSS colour strings, indexed by value.
import * as THREE from 'three'

import { rfsColor } from './theme'

const N = 129 // odd: index 64 is exactly zero

let lut: string[] | null = null

function table(): string[] {
  if (lut) return lut
  const neg = new THREE.Color(rfsColor('fg'))
  const zero = new THREE.Color(rfsColor('panel'))
  const pos = new THREE.Color(rfsColor('accent'))
  const mid = (N - 1) / 2
  lut = Array.from({ length: N }, (_, i) => {
    const u = (i - mid) / mid // -1..1
    const c = zero.clone().lerp(u < 0 ? neg : pos, Math.abs(u))
    return c.getStyle()
  })
  return lut
}

/** CSS colour of `v` on a symmetric scale of +/- `scale` (clipped). */
export function diverging(v: number, scale: number): string {
  const t = table()
  const mid = (N - 1) / 2
  const u = Math.max(-1, Math.min(1, v / scale))
  return t[Math.round(mid + u * mid)]
}
