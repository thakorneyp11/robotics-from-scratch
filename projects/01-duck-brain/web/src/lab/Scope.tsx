// A joint scope: target (MUTED, dashed) and angle (ACCENT) over the last few seconds of sim time.
// Chart rules from common/theme.py: horizontal grid only, mono ticks, lines labelled at their end.
import { useEffect, useRef, useState } from 'react'

const PAD = { l: 34, r: 46, t: 6, b: 16 }
const MIN_SPAN_DEG = 4

function niceStep(span: number, target = 4): number {
  const raw = span / target
  const p = 10 ** Math.floor(Math.log10(raw))
  for (const m of [1, 2, 5, 10]) if (m * p >= raw) return m * p
  return 10 * p
}

function path(t: Float64Array, v: Float64Array, x: (t: number) => number, y: (v: number) => number, maxPts: number): string {
  const n = t.length
  if (!n) return ''
  const stride = Math.max(1, Math.floor(n / maxPts))
  let d = ''
  for (let i = 0; i < n; i += stride) d += `${i ? 'L' : 'M'}${x(t[i]).toFixed(1)},${y(v[i]).toFixed(1)}`
  d += `L${x(t[n - 1]).toFixed(1)},${y(v[n - 1]).toFixed(1)}`
  return d
}

export function Scope({ t, actual, target, window: win, height = 150 }: { t: Float64Array; actual: Float64Array; target: Float64Array; window: number; height?: number }) {
  const ref = useRef<HTMLDivElement>(null)
  const [w, setW] = useState(0)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const ro = new ResizeObserver(() => setW(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const toDeg = 180 / Math.PI
  const n = t.length
  const tEnd = n ? t[n - 1] : 0
  let lo = Infinity
  let hi = -Infinity
  for (let i = 0; i < n; i++) {
    lo = Math.min(lo, actual[i] * toDeg, target[i] * toDeg)
    hi = Math.max(hi, actual[i] * toDeg, target[i] * toDeg)
  }
  if (!n) {
    lo = -1
    hi = 1
  }
  if (hi - lo < MIN_SPAN_DEG) {
    const c = (hi + lo) / 2
    lo = c - MIN_SPAN_DEG / 2
    hi = c + MIN_SPAN_DEG / 2
  }
  const step = niceStep(hi - lo)
  lo = Math.floor(lo / step) * step
  hi = Math.ceil(hi / step) * step
  const iw = Math.max(1, w - PAD.l - PAD.r)
  const ih = height - PAD.t - PAD.b
  const x = (tt: number) => PAD.l + ((tt - (tEnd - win)) / win) * iw
  const y = (deg: number) => PAD.t + (1 - (deg - lo) / (hi - lo)) * ih
  const ticks: number[] = []
  for (let v = lo; v <= hi + 1e-9; v += step) ticks.push(Number(v.toFixed(6)))
  const yA = n ? y(actual[n - 1] * toDeg) : 0
  const yT = n ? y(target[n - 1] * toDeg) : 0
  // end labels: keep them 11 px apart
  let la = yA
  let lt = yT
  if (Math.abs(la - lt) < 11) {
    const mid = (la + lt) / 2
    const up = la <= lt
    la = mid + (up ? -5.5 : 5.5)
    lt = mid + (up ? 5.5 : -5.5)
  }
  const fmt = (v: number) => `${v < 0 ? '−' : ''}${Math.abs(v)}°`

  return (
    <div ref={ref} className="w-full">
      {w > 0 && (
        <svg width={w} height={height} className="block" role="img" aria-label="joint target and angle over time">
          {ticks.map((v) => (
            <g key={v}>
              <line x1={PAD.l} x2={PAD.l + iw} y1={y(v)} y2={y(v)} stroke="var(--rfs-line)" />
              <text x={PAD.l - 5} y={y(v)} dy="0.32em" textAnchor="end" fill="var(--rfs-muted)" fontFamily="var(--rfs-font-mono)" fontSize={10}>
                {fmt(v)}
              </text>
            </g>
          ))}
          <text x={PAD.l} y={height - 3} fill="var(--rfs-muted)" fontFamily="var(--rfs-font-mono)" fontSize={10}>
            −{win} s
          </text>
          <text x={PAD.l + iw} y={height - 3} textAnchor="end" fill="var(--rfs-muted)" fontFamily="var(--rfs-font-mono)" fontSize={10}>
            now
          </text>
          <path d={path(t, target.map((v) => v * toDeg), x, y, iw)} fill="none" stroke="var(--rfs-muted)" strokeWidth={1.25} strokeDasharray="4 3" />
          <path d={path(t, actual.map((v) => v * toDeg), x, y, iw)} fill="none" stroke="var(--rfs-accent)" strokeWidth={1.75} />
          {n > 0 && (
            <>
              <text x={PAD.l + iw + 5} y={la} dy="0.32em" fill="var(--rfs-accent)" fontFamily="var(--rfs-font-mono)" fontSize={10}>
                angle
              </text>
              <text x={PAD.l + iw + 5} y={lt} dy="0.32em" fill="var(--rfs-muted)" fontFamily="var(--rfs-font-mono)" fontSize={10}>
                target
              </text>
            </>
          )}
        </svg>
      )}
    </div>
  )
}
