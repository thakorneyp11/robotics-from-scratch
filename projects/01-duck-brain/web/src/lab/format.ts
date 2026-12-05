// Number formatting for the panels: every value shown comes from meta.json or the model; these
// only choose how many digits to print.

const MINUS = '−'

function sign(s: string): string {
  return s.startsWith('-') ? MINUS + s.slice(1) : s
}

/** Significant digits, trailing zeros dropped: 13.37, 0.027, 0.0726. */
export function num(x: number, digits = 4): string {
  if (x === 0) return '0'
  return sign(String(Number(x.toPrecision(digits))))
}

/** Radians as degrees, one decimal: "78.4°". */
export function deg(rad: number): string {
  const s = ((rad * 180) / Math.PI).toFixed(1)
  return (s === '-0.0' ? '0.0' : sign(s)) + '°' // no "−0.0°" for a value that rounds to zero
}

/** Bytes as kB / MB for the loader. */
export function bytes(n: number): string {
  return n < 1e6 ? `${(n / 1e3).toFixed(0)} kB` : `${(n / 1e6).toFixed(1)} MB`
}

/** A body-frame axis such as [0, 0, 1] as "0 0 1" (components rounded to 3 decimals). */
export function vec(v: number[]): string {
  return v.map((x) => num(Math.round(x * 1000) / 1000, 3)).join(' ')
}
