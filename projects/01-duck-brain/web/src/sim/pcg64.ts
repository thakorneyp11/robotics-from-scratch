// numpy's PCG64 bit generator and Generator.integers(low, high) for small ranges, in TypeScript,
// so the Microduck's as_trained command delay draws the same lags as MicroduckSim
// (`np.random.default_rng(0).integers(3, 7)` once per physics step).
//
//   PCG64 (numpy/random/src/pcg64/pcg64.h): 128-bit LCG, step then XSL-RR output; next_uint32
//   returns the low half of a 64-bit draw and keeps the high half for the next call.
//   integers(low, high) with int64 dtype (numpy/random/src/distributions/distributions.c,
//   random_bounded_uint64_fill): range = high - low - 1; ranges below 2^32 use Lemire's
//   method on 32-bit draws (buffered_bounded_lemire_uint32).
// The start state comes from meta.json (web_export.py reads it from numpy); the test checks the
// first 256 draws against numpy's.

const MASK64 = (1n << 64n) - 1n
const MASK128 = (1n << 128n) - 1n
const MULT = 0x2360ed051fc65da44385df649fccf645n // PCG_DEFAULT_MULTIPLIER_128

export interface Pcg64State {
  state: string // 128-bit unsigned, decimal
  inc: string
  has_uint32: number
  uinteger: number
}

export class Pcg64 {
  private state: bigint
  private readonly inc: bigint
  private hasUint32: boolean
  private uinteger: number

  constructor(s: Pcg64State) {
    this.state = BigInt(s.state)
    this.inc = BigInt(s.inc)
    this.hasUint32 = !!s.has_uint32
    this.uinteger = s.uinteger >>> 0
  }

  next64(): bigint {
    this.state = (this.state * MULT + this.inc) & MASK128
    const s = this.state
    const x = ((s >> 64n) ^ s) & MASK64
    const rot = s >> 122n
    return ((x >> rot) | (x << ((64n - rot) & 63n))) & MASK64
  }

  next32(): number {
    if (this.hasUint32) {
      this.hasUint32 = false
      return this.uinteger
    }
    const n = this.next64()
    this.hasUint32 = true
    this.uinteger = Number(n >> 32n)
    return Number(n & 0xffffffffn)
  }

  /** Generator.integers(low, high): an integer in [low, high), for high - low <= 2^32. */
  integers(low: number, high: number): number {
    const rng = high - low - 1
    if (rng < 0 || rng >= 0xffffffff) throw new Error('integers: range not supported')
    if (rng === 0) return low
    const excl = rng + 1
    // products stay below 2^34: exact in doubles
    let m = this.next32() * excl
    let leftover = m % 2 ** 32
    if (leftover < excl) {
      const threshold = (0xffffffff - rng) % excl
      while (leftover < threshold) {
        m = this.next32() * excl
        leftover = m % 2 ** 32
      }
    }
    return low + Math.floor(m / 2 ** 32)
  }
}
