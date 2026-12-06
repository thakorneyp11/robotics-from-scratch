// A policy network in plain TypeScript, from the float32 blob web_export.py writes:
// normalize -> dense layers -> output map. Weights are (in, out) row-major for every duck
// (the exporter transposes the Microduck's Gemm transB weights). Forward returns every layer's
// activations, so the UI can draw them.

export interface BlobRef {
  offset: number // in float32 elements
  length: number
}

export type Activation = 'silu' | 'elu' | 'none'

export interface LayerHeader {
  in: number
  out: number
  activation: Activation
  alpha?: number // ELU alpha (from the ONNX node attribute)
  weight: BlobRef & { shape: [number, number] }
  bias: BlobRef
}

export interface PolicyHeader {
  name: string
  source: string
  input: number
  output: { kind: 'tanh_first' | 'raw'; n: number }
  normalize: { op: 'mul' | 'div'; mean: BlobRef; scale: BlobRef }
  layers: LayerHeader[]
  params: number
}

export interface Forward {
  norm: Float32Array // the normalized observation
  layers: Float32Array[] // each layer's output: hidden layers after activation, the last one raw
  action: Float32Array // what the duck uses (Open Duck: tanh of the first n; Microduck: raw)
}

interface Layer {
  nIn: number
  nOut: number
  W: Float32Array // (in, out) row-major
  b: Float32Array
  act: Activation
  alpha: number
}

export class Mlp {
  readonly header: PolicyHeader
  private readonly mean: Float32Array
  private readonly scale: Float32Array
  private readonly layers: Layer[]

  constructor(header: PolicyHeader, blob: Float32Array) {
    const get = (r: BlobRef) => {
      if (r.offset + r.length > blob.length) throw new Error(`${header.name}: blob too short`)
      return blob.subarray(r.offset, r.offset + r.length)
    }
    this.header = header
    this.mean = get(header.normalize.mean)
    this.scale = get(header.normalize.scale)
    this.layers = header.layers.map((l) => {
      if (l.weight.length !== l.in * l.out || l.bias.length !== l.out) throw new Error(`${header.name}: bad layer shape`)
      return { nIn: l.in, nOut: l.out, W: get(l.weight), b: get(l.bias), act: l.activation, alpha: l.alpha ?? 1 }
    })
  }

  get widths(): number[] {
    return [this.header.input, ...this.layers.map((l) => l.nOut)]
  }

  forward(obs: ArrayLike<number>): Forward {
    const n = this.header.input
    if (obs.length !== n) throw new Error(`${this.header.name}: obs has ${obs.length} numbers, expected ${n}`)
    const norm = new Float32Array(n)
    const mul = this.header.normalize.op === 'mul'
    for (let i = 0; i < n; i++) {
      const x = Math.fround(obs[i]) - this.mean[i] // the policy reads float32
      norm[i] = mul ? x * this.scale[i] : x / this.scale[i]
    }
    const outs: Float32Array[] = []
    let x: Float32Array = norm
    for (const l of this.layers) {
      const z = new Float64Array(l.nOut)
      z.set(l.b)
      for (let i = 0; i < l.nIn; i++) {
        const xi = x[i]
        if (xi === 0) continue
        const row = i * l.nOut
        for (let j = 0; j < l.nOut; j++) z[j] += xi * l.W[row + j]
      }
      const y = new Float32Array(l.nOut)
      for (let j = 0; j < l.nOut; j++) {
        const v = z[j]
        y[j] = l.act === 'silu' ? v / (1 + Math.exp(-v)) : l.act === 'elu' ? (v > 0 ? v : l.alpha * Math.expm1(v)) : v
      }
      outs.push(y)
      x = y
    }
    const o = this.header.output
    const last = outs[outs.length - 1]
    const action = o.kind === 'tanh_first' ? last.slice(0, o.n).map(Math.tanh) : last.slice(0, o.n)
    return { norm, layers: outs, action }
  }
}
