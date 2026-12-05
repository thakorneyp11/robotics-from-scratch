// The TS MLP (src/policy/mlp.ts) against onnxruntime: fixtures/<duck>/mlp.json holds traced
// observations from the Python ports and onnxruntime's output for every exported policy, plus the
// walk policy's per-layer activations from the numpy port. Written by
// `web_export.py --fixtures` into web/fixtures/ (gitignored), so this skips without them.
import { existsSync, readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

import { Mlp, type PolicyHeader } from '../src/policy/mlp'
import { type ByteReader, loadPolicyFiles, manifest } from '../src/sim/assets'

const ASSETS = resolve(import.meta.dirname, '../public/assets')
const FIXTURES = resolve(import.meta.dirname, '../fixtures')
const TOL = 1e-5

interface MlpFixture {
  walk: string
  obs: number[][]
  policies: Record<string, { ort: number[][]; layers?: Record<string, number[][]> }>
}

const fsReader: ByteReader = async (path, onBytes) => {
  const b = new Uint8Array(readFileSync(join(ASSETS, path)))
  onBytes(b.length)
  return b
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length)
  let m = 0
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]))
  return m
}

for (const duck of ['open', 'micro'] as const) {
  const fixture = join(FIXTURES, duck, 'mlp.json')
  const have = existsSync(fixture) && !!manifest.ducks[duck]

  describe.skipIf(!have)(`${duck}: TS MLP vs onnxruntime`, () => {
    const fx = have ? (JSON.parse(readFileSync(fixture, 'utf8')) as MlpFixture) : null

    it('has at least 20 traced observations', () => {
      expect(fx!.obs.length).toBeGreaterThanOrEqual(20)
    })

    for (const name of have ? Object.keys(fx!.policies) : []) {
      it(`${name}: actions match onnxruntime`, async () => {
        const { header, blob } = await loadPolicyFiles(duck, name, fsReader)
        const mlp = new Mlp(header as PolicyHeader, blob)
        const ref = fx!.policies[name]
        let worst = 0
        let worstLayer = 0
        fx!.obs.forEach((o, i) => {
          const f = mlp.forward(o)
          worst = Math.max(worst, maxAbsDiff(f.action, ref.ort[i]))
          if (ref.layers) {
            const L = ref.layers
            const pairs: [Float32Array, number[]][] = [
              [f.norm, L.norm[i]],
              [f.layers[0], L.h1[i]],
              [f.layers[1], L.h2[i]],
              [f.layers[2], L.h3[i]],
              [f.layers[3], L.out[i]],
            ]
            for (const [mine, theirs] of pairs) worstLayer = Math.max(worstLayer, maxAbsDiff(mine, theirs))
          }
        })
        console.log(
          `${duck}/${name}: max |TS - onnxruntime| ${worst.toExponential(2)} over ${fx!.obs.length} obs` +
            (ref.layers ? `; per-layer max |TS - numpy| ${worstLayer.toExponential(2)}` : ''),
        )
        expect(worst).toBeLessThan(TOL)
        if (ref.layers) expect(worstLayer).toBeLessThan(TOL)
      })
    }
  })
}
