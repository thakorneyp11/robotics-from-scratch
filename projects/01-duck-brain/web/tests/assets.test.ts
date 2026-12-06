// Where the page fetches each asset from: by path from public/assets/ in local dev, by sha256 from
// the content-addressed store (R2) when VITE_ASSETS_BASE is set. See src/sim/assets.ts.
import { describe, expect, it } from 'vitest'

import { assetSource, assetUrl } from '../src/sim/assets'

const SHA = 'cf4407956caf05b2e9bb2c75764fa365d217f44efb5d365ed18ccfa62db3436f'

describe('asset URLs', () => {
  it('local dev: no VITE_ASSETS_BASE, files by path under public/assets/', () => {
    for (const env of [undefined, '', '  ']) {
      const src = assetSource(env)
      expect(src).toEqual({ base: '/assets', byHash: false })
      expect(assetUrl(src, 'micro/scene/assets/ankle_l_v1.stl', SHA)).toBe('/assets/micro/scene/assets/ankle_l_v1.stl')
      expect(assetUrl(src, 'micro/meta.json')).toBe('/assets/micro/meta.json')
    }
  })

  it('deployed: VITE_ASSETS_BASE set, files by sha256 (trailing slashes dropped)', () => {
    for (const env of ['https://assets.example.com/ducklab', 'https://assets.example.com/ducklab/']) {
      const src = assetSource(env)
      expect(src).toEqual({ base: 'https://assets.example.com/ducklab', byHash: true })
      expect(assetUrl(src, 'micro/scene/assets/ankle_l_v1.stl', SHA)).toBe(`https://assets.example.com/ducklab/sha256/${SHA}`)
    }
  })

  it('deployed: a file without a sha256 cannot be fetched', () => {
    expect(() => assetUrl(assetSource('https://assets.example.com/ducklab'), 'micro/meta.json')).toThrow(/no sha256/)
  })
})
