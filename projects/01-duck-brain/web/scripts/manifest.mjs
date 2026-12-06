// Shared by upload-assets.mjs and check-remote-assets.mjs: every file assets.json lists, once per
// sha256. The deployed site fetches each from `${VITE_ASSETS_BASE}/sha256/<hex>` (src/sim/assets.ts).
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

export const WEB = join(dirname(fileURLToPath(import.meta.url)), '..')
export const KEY_PREFIX = 'ducklab/sha256/'

/** [{ sha256, bytes, path: '<duck>/<path>' }], one per unique sha256, in manifest order. */
export function uniqueFiles() {
  const manifest = JSON.parse(readFileSync(join(WEB, 'assets.json'), 'utf8'))
  const bySha = new Map()
  for (const [duck, d] of Object.entries(manifest.ducks)) {
    const entries = [...d.files, d.meta, ...d.policies.flatMap((p) => [p.header, p.blob])]
    for (const e of entries) {
      const seen = bySha.get(e.sha256)
      if (seen && seen.bytes !== e.bytes) throw new Error(`assets.json: sha256 ${e.sha256} listed with ${seen.bytes} and ${e.bytes} bytes`)
      if (!seen) bySha.set(e.sha256, { sha256: e.sha256, bytes: e.bytes, path: `${duck}/${e.path}` })
    }
  }
  return [...bySha.values()]
}

/** Run `fn` over `items`, at most `n` at a time. */
export async function pool(items, n, fn) {
  const out = new Array(items.length)
  let next = 0
  const worker = async () => {
    while (next < items.length) {
      const i = next++
      out[i] = await fn(items[i], i)
    }
  }
  await Promise.all(Array.from({ length: Math.min(n, items.length) }, worker))
  return out
}

export const mb = (n) => `${(n / 1e6).toFixed(1)} MB`
