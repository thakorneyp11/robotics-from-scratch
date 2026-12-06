// Before a deploy: is every file in assets.json at `${base}/sha256/<hex>`? No credentials, only
// public HEADs. Vercel runs it before `npm run build`, so a site can't ship ahead of its assets.
//   node scripts/check-remote-assets.mjs [--base https://assets.example.com/ducklab] [--origin https://site]
// The base comes from --base or VITE_ASSETS_BASE; with neither (local builds) the check is skipped.
import { mb, pool, uniqueFiles } from './manifest.mjs'

const arg = (name) => {
  const i = process.argv.indexOf(name)
  return i > 0 ? process.argv[i + 1] : undefined
}
const base = (arg('--base') ?? process.env.VITE_ASSETS_BASE ?? '').trim().replace(/\/+$/, '')
// R2 answers with CORS headers only to a request that carries an Origin, as the browser's does
const origin = arg('--origin') ?? 'https://duck-lab.thakorns.com'

if (!base) {
  console.log('check-remote-assets: VITE_ASSETS_BASE is not set, so the site reads public/assets/; skipped.')
  if (process.env.VERCEL) console.log('warning: on Vercel without VITE_ASSETS_BASE the deployed site has no assets.')
  process.exit(0)
}

const files = uniqueFiles()
const missing = []
let first
await pool(files, 8, async (f) => {
  const url = `${base}/sha256/${f.sha256}`
  try {
    const res = await fetch(url, { method: 'HEAD', headers: { Origin: origin } })
    first ??= res
    const len = res.headers.get('content-length')
    if (!res.ok) missing.push(`HTTP ${res.status}  ${f.path}`)
    else if (len !== null && Number(len) !== f.bytes) missing.push(`${len} bytes, expected ${f.bytes}  ${f.path}`)
  } catch (err) {
    missing.push(`${err?.cause?.code ?? err?.name ?? 'error'}  ${f.path}`)
  }
})

const total = files.reduce((s, f) => s + f.bytes, 0)
if (first) {
  const cc = first.headers.get('cache-control') ?? ''
  const acao = first.headers.get('access-control-allow-origin')
  if (!cc.includes('immutable')) console.warn(`warning: cache-control is '${cc}', expected immutable (set at upload)`)
  if (!acao) console.warn(`warning: no access-control-allow-origin for Origin ${origin} (the bucket's CORS policy)`)
}
if (missing.length) {
  console.error(`${missing.length} of ${files.length} assets missing at ${base}/sha256/ (make upload-assets APPLY=1):\n  ${missing.join('\n  ')}`)
  process.exit(1)
}
console.log(`check-remote-assets: all ${files.length} files (${mb(total)}) present at ${base}/sha256/`)
