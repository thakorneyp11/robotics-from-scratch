// The Duck Lab's assets: web/assets.json (committed, written by web_export.py) lists every file
// with its size and sha256. With VITE_ASSETS_BASE set (the deployed site), files are fetched by
// content from `${base}/sha256/<hex>` (uploaded by scripts/upload-assets.mjs); without it (local
// dev), by path from this app's public/assets/<duck>/. Either way each file is checked against its
// sha256 before it reaches MuJoCo.
import manifestJson from '../../assets.json'
import type { DuckMeta } from './meta'
import { type Mujoco, writeScene } from './mujoco'

export interface FileEntry {
  path: string // relative to the duck's folder, e.g. "scene/assets/head.stl"
  bytes: number
  sha256: string
}

export interface DuckEntry {
  label: string
  entry: string // the default scene, e.g. "scene/scene_flat_terrain.xml"
  scenes: string[]
  scene_files: Record<string, string[]> // per scene: the files it needs (the site fetches only these)
  files: FileEntry[] // scene XMLs and everything they reference (the union)
  meta: FileEntry
  policies: { name: string; header: FileEntry; blob: FileEntry }[]
}

export interface AssetManifest {
  version: string
  ducks: Record<string, DuckEntry>
}

export type DuckName = 'open' | 'micro'

export const manifest = manifestJson as AssetManifest

/** Where the asset files are served from (no trailing slash), and whether by sha256 or by path. */
export interface AssetSource {
  base: string
  byHash: boolean
}

/** VITE_ASSETS_BASE, if set and not empty, is a content-addressed store; else public/assets/. */
export function assetSource(env: string | undefined = import.meta.env.VITE_ASSETS_BASE): AssetSource {
  const remote = env?.trim()
  if (remote) return { base: remote.replace(/\/+$/, ''), byHash: true }
  return { base: `${import.meta.env.BASE_URL}assets`.replace(/\/+$/, ''), byHash: false }
}

/** The URL of one file: `path` is relative to the assets base, e.g. "open/meta.json". */
export function assetUrl(src: AssetSource, path: string, sha256?: string): string {
  if (!src.byHash) return `${src.base}/${path}`
  if (!sha256) throw new Error(`${path}: no sha256, and the asset store is content-addressed`)
  return `${src.base}/sha256/${sha256}`
}

/** Reads one file (path relative to the assets base); calls `onBytes(n)` as chunks arrive. The
 *  sha256 is passed for readers that fetch by content; readers keyed by path can ignore it. */
export type ByteReader = (path: string, onBytes: (n: number) => void, sha256?: string) => Promise<Uint8Array>

/** The browser reader: fetch, streamed so progress moves while a file downloads. */
export function fetchReader(src: AssetSource = assetSource()): ByteReader {
  return async (path, onBytes, sha256) => {
    const url = assetUrl(src, path, sha256)
    const res = await fetch(url)
    if (!res.ok || !res.body) throw new Error(`${src.byHash ? `${path} (${url})` : url}: HTTP ${res.status}`)
    const reader = res.body.getReader()
    const chunks: Uint8Array[] = []
    let n = 0
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      chunks.push(value)
      n += value.length
      onBytes(value.length)
    }
    const out = new Uint8Array(n)
    let at = 0
    for (const c of chunks) {
      out.set(c, at)
      at += c.length
    }
    return out
  }
}

export async function sha256Hex(bytes: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>)
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('')
}

export interface Progress {
  received: number
  total: number
}

/** Read `entries` (paths relative to `prefix`), verifying each one's size and sha256. */
export async function readVerified(
  entries: FileEntry[],
  prefix: string,
  read: ByteReader,
  onProgress?: (p: Progress) => void,
): Promise<Map<string, Uint8Array>> {
  const total = entries.reduce((s, e) => s + e.bytes, 0)
  let received = 0
  onProgress?.({ received, total })
  const got = await Promise.all(
    entries.map(async (e) => {
      const bytes = await read(
        `${prefix}/${e.path}`,
        (n) => {
          received += n
          onProgress?.({ received: Math.min(received, total), total })
        },
        e.sha256,
      )
      if (bytes.length !== e.bytes) throw new Error(`${prefix}/${e.path}: ${bytes.length} bytes, expected ${e.bytes}`)
      const sha = await sha256Hex(bytes)
      if (sha !== e.sha256) throw new Error(`${prefix}/${e.path}: sha256 ${sha} != manifest ${e.sha256}`)
      return [e.path, bytes] as const
    }),
  )
  return new Map(got)
}

export interface LoadedDuck {
  duck: DuckName
  root: string // virtual FS folder, e.g. "/open"
  entry: string // scene path relative to root
  meta: DuckMeta
}

// files already written into the virtual FS, per duck (MuJoCo's module is one per page)
const written = new Map<DuckName, Set<string>>()

/** Bytes still to download for `scene` (0 once it is in the virtual FS). */
export function sceneBytes(duck: DuckName, scene: string): number {
  const d = manifest.ducks[duck]
  const have = written.get(duck)
  const own = new Set(d.scene_files[scene] ?? [])
  return d.files.filter((e) => own.has(e.path) && !have?.has(e.path)).reduce((s, e) => s + e.bytes, 0)
}

/** Download (or read) the files `scene` needs that aren't in the virtual FS yet, verify them, and
 *  write them under /<duck>/. Scenes share their meshes, so a second scene fetches only its own. */
export async function loadScene(
  mj: Mujoco,
  duck: DuckName,
  scene: string,
  opts: { read?: ByteReader; onProgress?: (p: Progress) => void } = {},
): Promise<void> {
  const d = manifest.ducks[duck]
  const own = d?.scene_files[scene]
  if (!own) throw new Error(`assets.json: no scene '${scene}' for '${duck}'`)
  const have = written.get(duck) ?? new Set<string>()
  written.set(duck, have)
  const need = new Set(own.filter((p) => !have.has(p)))
  const entries = d.files.filter((e) => need.has(e.path))
  const files = await readVerified(entries, duck, opts.read ?? fetchReader(), opts.onProgress)
  writeScene(mj, `/${duck}`, files)
  for (const p of files.keys()) have.add(p)
}

/** Download (or read) one duck's meta.json and its default scene's files (verified), and write the
 *  scene into MuJoCo's virtual FS under /<duck>/. Other scenes: loadScene. Policies: loadPolicyFiles. */
export async function loadDuck(
  mj: Mujoco,
  duck: DuckName,
  opts: { read?: ByteReader; onProgress?: (p: Progress) => void } = {},
): Promise<LoadedDuck> {
  const d = manifest.ducks[duck]
  if (!d) throw new Error(`assets.json has no duck '${duck}' (run web_export.py --duck ${duck})`)
  const read = opts.read ?? fetchReader()
  const total = sceneBytes(duck, d.entry) + d.meta.bytes
  let metaGot = 0
  let sceneGot = 0
  const report = () => opts.onProgress?.({ received: Math.min(sceneGot + metaGot, total), total })
  const [metaFiles] = await Promise.all([
    readVerified([d.meta], duck, read, (p) => {
      metaGot = p.received
      report()
    }),
    loadScene(mj, duck, d.entry, {
      read,
      onProgress: (p) => {
        sceneGot = p.received
        report()
      },
    }),
  ])
  const meta = JSON.parse(new TextDecoder().decode(metaFiles.get(d.meta.path)!)) as DuckMeta
  return { duck, root: `/${duck}`, entry: d.entry, meta }
}

/** One exported policy: its JSON header and float32 blob (see src/policy/mlp.ts). */
export async function loadPolicyFiles(
  duck: DuckName,
  name: string,
  read: ByteReader = fetchReader(),
): Promise<{ header: unknown; blob: Float32Array }> {
  const p = manifest.ducks[duck]?.policies.find((x) => x.name === name)
  if (!p) throw new Error(`assets.json: no policy '${name}' for '${duck}'`)
  const files = await readVerified([p.header, p.blob], duck, read)
  const bin = files.get(p.blob.path)!
  // copy: the blob is little-endian float32 and the Float32Array needs 4-byte alignment
  const blob = new Float32Array(bin.slice().buffer, 0, bin.length / 4)
  return { header: JSON.parse(new TextDecoder().decode(files.get(p.header.path)!)), blob }
}
