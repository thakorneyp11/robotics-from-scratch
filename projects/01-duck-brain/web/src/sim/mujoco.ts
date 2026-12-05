// MuJoCo WASM: one module per page, scene files written into its Emscripten virtual FS.
import loadMujoco, { type MainModule, type MjModel } from '@mujoco/mujoco'

export type Mujoco = MainModule

let modulePromise: Promise<Mujoco> | null = null

/** The MuJoCo WASM module, instantiated once (React StrictMode mounts effects twice). */
export function getMujoco(): Promise<Mujoco> {
  modulePromise ??= loadMujoco()
  return modulePromise
}

/** A scene as relative path -> file bytes, e.g. "scene_flat_terrain.xml", "assets/head.stl". */
export type SceneFiles = Map<string, Uint8Array>

function mkdirp(mj: Mujoco, dir: string): void {
  let path = ''
  for (const part of dir.split('/').filter(Boolean)) {
    path += `/${part}`
    if (!mj.FS.analyzePath(path, false).exists) mj.FS.mkdir(path)
  }
}

/** Write every file under `root` in the virtual FS (overwrites), so the XML's
 *  <include file> and meshdir-relative <mesh file> paths resolve like on disk. */
export function writeScene(mj: Mujoco, root: string, files: SceneFiles): void {
  for (const [rel, bytes] of files) {
    const full = `${root}/${rel}`
    mkdirp(mj, full.slice(0, full.lastIndexOf('/')))
    mj.FS.writeFile(full, bytes)
  }
}

/** Compile `entry` (relative to `root`) from the virtual FS. Throws on XML/mesh errors. */
export function loadModel(mj: Mujoco, root: string, entry: string): MjModel {
  return mj.MjModel.from_xml_path(`${root}/${entry}`)
}

/** Browser side: fetch `manifest.json` under `baseUrl` and every file it lists. */
export async function fetchScene(baseUrl: string): Promise<SceneFiles> {
  const res = await fetch(`${baseUrl}/manifest.json`)
  if (!res.ok) throw new Error(`${baseUrl}/manifest.json: HTTP ${res.status}`)
  const { files } = (await res.json()) as { files: string[] }
  const entries = await Promise.all(
    files.map(async (rel) => {
      const r = await fetch(`${baseUrl}/${rel}`)
      if (!r.ok) throw new Error(`${baseUrl}/${rel}: HTTP ${r.status}`)
      return [rel, new Uint8Array(await r.arrayBuffer())] as const
    }),
  )
  return new Map(entries)
}
