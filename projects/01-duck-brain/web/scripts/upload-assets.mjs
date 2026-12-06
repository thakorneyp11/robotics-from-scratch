// Upload the Duck Lab's assets to R2, content-addressed: each file once, at ducklab/sha256/<hex>,
// never overwritten. A dry run unless --apply. Run from web/ (or `make upload-assets` at the root):
//   node --env-file=$HOME/.config/rfs/r2.env scripts/upload-assets.mjs [--apply]
// Env: R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET (default rfs-assets).
// Credential values are never printed: errors show only the SDK's error name and message.
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { extname, join } from 'node:path'

import { HeadObjectCommand, PutObjectCommand, S3Client } from '@aws-sdk/client-s3'

import { KEY_PREFIX, WEB, mb, pool, uniqueFiles } from './manifest.mjs'

const APPLY = process.argv.includes('--apply')
const CONCURRENCY = 6
const CONTENT_TYPES = {
  '.xml': 'application/xml',
  '.json': 'application/json',
  '.png': 'image/png',
  '.stl': 'application/octet-stream',
  '.obj': 'application/octet-stream',
  '.bin': 'application/octet-stream',
}

// 1. Every file on disk must match assets.json, or the export is stale: upload nothing.
const files = uniqueFiles()
const bad = []
for (const f of files) {
  const local = join(WEB, 'public', 'assets', f.path)
  if (!existsSync(local)) {
    bad.push(`missing  ${f.path}`)
    continue
  }
  f.body = readFileSync(local)
  const sha = createHash('sha256').update(f.body).digest('hex')
  if (f.body.length !== f.bytes || sha !== f.sha256) bad.push(`differs  ${f.path} (${f.body.length} bytes, sha256 ${sha.slice(0, 12)}…)`)
}
const total = files.reduce((s, f) => s + f.bytes, 0)
if (bad.length) {
  console.error(`public/assets/ does not match assets.json (re-run web_export.py):\n  ${bad.join('\n  ')}`)
  process.exit(1)
}
console.log(`local: ${files.length} unique files, ${mb(total)} (${total} bytes), all match assets.json`)

// 2. R2's S3 API. The key is scoped to this bucket; it lives in ~/.config/rfs/r2.env, not the repo.
const missing = ['R2_ACCOUNT_ID', 'R2_ACCESS_KEY_ID', 'R2_SECRET_ACCESS_KEY'].filter((k) => !process.env[k])
if (missing.length) {
  console.error(`missing env: ${missing.join(', ')}. Put them in ~/.config/rfs/r2.env (chmod 600) and run with node --env-file.`)
  process.exit(1)
}
const bucket = process.env.R2_BUCKET || 'rfs-assets'
const s3 = new S3Client({
  region: 'auto', // required by the SDK, not used by R2
  endpoint: `https://${process.env.R2_ACCOUNT_ID}.r2.cloudflarestorage.com`,
  credentials: { accessKeyId: process.env.R2_ACCESS_KEY_ID, secretAccessKey: process.env.R2_SECRET_ACCESS_KEY },
})
const why = (err) => `${err?.name ?? 'Error'}: ${err?.message ?? ''}`

// 3. HEAD each key: present is done (content-addressed, so never rewritten); 404 is to upload.
const present = []
const toUpload = []
const wrongSize = []
try {
  await pool(files, CONCURRENCY, async (f) => {
    try {
      const head = await s3.send(new HeadObjectCommand({ Bucket: bucket, Key: KEY_PREFIX + f.sha256 }))
      if (head.ContentLength !== undefined && head.ContentLength !== f.bytes) wrongSize.push(`${f.path}: ${head.ContentLength} bytes in R2, ${f.bytes} expected`)
      else present.push(f)
    } catch (err) {
      if (err?.$metadata?.httpStatusCode !== 404) throw err // a 403 or a network error is not "absent"
      toUpload.push(f)
    }
  })
} catch (err) {
  console.error(`HEAD failed, nothing uploaded. ${why(err)}`)
  process.exit(1)
}
if (wrongSize.length) {
  console.error(`objects in R2 with the wrong size (delete them by hand, then re-run):\n  ${wrongSize.join('\n  ')}`)
  process.exit(1)
}

const upBytes = toUpload.reduce((s, f) => s + f.bytes, 0)
for (const f of toUpload) console.log(`${APPLY ? 'put ' : 'would put '} ${KEY_PREFIX}${f.sha256.slice(0, 12)}…  ${f.path}`)

if (APPLY && toUpload.length) {
  try {
    await pool(toUpload, CONCURRENCY, (f) =>
      s3.send(
        new PutObjectCommand({
          Bucket: bucket,
          Key: KEY_PREFIX + f.sha256,
          Body: f.body,
          ContentType: CONTENT_TYPES[extname(f.path).toLowerCase()] ?? 'application/octet-stream',
          CacheControl: 'public, max-age=31536000, immutable',
          Metadata: { path: f.path },
        }),
      ),
    )
  } catch (err) {
    console.error(`upload failed (re-run to resume: present files are skipped). ${why(err)}`)
    process.exit(1)
  }
}

console.log(
  `bucket ${bucket}: ${files.length} unique files, ${present.length} already present, ` +
    `${toUpload.length} ${APPLY ? 'uploaded' : 'to upload'} (${mb(upBytes)})` +
    (!APPLY && toUpload.length ? '. Dry run: add --apply (make upload-assets APPLY=1) to upload.' : ''),
)
