# Duck Lab (web)

Project 01's two ducks, live in the browser. Built by Thakorn Swaengkit ([ThakornS](https://thakorns.com)); every page carries that credit, and the favicon is the TS mark in theme colours. MuJoCo runs compiled to WASM (`@mujoco/mujoco` 4.0.1, the version the Python side runs). three.js draws it. The UI is React, Tailwind v4 and shadcn/ui. Each duck's published policy runs in TypeScript, in the same control loop as the Python ports in `ducks/`.

| Route | What it does |
|---|---|
| `#micro-dissect`, `#open-dissect` | The duck at its home pose: explode it, click a part for its joint, servo and mass, see where each sensor sits. No hash lands here, on the Pollen Microduck, with a one-line intro. |
| `#micro-puppet`, `#open-puppet` | A slider per servo, policy off, on a stand or on the floor. A scope shows target vs angle, with a step test. "default targets" (or a double-click on a row) puts targets back without restarting. On the floor the Microduck starts from `meta.json`'s `puppet.floor_targets` (HOME with the neck pitched further back, from `floor_pose.py`), because it falls from HOME. That pose holds for a while, then tips as the servos sag; reset stands it up again. |
| `#micro-walk`, `#open-walk` | The policy walking, with its control loop on screen: sense, observation, policy, act. Steer it, shove it, drag it, slow it down, step it; "zero command" (or a double-click on a slider) clears the command. The README's experiments are switches. The Microduck has all ten of its policies. |
| `#compare` | Both ducks side by side on the README's "Two ducks" protocol, with one clock, one shove and a table built from each duck's `meta.json`. |

On a phone (under 900 px wide) every route keeps the 3D view pinned at the top and shows one section at a time below it, picked from a tab strip: Dissect has Parts, View and Senses; Puppet has Joints (one group of sliders at a time, each with its own reset), Run, Scope and Servo; Walk has Drive (a thumb pad for forward speed and turn rate), Skills, Shove, Inside (one loop stage at a time) and Tests; Compare puts the two ducks side by side over Run, Live and Specs. Pause, step, speed and reset sit on the view. Held sideways, the view and the sections sit side by side. Desktop keeps its own layout (`src/lab/mobile.tsx`).

Colours and fonts come from `common/web/tokens.css`. No colour literal belongs in `src/`. The credit's facts and the TS glyphs come from `common/brand.py`, through the generated `common/web/brand.ts` and `common/web/favicon.svg` (`make tokens`).

## Run it locally

```sh
# from projects/01-duck-brain (needs the vendor files: uv run python fetch_vendor.py --duck all)
uv run --no-sync python web_export.py --duck all --fixtures
# then, in web/
npm ci
npm run dev        # http://127.0.0.1:5173/
```

Locally, with `VITE_ASSETS_BASE` unset, the page reads its files from `public/assets/<duck>/<path>`. For the deployed set-up, see Deploy.

## Tests

```sh
npm run typecheck && npm run lint && npm run test && npm run build   # in web/
uv run --no-sync pytest projects/01-duck-brain/tests/test_web_export.py   # from the repo root
```

`npm run test` checks the TypeScript against Python. The MLP is checked against onnxruntime, and each sim against fixtures that the Python ports wrote. Those tests skip when `web/fixtures/` is missing, so run the export with `--fixtures` first.

## Assets

`web_export.py` copies each duck's scene files from `vendor/` into `public/assets/<duck>/`. That folder is gitignored. The exporter checks that the copy compiles to the same model. It writes `meta.json`: joints, servos, sensors, the observation layout and `file:line` sources, all read from the code and the compiled model. It writes each policy as a JSON header plus a float32 blob.

The committed `assets.json` lists every file with its size and sha256, plus a version hash over all of them. The page downloads against it, shows real byte progress, and rejects any file whose sha256 doesn't match. `web_export.py --check` recompiles every exported scene and re-verifies the hashes.

`--fixtures` writes `web/fixtures/` for the tests: onnxruntime outputs and sim rollouts. It sits outside `public/`, so `npm run build` copies only what the site loads into `dist/`.

## Deploy

```
browser ─ duck-lab.thakorns.com ─► Vercel project rfs-duck-lab (static Vite build, no secrets)
   └───── https://assets.thakorns.com/ducklab/sha256/<hex> ─► R2 bucket rfs-assets (public read, immutable)
```

The site is a static build on Vercel. The Vercel project's root directory is `web/`. The build also reads files outside it (`common/web/` and `common/assets/fonts/`), so the project must include source files outside the root directory. `vercel.json` holds the build, the security headers and the ignored-build step (`scripts/vercel-ignore.sh`, which skips a build when nothing under `web/`, `common/web/` or the fonts changed).

The Content-Security-Policy allows scripts only from the site itself, and fetches only from the site and `assets.thakorns.com`. `script-src` needs `'unsafe-eval'`: the `@mujoco/mujoco` glue (emscripten's embind) builds its call wrappers with `new Function`, and without it the page never loads MuJoCo. `img-src` allows `data:` for the favicon, which Vite inlines as a data URL. The CSP was checked by serving `dist/` locally with `vercel.json`'s headers and opening the pages in headless Chromium. If you change the CSP, check the pages again the same way: a blocked script shows only as a page that never finishes loading.

The assets are content-addressed: each file is stored once in R2 under its own sha256, at `ducklab/sha256/<hex>`. It is never overwritten and is cached forever. The page still checks every file against `assets.json`.

**The env var.** `VITE_ASSETS_BASE=https://assets.thakorns.com/ducklab`, set in the Vercel project. Vite inlines it into the bundle, so it is public by design; no `VITE_*` variable may hold a secret. With it set, `src/sim/assets.ts` fetches `${VITE_ASSETS_BASE}/sha256/<hex>`; unset, it reads `public/assets/` as in local dev.

**Upload the assets** before a deploy whose `assets.json` changed. From the repo root:

```sh
make upload-assets           # dry run: checks public/assets/ against assets.json, lists what R2 lacks
make upload-assets APPLY=1   # uploads those files
```

The script refuses to upload if a local file is missing or doesn't match `assets.json` (a stale export). It skips files already in R2, so a re-run resumes.

**The R2 key** lives only in `~/.config/rfs/r2.env` (mode 600) on the maintainer's machine, as `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` (optionally `R2_BUCKET`). It is an R2 API token for the one bucket `rfs-assets`, with Object Read & Write and a one-year TTL. Rotate or revoke it in Cloudflare → R2 → API tokens. The bucket needs a CORS rule that allows `GET` and `HEAD` from the site's origin.

**The build check.** Vercel runs `node scripts/check-remote-assets.mjs` before `npm run build`. It sends a HEAD for every file in `assets.json` to `${VITE_ASSETS_BASE}/sha256/<hex>`, and the build fails if any is missing, so a site can't ship ahead of its assets. It warns if the responses lack `immutable` caching or a CORS header. Without `VITE_ASSETS_BASE` it skips. Run it by hand with `npm run assets:check -- --base <url>`.

**Rollback.** Use Vercel's Instant Rollback to an earlier deployment. The upload never overwrites or deletes a file, so an earlier deployment still finds every file it lists.

## How close the browser is to Python

Measured by the tests in `tests/` and the checks in this branch's commits:

- **MuJoCo.** WASM 4.0.1 matches native 4.0.1 to 4.4e-16 in qpos, over 2 s with ctrl held at home.
- **Policies.** The TS MLP matches onnxruntime to 3.9e-7 for Open Duck and 1.1e-6 for all 10 Microduck policies.
- **Open Duck, teacher-forced.** Replaying the Python rollout's ctrl matches its qpos to 1.1e-15.
- **Microduck, teacher-forced.** With Python's targets, BAM matches per physics step: ctrl 9.2e-16, frictionloss 8.3e-16, qpos 3.9e-16. With Python's actions, the walk, `as_trained`, kick and roulade runs stay within 1.6e-10 in qpos. The `as_trained` command delay uses a PCG64 port whose draws equal numpy's.
- **Walk speeds.** Open Duck's browser walk speeds equal Python DuckSim's under the same protocol to 7e-9 m/s. The Microduck, standing 1 s then walking at 0.3 m/s, covers 0.098546 m/s over 3–12 s in the browser and 0.098772 m/s in Python's MicroduckSim.

What is not exact: the closed loop. The TS MLP differs from onnxruntime by about 1e-6, and the policy feeds its own output back in. For Open Duck, over 150 steps, obs stay within 7.0e-6 and actions within 4.6e-7. For the Microduck, the observation first differs by more than 1e-4 at control step 73, and qpos at step 112. After that the two runs walk the same way but are not the same trajectory.

## Licences

- **Microduck meshes:** CC BY-NC-SA 4.0, © Pollen Robotics. The credit line is pinned to every Microduck view.
- **Microduck policies and code:** Apache-2.0.
- **Open Duck sim files:** they come from `Open_Duck_Playground`, which has no licence file. The deployed site hosts them for this non-commercial demo; if the project's author asks, they come down (drop Open Duck from `assets.json` and its routes).
