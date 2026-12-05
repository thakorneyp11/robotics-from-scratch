# Duck Lab (web)

Project 01's ducks running live in the browser: MuJoCo compiled to WASM (`@mujoco/mujoco`), drawn with three.js, UI in React + Tailwind v4 + shadcn/ui. Colours and fonts come from `common/web/tokens.css`; no colour literal belongs in `src/`.

```sh
# from projects/01-duck-brain: export the scenes, meta and policies into web/public/assets/
uv run --no-sync python web_export.py --duck all --fixtures   # --check verifies an export
# then, in web/
npm install
npm run dev        # http://127.0.0.1:5173/#open-dissect   (#spike: the MuJoCo spike, dev builds only)
npm run typecheck && npm run lint && npm run test && npm run build
```

`web_export.py` copies each duck's scene files from `vendor/` into `public/assets/<duck>/` (gitignored), checks the copy compiles to the same model, and writes `meta.json` (joints, servos, sensors, file:line sources) and each policy as a JSON header plus a float32 blob. The committed `assets.json` lists every file with its size and sha256; the page downloads against it and shows real byte progress. `--fixtures` adds `public/assets/fixtures/` (onnxruntime outputs, a sim rollout) for the tests, which skip when it is missing.

Routes: `#<duck>-<mode>`, e.g. `#open-dissect`. The Microduck and the Puppet and Walk modes are not built yet.
