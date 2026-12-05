# Duck Lab (web)

Project 01's ducks running live in the browser: MuJoCo compiled to WASM (`@mujoco/mujoco`), drawn with three.js, UI in React + Tailwind v4 + shadcn/ui. Colours and fonts come from `common/web/tokens.css`; no colour literal belongs in `src/`.

```sh
npm install
npm run dev        # http://127.0.0.1:5173  (#spike opens the Open Duck spike)
npm run typecheck && npm run lint && npm run test && npm run build
```

`public/assets/open/` holds the Open Duck scene XML and STL meshes copied from `vendor/` (gitignored). The tests that need it skip when it is missing.
