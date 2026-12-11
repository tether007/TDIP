# Frontend

A React single-page app for [TDIP](../README.md): a CAD-style 3D scene editor with simulated thermal
cameras, a results viewer, and an inpainting panel. It talks to the [backend](../backend/README.md)
through `/api/...`.

Stack: React 18, Three.js 0.169 via `@react-three/fiber` and `@react-three/drei`, Zustand for state,
`lucide-react` icons, Vite 5. There is no TypeScript, router or test runner.

## Run

```
cd frontend
npm install
npm run dev        # http://localhost:5173, proxies /api to http://127.0.0.1:8000
npm run build      # writes frontend/dist
npm run preview    # serves dist with Vite (the backend can also serve it)
```

Start the backend too ([../backend/README.md](../backend/README.md)). For demos, `../start-demo.bat`
uses the production build in `dist/`, served by the backend on port 8000, and needs no npm.

`npm install` and `npm run build` need access to your npm registry. If the registry is a company
mirror, run them on the company network and keep `dist/` for later offline use. `frontend/dist/` and
`node_modules/` are git-ignored, so rebuild after changing any source file.

## Folder map

```
frontend/
  index.html            Page shell: title "TDIP", favicon links, theme colour
  vite.config.js        Dev server on port 5173 with /api proxy
  public/               Copied as-is into dist: logo.jpg (source), logo-mark.png,
                        favicon.ico, icon-192.png (generated from logo.jpg)
  src/
    main.jsx            React entry
    App.jsx             Layout: toolbar, model tree, viewport, properties, results dock,
                        status bar, inpainting modal, keyboard shortcuts
    api.js              fetch wrappers for the backend
    capture.js          Capture logic: render, send, or denoise an image panel
    store.js            Zustand store: scene, UI state, latest job, autosave
    styles.css          Theme variables and all styles
    components/
      Toolbar.jsx       Ribbon with the Home, View, Capture and Inpaint tabs
      ModelTree.jsx     List of cameras and scene objects (select, hide)
      Properties.jsx    Edit the selected object, camera, image panel or environment
      Viewport.jsx      The 3D canvas: objects, gizmos, grid, live-view feeder
      LiveView.jsx      Picture-in-picture feed of the active camera
      ResultsDock.jsx   Capture results: slider, read-out, metrics, chart, download
      Compare.jsx       Before/after slider
      Chart.jsx         Loss, PSNR and variance curves with step markers
      InpaintPanel.jsx  Full-screen inpainting workflow
    sim/
      presets.js        Camera and material presets, default scene, object factories
      thermal.js        Radiometric shaders, thermal frame rendering, colour palette painting
      bridge.js         Handles for non-React code (renderer, camera, view buttons)
      imports.js        Importing GLB / STL / OBJ models
      images.js         Adding image panels to the stage (decoded by the backend)
      imageAssets.js    In-memory textures and files for image panels
      inferno.js        Inferno colour table (256 entries)
```

## Scene model

The scene is a list of plain objects in the store. Positions are in metres, rotations in radians.

| `kind` | Extra fields | Notes |
|---|---|---|
| `box`, `cylinder`, `sphere`, `cone`, `torus`, `plane` | `thermal: { temp, grad, emis }` | `temp` in C, `grad` = bottom-to-top temperature difference in K, `emis` 0.02 to 1 |
| `import` | `thermal` | A GLB, STL or OBJ model, scaled so its largest side is 1.5 m and placed on the floor |
| `image` | `image: { width, height, lo, hi, capture, srcLo, srcHi }` | A thermal image panel. `lo`/`hi` map pixel 0..1 to degrees C. `capture` is `"original"` or `"camera"` |
| `camera` | `sensor`, `engine` | See below |

Camera `sensor`: `width`, `height`, `hfov`, `netd` (mK), `fpn` (mK), `dead` (%), `blur` (px), `bits`,
`rmin`, `rmax` (C), `preset`. Camera `engine`: `model`, `iterations` (empty = the model's default),
`selection`, `warm`. These are mapped to the backend's parameter names in `capture.js`.

The default scene has a back wall, floor, steam pipe, motor housing, steel tank, an operator, and one
camera ("Degraded sensor, 320 x 240"). Camera presets: Cooled MWIR 640 x 512, Uncooled LWIR 640 x 512,
Uncooled LWIR 320 x 240, Entry-level 160 x 120, Degraded 320 x 240, Stress test 320 x 240. Nine
material presets (wall, concrete, skin, engine, pipe, polished metal, painted metal, water, PCB)
fill in temperature, gradient and emissivity.

## How the thermal view works

`sim/thermal.js` renders the scene with a custom shader into a float render target, one temperature
per pixel (degrees C):

```
eps_eff  = eps * mix(0.55, 1, |cos(view angle)|)         emissivity falls at grazing angles
T_obj    = temp + gradient * (height fraction - 0.5)
T_app    = eps_eff * T_obj + (1 - eps_eff) * T_ambient    reflected ambient
T_sensor = tau * T_app + (1 - tau) * T_ambient            tau = exp(-k * distance)
```

This is a simplified radiometric model, not a heat-transfer solver. `T_ambient` and `k` are the
Environment settings (select nothing to edit them). The same shaders drive the "Thermal" display
mode of the 3D view, with an inferno palette scaled to the scene's temperature range, and the
live-view panel.

**Image panels** use their own shader: the pixel value (0..1) maps linearly to `lo`..`hi` C, then the
same air attenuation applies. This mapping is an assumption; raw sensor counts are not calibrated to
degrees.

## What a Capture does

1. If a visible image panel set to **Denoise the original image** is inside the active camera's
   field of view, the original file is uploaded to `/api/jobs` and denoised directly. No sensor noise
   is added. A notice in the status bar says which image is used.
2. Otherwise the scene is rendered at the camera's resolution. The capture is refused when the
   render contains invalid values, or the scene has less than 0.5 C of contrast. If the scene goes
   outside the camera's temperature range, a notice warns that values will be clipped.
3. The frame (float32) and the sensor and engine settings are sent to `/api/captures`.
4. `ResultsDock` polls the job every 500 ms, shows a live preview while it runs, and when done shows
   the before/after slider, the hover read-out (noisy, restored and truth values), metrics, a chart of
   the optimisation and a download link.

The **Capture** tab also has "Denoise image file" (any image, no 3D scene) and "Add test noise"
(0 to 0.5). With test noise above 0 the file is treated as clean, noise is added, and PSNR/SSIM are
shown against the original.

## Inpainting panel

Opened from the **Inpaint** tab. Choose an image, then how the hole is defined:

- **The image already contains the mask** (checkbox): the hole is found inside the image. Choose its
  colour, or leave Auto-detect.
- **Upload mask**: a separate mask file, with a switch for which colour marks the missing area.
- **Random pixels, Scratches, Centre block**: a generated hole at 5% to 70%. The image is treated as the
  original and the result is scored against it.

Then pick a recipe (Auto, or one of the three from the DIP paper), iterations and seed, and press
**Inpaint**. A slider compares the result with the hole-marked image, the original, classical (Telea)
inpainting, or the mask. See [../backend/README.md](../backend/README.md#inpainting) for how each option works.

## Persistence

The scene (objects and environment) is saved to `localStorage` under `thermal-sim-scene-v1`, about
300 ms after each change. Imported 3D models and image panels cannot be serialised, so they are not
saved and disappear on reload. **Reset scene** restores the default.

## Keyboard

`W` move, `E` rotate, `R` scale, `Q` select, `1` to `4` isometric/front/top/right views, `Del` or
`Backspace` delete, `Ctrl+D` duplicate, `Esc` deselect. Shortcuts are ignored while typing in a field.

## Branding and theme

The theme colours are CSS variables at the top of `src/styles.css` (page, panel, text, accent,
and so on). The logo is generated for that theme: `public/logo-mark.png` has a transparent background
and light text, and `favicon.ico` and `icon-192.png` show it on a dark tile. To change the logo,
replace `public/logo.jpg` and run `tools/make_brand_assets.py` from the repository root
(see [../tools/README.md](../tools/README.md)).

## Development notes

- In development mode (`npm run dev`) the renderer handles are exposed as `window.__sim` for
  debugging.
- `Viewport.jsx` swaps materials on each object for the Wireframe and Thermal display modes and for
  the thermal render pass, then restores them. Objects register on thermal render layer 1; cameras
  and helpers do not.
- The live view re-renders at most four times per second at no more than 192 pixels wide.
- The bundle is one chunk of roughly 1.1 MB. Vite warns about this; it is harmless for local use.
