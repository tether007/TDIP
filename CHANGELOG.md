# Changelog

All notable changes to DIP-Sim (thermal camera simulator with Deep Image Prior restoration).

**How to read this file.** Newest first. Each entry says what changed, why, and how it was checked.
Numbers quoted here come from runs on the development laptop (NVIDIA RTX PRO 1000 Blackwell, 8 GB).
"Synthetic" means a generated test image, not a real thermal or paper image. Entries marked
*(reconstructed)* were written from git history and the README after the fact.

Rules for keeping this file current:
- Every code change gets an entry under **Unreleased** in the same work session.
- Every claimed improvement lists the benchmark that supports it. Ideas that did not help are
  recorded under **Tried and rejected**, not deleted.
- When a version is committed, move its entry under a dated heading with the commit hash.

---

## [Unreleased]

### Changed
- **Branding: TDIP logo replaces the default look.** Source is `frontend/public/logo.jpg`
  (black "TDIP" wordmark with a green square, on white).
  - The black text would be invisible on the dark UI, so the generated mark keeps the green
    square and recolours the text to the theme text colour (`--text`, `#e9ebee`) on a
    transparent background. Output `frontend/public/logo-mark.png`.
  - `favicon.ico` (16, 24, 32, 48, 64, 128, 256 px, PNG-in-ICO) and `icon-192.png` show the mark on
    a rounded tile in the theme page colour (`--page`, `#16181b`).
  - The small flame icon in the ribbon is replaced by the logo mark.
  - The title line "Thermal Sim / Thermal imaging simulator - Deep Image Prior restoration" is removed
    from the top of the page. Browser tab title is now "TDIP" (was "Thermal DIP Denoiser").
    The flame icon is still used for the "Thermal" view button.
  - Regenerate the assets with `backend\.venv\Scripts\python tools\make_brand_assets.py`
    (new script `tools/make_brand_assets.py`). The original `logo.jpg` is not modified.
  - Files: `frontend/index.html`, `frontend/src/App.jsx`, `frontend/src/components/Toolbar.jsx`,
    `frontend/src/styles.css`, `frontend/public/*`.
  - Checked: the mark and tile were rendered and inspected; the ICO has 7 valid PNG entries;
    the built app serves `/favicon.ico`, `/logo-mark.png`, `/icon-192.png` with HTTP 200.
    Not yet viewed in a real browser tab (browsers cache favicons, so a hard refresh is needed).

### Added
- **Documentation for every top-level folder.** New or rewritten: `README.md` (overview, quick
  start, how a capture works, limits, troubleshooting), `backend/README.md` (modules, presets,
  algorithms, full API reference), `frontend/README.md` (folder map, scene model, thermal shader,
  capture flow, inpainting panel), `ml-models/README.md` (notebook, weights, which files are
  present), `assets/README.md`, `tools/README.md`.
  - Checked against the code: preset tables, step limits, route list (from the app's OpenAPI
    schema), CORS origins, image and upload limits, job retention, hole-coverage limits, keyboard
    shortcuts, storage key, live-view limits, and all relative links between the READMEs.
  - Notebook figures in `ml-models/README.md` are quoted from the notebook and labelled as such;
    they were not re-measured.
  - `tools/` is listed in `.gitignore`, so `tools/README.md` and the script are not tracked by git
    unless that line is removed.
  - Not done: sub-folder READMEs (`backend/app`, `frontend/src`); their layout is described in the
    parent READMEs instead.
- **Thermal image panels on the 3D stage ("Add image").** A thermal image (TIFF, PNG, JPG, BMP)
  can be placed in the scene as a flat panel, for demos.
  - The backend decodes the file (`POST /api/preview-image`), because browsers cannot read
    16-bit TIFF. The panel shows in the shaded view as grayscale, in the thermal view in the
    inferno palette, and in the camera's live feed. It has a position, rotation and width, and
    keeps the image proportions.
  - **Capture behaviour, per panel ("On capture"):**
    - *Denoise the original image* (default): when the active camera is aimed at the panel (its
      centre is inside the camera's field of view), Capture sends the original file straight to
      the denoiser through the existing upload path. No sensor noise is added. A status-bar
      notice says which image is being denoised. If the camera is not aimed at any such panel,
      Capture renders the 3D scene as before.
    - *Photograph it through the camera*: the panel is part of the radiometric scene; pixel values
      map linearly to the panel's "Coolest pixel" and "Hottest pixel" temperatures (default 20 to
      60 C, editable), air attenuation applies, then the sensor model adds noise and DIP denoises.
      The mapping is an assumption: raw sensor counts are not calibrated to degrees.
  - Image panels are not saved with the scene (the files cannot be serialised), like imported 3D
    models. Reloading the page removes them.
  - The "Add test noise" setting of the Capture tab also applies to this path, which gives PSNR/SSIM.
  - Files: `backend/app/main.py`, `frontend/src/sim/imageAssets.js`, `images.js`, `thermal.js`,
    `presets.js`, `frontend/src/capture.js`, `store.js`, `components/Viewport.jsx`,
    `Toolbar.jsx`, `Properties.jsx`, `ModelTree.jsx`.
  - Checked in headless Chrome against the running app with `assets/FLIR_00001.tiff`: the file
    input added the panel; shaded view, thermal view and live feed all showed it; Capture with the
    camera aimed at it denoised the original (640x512, Skip+, finished on the GPU in about 80 s)
    and the results dock showed the input/restored comparison. Not checked: "through the camera"
    capture mode end to end (only its rendering in the live feed), and Firefox/Edge.
  - **Finding (existing denoiser, not changed):** on this nearly noise-free FLIR frame (estimated
    noise 0.23%), the default 1000 steps of Skip+ leave the output visibly softer than the input
    (plate, wires and leaf edges blurred; mean absolute difference 19.2 counts). At 3000 steps
    these details come back (difference 12.0 counts) but leaf texture is still softer than the
    input, and the run takes about 170 s. One image, one seed. For clean frames, a higher
    iteration count or skipping denoising is advisable. Not tuned yet.
- **Inpaint tab: "The image already contains the mask" checkbox.** The hole is found inside the
  uploaded image, so no separate mask file is needed.
  - Detection order on *Auto-detect*: transparent pixels, then a flat marker colour (magenta, green,
    red or blue first, then white or black chosen by how solid the area is), then for
    grayscale/thermal images the solid white or black area.
  - A dropdown forces the colour when Auto picks the wrong area. Clear error messages when nothing
    matches (marker must cover 0.05% to 60% of the image).
  - For grayscale images the value range is taken from the known pixels only, so a saturated
    white block cannot squash the temperature scale.
  - Files: `backend/app/inpaint.py` (`load_embedded`), `backend/app/inpaint_api.py`
    (`embedded_mask`, `marker` form fields), `frontend/src/api.js`,
    `frontend/src/components/InpaintPanel.jsx`.
  - Checked: magenta block in PNG and JPEG (q90), white block among black specks, 16-bit
    grayscale with white or black block, RGBA transparency, plus error cases (clean image, forced
    colour absent, forced colour on grayscale). All detected the block with 100% coverage.
    One short end-to-end job completed. Not yet clicked through in the browser.
- **One-click local demo.** `start-demo.bat` starts the backend and opens `http://localhost:8000`.
  The backend now serves the built frontend (`frontend/dist`) from the same port, so one process
  is enough. Needs no network once `dist` exists.
  - Checked: `/`, the JS bundle, `/api/models`, `/api/inpaint/presets` all return 200.
- `CHANGELOG.md` (this file).

### Fixed
- Port 8000 held by a leftover server from earlier in the session made the new server fail to
  start (`[Errno 10048]`) and the old copy answered without the page-serving code (404 on `/`).
  Leftover processes stopped. No code change; recorded because it looks like a bug from outside.

### Environment findings (affect deployment and model downloads)
- npm registry is the company Artifactory (`sres.web.boeing.com/.../npm-releases/`), with a
  company CA bundle. `npx http-server` fails off the company network because it downloads its
  package first. This is not a localhost problem.
- pip uses the company Artifactory as well (`.../pypi-releases/simple`).
- Probed from the work laptop (HEAD requests, nothing downloaded): the company proxy
  (`www-proxy.web.boeing.com`) refuses tunnels to github.com, objects.githubusercontent.com,
  huggingface.co, cdn-lfs.huggingface.co, download.pytorch.org and pypi.org. The Artifactory
  PyPI mirror answers 403 without credentials. Pretrained model weights therefore cannot be
  downloaded on this machine.
- Python 3.14, torch 2.11.0+cu128 (CUDA available), numpy 2.5.5, OpenCV 5.1.0 (headless) in
  `backend/.venv`.
- `assets/` holds four FLIR thermal samples (two 16-bit TIFF, two 8-bit JPEG, 640x512). They are
  usable as real thermal test data. They have not been benchmarked yet.
- The DIP paper PDF now lives in `ml-models/`.

### Decisions
- **Pretrained first fill (e.g. LaMa) + DIP refinement: dropped, not started.** Reason: the owner
  decided not to use pretrained models, and the network blocks the downloads anyway. No code was
  written for it. The inpainting feature stays as the DIP-only implementation in 0.3.0 plus the
  embedded-mask checkbox above, and is treated as final for now.
- The ideas listed to the owner but not built: seed and flip/rotate ensembles, output averaging
  for inpainting, hidden-patch validation to choose recipe and step, classical warm start,
  TV/DeepRED-style regularisers, Fourier-feature input. None was tested in this project, and the
  expected gains (about 1 to 4 dB) come from memory of the literature, not from our runs.

---

## [0.3.0] - 2026-12-11 - commit `cbe4b8c` "Added the Inpainting feature into the sim"

### Added
- **Deep Image Prior inpainting**, following `inpainting.ipynb` of the DIP paper (arXiv 1711.10925).
  - Three recipes from the notebook: *small holes* (kate/peppers: skip net with 128-channel skips,
    32-channel noise input, 6000 steps, noise 0.03), *large hole, textured* (library: depth-6 net,
    no skips, 1-channel noise input, 3000 steps) and *large hole, smooth* (vase: pixel-coordinate
    input, no skips, 5000 steps). "Auto" picks small-hole when the widest point of the hole is
    8 px or less from its edge, else large-texture.
  - `ConfigurableSkipNet` in `backend/app/skip_net.py` reproduces the reference `skip()` network
    with per-scale channels and filters.
  - Differences from the notebook, all deliberate: the image is padded instead of cropped (padded
    pixels count as unknown), known pixels are copied back unchanged into the result, the hole is
    grown by 1 px, and the notebook's `param_noise` is not applied because it has no effect there.
  - Inputs: image plus mask file (with a "white marks the hole" switch for the paper's masks), or a
    generated hole (random pixels, scratches, centre block). Generated holes treat the upload as
    the original, so the result is scored: PSNR, SSIM, and PSNR inside the hole only.
  - Classical Telea inpainting (OpenCV) is computed for every job as a comparison.
  - 16-bit grayscale (thermal) and RGB images are supported. Gray results download with the
    original value range.
  - Files: `backend/app/inpaint.py`, `backend/app/inpaint_api.py`, `backend/app/runtime.py`
    (one shared GPU job executor for denoising and inpainting), `frontend/src/components/InpaintPanel.jsx`,
    ribbon tab "Inpaint".
  - Checked (synthetic 192x128 16-bit image, small-hole recipe, 3000 steps, one seed):
    hole PSNR DIP 47.2 dB vs Telea 34.8 dB on 50% random pixels, and 45.5 dB vs 35.2 dB on
    scratches. Run time 41 to 54 s. At 100 to 150 steps DIP often loses to Telea on smooth
    content, so default step counts matter. Large-hole recipes were only smoke-tested.
- A bug found and fixed during testing: the depth-6 recipe crashed on small images because the
  deepest feature map was too small for reflection padding. The canvas is now at least
  3 cells wide at the deepest scale.

### Removed
- **Super-resolution** (`backend/app/sr.py`, `backend/_sr_test.py`). It was added in `cb8f14a`
  from `super-resolution.ipynb` and removed on the owner's decision to focus on inpainting.
  It was never benchmarked.

---

## [0.2.0] - 2026-12-11 - commit `cb8f14a` "Major codebase push" *(reconstructed)*

### Added
- Reference-free metrics for uploaded thermal images: estimated noise sigma before and after,
  noise reduction in dB, similarity to the input. PSNR/SSIM against the truth need a clean image,
  so uploads without one cannot have them.
- **Add test noise** option (Capture tab): the uploaded file is treated as clean, Gaussian noise
  is added, and the dashboard shows PSNR/SSIM against the original, the selection-rule table and
  the best-PSNR marker, as for simulator captures.
  - Checked on a synthetic 128x128 image with noise 0.1: PSNR 20.3 to 26.6 dB.
    Reference-free path on noise 6/255: estimated noise 4.6% to 0.13%.
- DIP paper PDF and `super-resolution.ipynb` added to the repo.
- Changes to `engine.py`, `imaging.py`, `main.py`, `capture.js`, `ResultsDock.jsx`,
  `Properties.jsx`, `presets.js`, `store.js`.

---

## [0.1.0] - 2026-12-08 - commit `4dfab68` "Version-1 of the codebase" *(reconstructed from README)*

### Added
- **Thermal Sim**: CAD-style 3D scene editor (React, Three.js, Vite) with thermal cameras, a
  radiometric shader (emissivity, reflected ambient, vertical gradient, air attenuation), and a
  capture button.
- **Sensor model** (`sensor.py`): optics blur, NETD noise, stripe noise, dead pixels, ADC
  quantisation. The blurred, noise-free frame is kept as ground truth for scoring.
- **DIP denoising engine** (`engine.py`): a fresh network per image, random input, Adam or L-BFGS
  (strong-Wolfe line search), divergence guard.
  - Presets: the notebook networks (`model_1`, U-Net, U-Net L-BFGS, attention Res-U-Net, optimized)
    and the DIP paper's skip network (`Skip`, and `Skip+` with stuck-pixel masking and a
    bias-corrected output average).
  - Best-output selection: *reference* (PSNR against clean, simulation only), *blind* (noise-level
    discrepancy rule, or windowed output variance for uploads), *last step*.
  - Saved `.pth` weights usable as an optional warm start (usually scores worse than fresh start).
- FastAPI backend (`/api/models`, `/api/captures`, `/api/jobs`, image, raw and download endpoints).
- Upload path for external thermal images (TIFF, PNG, JPG, BMP).
- Notebooks `ml-models/MPP_Preprocessing.ipynb` and the five `.pth` files supplied by the owner.
  No ML models were written by this project; only the backend and frontend.

---

## Tried and rejected
*(Nothing yet. Methods that fail the benchmark are listed here with their numbers.)*

## Open questions
- No benchmark of the inpainting recipes on real thermal images (the `assets/` FLIR files) or
  over several seeds exists yet. The 0.3.0 numbers come from one synthetic image and one seed.
- The large-hole recipes (library, vase) were only smoke-tested, so their quality on real data
  is unknown.
- Optional ideas not built are listed under Decisions above.
- Default denoising settings are not tuned for low-noise real frames (see the finding under
  "Thermal image panels"). A benchmark of step counts on the four FLIR samples would settle it.
