# TDIP (DIP-Sim)

A thermal-camera simulator with **Deep Image Prior (DIP)** restoration. You build a 3D scene,
point a simulated thermal camera at it, and press **Capture**. The frame goes through a sensor
noise model and is then denoised by a network that is fitted to that one image, with no training
data. The app can also denoise an uploaded thermal image and **inpaint** (fill in) missing regions.

The method is from Ulyanov, Vedaldi and Lempitsky, *Deep Image Prior* (arXiv 1711.10925).
The networks in `ml-models/` and the notebook behind them are the owner's own experiments.
Everything else (backend, frontend, sensor model, inpainting) is in this repository.

| Folder / file | What it is | Docs |
|---|---|---|
| [`backend/`](backend/README.md) | FastAPI server: sensor model, DIP engine, inpainting, REST API | [backend/README.md](backend/README.md) |
| [`frontend/`](frontend/README.md) | React + Three.js app: 3D scene editor, results viewer, inpainting panel | [frontend/README.md](frontend/README.md) |
| [`ml-models/`](ml-models/README.md) | The owner's research notebook and two saved weight files | [ml-models/README.md](ml-models/README.md) |
| [`assets/`](assets/README.md) | Four sample thermal images for demos and tests | [assets/README.md](assets/README.md) |
| [`tools/`](tools/README.md) | Maintenance scripts (logo and favicon generator). Git-ignored | [tools/README.md](tools/README.md) |
| `start-demo.bat` | One-click local demo launcher (Windows) | below |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed, how it was checked, what was rejected | |

---

## What it does

1. **Simulate and denoise (3D scene).** Place boxes, cylinders, spheres, imported 3D models and
   thermal image panels. Each object has a temperature, a vertical temperature gradient and an
   emissivity. Press **Capture**: the camera renders the scene as temperatures in degrees C, the
   sensor model adds realistic noise, and DIP restores the frame. Results show a before/after
   slider, PSNR/SSIM against the noise-free scene, a temperature read-out under the cursor and the
   optimisation curves.
2. **Denoise an uploaded image.** TIFF (including 16-bit), PNG, JPG or BMP. Colour images keep their
   colours: the network restores brightness and the original colour is recombined.
3. **Inpaint.** Upload an image plus a mask, or an image that already contains its hole, or let the
   app punch a test hole into a clean image and score the result. Compared against classical
   (Telea) inpainting.
4. **Image panels on the stage (demo).** Put a thermal image into the 3D scene. If the active camera
   is aimed at it, Capture denoises the original image directly.

## Quick start

### Demo mode (one process, recommended for presenting)

Needs the Python environment in `backend/.venv` and a built frontend (`frontend/dist`). Both are
already present on the development laptop.

```
start-demo.bat
```

This starts the backend on `http://127.0.0.1:8000`, serves the built frontend from the same port
and opens the browser. Close the window to stop. It needs no network once `frontend/dist` exists.
If `frontend/dist` is missing, the script runs `npm install` and `npm run build`, and those need
access to your npm registry.

### Development mode (hot reload)

Terminal 1, the backend:

```
cd backend
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Terminal 2, the frontend:

```
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` to the backend on port 8000.

### First-time setup of the backend environment

```
cd backend
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
```

Install PyTorch for your hardware first (the CUDA build above, or the CPU build). The project was
developed with Python 3.14 and `torch 2.11.0+cu128` on an NVIDIA RTX PRO 1000 laptop GPU (8 GB).
Other versions are untested. Without a GPU everything still works, but a run is many times slower.

## How a capture works

```
 3D scene ──render──► clean frame (deg C) ──sensor model──► noisy frame ──DIP──► restored frame
                          │                                    │                    │
                          └── truth (blurred, noise-free) ─────┴───── PSNR / SSIM ───┘
```

1. **Render.** The browser renders the scene from the camera into a float render target. A shader
   gives each pixel a temperature: emissivity (reduced at grazing angles), reflected ambient,
   vertical gradient and air attenuation. This is a simplified radiometric model, not a
   heat-transfer solver.
2. **Sensor model.** The frame is posted to `POST /api/captures`. The server applies optics blur,
   random noise (NETD), column stripe noise, stuck pixels and ADC quantisation. The blurred,
   noise-free frame is kept as ground truth for scoring.
3. **DIP.** A fresh network is built, a random input of the same size is drawn, and an optimiser
   fits `network(input)` to the noisy frame. Early in the run the network reproduces the image
   structure; later it starts to reproduce the noise as well. The result is therefore taken from a
   chosen step, not the last one by default.
4. **Choosing the step.** *Reference* picks the best PSNR against the clean scene (simulation only).
   *Blind* needs no clean image: it takes the first step where the output is as far from the noisy
   frame as the expected noise level (from the sensor spec for captures, estimated from the image
   for uploads). *Last step* takes the final one.

Inpainting uses the same idea with a different loss: the network is fitted only to the pixels that
are known, and its structure fills the hole. Details are in [backend/README.md](backend/README.md).

## Using the app

| Task | Where |
|---|---|
| Add objects, cameras, 3D models, image panels | **Home** tab |
| Switch view (iso, front, top...), projection, shaded / wireframe / thermal display | **View** tab |
| Pick the denoising model, iterations, best-output rule; denoise an image file | **Capture** tab |
| Inpainting | **Inpaint** tab, then **Open inpainting** |
| Camera, sensor and engine settings | Properties panel (right side) with the camera selected |

Keyboard: `W` move, `E` rotate, `R` scale, `Q` select, `1` to `4` standard views, `Del` delete,
`Ctrl+D` duplicate, `Esc` deselect. The scene (except imported 3D models and image panels) is
saved in the browser and restored on reload.

## Limits to know about

- **One job at a time.** Denoising and inpainting share one GPU worker. Jobs live in memory and
  are lost when the server restarts (the newest 12 denoising and 8 inpainting jobs are kept).
- **Image size:** at most 1024 x 768 pixels (786,432). Uploads are limited to 64 MB.
- **No authentication.** Run it on `127.0.0.1` as `start-demo.bat` does. CORS only allows
  `localhost:5173` and `127.0.0.1:5173`.
- **Speed (measured on the development laptop):** Skip+ denoising of a 640 x 512 frame takes about
  1 to 1.5 minutes at its default 1000 steps and about 3 minutes at 3000 steps. A small-hole
  inpainting run on a 192 x 128 image at 3000 steps takes about 40 to 55 seconds.
- **Very clean images.** On a nearly noise-free real frame (`assets/FLIR_00001.tiff`, estimated noise
  0.23%) the default 1000 steps leave the result visibly softer than the input; 3000 steps recovers
  most detail. See [CHANGELOG.md](CHANGELOG.md) for the numbers.
- **No automated test suite.** Behaviour was checked with ad-hoc scripts and runs, recorded in
  the changelog.
- **No LICENSE file** has been added yet.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `[Errno 10048]` / "only one usage of each socket address" | Port 8000 is already used by an older server. Close the old window, or run `taskkill /F /IM python.exe`, then start again. |
| `localhost:8000` shows `{"detail":"Not Found"}` | The server that answered is an older copy without the page-serving code, or `frontend/dist` does not exist. Restart the server; run `npm run build` in `frontend/` if needed. |
| `npm install` or `npx` fails at home | The npm registry on this machine is a company-internal mirror that is only reachable on the company network or VPN. Demo mode does not need npm. |
| Header says `cpu` instead of `cuda` | PyTorch was installed without CUDA, or the GPU is not available. |
| "GPU ran out of memory" | Use a smaller image or camera resolution. |
| Favicon or logo looks old | Browsers cache favicons. Hard-refresh with `Ctrl+F5`. |

## Credits and data

- *Deep Image Prior*, Ulyanov, Vedaldi, Lempitsky, arXiv 1711.10925. The skip network and the
  denoising and inpainting recipes are re-implemented from the paper's notebooks and reference code
  (Apache License 2.0, https://github.com/DmitryUlyanov/deep-image-prior).
- The notebook in `ml-models/` fits its networks to a frame of the FLIR ADAS thermal dataset
  (Kaggle: `deepnewbie/flir-thermal-images-dataset`). The images in `assets/` look like frames from
  that dataset; check the dataset's terms before redistributing them.
