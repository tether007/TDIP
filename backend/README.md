# Backend

FastAPI server that applies the thermal sensor model, runs Deep Image Prior (DIP) denoising and
inpainting on the GPU, and serves the built frontend. It does not contain any trained models of its
own: every DIP run fits a fresh network to the one image it is given.

- Entry point: `app/main.py` (`app.main:app`)
- Python 3.14 and `torch 2.11.0+cu128` were used for development
- Part of [TDIP](../README.md). Frontend: [../frontend/README.md](../frontend/README.md)

## Setup and run

```
cd backend
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

`requirements.txt` lists `fastapi`, `uvicorn[standard]`, `python-multipart`, `numpy`,
`opencv-python-headless` and `torchmetrics`. PyTorch is installed separately because the right build
depends on your hardware (use the `cpu` index URL for a CPU-only machine). The server uses CUDA when
available and falls back to the CPU otherwise.

Interactive API docs are at `http://127.0.0.1:8000/docs` while the server runs.

If `../frontend/dist` exists, the server also serves the built web app from `/`. The `/api/...`
routes take precedence, so the same process serves both.

## Module map

| File | Responsibility |
|---|---|
| `app/main.py` | App setup, CORS, denoising endpoints, job store, static frontend mount |
| `app/inpaint_api.py` | Inpainting endpoints and job store (`/api/inpaint`) |
| `app/runtime.py` | The single shared GPU worker (`ThreadPoolExecutor(max_workers=1)`) |
| `app/engine.py` | DIP denoising engine: presets, optimisation loop, best-step selection, PSNR/SSIM |
| `app/inpaint.py` | Inpainting engine: recipes, mask loading and generation, embedded-mask detection, Telea baseline, scoring |
| `app/skip_net.py` | `SkipNet` (denoising) and `ConfigurableSkipNet` (inpainting), after the DIP reference `skip()` network |
| `app/architectures.py` | `DIP_V1`, `UNetDIP`, `AttentionResUNetDIP`, copied from the research notebook |
| `app/sensor.py` | Thermal sensor model (blur, noise, stripes, stuck pixels, quantisation) |
| `app/imaging.py` | Image decoding and normalisation, noise estimation, outlier mask, PNG encoding |

`app/architectures.py` must not be edited casually: the layer names have to match the saved `.pth`
state dictionaries in `../ml-models/`.

## Concurrency and storage

- Jobs run **one at a time**, in submission order, on a shared worker. Denoising and inpainting jobs
  share it, so a long run blocks the next one.
- Jobs are kept **in memory only**: the newest 12 denoising jobs and the newest 8 inpainting jobs.
  Restarting the server clears them. Nothing is written to disk.
- There is no authentication. CORS allows `http://localhost:5173` and `http://127.0.0.1:5173` only
  (the Vite dev server). The built app is served from the same origin, so it needs no CORS.

## Limits

| Limit | Value |
|---|---|
| Image size | at most 1024 x 768 = 786,432 pixels, at least 16 x 16 |
| Upload size | 64 MB (HTTP 413 above that) |
| Capture frame size | width and height 16 to 2048, and the pixel limit above |
| Denoising steps | per preset, see below |
| Inpainting hole | must exist, and cover at most 85% of the image |

## Denoising

### Presets (`GET /api/models`)

| id | Network | Optimiser | Default steps | Max steps | Notes |
|---|---|---|---|---|---|
| `skip_plus` (recommended) | `SkipNet`, 64 channels, 4 skip channels, 5 scales | Adam 0.01 | 1000 | 4000 | 32-channel noise input, output moving average 0.99 with bias correction, stuck-pixel masking |
| `skip_ref` | `SkipNet`, 128 channels | Adam 0.01 | 1500 | 4000 | The DIP paper's recipe, output moving average 0.99, no masking |
| `model_1` | `DIP_V1` encoder-decoder | Adam 5e-4 | 200 | 3000 | Notebook network |
| `model_2_unet` | `UNetDIP` | Adam 5e-4 | 200 | 3000 | Notebook network |
| `model_2_unet_lbfgs` | `UNetDIP` | L-BFGS (strong Wolfe) | 100 | 500 | "steps" = max iterations |
| `model_3_attention_resunet` | `AttentionResUNetDIP` | Adam 5e-4 | 200 | 3000 | Notebook network |
| `model_3_attention_resunet_optimized` | `AttentionResUNetDIP` | Adam 1e-3 | 1500 | 5000 | Notebook network |

The `skip_*` presets use a 32-channel random input (uniform 0 to 0.1) that gets fresh Gaussian noise
(std 1/30) added every step. The notebook networks use a single-channel random input (uniform 0 to 1)
with noise of std 0.01 added to it at every Adam step (L-BFGS uses the fixed input).

`checkpoint_available` is true only when the preset's `.pth` file exists in `../ml-models/`. Right now
that is `model_2_unet_lbfgs` and `model_3_attention_resunet_optimized`. The weights were fitted to one
specific image, so starting from them (the `warm_start` option) usually scores worse than a fresh start.

### The optimisation loop

1. The image is padded to a size the network accepts (a multiple of 8 for the notebook networks, 32
   for `skip_*`), using reflection padding, and cropped back afterwards.
2. For every step the loss is the mean squared error between `network(z)` and the noisy image. With
   masking (`skip_plus`), pixels flagged as outliers (isolated pixels far from their 5 x 5 median) are
   left out of the loss and are filled in by the network.
3. A divergence guard stops a run whose loss becomes NaN, or exceeds 1.5 times its best value and its
   starting value after step 10. The result is then the last stable step.
4. Cancelling a job stops it at the next step.

### Choosing the best step (`selection`)

| Value | Rule |
|---|---|
| `reference` | The step with the best PSNR against a clean reference. Needs one (simulated captures, or an upload with `noise_std > 0`). |
| `blind` | The first step (from step 3) where the robust MSE to the noisy image, `median(r^2) / 0.4549`, falls to the expected noise variance. The noise level comes from the sensor spec for captures, and is estimated from the image for uploads (a 3 x 3 Laplacian-difference estimator). If it is never reached, the last step is used. |
| `final` | The last step. |
| `auto` | `reference` when a clean reference exists, otherwise `blind`. |

When a job has no noise level, the engine falls back to a windowed output-variance rule (ES-WMV).
The API always supplies a noise level, so this path is not reached through the HTTP API.

### Sensor model (`app/sensor.py`)

Applied to a clean frame in degrees C, in this order: Gaussian optics blur (`blur_px`) which also
produces the ground truth, per-pixel noise (`netd_mk`), column stripes plus a smaller per-pixel offset
(`fpn_mk`), clipping to the camera range, stuck pixels at the range limits (`dead_pct`), and
quantisation to `bits`. Captured frames are then normalised with the 0.5th and 99.5th percentiles
(so stuck pixels do not squash the signal).

## Inpainting

### Recipes (`GET /api/inpaint/presets`)

| id | Notebook case | Network | Input | Default steps | Max |
|---|---|---|---|---|---|
| `texture_small` | kate / peppers | 5 scales, 128 channels, 128-channel skips, nearest upsampling | 32-channel noise | 6000 | 12000 |
| `large_texture` | library | 6 scales (16, 32, 64, 128, 128, 128), no skips, 5 x 5 down filters | 1-channel noise | 3000 | 8000 |
| `large_smooth` | vase | 5 scales, 128 channels, no skips | pixel coordinates (x, y) | 5000 | 10000 |

All use Adam 0.01. `auto` picks `texture_small` when no hole pixel is more than 8 pixels from the
hole's edge (thin or scattered holes), and `large_texture` otherwise. `large_smooth` is never chosen
automatically.

### How it works

- The loss is `mse(out * known, image * known)`: the network is fitted to the known pixels only.
- The canvas is padded to a multiple of `2^depth` and at least 3 cells at the deepest scale. Padded
  pixels count as unknown. (The notebook crops instead.)
- The final result keeps every known pixel exactly as uploaded; only the hole comes from the network.
- A hole mask is grown by 1 pixel so soft or compressed mask edges are not trusted.
- A classical Telea inpainting (OpenCV, radius 3) is computed for every job for comparison.
- The notebook's `param_noise` setting is not applied (in the notebook it has no effect).

### Where the hole comes from

| Mode | How |
|---|---|
| Uploaded mask (`mask_type=upload`) | A mask image. With `white_is_hole=true` white marks the missing area; set it to `false` for the paper's masks (white = keep). Mask is min-max scaled and thresholded at 0.5. A mask of a different size is resized (nearest). |
| Generated (`random`, `scratches`, `block`) | `mask_amount` (0.01 to 0.8) of the image. The upload is treated as the **original**, so the result is scored. |
| Embedded (`embedded_mask=true`) | The hole is inside the image itself. See below. |

**Embedded masks.** `marker` is `auto`, `transparent`, `magenta`, `green`, `red`, `blue`, `white` or
`black`. On `auto`:

1. Transparent pixels (alpha below half) are used if there are any.
2. For colour images, pixels within 12 levels (per channel) of magenta, green, red or blue are
   considered first. If none qualifies, white and black are considered, and the one that forms the
   more solid area wins.
3. For grayscale images (including 16-bit), the brightest or darkest value forms the candidate area
   (exact value for 16-bit, within 12 levels for 8-bit), and the more solid area wins.

A candidate must cover between 0.05% and 60% of the image, otherwise the request is rejected with a
message asking you to choose a colour. For grayscale images the value range used for scaling comes from
the known pixels only.

### Metrics

Every finished job has `known_fit_psnr` (how well the network matches the known pixels). Jobs with a
clean original (generated holes) also have `dip` and `baseline` entries, each with `psnr`, `ssim` and
`hole_psnr` (PSNR inside the hole only).

## API reference

All paths are under the server root. Errors use FastAPI's `{"detail": ...}` body with status 404
(unknown id, model or preset), 413 (file too large) or 422 (invalid input).

### Models and helpers

| Method and path | Description |
|---|---|
| `GET /api/models` | `{ device, models: [{ id, label, description, optimizer, default_iterations, max_iterations, recommended, checkpoint_available }] }` |
| `POST /api/preview-image` | multipart `file`. Returns an 8-bit grayscale PNG (min-max scaled) with headers `X-Width`, `X-Height`, `X-Lo`, `X-Hi` (original value range). Used to show TIFF and 16-bit files in the 3D scene. |

### Denoising

| Method and path | Description |
|---|---|
| `POST /api/captures` | multipart: `frame` (float32 little-endian, row-major, degrees C, exactly `width * height * 4` bytes) and `params` (JSON, below). Applies the sensor model and starts a job. |
| `POST /api/jobs` | multipart: `file`, `model`, optional `iterations`, `warm_start`, `selection`, `noise_std` (0 to 0.5; above 0 the upload is treated as clean and noise is added, enabling PSNR/SSIM). Starts a job. |
| `GET /api/jobs/{id}` | Job status (fields below). |
| `POST /api/jobs/{id}/cancel` | Cancels a queued or running job. |
| `GET /api/jobs/{id}/image/{kind}?cmap=` | PNG preview. `kind`: `input`, `preview` (live), `result`, `truth`. `cmap`: `inferno`, `gray`, or `rgb` (only for uploaded colour images). |
| `GET /api/jobs/{id}/raw/{kind}` | float32 values in physical units (degrees C for captures, original counts for uploads); headers `X-Width`, `X-Height`, `X-Units`. `kind`: `input`, `result`, `truth`. |
| `GET /api/jobs/{id}/download` | 16-bit PNG. Captures: value = (T in C + 273.15) * 100 (units of 0.01 K). Uploads: the original value range for 16-bit sources, otherwise scaled to 16 bits. |

`params` for `/api/captures`:

```json
{
  "width": 320, "height": 240,
  "model": "skip_plus", "iterations": null, "selection": "auto",
  "warm_start": false, "seed": null,
  "sensor": { "netd_mk": 50, "fpn_mk": 0, "dead_pct": 0, "blur_px": 0.7,
              "bits": 14, "range_min": -20, "range_max": 150 }
}
```

A job reports `id, kind ("capture" | "upload"), status ("queued" | "running" | "done" | "error" |
"cancelled"), error, step, iterations, model, warm_start, selection_requested, units, has_truth,
has_color, history[], metrics, info, seconds, device, width, height, range`. `metrics` holds PSNR/SSIM
before and after when a reference exists, and otherwise noise estimates before and after
(`noise_before`, `noise_after`, `noise_reduction_db`) and similarity to the input
(`fidelity_psnr`, `fidelity_ssim`). `info` records which step was selected and why, plus
`oracle_iter`/`oracle_psnr` (best possible step), `blind_iter`, and any divergence or masked-pixel counts.

### Inpainting

| Method and path | Description |
|---|---|
| `GET /api/inpaint/presets` | The three recipes. |
| `POST /api/inpaint` | multipart: `file`; optional `mask` (file); `embedded_mask` (bool); `marker`; `mask_type` (`upload` default, `random`, `scratches`, `block`); `mask_amount`; `white_is_hole`; `preset` (`auto` default); `iterations`; `seed`. Starts a job. |
| `GET /api/inpaint/{id}` | Job status: `id, status, error, step, iterations, preset, preset_label, mask_source, seed, color, has_truth, hole_fraction, history[], metrics, seconds, device, width, height`. |
| `POST /api/inpaint/{id}/cancel` | Cancels the job. |
| `GET /api/inpaint/{id}/image/{kind}?cmap=` | PNG. `kind`: `original`, `masked` (hole painted magenta), `mask`, `result`, `preview` (live), `baseline` (Telea). `cmap`: `inferno` or `gray` (single-channel images only). |
| `GET /api/inpaint/{id}/download` | Colour images: 8-bit PNG. Single-channel: 16-bit PNG (original value range for 16-bit sources). |

### Examples (PowerShell; use `curl.exe`, not the `curl` alias)

Denoise an image file:

```
curl.exe -F "file=@../assets/FLIR_00001.tiff" -F "model=skip_plus" -F "iterations=1000" http://127.0.0.1:8000/api/jobs
curl.exe http://127.0.0.1:8000/api/jobs/<id>
curl.exe -o restored.png http://127.0.0.1:8000/api/jobs/<id>/download
```

Inpaint with a generated test hole, which also returns scores:

```
curl.exe -F "file=@../assets/FLIR_00002.tiff" -F "mask_type=random" -F "mask_amount=0.3" http://127.0.0.1:8000/api/inpaint
```

## Notes and known behaviour

- `torch.backends.cudnn.benchmark` is enabled because the input size repeats across steps.
- Out-of-memory on the GPU ends a job with the message "GPU ran out of memory"; use a smaller image.
- On nearly noise-free frames the default denoising length can leave the result softer than the
  input; longer runs recover detail. See [../CHANGELOG.md](../CHANGELOG.md).
- There is no automated test suite. Checks used during development are described in the changelog.
