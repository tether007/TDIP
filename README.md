# Thermal Sim

A CAD-style 3D simulator for thermal cameras. You build a scene, place a thermal camera, press
Capture, and the frame goes through a sensor noise model and then Deep Image Prior (DIP)
restoration using the networks from `ml-models/MPP_Preprocessing.ipynb`.

## Run

Backend (`backend/.venv` already has CUDA PyTorch):

    cd backend
    .venv\Scripts\python -m uvicorn app.main:app --port 8000

Frontend:

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173.

## How a capture works

1. The browser renders the scene from the camera into a float render target. The shader gives
   each pixel a temperature in degrees C (emissivity, reflected ambient, vertical gradient, air
   attenuation). This is a simplified radiometric model, not a heat-transfer solver.
2. The frame is posted to `POST /api/captures`. The backend applies the sensor model
   (optics blur, NETD noise, stripe noise, dead pixels, ADC quantisation). The blurred,
   noise-free frame is kept as ground truth for scoring.
3. A fresh network of the chosen architecture is built, a random input `z` of the same size is
   drawn, and the optimiser fits `network(z)` to the noisy frame (Adam or L-BFGS, notebook settings).
4. The best output of the loop is returned. Selection rules:
   - **Reference**: highest PSNR against the clean scene (the notebook's rule, simulation only).
   - **Blind**: needs no clean image. For simulated captures it takes the first step where the
     robust MSE to the noisy frame falls to the sensor's expected noise variance. For uploaded
     images it uses windowed output variance (ES-WMV).
   - **Last step**.

   Very noisy images are memorised within about 10 to 20 steps, after which the output turns back
   into the noisy input. Blind selection therefore uses the noise level (from the sensor spec for
   captures, or estimated from the image for uploads) to stop at the right step. L-BFGS uses a
   strong-Wolfe line search, and a divergence guard stops a run whose loss blows up and returns the
   last stable step.

The `.pth` files hold weights fitted to one training image, so they are only an optional warm start
("Start from saved .pth weights"), which usually scores worse than a fresh start.

## API

- `GET /api/models`
- `POST /api/captures` multipart: `frame` (float32 LE, row-major, degrees C), `params` (JSON)
- `POST /api/jobs` multipart: `file`, `model`, optional `iterations`, `warm_start`, `selection`, `noise_std`
- `GET /api/jobs/{id}` status, history, metrics, selection info
- `POST /api/jobs/{id}/cancel`
- `GET /api/jobs/{id}/image/{input|preview|result|truth}?cmap=inferno|gray`
- `GET /api/jobs/{id}/raw/{input|result|truth}` float32 values in degrees C
- `GET /api/jobs/{id}/download` 16-bit PNG (captures: 0.01 K units)
