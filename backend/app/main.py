from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from . import engine, inpaint_api, runtime
from .imaging import (
    ImageError,
    LoadedImage,
    check_size,
    estimate_noise_sigma,
    load_image,
    normalise_capture,
    outlier_valid_mask,
    to_png_color,
    to_png_download,
    to_png_preview,
    to_png_radiometric,
)
from .sensor import SensorParams, apply_sensor, noise_std_c

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_JOBS_KEPT = 12

app = FastAPI(title="Thermal DIP Simulator")
app.include_router(inpaint_api.router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# One GPU job at a time.
_executor = runtime.executor
_jobs: "OrderedDict[str, Job]" = OrderedDict()
_lock = threading.Lock()


class Job:
    def __init__(
        self,
        kind: str,
        preset: engine.Preset,
        iterations: int,
        warm_start: bool,
        selection: str,
        units: str,
    ):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind  # "capture" | "upload"
        self.preset = preset
        self.iterations = iterations
        self.warm_start = warm_start
        self.selection = selection
        self.units = units
        self.status = "queued"  # queued | running | done | error | cancelled
        self.error: Optional[str] = None
        self.step = 0
        self.history: list[dict] = []
        self.seconds = 0.0
        self.device = ""
        self.cancel = threading.Event()
        self.src: Optional[LoadedImage] = None
        self.input_img: Optional[np.ndarray] = None  # normalised frame the network is fitted to
        self.truth: Optional[np.ndarray] = None  # normalised clean reference (simulation only)
        self.preview: Optional[np.ndarray] = None
        self.result: Optional[np.ndarray] = None
        self.metrics: Optional[dict] = None
        self.info: Optional[dict] = None
        self.seed = 0
        self.noise_sigma: Optional[float] = None  # normalised noise std for the blind rule
        self.noise_source = ""  # "sensor spec" | "estimated from image"
        self.valid: Optional[np.ndarray] = None  # False = outlier pixel left out of the loss

    def public(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "error": self.error,
            "step": self.step,
            "iterations": self.iterations,
            "model": self.preset.id,
            "warm_start": self.warm_start,
            "selection_requested": self.selection,
            "units": self.units,
            "has_truth": self.truth is not None,
            "has_color": self.src is not None and self.src.color is not None,
            "history": self.history,
            "metrics": self.metrics,
            "info": self.info,
            "seconds": round(self.seconds, 2),
            "device": self.device,
            "width": None if self.input_img is None else int(self.input_img.shape[1]),
            "height": None if self.input_img is None else int(self.input_img.shape[0]),
            "range": None if self.src is None else [self.src.lo, self.src.hi],
        }


def _run(job: Job) -> None:
    if job.cancel.is_set():
        job.status = "cancelled"
        return
    job.status = "running"

    def on_progress(step: int, total: int, preview: np.ndarray, entry: dict) -> None:
        job.step = step
        job.preview = preview
        job.history = job.history + [entry]

    try:
        res = engine.run_dip(
            job.input_img,
            job.preset,
            job.iterations,
            selection=job.selection,
            warm_start=job.warm_start,
            reference=job.truth,
            seed=job.seed,
            noise_sigma=job.noise_sigma,
            valid=job.valid,
            on_progress=on_progress,
            cancel=job.cancel,
        )
        job.result = res.output
        job.preview = res.output
        job.info = res.info
        if job.noise_sigma is not None:
            job.info["noise_sigma"] = job.noise_sigma
            job.info["blind_method"] = f"noise level, {job.noise_source}"
        job.device = res.device
        job.seconds = res.seconds
        job.step = job.iterations
        if job.truth is not None:
            ref_t = torch.from_numpy(job.truth)[None, None].float()
            out_t = torch.from_numpy(res.output)[None, None].float()
            in_t = torch.from_numpy(job.input_img)[None, None].float()
            job.metrics = {
                "noisy_psnr": engine.psnr(in_t, ref_t),
                "noisy_ssim": engine.ssim(in_t, ref_t),
                "denoised_psnr": engine.psnr(out_t, ref_t),
                "denoised_ssim": engine.ssim(out_t, ref_t),
            }
        else:
            # No clean image exists, so PSNR against the truth is impossible. Report what can be
            # measured from the image alone: noise level before/after and similarity to the input.
            in_t = torch.from_numpy(job.input_img)[None, None].float()
            out_t = torch.from_numpy(res.output)[None, None].float()
            s_in = estimate_noise_sigma(job.input_img)
            s_out = estimate_noise_sigma(res.output)
            job.metrics = {
                "reference_free": True,
                "noise_before": s_in,
                "noise_after": s_out,
                "noise_reduction_db": 20.0 * float(np.log10(max(s_in, 1e-9) / max(s_out, 1e-9))),
                "fidelity_psnr": engine.psnr(out_t, in_t),
                "fidelity_ssim": engine.ssim(out_t, in_t),
            }
        job.status = "done"
    except engine.Cancelled:
        job.status = "cancelled"
    except torch.cuda.OutOfMemoryError:
        job.status = "error"
        job.error = "GPU ran out of memory. Lower the camera resolution or pick a smaller model."
        torch.cuda.empty_cache()
    except Exception as exc:  # surface any failure to the UI
        job.status = "error"
        job.error = f"{type(exc).__name__}: {exc}"


def _submit(job: Job) -> dict:
    with _lock:
        _jobs[job.id] = job
        while len(_jobs) > MAX_JOBS_KEPT:
            _jobs.popitem(last=False)
    _executor.submit(_run, job)
    return job.public()


def _has_ckpt(p: engine.Preset) -> bool:
    return p.checkpoint is not None and (engine.MODELS_DIR / p.checkpoint).is_file()


def _preset_and_iters(model: str, iterations: Optional[int]) -> tuple[engine.Preset, int]:
    preset = engine.PRESETS.get(model)
    if preset is None:
        raise HTTPException(404, f"Unknown model '{model}'.")
    its = preset.iterations if iterations is None else iterations
    if not 1 <= its <= preset.max_iterations:
        raise HTTPException(422, f"iterations must be between 1 and {preset.max_iterations}.")
    return preset, its


@app.post("/api/preview-image")
async def preview_image(file: UploadFile = File(...)):
    """Decode an image (TIFF, 16-bit PNG, JPG, ...) and return an 8-bit grayscale PNG, min-max
    normalised, so the browser can show it as a panel in the 3D scene."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 64 MB.")
    try:
        src = load_image(data)
    except ImageError as exc:
        raise HTTPException(422, str(exc))
    h, w = src.norm.shape
    return Response(
        to_png_preview(src.norm, "gray"),
        media_type="image/png",
        headers={
            "X-Width": str(w),
            "X-Height": str(h),
            "X-Lo": repr(float(src.lo)),
            "X-Hi": repr(float(src.hi)),
            "Cache-Control": "no-store",
            "Access-Control-Expose-Headers": "X-Width, X-Height, X-Lo, X-Hi",
        },
    )


@app.get("/api/models")
def list_models():
    return {
        "device": str(engine.pick_device()),
        "models": [
            {
                "id": p.id,
                "label": p.label,
                "description": p.description,
                "optimizer": p.optimizer,
                "default_iterations": p.iterations,
                "recommended": p.recommended,
                "max_iterations": p.max_iterations,
                "checkpoint_available": _has_ckpt(p),
            }
            for p in engine.PRESETS.values()
        ],
    }


# ---------------------------------------------------------------- simulated capture
class CaptureParams(BaseModel):
    width: int = Field(ge=16, le=2048)
    height: int = Field(ge=16, le=2048)
    model: str
    iterations: Optional[int] = None
    selection: Literal["auto", "reference", "blind", "final"] = "auto"
    warm_start: bool = False
    seed: Optional[int] = None
    sensor: SensorParams = SensorParams()


@app.post("/api/captures")
async def create_capture(frame: UploadFile = File(...), params: str = Form(...)):
    """Receive a clean radiometric frame (float32, row-major, degrees C) rendered by the
    simulator, apply the sensor model, then denoise it with DIP."""
    try:
        p = CaptureParams.model_validate_json(params)
    except ValidationError as exc:
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    preset, its = _preset_and_iters(p.model, p.iterations)
    if p.warm_start and not _has_ckpt(preset):
        raise HTTPException(422, f"{preset.label} has no saved weights to start from.")
    try:
        check_size(p.height, p.width)
    except ImageError as exc:
        raise HTTPException(422, str(exc))

    raw = await frame.read(p.width * p.height * 4 + 1)
    if len(raw) != p.width * p.height * 4:
        raise HTTPException(422, f"Frame must be {p.width}x{p.height} float32 ({p.width * p.height * 4} bytes).")
    clean = np.frombuffer(raw, dtype="<f4").reshape(p.height, p.width)
    if not np.isfinite(clean).all():
        raise HTTPException(422, "Frame contains NaN or infinite values.")

    seed = p.seed if p.seed is not None else int(np.random.SeedSequence().entropy % (2**31))
    rng = np.random.default_rng(seed)
    try:
        noisy_c, truth_c = apply_sensor(clean, p.sensor, rng)
        noisy_n, truth_n, lo, hi = normalise_capture(noisy_c, truth_c)
    except ImageError as exc:
        raise HTTPException(422, str(exc))
    except ValueError as exc:
        raise HTTPException(422, str(exc))

    job = Job("capture", preset, its, p.warm_start, p.selection, "°C")
    job.seed = seed % (2**31)
    job.src = LoadedImage(noisy_n, lo, hi, np.dtype(np.float32))
    job.input_img = noisy_n
    job.truth = truth_n
    job.noise_sigma = noise_std_c(p.sensor) / (hi - lo)
    job.noise_source = "sensor spec"
    if preset.use_mask:
        job.valid = outlier_valid_mask(noisy_n, job.noise_sigma)
    return _submit(job)


# ---------------------------------------------------------------- image upload
@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    model: str = Form(...),
    iterations: Optional[int] = Form(None),
    warm_start: bool = Form(False),
    noise_std: float = Form(0.0),
    selection: str = Form("auto"),
):
    preset, its = _preset_and_iters(model, iterations)
    if selection not in engine.SELECTIONS:
        raise HTTPException(422, f"selection must be one of {engine.SELECTIONS}.")
    if not 0.0 <= noise_std <= 0.5:
        raise HTTPException(422, "noise_std must be between 0 and 0.5.")
    if warm_start and not _has_ckpt(preset):
        raise HTTPException(422, f"{preset.label} has no saved weights to start from.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 64 MB.")
    try:
        src = load_image(data)
    except ImageError as exc:
        raise HTTPException(422, str(exc))

    truth: Optional[np.ndarray] = None
    inp = src.norm
    if noise_std > 0:
        # Simulation mode (same as the notebook): treat the upload as clean, add noise.
        truth = src.norm
        inp = np.clip(
            src.norm + np.random.default_rng().normal(0, noise_std, src.norm.shape), 0, 1
        ).astype(np.float32)
    if selection == "reference" and truth is None:
        raise HTTPException(422, "selection='reference' needs a clean reference (set noise_std > 0).")

    if noise_std > 0:
        src.color = None  # the colour view would show the clean original, not the noisy input
    job = Job("upload", preset, its, warm_start, selection, "counts")
    job.src = src
    job.input_img = inp
    job.truth = truth
    job.noise_sigma = estimate_noise_sigma(inp)
    job.noise_source = "estimated from image"
    if preset.use_mask:
        job.valid = outlier_valid_mask(inp, job.noise_sigma)
    return _submit(job)


# ---------------------------------------------------------------- job access
def _get(job_id: str) -> Job:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _get(job_id).public()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = _get(job_id)
    job.cancel.set()
    if job.status == "queued":
        job.status = "cancelled"
    return job.public()


def _pick(job: Job, kind: str) -> np.ndarray:
    if kind not in ("input", "preview", "result", "truth"):
        raise HTTPException(404, "Unknown image kind.")
    img = {"input": job.input_img, "preview": job.preview, "result": job.result, "truth": job.truth}[kind]
    if img is None:
        raise HTTPException(404, "Image not available yet.")
    return img


@app.get("/api/jobs/{job_id}/image/{kind}")
def get_image(job_id: str, kind: str, cmap: str = "inferno"):
    job = _get(job_id)
    if cmap not in ("inferno", "gray", "rgb"):
        raise HTTPException(422, "cmap must be 'inferno', 'gray' or 'rgb'.")
    if cmap == "rgb":
        color = job.src.color if job.src is not None else None
        if color is None:
            raise HTTPException(422, "This job has no colour source (only uploaded RGB images do).")
        img = _pick(job, kind)
        if kind == "input":
            body = to_png_color(color.bgr)  # the image exactly as uploaded
        elif kind == "truth":
            raise HTTPException(404, "No clean reference for colour images.")
        else:
            body = to_png_color(color.colorize(img))
        return Response(body, media_type="image/png", headers={"Cache-Control": "no-store"})
    return Response(
        to_png_preview(_pick(job, kind), cmap),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}/raw/{kind}")
def get_raw(job_id: str, kind: str):
    """Float32 little-endian array in physical units (degrees C for captures)."""
    job = _get(job_id)
    if job.src is None:
        raise HTTPException(404, "Not available.")
    img = _pick(job, kind)
    return Response(
        job.src.to_physical(img).astype("<f4").tobytes(),
        media_type="application/octet-stream",
        headers={
            "X-Width": str(img.shape[1]),
            "X-Height": str(img.shape[0]),
            "X-Units": job.units,
            "Cache-Control": "no-store",
            "Access-Control-Expose-Headers": "X-Width, X-Height, X-Units",
        },
    )


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str):
    job = _get(job_id)
    if job.result is None or job.src is None:
        raise HTTPException(404, "Result not available.")
    if job.kind == "capture":
        body, name = to_png_radiometric(job.src.to_physical(job.result)), f"restored_{job.id}_cK.png"
    else:
        body, name = to_png_download(job.result, job.src), f"denoised_{job.id}.png"
    return Response(
        body,
        media_type="image/png",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


# ---------------------------------------------------------------- built frontend (demo mode)
# After `npm run build`, the backend serves the UI itself: one process, one port.
_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="ui")
