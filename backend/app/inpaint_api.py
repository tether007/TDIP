"""HTTP endpoints for the inpainting demo (`/api/inpaint`)."""
from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from typing import Optional

import cv2
import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from . import inpaint as ip
from . import runtime
from .engine import Cancelled
from .imaging import ImageError, to_png_color, to_png_download

router = APIRouter(prefix="/api/inpaint")

MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_JOBS_KEPT = 8
HOLE_COLOR_BGR = (255, 0, 255)  # magenta marks the hole in previews

_jobs: "OrderedDict[str, InpaintJob]" = OrderedDict()
_lock = threading.Lock()


class InpaintJob:
    def __init__(self, preset: ip.InpaintPreset, iterations: int, seed: int, mask_source: str):
        self.id = uuid.uuid4().hex[:12]
        self.preset = preset
        self.iterations = iterations
        self.seed = seed
        self.mask_source = mask_source
        self.status = "queued"
        self.error: Optional[str] = None
        self.step = 0
        self.history: list[dict] = []
        self.seconds = 0.0
        self.device = ""
        self.cancel = threading.Event()
        self.image: Optional[ip.InpaintImage] = None
        self.hole: Optional[np.ndarray] = None
        self.truth: Optional[np.ndarray] = None  # (C,H,W), only for generated masks
        self.baseline: Optional[np.ndarray] = None
        self.preview: Optional[np.ndarray] = None  # raw network output while running
        self.result: Optional[np.ndarray] = None  # composited final image
        self.metrics: Optional[dict] = None

    def public(self) -> dict:
        c, h, w = self.image.arr.shape
        return {
            "id": self.id,
            "status": self.status,
            "error": self.error,
            "step": self.step,
            "iterations": self.iterations,
            "preset": self.preset.id,
            "preset_label": self.preset.label,
            "mask_source": self.mask_source,
            "seed": self.seed,
            "color": self.image.color,
            "has_truth": self.truth is not None,
            "hole_fraction": float(self.hole.mean()),
            "history": self.history,
            "metrics": self.metrics,
            "seconds": round(self.seconds, 2),
            "device": self.device,
            "width": w,
            "height": h,
        }


def _run(job: InpaintJob) -> None:
    if job.cancel.is_set():
        job.status = "cancelled"
        return
    job.status = "running"

    def on_progress(step: int, total: int, preview: np.ndarray, entry: dict) -> None:
        job.step = step
        job.preview = preview
        job.history = job.history + [entry]

    try:
        arr, hole, color = job.image.arr, job.hole, job.image.color
        job.baseline = ip.classical_baseline(arr, hole, color)
        res = ip.run_inpaint(
            arr, hole, job.preset, job.iterations, seed=job.seed, truth=job.truth,
            on_progress=on_progress, cancel=job.cancel,
        )
        job.result = ip.composite(arr, res.output, hole)
        job.preview = res.output
        job.device, job.seconds, job.step = res.device, res.seconds, job.iterations

        # Fit of the network on the pixels it was trained on (known area only).
        kn = ~hole
        fit_mse = float(((res.output - arr) ** 2)[:, kn].mean())
        metrics: dict = {"known_fit_psnr": float("inf") if fit_mse == 0 else float(-10 * np.log10(fit_mse))}
        if job.truth is not None:
            metrics["dip"] = ip.score(job.result, job.truth, hole)
            metrics["baseline"] = ip.score(job.baseline, job.truth, hole)
        job.metrics = metrics
        job.status = "done"
    except Cancelled:
        job.status = "cancelled"
    except torch.cuda.OutOfMemoryError:
        job.status = "error"
        job.error = "GPU ran out of memory. Use a smaller image."
        torch.cuda.empty_cache()
    except Exception as exc:
        job.status = "error"
        job.error = f"{type(exc).__name__}: {exc}"


@router.get("/presets")
def presets():
    return {
        "presets": [
            {
                "id": p.id,
                "label": p.label,
                "description": p.description,
                "default_iterations": p.iterations,
                "max_iterations": p.max_iterations,
            }
            for p in ip.INPAINT_PRESETS.values()
        ]
    }


@router.post("")
async def create(
    file: UploadFile = File(...),
    mask: Optional[UploadFile] = File(None),
    embedded_mask: bool = Form(False),  # the image already contains its hole; ignore mask options
    marker: str = Form("auto"),  # hole colour for embedded masks
    mask_type: str = Form("upload"),  # upload | random | scratches | block
    mask_amount: float = Form(0.3),
    white_is_hole: bool = Form(True),
    preset: str = Form("auto"),
    iterations: Optional[int] = Form(None),
    seed: Optional[int] = Form(None),
):
    if preset != "auto" and preset not in ip.INPAINT_PRESETS:
        raise HTTPException(404, f"Unknown preset '{preset}'.")
    if iterations is not None and iterations < 1:
        raise HTTPException(422, "iterations must be at least 1.")

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is larger than 64 MB.")
    seed = seed if seed is not None else int(np.random.SeedSequence().entropy % (2**31))
    try:
        truth = None
        if embedded_mask:
            # The hole is part of the image itself; no separate mask.
            image, hole, found = ip.load_embedded(data, marker)
            source = f"mask in the image ({found})"
        else:
            image = ip.load_inpaint_image(data)
            _, h, w = image.arr.shape
            if mask_type == "upload":
                if mask is None:
                    raise ImageError("Upload a mask image, or choose a generated mask.")
                mdata = await mask.read(MAX_UPLOAD_BYTES + 1)
                hole = ip.load_mask(mdata, h, w, white_is_hole)
                source = "uploaded mask"
            else:
                hole = ip.make_mask(mask_type, mask_amount, h, w, seed)
                truth = image.arr.copy()  # the upload is the original; the hole is simulated
                source = f"generated ({mask_type}, {mask_amount:.0%})"
    except ImageError as exc:
        raise HTTPException(422, str(exc))

    pid = ip.auto_preset(hole) if preset == "auto" else preset
    p = ip.INPAINT_PRESETS[pid]
    its = p.iterations if iterations is None else iterations
    if its > p.max_iterations:
        raise HTTPException(422, f"iterations must be at most {p.max_iterations} for this preset.")

    job = InpaintJob(p, its, seed % (2**31), source)
    job.image, job.hole, job.truth = image, hole, truth
    if truth is not None:
        # The network must not see the original inside the hole.
        job.image = ip.InpaintImage(np.where(hole[None], 0.0, truth).astype(np.float32), image.color, image.src)
        job.truth = truth
    with _lock:
        _jobs[job.id] = job
        while len(_jobs) > MAX_JOBS_KEPT:
            _jobs.popitem(last=False)
    runtime.executor.submit(_run, job)
    return job.public()


def _get(job_id: str) -> InpaintJob:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found.")
    return job


@router.get("/{job_id}")
def get_job(job_id: str):
    return _get(job_id).public()


@router.post("/{job_id}/cancel")
def cancel(job_id: str):
    job = _get(job_id)
    job.cancel.set()
    if job.status == "queued":
        job.status = "cancelled"
    return job.public()


def _to_bgr(arr: np.ndarray, color: bool, cmap: str) -> np.ndarray:
    u8 = np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if color:
        return cv2.cvtColor(np.ascontiguousarray(u8.transpose(1, 2, 0)), cv2.COLOR_RGB2BGR)
    g = u8[0]
    return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO) if cmap == "inferno" else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


@router.get("/{job_id}/image/{kind}")
def image(job_id: str, kind: str, cmap: str = "inferno"):
    job = _get(job_id)
    if cmap not in ("inferno", "gray"):
        raise HTTPException(422, "cmap must be 'inferno' or 'gray'.")
    color = job.image.color
    hole = job.hole
    # "original" is what the user uploaded (a generated-mask job shows the true original).
    original = job.truth if job.truth is not None else job.image.arr
    if kind == "mask":
        body = to_png_color(np.where(hole, 255, 0).astype(np.uint8))
        return Response(body, media_type="image/png", headers={"Cache-Control": "no-store"})
    if kind == "original":
        bgr = _to_bgr(original, color, cmap)
    elif kind == "masked":
        bgr = _to_bgr(original, color, cmap)
        bgr[hole] = HOLE_COLOR_BGR
    elif kind == "result":
        if job.result is None:
            raise HTTPException(404, "Result not ready.")
        bgr = _to_bgr(job.result, color, cmap)
    elif kind == "preview":
        if job.preview is None:
            raise HTTPException(404, "No preview yet.")
        bgr = _to_bgr(ip.composite(job.image.arr, job.preview, hole), color, cmap)
    elif kind == "baseline":
        if job.baseline is None:
            raise HTTPException(404, "Baseline not ready.")
        bgr = _to_bgr(job.baseline, color, cmap)
    else:
        raise HTTPException(404, "Unknown image kind.")
    return Response(to_png_color(bgr), media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/{job_id}/download")
def download(job_id: str):
    job = _get(job_id)
    if job.result is None:
        raise HTTPException(404, "Result not available.")
    if job.image.color:
        body = to_png_color(_to_bgr(job.result, True, "gray"))
        name = f"inpainted_{job.id}.png"
    else:
        body = to_png_download(job.result[0], job.image.src)
        name = f"inpainted_{job.id}_16bit.png"
    return Response(body, media_type="image/png", headers={"Content-Disposition": f'attachment; filename="{name}"'})
