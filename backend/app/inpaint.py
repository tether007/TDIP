"""Deep Image Prior inpainting (Ulyanov et al., inpainting.ipynb).

A fresh network is fitted to the pixels that are KNOWN: loss = mse(out * m, img * m) with m = 1
on known pixels and 0 in the hole. The network structure fills the hole. The recipes are the
notebook's three setups:

  texture_small  "kate"/"peppers": text, scratches, scattered pixels. Skip net with 128-channel
                 skips, 32-channel noise input, 6000 steps, input noise std 0.03.
  large_smooth   "vase": a big hole in a smooth/structured picture. Coordinate (meshgrid) input,
                 no skips, 5000 steps, input noise std 0.03.
  large_texture  "library": a big hole in a textured picture. Depth-6 net, 1-channel noise input,
                 no skips, 3000 steps. (The notebook's `param_noise` is a no-op there, as the
                 perturbed weights are never used, so it is not applied.)

Beyond the notebook: the hole is padded instead of cropping the image (padded pixels count as
unknown), the final image keeps every known pixel exactly as uploaded, and the result is compared
with classical (Telea) inpainting.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import Cancelled, pick_device, psnr, ssim
from .imaging import ImageError, LoadedImage, check_size
from .skip_net import ConfigurableSkipNet


# ---------------------------------------------------------------- presets
@dataclass(frozen=True)
class InpaintPreset:
    id: str
    label: str
    description: str
    input_kind: str  # "noise" | "meshgrid"
    input_depth: int
    lr: float
    iterations: int
    max_iterations: int
    reg_std: float
    depth: int
    build: Callable[[int], nn.Module]  # out_channels -> network


def _kate(c: int) -> nn.Module:
    return ConfigurableSkipNet(32, c, [128] * 5, [128] * 5, [128] * 5, 3, 3, 1, "nearest", True)


def _vase(c: int) -> nn.Module:
    return ConfigurableSkipNet(2, c, [128] * 5, [128] * 5, [0] * 5, 3, 3, 1, "nearest", True)


def _library(c: int) -> nn.Module:
    ch = [16, 32, 64, 128, 128, 128]
    return ConfigurableSkipNet(1, c, ch, ch, [0] * 6, 5, 3, 1, "nearest", False)


INPAINT_PRESETS: dict[str, InpaintPreset] = {
    p.id: p
    for p in [
        InpaintPreset(
            "texture_small", "Small holes: text, scratches, scattered pixels",
            "Paper's 'kate' and 'peppers' setup. Wide skip connections, 32-channel noise input.",
            "noise", 32, 0.01, 6000, 12000, 0.03, 5, _kate,
        ),
        InpaintPreset(
            "large_texture", "Large hole in a textured image",
            "Paper's 'library' setup. Depth-6 network without skips, 1-channel noise input.",
            "noise", 1, 0.01, 3000, 8000, 0.0, 6, _library,
        ),
        InpaintPreset(
            "large_smooth", "Large hole in a smooth or structured image",
            "Paper's 'vase' setup. Pixel-coordinate input and a network without skips.",
            "meshgrid", 2, 0.01, 5000, 10000, 0.03, 5, _vase,
        ),
    ]
}


def auto_preset(hole: np.ndarray) -> str:
    """Thin or scattered holes (widest point <= 8 px from the hole edge) use the small-hole
    recipe; wider holes use the large-hole texture recipe."""
    dist = cv2.distanceTransform(hole.astype(np.uint8), cv2.DIST_L2, 3)
    return "texture_small" if float(dist.max()) <= 8.0 else "large_texture"


# ---------------------------------------------------------------- image + mask IO
@dataclass
class InpaintImage:
    arr: np.ndarray  # (C, H, W) float32 in [0, 1]; C = 3 (RGB) or 1
    color: bool
    src: LoadedImage  # range/dtype bookkeeping for the 1-channel download


def load_inpaint_image(data: bytes) -> InpaintImage:
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ImageError("Could not decode the image. Use PNG, JPG, BMP or TIFF.")
    if raw.ndim == 3 and raw.shape[2] == 4:
        raw = raw[:, :, :3]
    if raw.ndim == 3 and raw.shape[2] == 3:
        check_size(*raw.shape[:2])
        f = raw.astype(np.float32)
        scale = 255.0 if raw.dtype == np.uint8 else 65535.0 if raw.dtype == np.uint16 else max(float(f.max()), 1e-12)
        rgb = np.clip(cv2.cvtColor(f / scale, cv2.COLOR_BGR2RGB), 0, 1).astype(np.float32)
        dummy = LoadedImage(rgb[..., 0], 0.0, 1.0, raw.dtype)
        return InpaintImage(np.ascontiguousarray(rgb.transpose(2, 0, 1)), True, dummy)
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if raw.ndim != 2:
        raise ImageError("Unsupported image layout.")
    check_size(*raw.shape)
    f = raw.astype(np.float32)
    lo, hi = float(f.min()), float(f.max())
    if hi - lo < 1e-12:
        raise ImageError("Image is constant; nothing to inpaint.")
    norm = ((f - lo) / (hi - lo)).astype(np.float32)
    return InpaintImage(norm[None], False, LoadedImage(norm, lo, hi, raw.dtype))


_CHROMATIC = {"magenta": (255, 0, 255), "green": (0, 255, 0), "red": (0, 0, 255), "blue": (255, 0, 0)}  # BGR
_NEUTRAL = {"white": (255, 255, 255), "black": (0, 0, 0)}
MARKER_CHOICES = ("auto", "transparent", *_CHROMATIC, *_NEUTRAL)
_MIN_HOLE, _MAX_HOLE = 0.0005, 0.6  # plausible share of the image


def _solidity(m: np.ndarray) -> float:
    """Share of marker pixels whose 3x3 neighbourhood is all marker. Solid painted areas score
    high; natural black or white pixels scattered through a picture score low."""
    er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8))
    return float(er.sum()) / max(float(m.sum()), 1.0)


def load_embedded(data: bytes, marker: str = "auto", grow: int = 1) -> tuple[InpaintImage, np.ndarray, str]:
    """Load an image that already contains its hole; no separate mask file.

    The hole is found from, in order (for `auto`): transparent pixels, a flat marker colour
    (magenta, green, red or blue; else white or black), or for a grayscale/thermal image its
    brightest or darkest solid area. `marker` forces one of these. Returns (image, hole, label).
    """
    if marker not in MARKER_CHOICES:
        raise ImageError(f"Unknown hole colour '{marker}'.")
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ImageError("Could not decode the image. Use PNG, JPG, BMP or TIFF.")

    alpha = None
    if raw.ndim == 3 and raw.shape[2] in (2, 4):
        alpha = raw[:, :, -1]
        raw = raw[:, :, :-1]
    if raw.ndim == 3 and raw.shape[2] == 1:
        raw = raw[:, :, 0]
    if raw.ndim not in (2, 3):
        raise ImageError("Unsupported image layout.")
    check_size(*raw.shape[:2])

    hole: Optional[np.ndarray] = None
    label = ""
    if alpha is not None and marker in ("auto", "transparent"):
        a_max = 255.0 if alpha.dtype == np.uint8 else 65535.0 if alpha.dtype == np.uint16 else max(float(alpha.max()), 1.0)
        t = alpha.astype(np.float32) < 0.5 * a_max
        if t.any():
            hole, label = t, "transparent pixels"
    if hole is None and marker == "transparent":
        raise ImageError("This image has no transparent pixels.")

    if raw.ndim == 3:  # colour
        f = raw.astype(np.float32)
        scale = 255.0 if raw.dtype == np.uint8 else 65535.0 if raw.dtype == np.uint16 else max(float(f.max()), 1e-12)
        u8 = np.clip(f / scale * 255.0 + 0.5, 0, 255).astype(np.uint8)
        if hole is None:
            names = [*_CHROMATIC, *_NEUTRAL] if marker == "auto" else [marker]
            found: dict[str, np.ndarray] = {}
            for n in names:
                tgt = np.array((_CHROMATIC | _NEUTRAL)[n], np.int32)
                m = np.abs(u8.astype(np.int32) - tgt).max(axis=2) <= 12
                if _MIN_HOLE <= float(m.mean()) <= _MAX_HOLE:
                    found[n] = m
            if not found:
                what = "a flat-coloured area" if marker == "auto" else f"{marker} pixels"
                raise ImageError(
                    f"Could not find {what} covering between 0.05% and 60% of the image. "
                    "Choose the colour of the masked area from the list."
                )
            chromatic = [n for n in found if n in _CHROMATIC]
            if chromatic:  # these colours are rare in real pictures, so trust them first
                pick = max(chromatic, key=lambda n: found[n].sum())
            else:
                pick = max(found, key=lambda n: _solidity(found[n]))
            hole, label = found[pick], f"{pick} pixels"
        rgb = cv2.cvtColor(u8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        arr = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        src = LoadedImage(rgb[..., 0], 0.0, 1.0, raw.dtype)
        color = True
    else:  # grayscale / thermal
        f = raw.astype(np.float32)
        if hole is None:
            if marker in _CHROMATIC:
                raise ImageError(f"A grayscale image has no {marker} pixels. Choose white, black or transparent.")
            tol = 12.0 if raw.dtype == np.uint8 else 0.0
            both = {"white": f >= float(f.max()) - tol, "black": f <= float(f.min()) + tol}
            names = list(both) if marker == "auto" else [marker]
            found = {n: both[n] for n in names if _MIN_HOLE <= float(both[n].mean()) <= _MAX_HOLE}
            if not found:
                raise ImageError(
                    "Could not find a solid white or black area covering between 0.05% and 60% of the image. "
                    "Choose white, black or transparent from the list."
                )
            pick = max(found, key=lambda n: _solidity(found[n]))
            hole, label = found[pick], f"{pick} area"
        known = ~hole
        if not known.any():
            raise ImageError("Every pixel is part of the hole.")
        lo, hi = float(f[known].min()), float(f[known].max())  # range from real pixels only
        if hi - lo < 1e-12:
            raise ImageError("The known pixels are constant; nothing to learn from.")
        norm = np.clip((f - lo) / (hi - lo), 0, 1).astype(np.float32)
        arr, color = norm[None], False
        src = LoadedImage(norm, lo, hi, raw.dtype)

    return InpaintImage(arr, color, src), finish_hole(hole, grow), label


def load_mask(data: bytes, h: int, w: int, white_is_hole: bool, grow: int = 1) -> np.ndarray:
    """Decode an uploaded mask to a bool hole map (True = missing). The hole is grown by `grow`
    pixels so anti-aliased mask edges and damaged borders are not trusted."""
    m = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ImageError("Could not decode the mask image.")
    if m.ndim == 3:
        m = m[:, :, :3].max(axis=2)
    f = m.astype(np.float32)
    span = float(f.max() - f.min())
    if span < 1e-6:
        raise ImageError("The mask is a single flat colour. Paint the missing area in a different shade.")
    f = (f - f.min()) / span
    if f.shape != (h, w):
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_NEAREST)
    white = f > 0.5
    return finish_hole(white if white_is_hole else ~white, grow)


def finish_hole(hole: np.ndarray, grow: int = 1) -> np.ndarray:
    if grow > 0:
        k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
        hole = cv2.dilate(hole.astype(np.uint8), k) > 0
    frac = float(hole.mean())
    if frac == 0.0:
        raise ImageError("The mask has no hole. Check the 'white marks the hole' setting.")
    if frac > 0.85:
        raise ImageError(
            f"The hole covers {frac:.0%} of the image; too little is left to learn from. "
            "Check the 'white marks the hole' setting."
        )
    return hole


def make_mask(kind: str, amount: float, h: int, w: int, seed: int) -> np.ndarray:
    """Synthetic holes for testing against a known original."""
    rng = np.random.default_rng(seed)
    amount = float(np.clip(amount, 0.01, 0.8))
    if kind == "random":
        hole = rng.random((h, w)) < amount
    elif kind == "block":
        bh, bw = max(2, int(h * amount**0.5)), max(2, int(w * amount**0.5))
        y0, x0 = (h - bh) // 2, (w - bw) // 2
        hole = np.zeros((h, w), bool)
        hole[y0 : y0 + bh, x0 : x0 + bw] = True
    elif kind == "scratches":
        canvas = np.zeros((h, w), np.uint8)
        for _ in range(400):
            if canvas.mean() >= amount:
                break
            p = rng.integers(0, [w, h], size=2)
            ang = rng.uniform(0, 2 * np.pi)
            ln = rng.uniform(0.15, 0.6) * max(h, w)
            q = (p + ln * np.array([np.cos(ang), np.sin(ang)])).astype(int)
            cv2.line(canvas, tuple(int(v) for v in p), tuple(int(v) for v in q), 1, int(rng.integers(1, 4)))
        hole = canvas > 0
    else:
        raise ImageError(f"Unknown mask type '{kind}'.")
    return finish_hole(hole, 0)


# ---------------------------------------------------------------- engine
@dataclass
class InpaintResult:
    output: np.ndarray  # (C, H, W) raw network output in [0, 1]
    info: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    device: str = "cpu"
    seconds: float = 0.0


def composite(orig: np.ndarray, net_out: np.ndarray, hole: np.ndarray) -> np.ndarray:
    """Known pixels stay exactly as uploaded; the network only fills the hole."""
    return np.where(hole[None], net_out, orig).astype(np.float32)


def classical_baseline(orig: np.ndarray, hole: np.ndarray, color: bool) -> np.ndarray:
    """Telea fast-marching inpainting, for comparison."""
    u8 = np.clip(orig.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    u8 = np.ascontiguousarray(u8[..., 0] if not color else cv2.cvtColor(u8, cv2.COLOR_RGB2BGR))
    out = cv2.inpaint(u8, hole.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    out = out[None] if not color else cv2.cvtColor(out, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    return composite(orig, out.astype(np.float32) / 255.0, hole)


def score(pred: np.ndarray, truth: np.ndarray, hole: np.ndarray) -> dict:
    p = torch.from_numpy(pred)[None].float()
    t = torch.from_numpy(truth)[None].float()
    hm = torch.from_numpy(hole)[None, None].float()
    mse_hole = (((p - t) ** 2) * hm).sum().item() / max(hm.sum().item() * pred.shape[0], 1.0)
    return {
        "psnr": psnr(p, t),
        "ssim": ssim(p, t),
        "hole_psnr": float("inf") if mse_hole == 0 else float(-10.0 * np.log10(mse_hole)),
    }


def run_inpaint(
    img: np.ndarray,
    hole: np.ndarray,
    preset: InpaintPreset,
    iterations: int,
    seed: int = 0,
    truth: Optional[np.ndarray] = None,
    on_progress: Optional[Callable[[int, int, np.ndarray, dict], None]] = None,
    cancel: Optional[threading.Event] = None,
) -> InpaintResult:
    c, h, w = img.shape
    device = pick_device()
    torch.manual_seed(seed)

    mult = 2**preset.depth
    # Canvas divisible by 2**depth, and at least 3 cells at the deepest scale (reflection
    # padding of the 5x5 filters needs more than 2 pixels there).
    ph = max(-(-h // mult), 3) * mult - h
    pw = max(-(-w // mult), 3) * mult - w
    x = torch.from_numpy(img)[None].float().to(device)
    known = torch.from_numpy((~hole).astype(np.float32))[None, None].to(device)
    if ph or pw:
        mode = "reflect" if ph < h and pw < w else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
        known = F.pad(known, (0, pw, 0, ph), value=0.0)  # padded pixels are unknown
    hp, wp = x.shape[-2:]

    if preset.input_kind == "meshgrid":
        gx, gy = np.meshgrid(np.arange(wp) / float(wp - 1), np.arange(hp) / float(hp - 1))
        z = torch.from_numpy(np.stack([gx, gy])[None].astype(np.float32)).to(device)
    else:
        z = torch.rand(1, preset.input_depth, hp, wp, device=device) * 0.1

    net = preset.build(c).to(device)
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=preset.lr)
    noise_buf = torch.empty_like(z)
    hole_t = torch.from_numpy(hole)[None, None].float().to(device)
    truth_t = None if truth is None else torch.from_numpy(truth)[None].float().to(device)
    n_hole = max(float(hole_t.sum().item()) * c, 1.0)

    history: list[dict] = []
    stride = max(1, iterations // 100)
    t0 = time.time()
    try:
        for i in range(1, iterations + 1):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            opt.zero_grad(set_to_none=True)
            zin = z + noise_buf.normal_() * preset.reg_std if preset.reg_std > 0 else z
            out = net(zin)
            loss = F.mse_loss(out * known, x * known)
            loss.backward()
            opt.step()
            if i % stride == 0 or i == iterations:
                lv = float(loss.item())
                if not np.isfinite(lv):
                    raise RuntimeError("The optimiser diverged (loss became NaN). Try again with another seed.")
                entry = {"iter": i, "loss": lv}
                cur = out.detach()[:, :, :h, :w].clamp(0, 1)
                if truth_t is not None:
                    mse_h = float((((cur - truth_t) ** 2) * hole_t).sum().item()) / n_hole
                    entry["psnr"] = float("inf") if mse_h == 0 else -10.0 * float(np.log10(mse_h))
                history.append(entry)
                if on_progress is not None:
                    on_progress(i, iterations, cur[0].float().cpu().numpy(), entry)
        with torch.no_grad():
            final = net(z)[0, :, :h, :w].clamp(0, 1).float().cpu().numpy()
    finally:
        if device.type == "cuda":
            del net, opt, z, noise_buf, x, known
            torch.cuda.empty_cache()

    return InpaintResult(
        output=final,
        info={"padded": [int(ph), int(pw)]},
        history=history,
        device=str(device),
        seconds=time.time() - t0,
    )
