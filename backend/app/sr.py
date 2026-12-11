"""Deep Image Prior super-resolution (Ulyanov et al., section on super-resolution).

Follows `super-resolution.ipynb`: the network maps a fixed noise input to the HIGH-resolution
image; a fixed Lanczos2 downsampler maps that to low resolution, and the loss is MSE against
the given low-resolution image. Nothing is trained beforehand. Notebook settings:
  skip network (128 channels, 4 skip channels, 5 scales, bilinear upsampling, reflection pad),
  32-channel noise input, Adam lr 0.01,
  x4: 2000 iterations, input noise std 0.03     x8: 4000 iterations, input noise std 0.05.
The output is the network's last output (the paper takes the final iteration for SR).
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import Cancelled, pick_device, psnr
from .skip_net import SkipNet

FACTORS = (2, 4, 8)
MAX_HR_PIXELS = 1_600_000  # output size cap (memory)
INPUT_DEPTH = 32
INPUT_SCALE = 0.1
LR = 0.01


def default_iterations(factor: int) -> int:
    return 4000 if factor == 8 else 2000


def noise_std_for(factor: int) -> float:
    return 0.05 if factor == 8 else 0.03


def max_iterations(factor: int) -> int:
    return 8000


def _lanczos(x: np.ndarray, support: int) -> np.ndarray:
    px = np.pi * x
    return support * np.sin(px) * np.sin(px / support) / (px * px)


class LanczosDownsampler(nn.Module):
    """Lanczos2 low-pass + decimation by `factor` (the notebook's Downsampler, phase 0.5,
    preserve_size=True). Kernel is (4f x 4f), centred between pixels."""

    def __init__(self, factor: int, support: int = 2):
        super().__init__()
        k = 4 * factor
        idx = np.arange(1, k + 1, dtype=np.float64)
        d = np.abs(idx + 0.5 - (k + 2) / 2.0) / factor
        w1 = _lanczos(d, support)
        w2 = np.outer(w1, w1)
        w2 /= w2.sum()
        self.register_buffer("kernel", torch.from_numpy(w2).float()[None, None])
        self.factor = factor
        self.pad = (k - factor) // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.pad,) * 4, mode="replicate")
        return F.conv2d(x, self.kernel, stride=self.factor)


@dataclass
class SrResult:
    output: np.ndarray  # (H*f, W*f) float32 in [0, 1]
    bicubic: np.ndarray  # same size, bicubic upsample of the input (baseline)
    info: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    device: str = "cpu"
    seconds: float = 0.0


def check_sr_size(h: int, w: int, factor: int) -> None:
    if factor not in FACTORS:
        raise ValueError(f"Super-resolution factor must be one of {FACTORS}.")
    if h * w * factor * factor > MAX_HR_PIXELS:
        raise ValueError(
            f"Super-resolved image would be {w * factor}x{h * factor} "
            f"({h * w * factor * factor:,} pixels); the limit is {MAX_HR_PIXELS:,}. "
            "Use a smaller factor or a smaller image."
        )


def bicubic_up(img: np.ndarray, factor: int) -> np.ndarray:
    h, w = img.shape
    return np.clip(cv2.resize(img, (w * factor, h * factor), interpolation=cv2.INTER_CUBIC), 0, 1).astype(np.float32)


def run_sr(
    lr_img: np.ndarray,
    factor: int,
    iterations: int,
    seed: int = 0,
    on_progress: Optional[Callable[[int, int, np.ndarray, dict], None]] = None,
    cancel: Optional[threading.Event] = None,
) -> SrResult:
    """Fit a fresh network so that downsample(network(z)) matches `lr_img` (H, W in [0, 1])."""
    h, w = lr_img.shape
    check_sr_size(h, w, factor)
    device = pick_device()
    torch.manual_seed(seed)

    # Network canvas must be divisible by 32; pad the LR image (reflect) so f * size is.
    m = 32 // math.gcd(32, factor)
    ph, pw = (-h) % m, (-w) % m
    lr = torch.from_numpy(lr_img).float()[None, None].to(device)
    if ph or pw:
        mode = "reflect" if ph < h and pw < w else "replicate"
        lr = F.pad(lr, (0, pw, 0, ph), mode=mode)
    hp, wp = lr.shape[-2] * factor, lr.shape[-1] * factor

    net = SkipNet(INPUT_DEPTH, 1, channels=128, scales=5, skip_channels=4).to(device)
    net.train()
    down = LanczosDownsampler(factor).to(device)
    z = torch.rand(1, INPUT_DEPTH, hp, wp, device=device) * INPUT_SCALE
    noise_buf = torch.empty_like(z)
    reg = noise_std_for(factor)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    history: list[dict] = []
    stride = max(1, iterations // 100)
    t0 = time.time()
    try:
        for i in range(1, iterations + 1):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            opt.zero_grad(set_to_none=True)
            out = net(z + noise_buf.normal_() * reg)
            lo = down(out)
            loss = F.mse_loss(lo, lr)
            loss.backward()
            opt.step()
            if i % stride == 0 or i == iterations:
                lv = float(loss.item())
                if not math.isfinite(lv):
                    raise RuntimeError("Super-resolution diverged (loss became NaN).")
                entry = {"iter": i, "loss": lv, "psnr_lr": psnr(lo.detach(), lr)}
                history.append(entry)
                if on_progress is not None:
                    prev = out.detach()[0, 0, : h * factor, : w * factor].clamp(0, 1)
                    on_progress(i, iterations, prev.float().cpu().numpy(), entry)
        with torch.no_grad():
            final = net(z)
            lo = down(final)
            lr_psnr = psnr(lo, lr)
            out_np = final[0, 0, : h * factor, : w * factor].clamp(0, 1).float().cpu().numpy()
    finally:
        if device.type == "cuda":
            del net, opt, z, noise_buf
            torch.cuda.empty_cache()

    return SrResult(
        output=out_np,
        bicubic=bicubic_up(lr_img, factor),
        info={"factor": factor, "lr_psnr": lr_psnr, "out_width": w * factor, "out_height": h * factor},
        history=history,
        device=str(device),
        seconds=time.time() - t0,
    )
