"""Thermal sensor model applied to a clean radiometric frame (degrees C).

Order: optics blur -> (truth) -> temporal noise (NETD) + fixed-pattern noise + dead pixels
-> clip to the camera range -> quantise to the ADC bit depth.
"""
from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field


class SensorParams(BaseModel):
    netd_mk: float = Field(50.0, ge=0, le=5000, description="Noise-equivalent temperature difference, mK")
    fpn_mk: float = Field(0.0, ge=0, le=2000, description="Fixed-pattern noise (column stripes), mK")
    dead_pct: float = Field(0.0, ge=0, le=2, description="Stuck pixels, percent of the array")
    blur_px: float = Field(0.7, ge=0, le=4, description="Optics blur sigma in pixels")
    bits: int = Field(14, ge=8, le=16)
    range_min: float = Field(-20.0, ge=-200, le=2000)
    range_max: float = Field(150.0, ge=-200, le=2000)


def noise_std_c(p: SensorParams) -> float:
    """Expected per-pixel noise std in degrees C, from the sensor spec (dead pixels excluded)."""
    q = (p.range_max - p.range_min) / float(2**p.bits - 1)
    var = (p.netd_mk / 1000.0) ** 2 + (p.fpn_mk / 1000.0) ** 2 * 1.25 + q * q / 12.0
    return float(np.sqrt(var))


def apply_sensor(
    clean_c: np.ndarray, p: SensorParams, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return (noisy, truth) in degrees C. `truth` is the blurred, noise-free signal."""
    if p.range_max <= p.range_min:
        raise ValueError("range_max must be greater than range_min")
    x = clean_c.astype(np.float32)
    if p.blur_px > 0:
        x = cv2.GaussianBlur(x, (0, 0), p.blur_px)
    truth = x.copy()

    h, w = x.shape
    noisy = x.copy()
    if p.netd_mk > 0:
        noisy += rng.normal(0.0, p.netd_mk / 1000.0, (h, w)).astype(np.float32)
    if p.fpn_mk > 0:
        s = p.fpn_mk / 1000.0
        noisy += rng.normal(0.0, s, (1, w)).astype(np.float32)  # column stripes
        noisy += rng.normal(0.0, s * 0.5, (h, w)).astype(np.float32)  # per-pixel offset
    noisy = np.clip(noisy, p.range_min, p.range_max)

    n_dead = int(round(h * w * p.dead_pct / 100.0))
    if n_dead:
        idx = rng.choice(h * w, size=n_dead, replace=False)
        stuck = rng.choice([p.range_min, p.range_max], size=n_dead).astype(np.float32)
        noisy.reshape(-1)[idx] = stuck

    levels = float(2**p.bits - 1)
    span = p.range_max - p.range_min
    noisy = np.round((noisy - p.range_min) / span * levels) / levels * span + p.range_min
    return noisy.astype(np.float32), truth.astype(np.float32)
