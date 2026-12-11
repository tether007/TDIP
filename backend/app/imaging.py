from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

MAX_PIXELS = 1024 * 768


class ImageError(ValueError):
    pass


@dataclass
class ColorInfo:
    """Colour data of an uploaded RGB image, used to show the result in its original colours.

    The network restores luminance only. The colour view recombines the restored luminance
    with the original chroma (YCrCb), lightly smoothed so chroma noise does not show.
    """

    bgr: np.ndarray  # (H, W, 3) uint8 as uploaded (16-bit sources are scaled to 8-bit)
    y_lo: float
    y_hi: float
    cr: np.ndarray  # (H, W) float32, smoothed
    cb: np.ndarray

    def colorize(self, img01: np.ndarray) -> np.ndarray:
        y = img01 * (self.y_hi - self.y_lo) + self.y_lo
        ycc = np.stack([y, self.cr, self.cb], axis=-1)
        ycc = np.clip(ycc + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


@dataclass
class LoadedImage:
    norm: np.ndarray  # (H, W) float32 in [0, 1]
    lo: float  # physical value mapped to 0
    hi: float  # physical value mapped to 1
    dtype: np.dtype
    color: Optional[ColorInfo] = None

    def to_physical(self, img01: np.ndarray) -> np.ndarray:
        return (img01 * (self.hi - self.lo) + self.lo).astype(np.float32)


def check_size(h: int, w: int) -> None:
    if h < 16 or w < 16:
        raise ImageError("Image is too small (minimum 16x16).")
    if h * w > MAX_PIXELS:
        raise ImageError(f"Image is {w}x{h}; the limit is {MAX_PIXELS} pixels (about 1024x768).")


def load_image(data: bytes) -> LoadedImage:
    """Decode an uploaded image. Min-max normalised, as in the notebook."""
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ImageError("Could not decode the file. Use TIFF, PNG, JPG or BMP.")
    color: Optional[ColorInfo] = None
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.shape[2] == 3:
            bgr = arr
            if bgr.dtype != np.uint8:
                f3 = bgr.astype(np.float32)
                span = max(float(f3.max() - f3.min()), 1e-12)
                bgr = ((f3 - f3.min()) / span * 255.0 + 0.5).astype(np.uint8)
            ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            cr = cv2.GaussianBlur(ycc[:, :, 1], (0, 0), 1.5)
            cb = cv2.GaussianBlur(ycc[:, :, 2], (0, 0), 1.5)
            color = ColorInfo(bgr, float(ycc[:, :, 0].min()), float(ycc[:, :, 0].max()), cr, cb)
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        else:
            arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ImageError("Unsupported image layout.")
    check_size(*arr.shape)
    dtype = arr.dtype
    f = arr.astype(np.float32)
    lo, hi = float(f.min()), float(f.max())
    if hi - lo < 1e-12:
        raise ImageError("Image is constant; nothing to denoise.")
    if color is not None and color.y_hi - color.y_lo < 1e-6:
        color = None
    return LoadedImage(((f - lo) / (hi - lo)).astype(np.float32), lo, hi, dtype, color)


def normalise_capture(
    noisy: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Robust normalisation for simulated captures.

    Stuck pixels sit at the camera range limits, so min-max would squash the real signal.
    The 0.5 and 99.5 percentiles of the noisy frame define [0, 1], like an AGC stage.
    """
    lo, hi = (float(v) for v in np.percentile(noisy, [0.5, 99.5]))
    if hi - lo < 1e-6:
        raise ImageError("Captured frame has no contrast (flat scene); nothing to denoise.")
    n = np.clip((noisy - lo) / (hi - lo), 0, 1).astype(np.float32)
    t = np.clip((truth - lo) / (hi - lo), 0, 1).astype(np.float32)
    return n, t, lo, hi


def estimate_noise_sigma(img01: np.ndarray) -> float:
    """Blind noise std estimate for an image in [0, 1].

    The 3x3 Laplacian-difference mask [[1,-2,1],[-2,4,-2],[1,-2,1]] cancels smooth image
    content; its response to white noise has std 6*sigma. The median of |response| makes the
    estimate robust to edges and stuck pixels. Textured images are over-estimated, which
    only makes the stopping rule more conservative (earlier step).
    """
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(img01.astype(np.float32), cv2.CV_32F, k)[1:-1, 1:-1]
    return float(np.median(np.abs(r)) / (0.6745 * 6.0))


def outlier_valid_mask(img01: np.ndarray, sigma: float) -> np.ndarray:
    """True where a pixel can be trusted. Stuck/dead pixels are False.

    A pixel is an outlier when it differs from its 5x5 median by more than 6 sigma (at least
    0.05) AND it is isolated (at most one flagged pixel in its 3x3 neighbourhood). The
    isolation test keeps thin real features such as wires and pipes edges, which are flagged
    along their whole length, out of the mask.
    """
    x = img01.astype(np.float32)
    med = cv2.medianBlur(x, 5)
    flag = (np.abs(x - med) > max(6.0 * sigma, 0.05)).astype(np.float32)
    count = cv2.boxFilter(flag, cv2.CV_32F, (3, 3), normalize=False)
    return ~((flag > 0) & (count <= 2.0))


def to_png_preview(img01: np.ndarray, cmap: str = "inferno") -> bytes:
    u8 = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if cmap == "inferno":
        u8 = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def to_png_color(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def _encode16(a: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", a)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def to_png_download(img01: np.ndarray, src: LoadedImage) -> bytes:
    """16-bit grayscale PNG. For uint16 sources the original value range is restored."""
    if src.dtype == np.uint16:
        out = np.clip(src.to_physical(img01) + 0.5, 0, 65535).astype(np.uint16)
    else:
        out = np.clip(img01 * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    return _encode16(out)


def to_png_radiometric(temps_c: np.ndarray) -> bytes:
    """16-bit PNG in 0.01 K units (value = (T_C + 273.15) * 100)."""
    return _encode16(np.clip((temps_c + 273.15) * 100.0 + 0.5, 0, 65535).astype(np.uint16))
