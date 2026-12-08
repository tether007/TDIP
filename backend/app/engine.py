"""Deep Image Prior engine.

A DIP network is not a trained denoiser. The weights are fitted to ONE image by
optimising `network(z) ~ noisy_image`, and a good intermediate output is the denoised image.
For every image this module builds a fresh network, draws a random input `z` of matching
size, runs the optimiser, and returns the best output seen during the loop.

Two families of presets:
  legacy  the notebook's networks (wide skips). They reach their best output within tens of
          steps and then memorise the noise, so selecting the step matters a lot.
  skip    the Deep Image Prior paper's network (narrow skips) with an exponential moving
          average of the outputs. Quality stays near its best for hundreds of steps.
          "Skip+" adds a validity mask (stuck pixels are excluded from the loss and
          in-painted), a bias-corrected average, and a noise-level stopping rule.

Choosing the "best output":
  reference  PSNR against a clean reference (what the notebook does). Simulation only.
  blind      No clean image. With a noise level (sensor spec or estimated from the image) it
             uses the discrepancy principle; otherwise windowed output variance (ES-WMV).
  final      The last output.
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .architectures import AttentionResUNetDIP, DIP_V1, UNetDIP
from .skip_net import SkipNet

MODELS_DIR = Path(__file__).resolve().parents[2] / "ml-models"
PERTURB_STD = 0.01  # noise added to z each Adam step, same as the notebook


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    description: str
    arch: Callable[[], nn.Module]
    checkpoint: Optional[str]
    optimizer: str  # "adam" | "lbfgs"
    lr: float
    iterations: int  # default; for lbfgs this is max_iter
    max_iterations: int
    in_depth: int = 1  # channels of the random input z
    input_scale: float = 1.0  # z ~ U(0, 1) * input_scale
    reg_std: float = PERTURB_STD  # fresh noise added to z every step
    ema: float = 0.0  # output moving-average weight (0 = off)
    ema_bias_correct: bool = False
    pad_multiple: int = 8  # spatial size must be divisible by this
    use_mask: bool = False  # exclude outlier pixels from the loss
    blind_stop: float = 0.0  # blind rule: stop at crossing_step * blind_stop (0 = run all steps)
    amp: bool = False  # bf16 autocast for the forward pass (CUDA only)
    recommended: bool = False


def _legacy(id, label, description, arch, ckpt, optimizer, lr, its, max_its) -> Preset:
    return Preset(id, label, description, arch, ckpt, optimizer, lr, its, max_its)


PRESETS: dict[str, Preset] = {
    p.id: p
    for p in [
        Preset(
            "skip_plus",
            "Skip+ (recommended)",
            "Deep Image Prior skip network with output averaging, outlier masking and noise-level stopping.",
            lambda: SkipNet(1, 1, channels=128, scales=5, skip_channels=4),
            None, "adam", 0.01, 600, 4000,
            in_depth=1, input_scale=0.1, reg_std=1 / 30.0, ema=0.99, ema_bias_correct=True,
            pad_multiple=32, use_mask=True, blind_stop=1.5, recommended=True,
        ),
        Preset(
            "skip_ref",
            "Skip (original DIP recipe)",
            "The original paper's setup: 32-channel noise input, output averaging, no masking.",
            lambda: SkipNet(32, 1, channels=128, scales=5, skip_channels=4),
            None, "adam", 0.01, 1500, 4000,
            in_depth=32, input_scale=0.1, reg_std=1 / 30.0, ema=0.99,
            pad_multiple=32,
        ),
        _legacy(
            "model_1", "Model 1 - Encoder/Decoder (Adam)",
            "Plain conv encoder-decoder, no skip connections. Adam, lr 5e-4.",
            DIP_V1, "model_1.pth", "adam", 5e-4, 200, 3000,
        ),
        _legacy(
            "model_2_unet", "Model 2 - U-Net (Adam)",
            "U-Net with skip connections. Adam, lr 5e-4.",
            UNetDIP, "model_2_unet.pth", "adam", 5e-4, 200, 3000,
        ),
        _legacy(
            "model_2_unet_lbfgs", "Model 2 - U-Net (L-BFGS)",
            "U-Net optimised with L-BFGS (steps = max_iter).",
            UNetDIP, "model_2_unet_lbfgs.pth", "lbfgs", 1.0, 100, 500,
        ),
        _legacy(
            "model_3_attention_resunet", "Model 3 - Attention Res-U-Net (Adam)",
            "Residual blocks with attention gates on the skip paths. Adam, lr 5e-4.",
            AttentionResUNetDIP, "model_3_attention_resunet.pth", "adam", 5e-4, 200, 3000,
        ),
        _legacy(
            "model_3_attention_resunet_optimized", "Model 3 - Attention Res-U-Net (optimized)",
            "Same network, Adam lr 1e-3 and a longer schedule (1500 steps).",
            AttentionResUNetDIP, "model_3_attention_resunet_optimized.pth", "adam", 1e-3, 1500, 5000,
        ),
    ]
}

SELECTIONS = ("auto", "reference", "blind", "final")

torch.backends.cudnn.benchmark = True  # input sizes repeat across steps


class Cancelled(Exception):
    pass


class Diverged(Exception):
    """The loss blew up (or became NaN); the run stops and falls back to the last stable step."""


@dataclass
class RunResult:
    output: np.ndarray  # (H, W) float32 in [0, 1], same size as the input
    info: dict = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    device: str = "cpu"
    seconds: float = 0.0


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = F.mse_loss(a, b).item()
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    from torchmetrics.functional.image import structural_similarity_index_measure as _ssim

    return float(_ssim(a, b, data_range=1.0).item())


def _pad(x: torch.Tensor, mult: int) -> tuple[torch.Tensor, tuple[int, int]]:
    h, w = x.shape[-2:]
    ph = (-h) % mult
    pw = (-w) % mult
    if ph or pw:
        # reflect padding needs pad < size; fall back to replicate for tiny images
        mode = "reflect" if ph < h and pw < w else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x, (h, w)


def blind_window(total_steps: int) -> int:
    return int(min(50, max(5, total_steps // 10)))


def run_dip(
    noisy: np.ndarray,
    preset: Preset,
    iterations: int,
    selection: str = "auto",
    warm_start: bool = False,
    reference: Optional[np.ndarray] = None,
    seed: int = 0,
    on_progress: Optional[Callable[[int, int, np.ndarray, dict], None]] = None,
    cancel: Optional[threading.Event] = None,
    noise_sigma: Optional[float] = None,
    valid: Optional[np.ndarray] = None,
) -> RunResult:
    """Fit a fresh network to `noisy` (H, W float32 in [0, 1]); return the best output.

    reference    clean image (same normalisation): scores every step; picks the step when
                 selection is "reference" (or "auto").
    noise_sigma  noise std in the same units: enables the blind noise-level rule (first step
                 whose robust MSE to the noisy image drops to sigma^2).
    valid        (H, W) bool, False for pixels to leave out of the loss (stuck pixels).
                 Only used by presets with use_mask.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}")
    if selection == "reference" and reference is None:
        raise ValueError("selection='reference' needs a clean reference image")
    if selection == "auto":
        selection = "reference" if reference is not None else "blind"

    device = pick_device()
    torch.manual_seed(seed)

    target, (h, w) = _pad(torch.from_numpy(noisy).float()[None, None].to(device), preset.pad_multiple)
    ref = None
    if reference is not None:
        ref = torch.from_numpy(reference).float()[None, None].to(device)

    mask_pad = None  # float mask on the padded canvas, or None
    mask_crop = None  # bool mask on the image area
    if preset.use_mask and valid is not None and not bool(valid.all()):
        m = torch.from_numpy(valid.astype(np.float32))[None, None].to(device)
        mask_pad, _ = _pad(m, preset.pad_multiple)
        mask_crop = m[0, 0] > 0.5
    n_masked = 0 if mask_crop is None else int((~mask_crop).sum().item())

    model = preset.arch().to(device)
    if warm_start:
        if preset.checkpoint is None:
            raise ValueError(f"{preset.label} has no saved weights to start from.")
        sd = torch.load(MODELS_DIR / preset.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=True)
    model.train()

    # Random network input, same spatial size as the image.
    hp, wp = target.shape[-2:]
    z = torch.rand(1, preset.in_depth, hp, wp, device=device) * preset.input_scale
    noise_buf = torch.empty_like(z)

    def loss_fn(out: torch.Tensor) -> torch.Tensor:
        if mask_pad is None:
            return F.mse_loss(out, target)
        return (((out - target) ** 2) * mask_pad).sum() / mask_pad.sum().clamp_min(1.0)

    total = iterations
    win = blind_window(total)
    stride = max(1, total // 100)

    # ---- per-step bookkeeping ---------------------------------------------------------
    window: deque[torch.Tensor] = deque(maxlen=win)
    run_sum = torch.zeros(1, 1, h, w, dtype=torch.float64, device=device)
    run_sq = torch.zeros_like(run_sum)
    best_var = float("inf")
    best_var_step = 0
    best_var_out: Optional[torch.Tensor] = None
    best_psnr = -float("inf")
    best_psnr_step = 0
    best_psnr_out: Optional[torch.Tensor] = None
    disc_step = 0
    disc_out: Optional[torch.Tensor] = None
    last_out: Optional[torch.Tensor] = None
    last_step = 0
    first_loss: Optional[float] = None
    min_loss = float("inf")
    diverged_at: Optional[int] = None
    stop_after: Optional[int] = None
    stopped_early = False
    ema_raw: Optional[torch.Tensor] = None
    history: list[dict] = []
    t0 = time.time()
    blind_stop_active = selection == "blind" and noise_sigma is not None and preset.blind_stop > 0

    def observe(step: int, out: torch.Tensor, loss: float) -> None:
        nonlocal best_var, best_var_step, best_var_out, best_psnr, best_psnr_step, best_psnr_out
        nonlocal last_out, last_step, disc_step, disc_out, first_loss, min_loss, diverged_at
        nonlocal stop_after, ema_raw
        # Divergence guard: NaN/inf, or (after the first 10 steps) a loss that is 1.5x the best so
        # far and also worse than the untrained network. (L-BFGS without a line search can
        # overshoot, saturate the output sigmoid, and then stop with a flat all-white image.)
        if not math.isfinite(loss) or (
            first_loss is not None and step > 10 and loss > 1.5 * min_loss and loss > first_loss
        ):
            diverged_at = step
            raise Diverged()
        if first_loss is None:
            first_loss = loss
        min_loss = min(min_loss, loss)

        raw = out.detach().float()
        if preset.ema > 0:
            ema_raw = raw * (1 - preset.ema) if ema_raw is None else ema_raw * preset.ema + raw * (1 - preset.ema)
            rep = ema_raw / (1 - preset.ema**step) if preset.ema_bias_correct else ema_raw
        else:
            rep = raw
        cur = rep[..., :h, :w]
        last_out, last_step = cur, step

        entry: dict = {"iter": step, "loss": loss}
        if ref is not None:
            p = psnr(cur, ref)
            entry["psnr"] = p
            if p > best_psnr:
                best_psnr, best_psnr_step, best_psnr_out = p, step, cur.clone()

        if noise_sigma is not None:
            # Robust MSE: median(r^2) / 0.4549 equals sigma^2 for Gaussian noise and ignores
            # outliers such as stuck pixels, which the network never fits.
            d2 = (cur - target[..., :h, :w]).pow(2)
            d2 = d2[0, 0][mask_crop] if mask_crop is not None else d2.flatten()
            r2 = d2.median().item() / 0.4549
            entry["robust_mse"] = r2
            if disc_out is None and step >= 3 and r2 <= noise_sigma**2:
                disc_step, disc_out = step, cur.clone()
                if blind_stop_active:
                    stop_after = min(total, int(step * preset.blind_stop) + 10)

        # Running per-pixel sums over the last `win` outputs (float64 to avoid cancellation).
        c64 = cur.double()
        if len(window) == win:
            old = window[0].double()
            run_sum.sub_(old).add_(c64)
            run_sq.sub_(old * old).add_(c64 * c64)
        else:
            run_sum.add_(c64)
            run_sq.add_(c64 * c64)
        window.append(cur)
        if len(window) == win:
            var = (run_sq / win - (run_sum / win) ** 2).clamp_min(0).mean().item()
            entry["var"] = var
            if var < best_var:
                # the window's oldest output is the candidate (as in ES-WMV)
                best_var, best_var_step, best_var_out = var, step - win + 1, window[0].clone()

        if step % stride == 0 or step == total:
            history.append(entry)
            if on_progress is not None:
                on_progress(step, total, cur[0, 0].float().cpu().numpy(), entry)

    # ---- optimisation -----------------------------------------------------------------
    try:
        if preset.optimizer == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=preset.lr)
            for i in range(total):
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                opt.zero_grad(set_to_none=True)
                zin = z + noise_buf.normal_() * preset.reg_std if preset.reg_std > 0 else z
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=preset.amp and device.type == "cuda"):
                    out = model(zin)
                out = out.float()
                loss = loss_fn(out)
                loss.backward()
                opt.step()
                observe(i + 1, out, float(loss.item()))
                if stop_after is not None and i + 1 >= stop_after:
                    stopped_early = i + 1 < total
                    break
        else:
            # strong-Wolfe line search keeps full L-BFGS steps from overshooting; the evaluation
            # budget equals the requested step count so history/progress stay comparable.
            opt = torch.optim.LBFGS(
                model.parameters(),
                lr=preset.lr,
                max_iter=total,
                max_eval=total,
                tolerance_grad=1e-7,
                tolerance_change=1e-9,
                history_size=100,
                line_search_fn="strong_wolfe",
            )
            counter = {"n": 0}

            def closure():
                if cancel is not None and cancel.is_set():
                    raise Cancelled()
                opt.zero_grad()
                out = model(z)
                loss = loss_fn(out)
                loss.backward()
                counter["n"] += 1
                if counter["n"] <= total:
                    observe(counter["n"], out, float(loss.item()))
                return loss

            opt.step(closure)
    except Diverged:
        pass

    if diverged_at is not None and last_out is None:
        raise RuntimeError("The optimiser diverged on the first step; try a different model.")
    # (after a divergence last_out/last_step still hold the last stable step)

    # ---- choose the best output -------------------------------------------------------
    chosen, chosen_step, used = last_out, last_step, "final"
    if selection == "reference" and best_psnr_out is not None:
        chosen, chosen_step, used = best_psnr_out, best_psnr_step, "reference"
    elif selection == "blind":
        if noise_sigma is not None:
            if blind_stop_active:
                # averaged output at the stopping step (the average lags the raw output, so
                # the step where the noise level was first reached is too early)
                chosen, chosen_step = last_out, last_step
            else:
                # If the loss never reached sigma^2 the net never got down to the noise floor.
                chosen, chosen_step = (disc_out, disc_step) if disc_out is not None else (last_out, last_step)
            used = "blind"
        elif best_var_out is not None:
            chosen, chosen_step, used = best_var_out, best_var_step, "blind"

    info: dict = {
        "selection": used,
        "selected_iter": int(chosen_step),
        "last_iter": int(last_step),
        "window": win,
        "blind_method": "noise level" if noise_sigma is not None else "window variance",
        "diverged_at": diverged_at,
        "stopped_early": stopped_early,
        "masked_pixels": n_masked,
        "averaged": preset.ema > 0,
    }
    if noise_sigma is not None and blind_stop_active:
        blind_out, blind_step = last_out, last_step
    elif noise_sigma is not None:
        blind_out, blind_step = (disc_out, disc_step) if disc_out is not None else (last_out, last_step)
    else:
        blind_out, blind_step = best_var_out, best_var_step
    info["blind_iter"] = int(blind_step) if blind_out is not None else None
    if ref is not None:
        info["oracle_iter"] = int(best_psnr_step)
        info["oracle_psnr"] = best_psnr
        if blind_out is not None:
            info["blind_psnr"] = psnr(blind_out, ref)
        info["final_psnr"] = psnr(last_out, ref)

    output = chosen.clamp(0, 1)[0, 0].float().cpu().numpy()

    if device.type == "cuda":
        window.clear()
        del model, opt, target, z
        torch.cuda.empty_cache()

    return RunResult(
        output=output, info=info, history=history, device=str(device), seconds=time.time() - t0
    )
