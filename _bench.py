import sys, time, math, dataclasses
sys.path.insert(0, "backend")
import numpy as np, torch
from app import engine
from app.sensor import SensorParams, apply_sensor, noise_std_c
from app.imaging import normalise_capture, outlier_valid_mask


def scene(seed=0, H=256, W=320):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    t = np.full((H, W), 22.0, np.float32)
    for _ in range(7):
        cy, cx, s, a = rng.uniform(0, H), rng.uniform(0, W), rng.uniform(15, 50), rng.uniform(5, 25)
        t += a * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
    t[90:170, 110:230] = 70.0  # sharp-edged hot object
    t[40:48, :] = 55.0  # thin hot pipe (8 px)
    t[:, 20:23] = 45.0  # very thin line (3 px)
    return t


def run(preset_over, label, noisy, truth, sigma, valid, selection, its=None, **kw):
    p = engine.PRESETS[preset_over]
    if kw:
        p = dataclasses.replace(p, **kw)
    t0 = time.time()
    r = engine.run_dip(noisy, p, its or p.iterations, selection=selection, reference=truth,
                       noise_sigma=sigma, valid=valid, seed=0)
    i = r.info
    out_psnr = engine.psnr(torch.from_numpy(r.output)[None, None], torch.from_numpy(truth)[None, None])
    print(f"  {label:44s} chosen={i['selection']:9s}@{i['selected_iter']:4d} PSNR {out_psnr:5.2f} | oracle {i['oracle_psnr']:5.2f}@{i['oracle_iter']:4d} "
          f"| last {i['final_psnr']:5.2f} | steps {i['last_iter']:4d} | {time.time() - t0:4.0f}s masked={i['masked_pixels']}")
    return r


conds = {
    "degraded (netd 600, fpn 150, 0.2% dead)": SensorParams(netd_mk=600, fpn_mk=150, dead_pct=0.2),
    "stress (netd 2500, fpn 400, 1% dead)": SensorParams(netd_mk=2500, fpn_mk=400, dead_pct=1.0, bits=12),
}
which = sys.argv[1:] or ["legacy", "ref", "plus", "plus_blind"]
for name, sp in conds.items():
    clean = scene()
    rng = np.random.default_rng(3)
    noisy_c, truth_c = apply_sensor(clean, sp, rng)
    noisy, truth, lo, hi = normalise_capture(noisy_c, truth_c)
    sigma = noise_std_c(sp) / (hi - lo)
    valid = outlier_valid_mask(noisy, sigma)
    print(f"\n=== {name}: noisy PSNR {engine.psnr(torch.from_numpy(noisy)[None, None], torch.from_numpy(truth)[None, None]):.2f} dB, sigma_norm {sigma:.4f}, flagged {int((~valid).sum())} px")
    if "legacy" in which:
        run("model_3_attention_resunet", "legacy Attention Res-U-Net, best-PSNR", noisy, truth, sigma, None, "reference")
        run("model_3_attention_resunet", "legacy Attention Res-U-Net, blind", noisy, truth, sigma, None, "blind")
    if "ref" in which:
        run("skip_ref", "skip_ref (paper recipe) 1500, best-PSNR", noisy, truth, sigma, None, "reference")
    if "plus" in which:
        run("skip_plus", "skip_plus 600, best-PSNR", noisy, truth, sigma, valid, "reference")
    if "plus_blind" in which:
        run("skip_plus", "skip_plus 600, blind (stop 1.5x)", noisy, truth, sigma, valid, "blind")
