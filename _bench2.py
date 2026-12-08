import sys, time, dataclasses
sys.path.insert(0, "backend")
import numpy as np, torch
from app import engine
from app.skip_net import SkipNet
from app.sensor import SensorParams, apply_sensor, noise_std_c
from app.imaging import normalise_capture, outlier_valid_mask
exec(open("_bench.py").read().split("def run(")[0].split("from app.imaging import normalise_capture, outlier_valid_mask")[1])

conds = {
    "degraded": SensorParams(netd_mk=600, fpn_mk=150, dead_pct=0.2),
    "stress": SensorParams(netd_mk=2500, fpn_mk=400, dead_pct=1.0, bits=12),
}
T = lambda a: torch.from_numpy(a)[None, None]
base = engine.PRESETS["skip_ref"]


def variant(**kw):
    ch = kw.pop("channels", 128)
    ind = kw.get("in_depth", 32)
    return dataclasses.replace(base, arch=lambda: SkipNet(ind, 1, channels=ch, scales=5, skip_channels=4), **kw)


variants = {
    "ref32": variant(),
    "ref32+mask": variant(use_mask=True),
    "ref32+mask+bc": variant(use_mask=True, ema_bias_correct=True),
    "c64+mask+bc": variant(use_mask=True, ema_bias_correct=True, channels=64),
    "c128+mask+bc+amp": variant(use_mask=True, ema_bias_correct=True, amp=True),
    "c64+mask+bc+amp": variant(use_mask=True, ema_bias_correct=True, channels=64, amp=True),
    "amp+lr0.03": variant(use_mask=True, ema_bias_correct=True, amp=True, lr=0.03),
    "amp+lr0.02": variant(use_mask=True, ema_bias_correct=True, amp=True, lr=0.02),
}
pick = sys.argv[1:] or list(variants)
CK = [100, 200, 300, 450, 600, 900, 1200, 1500]
for name, sp in conds.items():
    clean = scene()
    noisy_c, truth_c = apply_sensor(clean, sp, np.random.default_rng(3))
    noisy, truth, lo, hi = normalise_capture(noisy_c, truth_c)
    sigma = noise_std_c(sp) / (hi - lo)
    valid = outlier_valid_mask(noisy, sigma)
    print(f"\n=== {name}: noisy {engine.psnr(T(noisy), T(truth)):.2f} dB")
    for v in pick:
        p = variants[v]
        t0 = time.time()
        r = engine.run_dip(noisy, p, 1500, selection="reference", reference=truth, noise_sigma=sigma, valid=valid)
        dt = time.time() - t0
        curve = {h["iter"]: h["psnr"] for h in r.history}
        pts = []
        for c in CK:
            k = min(curve, key=lambda s: abs(s - c))
            pts.append(f"{c}:{curve[k]:.1f}")
        i = r.info
        print(f"  {v:20s} {dt:4.0f}s best {i['oracle_psnr']:.2f}@{i['oracle_iter']} last {i['final_psnr']:.2f} | " + " ".join(pts))
