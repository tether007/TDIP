import time
import numpy as np
import torch
from app import sr

for (h, w, f, its) in [(120, 160, 4, 30), (240, 320, 4, 30)]:
    y, x = np.mgrid[0:h, 0:w]
    img = (0.3 + 0.5 * ((x // 20 + y // 20) % 2)).astype(np.float32) * 0.8 + 0.1
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    r = sr.run_sr(img, f, its)
    print(h, w, f, r.output.shape, "s/iter %.3f" % ((time.time() - t) / its),
          "peak GB %.2f" % (torch.cuda.max_memory_allocated() / 1e9), r.info)
