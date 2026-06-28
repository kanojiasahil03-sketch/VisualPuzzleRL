
import sys, os, time, glob
import numpy as np
from PIL import Image

sys.path.insert(0, "/home/sahil/puzzle_rl/src/stage4_context_rl")
from simple_cutter import cut_image_simple

IMAGE_DIR = "/home/sahil/puzzle_rl/src/stage4_context_rl/data/train_images"
OUT_DIR   = "/home/sahil/puzzle_rl/src/stage4_context_rl/data/precut"
N_PIECES  = 9
N_SEEDS   = 4

os.makedirs(OUT_DIR, exist_ok=True)

exts = ["*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"]
paths = []
for ext in exts:
    paths += glob.glob(os.path.join(IMAGE_DIR, ext))
paths = sorted(paths)

print(f"Pre-generating {len(paths)} images x {N_SEEDS} seeds = {len(paths)*N_SEEDS} files")
t0 = time.time(); saved = 0; failed = 0

for i, path in enumerate(paths):
    name = os.path.splitext(os.path.basename(path))[0]
    for seed in range(N_SEEDS):
        out = os.path.join(OUT_DIR, f"{name}_s{seed}.npz")
        if os.path.exists(out):
            saved += 1
            continue
        try:
            ref = np.array(
                Image.open(path).convert("RGB").resize((256,256), Image.BILINEAR),
                dtype=np.uint8
            )
            pieces = cut_image_simple(path, N_PIECES, seed=seed*100+i)
            np.savez_compressed(out,
                ref_img  = ref,
                pieces   = np.array([p["image"]  for p in pieces], dtype=np.uint8),
                masks    = np.array([p["mask"]   for p in pieces], dtype=np.uint8),
                centers  = np.array([p["center"] for p in pieces], dtype=np.int32),
            )
            saved += 1
        except Exception as e:
            print(f"  FAIL {name} s{seed}: {e}")
            failed += 1

    elapsed = time.time() - t0
    rate    = max((i+1)*N_SEEDS / elapsed, 1e-6)
    remain  = (len(paths)-i-1) * N_SEEDS / rate
    print(f"[{i+1:3d}/{len(paths)}] saved={saved} failed={failed} | "
          f"elapsed={elapsed:.0f}s remaining={remain:.0f}s")

print(f"\nDone. {saved} files in {time.time()-t0:.0f}s")
