"""One test still: python still.py --t 6 --out a.png"""
import argparse, time
ap = argparse.ArgumentParser()
for k, d in dict(t=0., w=960, h=540, spp=12, threads=2).items(): ap.add_argument("--"+k, type=type(d), default=d)
ap.add_argument("--out", required=True); A = ap.parse_args(); a = time.time()
import scene
scene.setup(A.w, A.h, A.spp, A.threads); b = time.time(); scene.frame(A.t, A.out); print(f"RESULT t={A.t} build {b-a:.1f}s frame {time.time()-b:.1f}s")
