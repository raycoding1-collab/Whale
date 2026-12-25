"""Render one contiguous part of the film to a near-lossless 10-bit segment."""
import argparse, pathlib, subprocess, time
import film
ap = argparse.ArgumentParser()
ap.add_argument("--part", type=int, required=True); ap.add_argument("--parts", type=int, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--width", type=int, default=film.WIDTH); ap.add_argument("--spp", type=int, default=16); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--budget", type=float, default=290, help="minutes this part may take before samples are lowered")
A = ap.parse_args(); out = pathlib.Path(A.out); out.mkdir(parents=True, exist_ok=True)
nums = list(film.frames_of(A.part, A.parts)); nums = nums[:A.limit] if A.limit else nums
import scene
start = time.time()
scene.setup(A.width, A.width * film.HEIGHT // film.WIDTH, A.spp)
for i, n in enumerate(nums):
    if i > 1:                                                   # hosted runners are killed at 6 h: finish slightly noisier instead of not at all
        left = A.budget*60-(time.time()-start); need = (time.time()-start)/i*(len(nums)-i); c = scene.sc.cycles
        if need > left and c.samples > 8: c.samples -= 2; print(f"BEHIND SCHEDULE: samples lowered to {c.samples}", flush=True)
    t = time.time(); scene.frame(n / film.FPS, out / f"f_{i:04d}.png"); print(f"FRAME {n} ({i+1}/{len(nums)}) {time.time()-t:.0f}s", flush=True)
seg = out / f"part_{A.part:02d}.mkv"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(film.FPS), "-i", str(out / "f_%04d.png"), "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                "-c:v", "libx265", "-preset", "fast", "-crf", "6", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error", str(seg)], check=True)
print(f"PART {seg} {seg.stat().st_size/1e6:.1f} MB")
