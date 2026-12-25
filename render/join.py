"""Join rendered parts into the final film, refusing to ship one with missing frames."""
import argparse, json, pathlib, subprocess, sys
import film
ap = argparse.ArgumentParser()
ap.add_argument("--parts", type=int, required=True); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
A = ap.parse_args(); src = pathlib.Path(A.src)

def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=width,height,nb_read_packets", "-of", "json", str(path)], check=True, capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]; return s["width"], s["height"], int(s["nb_read_packets"])

files = [src / f"part_{i:02d}.mkv" for i in range(A.parts)]
for i, f in enumerate(files):
    want = len(film.frames_of(i, A.parts))
    if not f.exists(): sys.exit(f"missing {f}")
    if probe(f)[2] != want: sys.exit(f"{f} has {probe(f)[2]} frames, expected {want}")
lst = src / "list.txt"; lst.write_text("".join(f"file '{f.resolve()}'\n" for f in files))
snd = pathlib.Path(__file__).with_name("sound.py"); audio = []
if snd.exists():
    subprocess.run([sys.executable, str(snd), str(src / "sound.wav")], check=True); audio = ["-i", str(src / "sound.wav")]
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), *audio,
                "-c:v", "libx265", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
                "-x265-params", "log-level=error", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                *(["-c:a", "aac", "-b:a", "320k", "-shortest"] if audio else []), "-movflags", "+faststart", A.out], check=True)
w, h, n = probe(A.out); print(f"{A.out}: {w}x{h}, {n} frames")
if n != film.FRAMES: sys.exit(f"film has {n} frames, expected {film.FRAMES}")
