"""Photo + audio -> talking-head mp4. CPU, unattended, no GPU."""
import argparse, pathlib, shutil, subprocess, sys, time

def run(cmd, label):
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:]); print(r.stderr[-3000:])
        sys.exit(f"[fail] {label}")
    print(f"[ok] {label} in {time.time()-t:.1f}s")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--photo", required=True, type=pathlib.Path)
    p.add_argument("--audio", required=True, type=pathlib.Path)
    p.add_argument("--out", default=None, type=pathlib.Path)
    p.add_argument("--work", default="work", type=pathlib.Path)
    p.add_argument("--max-seconds", default=30.0, type=float)
    p.add_argument("--restore", action="store_true", help="GFPGAN pass (slow)")
    a = p.parse_args()

    out = a.out or pathlib.Path(f"out/take-{int(time.time())}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = a.work
    work.mkdir(parents=True, exist_ok=True)

    print("== 1/5 prep ==")
    run([sys.executable, "prep.py", "--photo", str(a.photo), "--audio", str(a.audio),
         "--work", str(work), "--max-seconds", str(a.max_seconds)], "prep")

    print("== 2/5 sync ==")
    raw = work / "raw.mp4"
    run([sys.executable, "Wav2Lip/inference.py",
         "--checkpoint_path", "Wav2Lip/checkpoints/wav2lip_gan.pth",
         "--face", str(work / "face.png"), "--audio", str(work / "audio.wav"),
         "--outfile", str(raw), "--static", "True", "--pads", "0", "12", "0", "0",
         "--nosmooth"], "wav2lip")

    src = raw
    if a.restore:
        print("== 3/5 restore ==")
        frames, fixed = work / "frames", work / "fixed"
        shutil.rmtree(frames, ignore_errors=True); shutil.rmtree(fixed, ignore_errors=True)
        frames.mkdir(); fixed.mkdir()
        run(["ffmpeg", "-y", "-i", str(raw), "-vsync", "0", str(frames / "%05d.png")], "split")
        run([sys.executable, "GFPGAN/inference_gfpgan.py", "-i", str(frames), "-o", str(fixed),
             "-v", "1.3", "-s", "1", "--bg_upsampler", "None"], "gfpgan")
        restored = fixed / "restored_faces"
        if restored.exists():
            run(["ffmpeg", "-y", "-framerate", "25", "-i", str(restored / "%05d.png"),
                 "-i", str(work / "audio.wav"), "-c:v", "libx264", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-c:a", "aac", str(out)], "assemble")
            src = out
        else:
            print("[warn] gfpgan produced no frames, skipping restore")

    print("== 4/5 export ==")
    if src != out:
        run(["ffmpeg", "-y", "-i", str(src), "-i", str(work / "audio.wav"),
             "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)], "mux")
    print("== 5/5 done ==")
    print(f"OUTPUT: {out.resolve()}")

if __name__ == "__main__":
    main()
