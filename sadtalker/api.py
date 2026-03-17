from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import subprocess, os, uuid, base64, glob, time

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

PORTRAIT = "/data/portrait.png"
SADTALKER_DIR = "/opt/sadtalker"


@app.get("/health")
def health():
    return {"status": "ok", "mode": "subprocess"}


@app.post("/animate")
async def animate(audio: UploadFile = File(...), mode: str = Form("speech")):
    uid = str(uuid.uuid4())[:8]
    audio_path = f"/tmp/in_{uid}.wav"   # WAV safer than mp3 for SadTalker
    out_dir = f"/tmp/out_{uid}"
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    raw = await audio.read()
    with open(audio_path, "wb") as f:
        f.write(raw)

    print(f"[animate] uid={uid} mode={mode} audio_size={len(raw)} bytes")
    print(f"[animate] portrait exists: {os.path.exists(PORTRAIT)}")
    print(f"[animate] out_dir: {out_dir}")

    exp = "0.3" if mode == "idle" else "1.0"
    cmd = [
        "python", "inference.py",
        "--driven_audio", audio_path,
        "--source_image", PORTRAIT,
        "--result_dir", out_dir,
        "--still",
        "--preprocess", "full",
        "--size", "512",        # 512 instead of 256 — 4x more pixels
        "--expression_scale", exp,
        "--batch_size", "4",
    ]
    print(f"[animate] CMD: {' '.join(cmd)}")

    proc = subprocess.run(
        cmd,
        cwd=SADTALKER_DIR,
        capture_output=True,
        timeout=300,
    )

    stdout = proc.stdout.decode(errors="replace")
    stderr = proc.stderr.decode(errors="replace")
    print(f"[animate] returncode: {proc.returncode}")
    if stdout:
        print(f"[animate] STDOUT:\n{stdout[-3000:]}")
    if stderr:
        print(f"[animate] STDERR:\n{stderr[-3000:]}")

    # SadTalker saves to out_dir/<timestamp>/*.mp4 — search recursively
    videos = sorted(
        glob.glob(f"{out_dir}/**/*.mp4", recursive=True),
        key=os.path.getmtime
    )
    print(f"[animate] videos found: {videos}")

    elapsed = time.time() - t0
    print(f"[animate] done in {elapsed:.1f}s")

    if not videos:
        try:
            os.remove(audio_path)
        except Exception:
            pass
        return {"error": "generation failed", "returncode": proc.returncode,
                "stderr_tail": stderr[-500:]}

    raw_video = videos[-1]

    # Upscale + sharpen with ffmpeg: 512→720, unsharp mask, fast encode
    upscaled = raw_video.replace(".mp4", "_hq.mp4")
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-i", raw_video,
        "-vf", "scale=720:720:flags=lanczos,unsharp=5:5:1.0:5:5:0.0",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "20",
        "-movflags", "+faststart",
        "-an",           # strip audio (not needed, reduces size)
        upscaled,
    ]
    ff = subprocess.run(ffmpeg_cmd, capture_output=True, timeout=60)
    video_path = upscaled if ff.returncode == 0 and os.path.exists(upscaled) else raw_video
    if ff.returncode != 0:
        print(f"[animate] ffmpeg upscale failed: {ff.stderr.decode()[-500:]}")

    with open(video_path, "rb") as f:
        video_b64 = base64.b64encode(f.read()).decode()

    # Cleanup
    try:
        os.remove(audio_path)
    except Exception:
        pass
    for v in videos:
        try:
            os.remove(v)
        except Exception:
            pass

    return {"video": video_b64, "time": round(elapsed, 1)}
