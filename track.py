import asyncio
import json
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web, WSMsgType

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "face_landmarker.task"

# Lazy-loaded MediaPipe objects
_landmarker = None
_mp_image_mod = None
_mp_image_format = None
_ts = 0
_track_err_reported = False


def _next_ts() -> int:
    global _ts
    _ts = max(_ts + 1, int(time.monotonic() * 1000))
    return _ts


def _get_landmarker():
    global _landmarker, _mp_image_mod, _mp_image_format
    if _landmarker is not None:
        return _landmarker
    import mediapipe as mp
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.tasks.python.vision import RunningMode
    from mediapipe.tasks.python.vision.face_landmarker import (
        FaceLandmarker,
        FaceLandmarkerOptions,
    )

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    _landmarker = FaceLandmarker.create_from_options(options)
    _mp_image_mod = mp.Image
    _mp_image_format = mp.ImageFormat.SRGB
    return _landmarker


def track(frame) -> tuple[dict[str, float], list[float], bool]:
    """Return (blendshape_name -> 0..1, head matrix 16 floats, face_present)."""
    landmarker = _get_landmarker()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = _mp_image_mod(image_format=_mp_image_format, data=rgb)
    ts_ms = _next_ts()
    result = landmarker.detect_for_video(mp_image, ts_ms)

    if not result.face_blendshapes or not result.facial_transformation_matrixes:
        return {}, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], False

    bs = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
    mat = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)
    head = mat.T.flatten().tolist()  # column-major for three.js Matrix4
    return bs, [float(x) for x in head], True


def smooth(prev: float, value: float, dt: float) -> float:
    """Adaptive EMA; alpha rises with |value - prev|; clamped 0.22..0.85."""
    delta = abs(value - prev)
    alpha = 0.22 + (0.85 - 0.22) * min(delta / 0.5, 1.0)
    alpha = max(0.22, min(0.85, alpha))
    return prev + alpha * (value - prev)


def on_dropout(state: dict) -> dict:
    """Multiply every coefficient by 0.85 per frame, hold last head. Never snap to 0."""
    bs = {k: v * 0.85 for k, v in state.get("bs", {}).items()}
    return {"bs": bs, "head": state.get("head", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), "ok": False}


def calibrate(samples: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """3 s neutral capture -> per-channel neutral offset + range."""
    if not samples:
        return {}
    keys = set()
    for s in samples:
        keys.update(s.keys())
    cal = {}
    for k in keys:
        vals = [s.get(k, 0.0) for s in samples]
        lo = min(vals)
        hi = max(vals)
        offset = sum(vals) / len(vals)
        # Range maps neutral offset -> 0 and full activation (1.0) -> 1.0.
        rng = max(1.0 - offset, 0.1)
        cal[k] = {"offset": offset, "range": rng, "lo": lo, "hi": hi}
    return cal


def apply_calibration(bs: dict[str, float], cal: dict[str, dict[str, float]]) -> dict[str, float]:
    """Apply per-channel neutral offset + range, clamp to 0..1."""
    if not cal:
        return {k: max(0.0, min(1.0, v)) for k, v in bs.items()}
    out = {}
    for k, v in bs.items():
        c = cal.get(k)
        if not c:
            out[k] = max(0.0, min(1.0, v))
            continue
        # subtract neutral offset, scale by observed range mapped to 0..1
        val = (v - c["offset"]) / c["range"]
        out[k] = max(0.0, min(1.0, val))
    return out


def _quat_from_mat4_colmajor(m: list[float]) -> list[float]:
    """Extract quaternion [x,y,z,w] from a 4x4 column-major matrix."""
    # column-major: m[col*4 + row]
    r00, r10, r20 = m[0], m[1], m[2]
    r01, r11, r21 = m[4], m[5], m[6]
    r02, r12, r22 = m[8], m[9], m[10]
    trace = r00 + r11 + r22
    if trace > 0:
        s = 0.5 / (trace + 1.0) ** 0.5
        w = 0.25 / s
        x = (r21 - r12) * s
        y = (r02 - r20) * s
        z = (r10 - r01) * s
    elif r00 > r11 and r00 > r22:
        s = 2.0 * (1.0 + r00 - r11 - r22) ** 0.5
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = 2.0 * (1.0 + r11 - r00 - r22) ** 0.5
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = 2.0 * (1.0 + r22 - r00 - r11) ** 0.5
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    # normalize
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    return [x / n, y / n, z / n, w / n]


def _slerp_quat(a: list[float], b: list[float], t: float) -> list[float]:
    """Slerp between quaternions [x,y,z,w]."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    dot = ax * bx + ay * by + az * bz + aw * bw
    if dot < 0:
        bx, by, bz, bw, dot = -bx, -by, -bz, -bw, -dot
    dot = max(-1.0, min(1.0, dot))
    if dot > 0.9995:
        r = [ax + t * (bx - ax), ay + t * (by - ay), az + t * (bz - az), aw + t * (bw - aw)]
    else:
        theta = np.arccos(dot)
        sin_t = np.sin(theta)
        wa = np.sin((1 - t) * theta) / sin_t
        wb = np.sin(t * theta) / sin_t
        r = [wa * ax + wb * bx, wa * ay + wb * by, wa * az + wb * bz, wa * aw + wb * bw]
    n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]) ** 0.5 or 1.0
    return [float(r[0] / n), float(r[1] / n), float(r[2] / n), float(r[3] / n)]


# ARKit -> rig target mapping (fixed per spec §5)
ARKIT_MAP = {
    "jawOpen": "aa",
    "mouthSmileLeft": "happy",
    "mouthSmileRight": "happy",
    "mouthPucker": "ou",
    "mouthFunnel": "oh",
    "eyeBlinkLeft": "blinkLeft",
    "eyeBlinkRight": "blinkRight",
    "browOuterUpLeft": "browRaiseLeft",
    "browOuterUpRight": "browRaiseRight",
}


def _safe01(v) -> float:
    try:
        f = float(v)
    except Exception:
        return 0.0
    if f != f:  # NaN
        return 0.0
    return max(0.0, min(1.0, f))


def retarget(bs: dict, head: list[float], rig) -> None:
    """Map ARKit names -> rig targets, slerp head at 0.25, clamp 0..1."""
    # blendshape mapping
    targets: dict[str, float] = {}
    for src, dst in ARKIT_MAP.items():
        v = _safe01(bs.get(src, 0.0))
        if dst == "happy":
            targets[dst] = max(targets.get(dst, 0.0), v)
        else:
            targets[dst] = v
    # blink = max(both)
    targets["blink"] = max(_safe01(bs.get("eyeBlinkLeft", 0.0)), _safe01(bs.get("eyeBlinkRight", 0.0)))
    for name, value in targets.items():
        rig.set(name, _safe01(value))

    # head matrix -> head bone quat, slerp 0.25
    q = _quat_from_mat4_colmajor(head)
    prev = getattr(rig, "head_quat", [0.0, 0.0, 0.0, 1.0])
    rig.head_quat = _slerp_quat(prev, q, 0.25)


IDENTITY_HEAD = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


class TrackerState:
    def __init__(self):
        self.bs: dict[str, float] = {}
        self.head: list[float] = list(IDENTITY_HEAD)
        self.ok: bool = False
        self.fps: float = 0.0
        self.smoothed: dict[str, float] = {}


async def index_handler(request: web.Request) -> web.FileResponse:
    return web.FileResponse(ROOT / "index.html")


async def warp2d_handler(request: web.Request) -> web.FileResponse:
    return web.FileResponse(ROOT / "warp2d.js")


async def sheet_driver_handler(request: web.Request) -> web.FileResponse:
    return web.FileResponse(ROOT / "sheet_driver.js")


async def ws_handler(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    request.app[CLIENTS_KEY].add(ws)
    try:
        async for msg in ws:
            if msg.type == WSMsgType.ERROR:
                break
    finally:
        request.app[CLIENTS_KEY].discard(ws)
    return ws


async def broadcast(app: web.Application, payload: dict) -> None:
    if not app[CLIENTS_KEY]:
        return
    msg = json.dumps(payload)
    dead = []
    for ws in list(app[CLIENTS_KEY]):
        try:
            await ws.send_str(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        app[CLIENTS_KEY].discard(ws)


async def capture_loop(app: web.Application) -> None:
    state: TrackerState = app[STATE_KEY]
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)

    frame_count = 0
    fps_t0 = time.perf_counter()
    last_t = time.perf_counter()
    err_reported = False

    try:
        while app[RUNNING_KEY]:
            ret, frame = cap.read()
            now = time.perf_counter()
            dt = max(now - last_t, 1e-3)
            last_t = now

            if not ret:
                dropped = on_dropout({"bs": state.smoothed, "head": state.head})
                state.smoothed = dropped["bs"]
                state.ok = False
            else:
                frame = cv2.flip(frame, 1)
                try:
                    bs, head, ok = track(frame)
                except Exception as e:
                    if not err_reported:
                        print(f"[track] frame={frame_count} error: {e!r}")
                        err_reported = True
                    bs, head, ok = {}, state.head, False

                if ok:
                    smoothed = {}
                    for k, v in bs.items():
                        prev = state.smoothed.get(k, v)
                        smoothed[k] = max(0.0, min(1.0, smooth(prev, v, dt)))
                    state.smoothed = smoothed
                    state.head = head
                    state.ok = True
                else:
                    dropped = on_dropout({"bs": state.smoothed, "head": state.head})
                    state.smoothed = dropped["bs"]
                    state.ok = False

            frame_count += 1
            elapsed = now - fps_t0
            if elapsed >= 1.0:
                state.fps = frame_count / elapsed
                frame_count = 0
                fps_t0 = now

            payload = {
                "bs": state.smoothed,
                "head": state.head,
                "ok": state.ok,
                "fps": round(state.fps, 1),
            }
            await broadcast(app, payload)
            await asyncio.sleep(1 / 60)
    finally:
        cap.release()


async def on_startup(app: web.Application) -> None:
    app[RUNNING_KEY] = True
    app[CAPTURE_TASK_KEY] = asyncio.create_task(capture_loop(app))


async def on_cleanup(app: web.Application) -> None:
    app[RUNNING_KEY] = False
    task = app.get(CAPTURE_TASK_KEY)
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    for ws in list(app[CLIENTS_KEY]):
        await ws.close()


CLIENTS_KEY = web.AppKey("clients", set)
STATE_KEY = web.AppKey("state", TrackerState)
RUNNING_KEY = web.AppKey("running", bool)
CAPTURE_TASK_KEY = web.AppKey("capture_task", asyncio.Task)
PHOTO_DRIVER_KEY = web.AppKey("photo_driver", object)
SOURCE_INFO_KEY = web.AppKey("source_info", dict)
INGEST_KEY = web.AppKey("ingest", dict)


async def source_upload_handler(request: web.Request) -> web.Response:
    from render.photo_driver import PhotoDriver
    reader = await request.multipart()
    field = await reader.next()
    if field is None:
        return web.json_response({"ok": False, "reason": "no file uploaded"}, status=400)
    filename = field.filename or "upload"
    ext = Path(filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        return web.json_response({"ok": False, "reason": f"unsupported image type: {ext}"}, status=400)
    data = await field.read()
    tmp = ROOT / "takes" / f"_source{ext}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(data)
    driver = PhotoDriver()
    ok, reason = driver.load(tmp)
    if not ok:
        request.app[SOURCE_INFO_KEY] = {"ok": False, "reason": reason, "name": filename}
        return web.json_response({"ok": False, "reason": reason}, status=400)
    request.app[PHOTO_DRIVER_KEY] = driver
    request.app[SOURCE_INFO_KEY] = {"ok": True, "name": filename, "kind": "neural"}
    return web.json_response({"ok": True, "name": filename, "kind": "neural"})


async def source_status_handler(request: web.Request) -> web.Response:
    return web.json_response(request.app.get(SOURCE_INFO_KEY, {"ok": False, "reason": "no source loaded"}))


async def frame_handler(request: web.Request) -> web.Response:
    driver = request.app.get(PHOTO_DRIVER_KEY)
    state: TrackerState = request.app[STATE_KEY]
    if driver is None:
        return web.Response(status=404, text="no source loaded")
    frame = driver.render(state.smoothed, state.head)
    if frame is None:
        return web.Response(status=500, text="render failed")
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return web.Response(status=500, text="encode failed")
    return web.Response(body=buf.tobytes(), content_type="image/jpeg")


async def ingest_handler(request: web.Request) -> web.Response:
    from render.ingest import ingest_form_a, ingest_form_b, SLOTS
    reader = await request.multipart()
    ingest_dir = ROOT / "takes" / "_ingest"
    ingest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    while True:
        field = await reader.next()
        if field is None:
            break
        filename = field.filename or "file"
        data = await field.read()
        p = ingest_dir / filename
        p.write_bytes(data)
        saved.append(p)

    if not saved:
        return web.json_response({"ok": False, "reason": "no files uploaded"}, status=400)

    json_files = [p for p in saved if p.suffix.lower() == ".json"]
    img_files = [p for p in saved if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]

    if json_files:
        # Form B: sheet + manifest replaces ingest set
        for old in ingest_dir.glob("*"):
            if old not in saved and old.suffix.lower() in {".png", ".jpg", ".jpeg", ".json"}:
                # keep newly saved; remove stale slot outputs later
                pass
        manifest = json_files[0]
        try:
            m = json.loads(manifest.read_text(encoding="utf-8"))
            sheet_name = m.get("sheet")
        except Exception:
            sheet_name = None
        sheet = None
        if sheet_name:
            for p in img_files:
                if p.name == sheet_name:
                    sheet = p
                    break
        if sheet is None and img_files:
            sheet = img_files[0]
        if sheet is None:
            return web.json_response({"ok": False, "reason": "missing sheet image"}, status=400)
        result = ingest_form_b(sheet, manifest)
    else:
        # Form A: merge into existing slot files so operator can replace/drop any slot
        # keep only known slot source files
        slot_files = []
        for slot in SLOTS:
            for ext in [".png", ".jpg", ".jpeg"]:
                c = ingest_dir / f"{slot}{ext}"
                if c.exists():
                    slot_files.append(c)
                    break
        # ensure newly uploaded slot-named files win (already written)
        by_stem = {}
        for p in slot_files:
            by_stem[p.stem.lower()] = p
        for p in saved:
            if p.stem.lower() in SLOTS:
                by_stem[p.stem.lower()] = p
        result = ingest_form_a(list(by_stem.values()))

    slot_urls = {}
    for name, slot in result.slots.items():
        out = ingest_dir / f"{name}.png"
        if slot.image is not None and slot.status == "ok":
            cv2.imwrite(str(out), slot.image)
            slot_urls[name] = f"/ingest/slot/{name}.png?t={int(time.time()*1000)}"
        elif out.exists() and slot.status != "ok":
            # keep old file? better remove stale served slot
            try:
                out.unlink()
            except Exception:
                pass

    payload = result.to_session()
    payload["slot_urls"] = slot_urls
    request.app[INGEST_KEY] = {"result": result, "payload": payload}
    return web.json_response(payload)


async def ingest_slot_handler(request: web.Request) -> web.Response:
    name = request.match_info.get("name", "")
    if name not in {"neutral", "jaw", "blink", "smile", "brow"}:
        return web.Response(status=404)
    p = ROOT / "takes" / "_ingest" / f"{name}.png"
    if not p.exists():
        return web.Response(status=404)
    return web.FileResponse(p)


async def ingest_status_handler(request: web.Request) -> web.Response:
    data = request.app.get(INGEST_KEY)
    if not data:
        return web.json_response({"ok": False, "reason": "no ingest"})
    return web.json_response(data["payload"])


async def ingest_clear_handler(request: web.Request) -> web.Response:
    ingest_dir = ROOT / "takes" / "_ingest"
    if ingest_dir.exists():
        for p in ingest_dir.glob("*"):
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass
    request.app[INGEST_KEY] = None
    return web.json_response({"ok": True})


def create_app() -> web.Application:
    app = web.Application()
    app[CLIENTS_KEY] = set()
    app[STATE_KEY] = TrackerState()
    app[PHOTO_DRIVER_KEY] = None
    app[SOURCE_INFO_KEY] = {"ok": False, "reason": "no source loaded"}
    app[INGEST_KEY] = None
    app.router.add_get("/", index_handler)
    app.router.add_get("/warp2d.js", warp2d_handler)
    app.router.add_get("/sheet_driver.js", sheet_driver_handler)
    app.router.add_get("/ws", ws_handler)
    app.router.add_post("/source", source_upload_handler)
    app.router.add_get("/source/status", source_status_handler)
    app.router.add_get("/frame.jpg", frame_handler)
    app.router.add_post("/api/ingest", ingest_handler)
    app.router.add_post("/api/ingest/clear", ingest_clear_handler)
    app.router.add_get("/api/ingest/status", ingest_status_handler)
    app.router.add_get("/ingest/slot/{name}.png", ingest_slot_handler)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


if __name__ == "__main__":
    web.run_app(create_app(), host="127.0.0.1", port=8787)
