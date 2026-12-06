# AGENTS.md — PERFORMANCE CAPTURE AVATAR (live + export)

> ## STOP — READ THIS FIRST
>
> **This is NOT facial recognition.**
>
> Recognition asks "who is this?" and outputs an identity embedding or a name.
> This project asks "what is this face doing right now?" and outputs **numeric
> expression coefficients and head rotation, per frame, forever, for the same
> person.**
>
> If you find yourself computing embeddings, comparing two faces, matching
> against a gallery, or printing a name — you are doing the wrong task. The one
> exception is a _secondary QA metric_ in M6, and it is marked as such.
>
> |             | Recognition (NOT this)      | This project                            |
> | ----------- | --------------------------- | --------------------------------------- |
> | Question    | who is this?                | what is the face doing?                 |
> | Output      | 128/512-d vector, name, box | ~52 floats + head quat, per frame       |
> | Cardinality | many known people           | one person, one session                 |
> | Time        | one-shot                    | 60 fps, continuous                      |
> | Failure     | wrong name                  | jitter, lag, dropout, mush              |
> | Fix         | better gallery / threshold  | better filter, better rig, better light |
>
> Vocabulary to use in all code, commits, comments and PRs:
> **tracker, landmarks, blendshape, coefficient, retarget, rig, solve, take,
> calibrate, damp, filter.** Never "recognize", "identify", "match", "gallery".

---

## 1. Mission

One system. A human operator sits at a webcam. The system drives a 3D avatar in
real time from the operator's face. The operator can record a **take**. A take
exports as a video file.

Two outputs from one code path:

- **LIVE** — real-time view, for demo/pitch and for live calls.
- **EXPORT** — the recorded take, rendered out as mp4, for delivery.

There is a third output, lower priority: **RE-RENDER** — an offline, higher
quality pass over the same take. Live view is the demo; re-render is the
commercial. Never build two separate products.

## 2. Non-goals

- No full-body or locomotion animation. Head, face and shoulders only.
- No training or fine-tuning any model. Use pretrained weights only.
- No auth, billing, tenancy, database, or deployment. Localhost only.
- No license or approval gating. Assume rights are handled out of band.
- No multi-face. Exactly one face, `num_faces=1`.

## 3. Stack (pinned — do not substitute)

| Concern   | Choice                                                                            |
| --------- | --------------------------------------------------------------------------------- |
| Capture   | OpenCV, 640x480, request 60 fps                                                   |
| Tracking  | MediaPipe Tasks `FaceLandmarker`, VIDEO mode, blendshapes ON, transform matrix ON |
| Smoothing | Adaptive EMA, alpha 0.22→0.85 scaled by delta                                     |
| Transport | aiohttp WebSocket on `127.0.0.1:8787`, 60 Hz broadcast                            |
| Render    | three.js r160 + `@pixiv/three-vrm` 3.0, 1280x720                                  |
| Record    | `canvas.captureStream(60)` + `MediaRecorder` (vp9/opus), mic track muxed in       |
| Export    | ffmpeg, `libx264 -crf 18 -preset slow`, aac 192k                                  |
| Tests     | pytest, headless, fixture-driven                                                  |

Pin exact versions in `requirements.txt` and the import map. No `latest`.

## 4. Layout

track.py capture -> landmarks -> blendshapes -> WS broadcast
index.html scene, VRM loader, retarget, recorder, export
rig/procedural.py fallback head (works with zero assets)
voice/convert.py operator mic -> target voice
render/offline.py take + audio -> high quality mp4
eval/ metrics + fixtures
takes/ recorded webm, gitignored
out/ exported mp4, gitignored

## 5. Core interfaces (implement exactly)

```python
# tracker
def track(frame) -> tuple[dict[str, float], list[float], bool]: ...
    # -> (blendshape_name -> 0..1, head matrix 16 floats, face_present)

def smooth(prev: float, value: float, dt: float) -> float: ...
    # adaptive EMA; alpha rises with |value - prev|; clamped 0.22..0.85

def on_dropout(state: dict) -> dict: ...
    # multiply every coefficient by 0.85 per frame, hold last head. Never snap to 0.

# retarget
def retarget(bs: dict, head: list[float], rig: Rig) -> None: ...
    # map ARKit names -> rig targets, slerp head at 0.25, clamp 0..1

# take
def start_take() -> str: ...
def stop_take() -> Path: ...        # returns takes/<iso>.webm
def export(take: Path) -> Path: ... # returns out/<iso>.mp4
ARKit name mapping (fixed):

jawOpen->aa   mouthSmileLeft/Right->happy   mouthPucker->ou   mouthFunnel->oh
eyeBlinkLeft->blinkLeft   eyeBlinkRight->blinkRight   blink->max(both)
browOuterUpLeft/Right->brow raise   head matrix -> head bone quat
6. Milestones
Each milestone ends with a passing test command. Do not start the next one until
the current test is green.

M0 — Skeleton runs
 requirements.txt, model downloaded to face_landmarker.task
 track.py serves / and /ws, broadcasts JSON {bs, head, ok, fps}
 index.html renders the procedural head, no assets needed
 HUD shows live fps and tracking|lost
Accept: pytest tests/test_boot.py — server answers / 200, /ws upgrades.
M1 — Tracking
 640x480 capture, mirrored, 60 fps requested
 Landmarks + blendshapes + transform matrix per frame
 Confidence floors: detect 0.5, track 0.5
Accept: pytest tests/test_track.py — on fixture clip, ≥95% of frames have ok=True.
M2 — Conditioning
 Adaptive EMA on every coefficient
 Dropout hold+decay (0.85/frame), never zero-snap
 calibrate(): 3 s neutral capture → per-channel neutral offset + range
 Clamp all outputs to 0..1 after calibration
Accept: pytest tests/test_cond.py — still fixture yields per-channel variance < 0.01; 300 ms occlusion never produces a value < 0.05 on a held pose.
M3 — Retarget + render
 ARKit→rig map applied per §5
 Head bone slerp 0.25; no snapping
 VRM file input; procedural fallback if none
 Verify each mapped channel in isolation via a debug slider panel
Accept: pytest tests/test_retarget.py — unit inputs map to expected targets, all values clamped, no NaN.
M4 — Record + export
 Space toggles record; mic track muxed into the same stream
 Take written to takes/, download button, timer + red dot
 export() shells ffmpeg exactly as §3
Accept: pytest tests/test_take.py — a 3 s headless take produces a playable mp4 with both video and audio streams (ffprobe reports 1 v + 1 a).
M5 — Voice
 Operator mic → voice conversion → out to the recorder, not to speakers (no feedback)
 Bypass switch to raw operator voice
 Latency logged per chunk
Accept: pytest tests/test_voice.py — 5 s fixture speech converts and muxes; added latency < 80 ms p95.
M6 — Offline re-render
 Read a take, extract audio, run portrait-animation pass, super-res, composite
 Presets: medium close, tight close, off-centre. No full body.
 Secondary QA only: identity cosine vs source still, ≥ 0.65. This is the
only place embeddings appear — it checks the render didn't drift, not who it is.
Accept: pytest tests/test_offline.py — fixture take → 1080p mp4; sync offset < 120 ms; identity ≥ 0.65.
M7 — Call layer
 WebRTC room (LiveKit or Daily); inbound → operator console
 Console: live transcript, push-to-talk, suggested replies
 Opening line enforced and logged: "This is [name]'s agent — how can I help?"
 Warm handoff to human, no dead air
Accept: pytest tests/test_call.py — two synthetic peers connect, avatar tracks, transcript lags < 1 s.
M8 — Hardening
 Tracker death → static portrait + voice continues, call survives
 Reconnect, jitter buffer, codec fallback
 10-minute soak, zero desync
Accept: pytest tests/test_soak.py — kill tracker at t=60 s, audio stream still alive at t=90 s.
7. Latency budget (enforced, not aspirational)
Stage	Budget
capture	16 ms
inference	12 ms
smoothing + retarget	2 ms
transport	5 ms
render	12 ms
end to end	< 60 ms p95
latency.py timestamps at capture and at render and logs the delta every second.
Exceeding 100 ms p95 blocks the milestone.

8. Anti-patterns — check yourself against these
Using face_recognition, dlib, or an embedding as the driver. Wrong layer.
Naming things recognizer, identify(), match_face().
One smoothing constant for all channels. Blink and brow need different values.
Snapping to neutral on dropout. Hold and decay.
Rendering at 1080p in real time on integrated graphics. 720p, always.
Optimizing the model when the real cost is capture or transport. Measure first.
Linear mapping signal → parameter. Every channel needs a curve and a dead zone.
Building the export path as a separate pipeline from the live path.

9. Working rules
Test before next milestone. No "done on eyeball."
Record the model file hash in models.lock.
Every generated artifact logs: model, version, seed, input hash.
If a milestone stalls past 2x its estimate, cut scope, not the milestone.
Commit the procedural fallback path early — the system must always run.
If you are unsure whether something is recognition or tracking, re-read §0.


10. Definition of done
An operator with a webcam can drive an avatar live at 60 fps, record a 30-second
take, export it as a playable 1080p mp4 with voice, and survive a 10-minute
session without desync — on integrated graphics, with no license checks.

How to run it: put it in the repo root, start the agent on M0, and let it go through M3 before you review anything by eye. M0–M2 are boring and exactly where agents go off the rails into recognition-land — the tests in M1 and M2 are what keep them honest.

Two things worth adding once it's moving: a `.cursor/rules` or equivalent pointing back at §0, and a fixture clip of your own face committed to `eval/fixtures` so the tests have something real to run against.
```
