# TASK — Expression asset ingest (sheet or individual files)

Replace the single-image path. The app must accept an **expression set** in
either of two forms, and drive it by cross-fade. Keep the existing tracker,
recorder, transport and export untouched.

## 1. Accepted inputs

Both must work from the file picker AND from drag-and-drop onto the canvas.

**Form A — individual files.** Multi-select. Filenames are the contract:
neutral.png (required, the base)
jaw.png mouth open, "ah"
blink.png eyes fully closed
smile.png closed-mouth smile
brow.png brows raised

**Form B — one sprite sheet.** A single image plus `sheet.json` alongside it:

```json
{ "sheet": "sheet.png", "cols": 3, "rows": 2,
  "slots": ["neutral","jaw","blink","smile","brow",null] }
Cut row-major into cols x rows cells, assign by slots. null = ignore cell.

2. Ingest rules
Only neutral is mandatory. Missing variants disable their channel; never
crash, never block.
Validate every image: exactly one face detected, min 512px, PNG or JPG.
Reject the set with a specific reason on: no face, >1 face, <512px, wrong
extension.
All cells after cut, and all individual files, must match the neutral's
dimensions within 5%. Reject otherwise with "dimension mismatch".
Show a thumbnail strip with per-slot status: ok / missing / rejected + reason.
Operator can drop or replace any slot without restarting.
3. Registration (critical)
Variants will not be pixel-aligned. On ingest, for each variant:

Detect the face, take the eye midpoint and interocular distance.
Compare against the neutral's.
Store { dx, dy, scale } per variant and apply it to that mesh's
position.x/y and scale every frame.
Store registration in the session so a reload reproduces it exactly. If a
variant's interocular distance differs by more than 25% from neutral, flag it
"poorly aligned" in the UI but still allow it.

4. Driver
Neutral plane at z = -D, opacity 1.
Each variant on its own plane, one step further back, opacity 0.
Per frame, opacity = min(1, coefficient * gain):
jaw   <- jawOpen * 1.6
blink <- max(eyeBlinkLeft, eyeBlinkRight) * 1.4
smile <- (mouthSmileLeft + mouthSmileRight) * 0.9
brow  <- (browOuterUpLeft + browOuterUpRight) * 1.1
Whole group: quaternion slerp to the head matrix at 0.2, group scale 1.06 so
rotation never reveals an edge.
Sub-threshold values under 0.02 snap to 0 so idle is silent.
5. Debug panel
Per channel: a slider (0-1) that overrides live input, a "force" toggle, and the
current opacity readout. Panel hidden behind a key (d) and excluded from the
recorded canvas.

6. Acceptance
pytest tests/test_ingest.py — Form A with all five passes; missing neutral
fails with the right reason; two faces rejected; a 4:5 against a 16:9 rejects
as dimension mismatch; a sheet + manifest cuts to five correct slots.
pytest tests/test_driver.py — forcing each slider moves only its own opacity;
all four at 0 leaves neutral at 1.0; values under 0.02 read as 0.
Manual: load a set, drive it, record 10s, export plays with all channels
visible and no jitter between variants.
7. Non-goals
No neural model. No video input. No auto-generation inside the app.
No warping beyond the group rotation in this task.
No changes to tracker, recorder, transport, export.
```
