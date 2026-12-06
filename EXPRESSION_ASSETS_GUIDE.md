# Expression Assets Guide (for this project)

This guide tells you what images to generate so the sprite/sheet pipeline loads correctly.

## Recommended: Form A (five separate files)

Use these exact filenames:

| File | Required? | What to show | Must stay unchanged |
|---|---:|---|---|
| `neutral.png` | Yes | Front-facing headshot, neutral relaxed face, **mouth closed**, **eyes open**, brows neutral | Base identity/framing |
| `jaw.png` | No | Same person, same framing, **mouth open wide** like saying “ah” | Eyes, brows, head pose, background |
| `blink.png` | No | Same person, same framing, **eyes fully closed** | Mouth neutral, brows, head pose |
| `smile.png` | No | Same person, same framing, **warm closed-mouth smile** | Eyes open, brows, head pose |
| `brow.png` | No | Same person, same framing, **eyebrows raised / slight surprise** | Eyes open, mouth mostly neutral |

Only `neutral.png` is required. Missing variants are allowed and disable that channel.

## Dimensions (required behavior)

- Use **exactly the same width and height** for all files/cells.
- Recommended: **1280×720 PNG** each (16:9).
- Alternate: **1024×576 PNG** each (16:9).
- Minimum accepted: **512px on both sides**.
- If any variant differs from neutral by more than **5%** in width or height, the set is rejected as `dimension mismatch`.

Do **not** mix aspect ratios (for example 16:9 with 4:5 or square).

## File format

Accepted:

- `.png`
- `.jpg`
- `.jpeg`

Best:

- `PNG`, opaque, 8-bit, `sRGB`
- Avoid `.webp`

## Face/framing rules

Every image must have:

- Exactly **one detectable face**
- Centered and consistent framing
- Head and shoulders visible
- Same crop, lighting, background, head angle, head size, identity
- No glasses, no hat, no text/watermark/logo, no major clothing/background changes

Small misalignment is tolerated by registration. If eye interocular distance differs by more than **25%** from neutral, the app flags the variant as **poorly aligned** but may still load it.

## Generation workflow (recommended)

1. Generate `neutral.png` first.
2. Generate variants from it with img2img, low denoise.
3. Keep all output sizes identical.

Suggested settings:

- `denoise`: `0.25–0.35`
- fixed seed
- same reference/base
- only expression instruction changes

Base prompt:

```text
professional studio headshot of the person in the reference image, facing camera dead-on, neutral relaxed expression, mouth closed, eyes open, even soft frontal lighting, plain mid-grey background, head and shoulders centred, sharp skin texture, photorealistic, 16:9
```

Variant prompts (from base):

```text
JAW:   same person, same framing, same light, mouth open wide as if speaking "ah"
BLINK: same person, same framing, same light, eyes fully closed
SMILE: same person, same framing, same light, warm closed-mouth smile
BROW:  same person, same framing, same light, eyebrows raised, slight surprise
```

Suggested negative/instruction text:

```text
no glasses, no hat, no text, no watermark, no background change, no crop change, no head turn, no body movement
```

## Optional Form B: sprite sheet

Use a `3×2` grid. No gaps, no borders, no labels.

Example sizes:

- Cell `1024×576`, sheet `3072×1152`
- Cell `1280×720`, sheet `3840×1440`

Layout (row-major):

| Cell | Slot |
|---|---|
| row 0, col 0 | `neutral` |
| row 0, col 1 | `jaw` |
| row 0, col 2 | `blink` |
| row 1, col 0 | `smile` |
| row 1, col 1 | `brow` |
| row 1, col 2 | `null` (unused) |

`sheet.json`:

```json
{
  "sheet": "sheet.png",
  "cols": 3,
  "rows": 2,
  "slots": ["neutral", "jaw", "blink", "smile", "brow", null]
}
```

Keep `sheet.png` and `sheet.json` together, then drag/drop or multi-select both in the app.

## Quick checklist before uploading

- [ ] `neutral.png` exists and is valid
- [ ] All files are the same exact size
- [ ] Only expressions changed (not pose/crop/background)
- [ ] Exactly one face in every file
- [ ] PNG/JPG only
- [ ] No glasses/hat/text/watermarks
