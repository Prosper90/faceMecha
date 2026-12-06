# RENDERER.md — WHY THE CURRENT BUILD LOOKS CARTOONISH, AND THE FIX

## 1. The symptom

The system currently renders one of two things:

- a procedural head assembled from spheres and boxes, or
- a `.vrm` model the operator picks from disk.

Both read as animation, not as a person. A real photograph cannot be used,
because the file picker only accepts `.vrm`.

## 2. Why

`.vrm` is a hand-authored 3D character format: glTF underneath, with a humanoid
bone rig, meshes, and morph targets. It is designed for VTubers and stylised
characters. Two consequences:

1. **A flat image cannot drive a VRM.** A `.jpg` has no mesh, no bones, no morph
   targets. There is nothing to set. This is expected behaviour, not a defect to
   patch.
2. **Even a correctly loaded VRM looks stylised.** VRM's expression set is a
   handful of presets (happy, angry, aa, blink). Mapping a 52-channel capture
   onto that is lossy by construction. Realistic faces need 52 dedicated morph
   targets, which means an artist per celebrity. That breaks the business
   constraint of "photo in, no artist."

The procedural head is correct as a zero-asset boot fallback. It is not the
product renderer.

## 3. Options considered

| Option                     | Realism           | Needs artist    | Verdict                |
| -------------------------- | ----------------- | --------------- | ---------------------- |
| Procedural head            | none              | no              | keep as boot fallback  |
| VRM rig                    | low, stylised     | yes, per person | keep as secondary path |
| Photo to 3D head, then rig | medium, plasticky | partly          | reject for v1          |
| **Neural portrait render** | **high**          | **no**          | **primary**            |
| External vendor            | highest           | no              | pitch de-risk only     |

Single-image 3D reconstruction (DECA/EMOCA-class, PIFu-class) produces a
scan-like surface: waxy skin, invented hair and teeth, and it still needs rigging
afterwards. It is more work for a worse close-up than neural warping.

## 4. The solution

**Warp the source photograph's own pixels with the driving signal.** No mesh, no
bones, no morph targets, no artist. Realism comes from the fact that the output
is the client's actual photograph, deformed — not a reconstruction of it.

Two renderers behind one interface, selected by file type:

- `.jpg/.jpeg/.png/.webp` to **NeuralRenderer** (primary)
- `.vrm` to **RigRenderer** (secondary, stylised)
- no source to **ProceduralRenderer** (fallback, must always run)

## 5. Interface

```python
class Renderer(Protocol):
    def load(self, source: Path) -> None: ...
    def drive(self, bs: dict[str, float], head: list[float]) -> None: ...
    def frame(self) -> bytes: ...
    def kind(self) -> str: ...          # "neural" | "rig" | "procedural"

def select(source: Path | None) -> Renderer: ...
```

The rest of the system must never branch on renderer kind. Nothing outside
render/ may know which model is in use.

6. Source preparation
   Before any driving:

detect the face, reject if absent or ambiguous
align by eye line, crop to a consistent head-and-shoulders frame
upscale to at least 1024 on the short edge
matte the hair, composite on the scene plate
pick the best frame from 6-10 supplied angles by sharpness and frontalness 7. Signal handling
Drive from the existing smoothed tracker stream. Smooth before the renderer,
never after. Face-restore (GFPGAN/CodeFormer class) runs on export only, never
in the live loop.

8. Hardware
   Neural real-time requires NVIDIA with CUDA, 12 GB or more. Run the render server
   on a rented GPU instance and connect over the network; local integrated graphics
   covers capture, transport, and the rig path. Offline re-render may run on the
   same rented instance, batched.

9. Milestones
   R0 — Interface and selection
   Renderer protocol, three implementations registered
   select() routes by extension, falls back safely
   Picker accepts images and .vrm
   Accept: unit test routes each extension correctly and never raises.
   R1 — Source prep
   detect, reject, align, crop, upscale, matte, best-frame pick
   rejection reasons surfaced to the operator
   Accept: a blurred, a glasses, and a no-face fixture each reject with the
   correct reason; a good portrait produces a 1024 crop.
   R2 — Neural renderer
   portrait model wrapped behind Renderer
   driven by the live tracker stream
   temporal stability at 30 fps minimum
   Accept: fixture portrait plus fixture driving clip produce 120+ frames;
   identity above 0.65; sync under 120 ms.
   R3 — Export quality
   restore pass, plate composite, grade, 1080p
   blind panel harness, 5 reviewers, shuffled pairs
   block export below 3 of 5
   Accept: panel report written per take; a deliberately degraded render fails
   the gate.
10. Risks
    Latency. Neural live sits near the 120 ms ceiling. Measure every commit;
    exceed 150 ms and the live product is in question.
    Cost. Roughly $0.40 per GPU-hour rented. Track cost per call-minute from
    day one.
    Model licensing. The leading portrait models restrict commercial use in
    places. Ignore for now, audit before launch.
    Profile drift. Side angles degrade fast. Enforce the photo brief.
    Single point of failure. If the neural path is down, the rig path must
    still boot so a demo never dies mid-pitch.
11. Definition of done
    A portrait plus a script produce a 1080p clip that three of five blind reviewers
    call a real person, exported from a live-recorded take, without an artist
    touching the file.
