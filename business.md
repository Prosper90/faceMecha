# BUSINESS.md — INTENT, PRODUCT, AND WHAT COUNTS AS SUCCESS

Read this before any code. It explains why the architecture is shaped the way it
is. Where this file and any other file disagree, this file wins.

## 1. What the business is

Brands pay for celebrity-fronted commercials. Normally the celebrity travels,
attends a studio, and burns a day. We remove the travel and the studio.

A client supplies a **photograph** and a script. We return a broadcast-ready
video, delivered to social. Separately, an operator answers inbound calls as
that celebrity's live avatar.

Rights, contracts and approvals are handled out of band. Assume they exist.
Build only the pipeline.

## 2. The two products

**Remote spot.** Photo plus audio in, mp4 out. No studio, no travel, no
schedule. Output is delivered to the client's social channels.

**Live agent.** A call comes in. A human operator sits behind a screen,
puppeteers the celebrity's face and speaks as them in real time, and answers the
caller. The opening line discloses it: "This is [name]'s agent, how can I help?"

Both are one system. The live view is the demonstration. The recorded take is
the deliverable. One code path, two outputs, never two products.

## 3. What is actually being sold

**Recognisability.** The client is buying "that is really them." Everything
technical is subordinate to that. A smooth, fast, feature-rich output that looks
like a cartoon is worth less than a slower, slightly rougher output that looks
like the human being.

Frame rate, resolution, and code cleanliness matter. Realism matters more.

## 4. The hard constraint

We start from **a photograph**. Not a scan, not a capture session, not a 3D
model, not an artist's weekend. Any pipeline that needs a 3D artist per
celebrity does not scale to a roster.

Consequence: the primary renderer must work directly from a still image and
must preserve its pixels. Stylised 3D rigs are a secondary path, not the point.
See `RENDERER.md`.

## 5. Framing rules

- Close-up or medium close. Head and shoulders.
- 9:16 and 16:9. 720p floor, 1080p for delivery.
- The face stays small enough in frame that no body has to be invented.
- No walking, no full-body, no wide shots, no wardrobe changes.

These are not limitations to overcome later. They are the product shape.

## 6. Success

Human judgement is the primary gate. Five blind reviewers see shuffled pairs of
real footage and our output. **At least three must call ours a real person**
without being told which is which. Below that, the take does not ship.

Automated floors that must also hold:

- lip-sync offset under 120 ms
- identity similarity to the source still above 0.65
- static-region flicker under threshold
- zero dropped frames in a 30 s take

## 7. Realism levers, in priority order

1. Source photo: 1024px or larger, even frontal light, neutral expression,
   mouth closed, eyes open, no glasses, no motion blur. Request 6-10 frames
   across small head angles and pick the best.
2. Face-restore pass on the output, export only.
3. Temporal smoothing on the driving signal, never on the output.
4. Scene plate, shallow depth of field, film grain, grade.

If quality is short, work this list top to bottom before touching a model
setting.

## 8. Demo versus delivery

- **Demo, for the raise:** real-time, 720p, latency up to 120 ms. Liveness is
  the message, not polish.
- **Delivery, for the client:** offline re-render of the same recorded take at
  1080p or higher, restore pass, plate, grade. Slow is acceptable.

The demo exists to prove the pipeline is live. The re-render exists to prove it
is broadcast-grade. Same take, two renders.

## 9. Commercial reality

Raising on a demo comes before any production commitment. A hero commercial cut
may be produced with an external vendor to de-risk the pitch, provided the
surrounding system does not care which renderer is underneath. Our own build
must be swappable in without touching anything around it.

## 10. What will kill this

In order of likelihood:

1. Output that reads as animated rather than human.
2. Shipping the built-in placeholder head or a hand-rigged model as the
   celebrity renderer.
3. Single-photo quality collapse under anything but a close-up.
4. Live latency above ~150 ms, which reads as a bad video call.
5. Per-call GPU cost that outruns the fee.

## 11. Anti-goals

- Wide shots. Body animation. Locomotion.
- Per-celebrity manual rigging as the primary path.
- Photoreal claims from a 512px source.
- Smoothing the output instead of the driving signal.
- Treating the live path and the export path as separate products.
- Any feature that improves a metric while making the face look less human.
