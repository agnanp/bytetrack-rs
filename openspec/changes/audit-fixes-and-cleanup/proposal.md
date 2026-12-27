# Proposal

## Why

A full codebase audit uncovered a tracking correctness bug where lost tracks never advance their Kalman filter across multi-frame occlusions, causing moving objects to lose their track IDs when they reappear. The audit also identified untested hot paths (sweep-and-prune matching for 16+ detections and all PyO3 Python bindings), duplicated NumPy extraction code, unused public dense-matching helpers, dead branches/enum variants, and a silent video-writer failure in the demo script.

## What Changes

- Advance Kalman filter predictions in place for `lost_stracks` on every frame so moving objects coast forward during multi-frame occlusion and re-associate cleanly when they reappear; add a multi-frame moving occlusion unit test.
- Add a unit test exercising the `cols >= 16` sweep-and-prune path in `assign_iou_boxes` and verifying exact cost equivalence with the dense assignment oracle.
- Add automated Python binding tests covering `float32`/`float64` arrays, empty `(0, 5)` inputs, non-contiguous/strided slices, invalid shapes/dtypes, and `img_info`/`img_size` rescaling.
- Deduplicate `f64` and `f32` array extraction in `src/python.rs` into a single generic helper.
- **BREAKING** Restrict the unused dense matching helpers (`CostMatrix`, `iou_distance`, `fuse_score`, `linear_assignment`, `linear_assignment_with_scratch`) in `src/matching.rs` to `#[cfg(test)]` (test oracle only), keeping the public surface lean.
- **BREAKING** Remove the unreachable `TrackState::Removed` enum variant from `src/basetrack.rs` and remove the dead `else { track.re_activate(...) }` branch in Stage 2 of `BYTETracker::update`.
- Check `writer.isOpened()` in `examples/track_video.py` and fail fast with a clear `RuntimeError` if the output video cannot be opened.

## Capabilities

### New Capabilities
- `tracker-core`: Defines lost-track Kalman propagation during multi-frame occlusion, lean `TrackState` lifecycle states (`New`, `Tracked`, `Lost`), and sweep-and-prune matching equivalence for 16+ detections.
- `python-bindings`: Defines verified Python/NumPy boundary behavior (contiguous and strided `float32`/`float64` inputs, error handling, rescaling) and demo script output-writer validation.

### Modified Capabilities
<!-- No main specs exist yet under openspec/specs/. -->

## Impact

- `src/byte_tracker.rs`: Lost-track prediction persistence, dead branch removal, and multi-frame occlusion test.
- `src/basetrack.rs`: Removes unused `TrackState::Removed` variant.
- `src/matching.rs`: Moves dense matching helpers under `#[cfg(test)]` and adds a 20+ box sweep-and-prune equivalence test.
- `src/python.rs`: Consolidates `f32`/`f64` array extraction into one generic helper.
- `tests/` (Python): Adds a small Python test script/suite for `bytetrack_rs`.
- `examples/track_video.py`: Adds `writer.isOpened()` guard.
