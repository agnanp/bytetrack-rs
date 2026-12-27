# Tasks

## 1. Tracker Core Bug Fix & Cleanup

- [x] 1.1 Update `BYTETracker::update` in `src/byte_tracker.rs` to drain `self.lost_stracks` into `strack_pool`, predict all pooled tracks in place, and retain unmatched non-expired lost tracks with their updated Kalman states; remove the unreachable `else { track.re_activate(...) }` branch in Stage 2; add a unit test confirming a moving track occluded for 3 consecutive frames recovers its original `track_id` and verify with `cargo test --locked`.
- [x] 1.2 Remove the unused `TrackState::Removed` variant from `src/basetrack.rs` and verify the crate compiles cleanly with `cargo test --locked`.

## 2. Matching Cleanup & Sweep-and-Prune Test

- [x] 2.1 Restrict `CostMatrix`, `iou_distance`, `fuse_score`, `linear_assignment`, and `linear_assignment_with_scratch` in `src/matching.rs` to `#[cfg(test)]` and verify `cargo clippy --all-targets -- -D warnings -W clippy::pedantic` passes with zero warnings.
- [x] 2.2 Add a unit test in `src/matching.rs` exercising `assign_iou_boxes` with 20+ tracks and detections (overlapping clusters + disjoint boxes, with and without score fusion) and asserting exact match count and total cost equivalence (`< 1e-12`) against the dense oracle; verify with `cargo test --locked`.

## 3. Python Bindings Cleanup & Tests

- [x] 3.1 Refactor `extract_detections_into` in `src/python.rs` to use a single generic `extract_array<T: numpy::Element + Copy + Into<f64>>` helper for `f64` and `f32`, and verify with `cargo clippy --features python --all-targets -- -D warnings -W clippy::pedantic`.
- [x] 3.2 Add `tests/test_python_bindings.py` using Python's `unittest` covering contiguous `float32`/`float64`, non-contiguous strided slices (`dets[::2]`), empty `(0, 5)` arrays, invalid shape/dtype `ValueError`, and `(img_info, img_size)` rescaling; build the extension with `maturin develop --release` and verify with `.venv/bin/python -m unittest discover -s tests`.

## 4. Demo Script Validation & Final Checks

- [x] 4.1 Add an `if not writer.isOpened(): raise RuntimeError(f"Failed to open output video: {out_path}")` check in `examples/track_video.py` right after `cv2.VideoWriter(...)` and verify syntax with `.venv/bin/python -m py_compile examples/track_video.py`.
- [x] 4.2 Run the full verification suite (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings -W clippy::pedantic`, `cargo clippy --features python --all-targets -- -D warnings -W clippy::pedantic`, `cargo test --locked`, and `.venv/bin/python -m unittest discover -s tests`) and confirm all pass.
