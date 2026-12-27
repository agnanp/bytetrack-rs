# Design

## Context

See `proposal.md` for motivation and scope. All changes stay inside the existing crate structure (`src/basetrack.rs`, `src/byte_tracker.rs`, `src/matching.rs`, `src/python.rs`), one new Python test file (`tests/test_python_bindings.py`), and `examples/track_video.py`. No new Rust or Python dependencies are needed.

## Goals / Non-Goals

**Goals:**
- Persist Kalman filter predictions on `self.lost_stracks` across consecutive unmatched frames without increasing per-frame allocations.
- Verify the `cols >= 16` sweep-and-prune path and the Python/NumPy binding surface with deterministic tests.
- Remove duplicated unpacking code, unreachable branches/variants, and unused public dense-matching helpers.

**Non-Goals:**
- Changing ByteTrack's association thresholds (`score > track_thresh`, `0.1 < score < track_thresh`) — these intentionally match official Python ByteTrack.
- Adding CI workflows or external test frameworks (`pytest`) when Python's built-in `unittest` suffices.

## Decisions

### 1. In-place Kalman prediction for `lost_stracks` (`src/byte_tracker.rs`)
- **Approach:** Instead of cloning `self.lost_stracks` into `strack_pool` and discarding unmatched clones, drain `self.lost_stracks` into `strack_pool` (skipping any ID already in confirmed `strack_pool`), run `track.predict(kf)` on every track in `strack_pool`, and after Stage 1 return unmatched `TrackState::Lost` tracks from `strack_pool` into `self.lost_stracks` (subject to `frame_id - t.frame_id <= max_time_lost`).
- **Alternative considered:** Predicting `self.lost_stracks` in place before cloning them into `strack_pool`. Draining into `strack_pool` is cleaner and avoids cloning every lost track on every frame.
- **Note on `predict()`:** For `TrackState::Lost`, `STrack::predict` already zeroes `mean[7]` (height velocity) before calling `kf.predict(mean, cov)`, matching upstream `STrack.multi_predict`.

### 2. Gate dense matching helpers behind `#[cfg(test)]` (`src/matching.rs`)
- **Approach:** Mark `CostMatrix`, `iou_distance`, `fuse_score`, `linear_assignment`, and `linear_assignment_with_scratch` with `#[cfg(test)]`.
- **Rationale:** `BYTETracker` exclusively uses `assign_iou_boxes` and `box_iou`, and `README.md` only documents `BYTETracker` and `ByteTrackConfig`. Keeping the dense pipeline under `#[cfg(test)]` retains it as an exact mathematical oracle for testing `assign_iou_boxes` (including the new 20+ box sweep-and-prune test) without exposing unused public API.

### 3. Generic NumPy array extraction (`src/python.rs`)
- **Approach:** Replace the two near-identical `f64`/`f32` blocks in `extract_detections_into` with a single helper:
  `fn extract_array<T: numpy::Element + Copy + Into<f64>>(arr: &PyReadonlyArray2<'_, T>, out: &mut Vec<[f64; 5]>) -> PyResult<()>`
  called from `extract_detections_into` for `f64` then `f32`.
- **Rationale:** Zero runtime overhead (monomorphized by Rust), preserves both the contiguous `as_slice()` fast path and strided `as_array().rows()` fallback, and removes ~25 duplicated lines.

### 4. Stdlib `unittest` suite for Python bindings (`tests/test_python_bindings.py`)
- **Approach:** Add `tests/test_python_bindings.py` using Python's built-in `unittest` module, runnable via `.venv/bin/python -m unittest discover -s tests`.
- **Rationale:** Requires no new dependencies in `pyproject.toml` or `uv.lock`, and directly tests the compiled `bytetrack_rs` extension after `maturin develop --release`.

### 5. Dead code & example guard (`src/basetrack.rs`, `src/byte_tracker.rs`, `examples/track_video.py`)
- Remove `TrackState::Removed` from `src/basetrack.rs`.
- Remove the unreachable `else { track.re_activate(...) }` branch in Stage 2 (`src/byte_tracker.rs`), since `r_tracked_indices` filters strictly to `TrackState::Tracked`.
- Add `if not writer.isOpened(): raise RuntimeError(f"Failed to open output video: {out_path}")` immediately after creating `cv2.VideoWriter` in `examples/track_video.py`.

## Risks / Trade-offs

- **[Breaking Rust API for undocumented callers]** → Moving `CostMatrix`/`linear_assignment` to `#[cfg(test)]` and removing `TrackState::Removed` could break downstream Rust code that directly imports `bytetrack_rs::matching` or exhaustively matches `TrackState`. Crate is v0.1.0 and `README.md` only documents `BYTETracker` and `ByteTrackConfig`, so risk is minimal.
- **[Python tests require built extension]** → `tests/test_python_bindings.py` imports `bytetrack_rs`, so it must run after `maturin develop` in `.venv`. Documented in `tasks.md` verification steps.
