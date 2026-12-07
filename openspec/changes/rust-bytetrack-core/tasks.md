# Tasks

## 1. Crate & Packaging Setup

- [x] 1.1 Create `Cargo.toml` (`crate-type = ["cdylib", "rlib"]`, `nalgebra`, optional `pyo3` + `numpy` behind `python` feature) and `pyproject.toml` configured for `maturin`, then verify `cargo check` succeeds without the `python` feature.

## 2. Rust Tracker Core

- [x] 2.1 Implement `src/basetrack.rs` (`TrackState` enum) and `src/kalman_filter.rs` (8D constant-velocity `KalmanFilter` with `initiate`, `predict`, `project`, `update` using `nalgebra` Cholesky), and verify unit tests match reference `kalman_filter.py` outputs within `1e-5`.
- [x] 2.2 Implement `src/matching.rs` (`iou_distance`, `fuse_score`, and `linear_assignment` with Jonker-Volgenant / cost-limit rectangular handling), and verify unit tests cover empty matrices, rectangular matrices, and threshold filtering.
- [x] 2.3 Implement `src/byte_tracker.rs` (`ByteTrackConfig`, `STrack`, `BYTETracker` with per-tracker ID counter, two-stage association, unconfirmed/lost/removed lifecycle, and optional `img_info`/`img_size` rescaling) and `src/lib.rs` public exports; verify Rust unit tests cover frame-1 activation, occlusion recovery via low-score detections, lost-buffer expiration, and isolated multi-tracker IDs.

## 3. Python Bindings

- [x] 3.1 Implement `src/python.rs` (`#[pyclass]` for `BYTETracker` and `STrack`, `#[pymodule]` `bytetrack_rs`) accepting `(N, 5)` `float32`/`float64` NumPy arrays and raising `ValueError` on invalid shapes; verify `cargo check --features python` succeeds.
- [x] 3.2 Build the Python wheel with `maturin develop` and verify a Python test script imports `bytetrack_rs`, runs multi-frame tracking (including empty frames and invalid shape `ValueError`), and confirms output tracks match expected IDs and boxes.

## 4. Parity & Verification

- [x] 4.1 Run `cargo test` and compare multi-frame Rust `BYTETracker` outputs against `ByteTrack/yolox/tracker/byte_tracker.py` on a synthetic sequence, verifying matching track IDs and box coordinates within `1e-4`.
