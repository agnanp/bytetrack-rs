# Design

## Context

See [proposal.md](proposal.md) for motivation. The reference implementation lives in `ByteTrack/yolox/tracker/` (~831 lines across `basetrack.py`, `kalman_filter.py`, `matching.py`, `byte_tracker.py`). This repository currently has no Rust crate yet.

## Goals / Non-Goals

**Goals:**
- Single Rust crate (`bytetrack-rs`) usable directly as a Rust library (`rlib`) and as a Python extension (`cdylib`) when the `python` feature is enabled.
- Algorithmic parity with `ByteTrack/yolox/tracker/` for Kalman filtering, IoU distance, score fusion, and two-stage association.
- Zero C/Cython/SciPy/PyTorch dependencies for Python users.

**Non-Goals:**
- Porting YOLOX model inference, preprocessing, or MOT dataset evaluation scripts.
- Strict `argparse.Namespace` drop-in compatibility with `yolox.tracker.byte_tracker.BYTETracker(args, frame_rate)`.
- Multi-class tracking extensions beyond standard ByteTrack (can be added later).

## Decisions

### 1. Single crate with optional `python` feature
- **Choice:** One `Cargo.toml` with `crate-type = ["cdylib", "rlib"]` and `pyo3` + `numpy` gated behind `#[cfg(feature = "python")]`.
- **Rationale:** Avoids workspace boilerplate for an ~800-line codebase while keeping pure Rust builds free of Python linker dependencies.
- **Alternative:** Cargo workspace with separate `bytetrack-core` and `bytetrack-py` crates — rejected as unnecessary indirection for 5 small modules.

### 2. Fixed-size stack matrices via `nalgebra` for 8D Kalman filter
- **Choice:** Use `nalgebra` (`SVector<f64, 8>`, `SMatrix<f64, 8, 8>`, `SVector<f64, 4>`, `SMatrix<f64, 4, 4>`) with `Cholesky` decomposition for the Kalman gain solve (`scipy.linalg.cho_factor` / `cho_solve` equivalent).
- **Rationale:** Stack-allocated fixed-size matrices eliminate heap allocations per track per frame and match the exact `f64` math in `kalman_filter.py`.
- **Alternative:** Hand-rolled 8x8 arrays — rejected because 4x4 Cholesky solve and matrix products are cleaner and less error-prone with `nalgebra`.

### 3. Linear assignment (Jonker-Volgenant / LAPJV)
- **Choice:** Implement or wrap Jonker-Volgenant (`lapjv`) with `extend_cost` and `cost_limit` semantics matching `lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)` in `matching.py`.
- **Rationale:** `lapjv` handles rectangular cost matrices with a cost threshold identically to Python `lap`.
- **Alternative:** Pure Hungarian algorithm — viable fallback, but must preserve `cost_limit` rectangular extension semantics; `lapjv` is direct and fast.

### 4. Per-tracker ID counter
- **Choice:** Store `next_track_id: u64` on `BYTETracker` instead of a global `AtomicU64` (unlike Python's `BaseTrack._count`).
- **Rationale:** Safe for concurrent or multi-stream trackers and deterministic in tests.

### 5. Module layout
```text
src/
  lib.rs            # Re-exports + optional #[pymodule]
  basetrack.rs      # TrackState enum
  kalman_filter.rs  # KalmanFilter (initiate, predict, project, update)
  matching.rs       # iou_distance, fuse_score, linear_assignment
  byte_tracker.rs   # STrack, BYTETracker, ByteTrackConfig
  python.rs         # #[cfg(feature = "python")] PyO3 wrappers
```

## Risks / Trade-offs

- **Floating-point tie-breaking in linear assignment** -> Verify parity against reference Python `BYTETracker` on multi-frame synthetic sequences; assert exact track IDs and close box coordinates (`1e-4` tolerance).
- **Python `float32` vs `float64` NumPy inputs** -> Accept both `PyReadonlyArray2<f32>` and `PyReadonlyArray2<f64>` in `update()`, converting internally to `f64` so callers from PyTorch/ONNX/OpenCV do not need manual `.astype(np.float64)`.
