# Proposal

## Why

The reference Python `ByteTrack` tracker (`ByteTrack/yolox/tracker/`) relies on NumPy, SciPy, and fragile C/Cython extensions (`cython_bbox`, `lap`) that are painful to build across environments and add Python loop overhead per frame. Porting the tracker core to a single Rust crate with optional PyO3 Python bindings gives a fast, dependency-light tracker usable directly in Rust and importable in Python via `maturin`.

## What Changes

- Add a pure Rust ByteTrack tracker core crate (`basetrack`, `kalman_filter`, `matching`, `byte_tracker`) implementing the two-stage IoU + Kalman filter multi-object association algorithm.
- Add optional Python bindings (`#[cfg(feature = "python")]`) using `PyO3` and `rust-numpy` built with `maturin`, exposing a clean Python API (`BYTETracker` with explicit keyword arguments and NumPy `(N, 5)` detection input).
- Replace global mutable track ID state (`BaseTrack._count`) with a per-tracker ID counter so multiple `BYTETracker` instances do not interfere.
- Exclude YOLOX detector/inference code; the tracker accepts bounding boxes `[x1, y1, x2, y2, score]` from any detector.

## Capabilities

### New Capabilities
- `tracker-core`: Pure Rust ByteTrack multi-object tracking engine (track lifecycle, 8D constant-velocity Kalman filter, IoU + linear assignment matching, two-stage high/low-score association).
- `python-bindings`: Clean PyO3/NumPy Python module exposing `BYTETracker` and `STrack` for zero-Cython Python integration.

### Modified Capabilities
- None.

## Impact

- New Rust crate (`Cargo.toml`, `pyproject.toml`, `src/`) at the repository root; `ByteTrack/` remains untouched as reference.
- Rust dependencies: `nalgebra` (8D Kalman filter linear algebra), linear assignment solver (LAPJV/Hungarian), and optional `pyo3` + `numpy` behind the `python` feature flag.
- Python consumers install via `maturin develop` / `pip install` and import `bytetrack_rs` without needing `cython_bbox`, `lap`, `scipy`, or `torch`.
