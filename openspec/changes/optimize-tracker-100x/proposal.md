# Proposal

## Why

The initial Rust `bytetrack-rs` port is 17.9x faster than Python `ByteTrack` at 20 objects/frame, but slows down to only 1.5x at 100 objects/frame (`2.85 ms/frame` vs `4.21 ms/frame`) because linear assignment runs an unreduced O((R+C)^3) Hungarian solver with hundreds of heap allocations per call and `BYTETracker::update()` repeatedly clones 650-byte `STrack` structs. Eliminating these algorithmic and allocation bottlenecks pushes `bytetrack-rs` to 100x+ faster than Python across 20 to 200+ objects/frame with zero approximation.

## What Changes

- Replace the dense 8x8 `nalgebra` Cholesky Kalman filter with an exact 4x(2x2) block-diagonal scalar Kalman filter (mathematically identical for ByteTrack's decoupled `(x,vx)`, `(y,vy)`, `(a,va)`, `(h,vh)` dynamics), removing the `nalgebra` dependency and shrinking `STrack` ~3.5x.
- Replace the naive `(R+C)x(R+C)` dense Hungarian solver with sparse threshold pruning, exact 1-to-1 isolated pair resolution, connected-component decomposition, and a Jonker-Volgenant (`lapjv`) solver with column reduction and reusable scratch buffers for remaining clusters.
- Eliminate per-frame `HashSet` allocations and redundant `STrack` clones in `BYTETracker::update()` using reusable scratch buffers.
- Optimize PyO3 input extraction to read C-contiguous NumPy arrays directly as slices and enable release LTO (`lto = "fat"`, `codegen-units = 1`).
- **BREAKING** (internal Rust types only): `kalman_filter::Mean`, `Covariance`, `Measurement`, and `ProjectedCov` switch from `nalgebra` matrix types to fixed `[f64; N]` / block-diagonal structs. The Python API and Rust `BYTETracker::update()` signature remain unchanged.

## Capabilities

### New Capabilities
- `tracker-performance`: High-density exact tracking performance guarantees (100x+ speedup over Python `ByteTrack` across 20–200+ objects/frame with exact mathematical parity).

### Modified Capabilities
- None.

## Impact

- Modified files: `Cargo.toml`, `src/kalman_filter.rs`, `src/matching.rs`, `src/byte_tracker.rs`, `src/python.rs`.
- Removes `nalgebra` (and its transitive crates) from `Cargo.toml`, leaving pure-Rust core with **zero third-party runtime dependencies**.
- Public Python API (`BYTETracker`, `STrack`) and Rust `BYTETracker::update()` signature stay 100% backwards compatible.
