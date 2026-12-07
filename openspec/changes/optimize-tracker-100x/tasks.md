# Tasks

## 1. Exact 4x(2x2) Block-Diagonal Kalman Filter

- [x] 1.1 Rewrite `src/kalman_filter.rs` using exact 4x(2x2) block-diagonal scalar math (`Mean = [f64; 8]`, `Covariance = [[f64; 3]; 4]`), remove `nalgebra` from `Cargo.toml`, add `[profile.release]` (`lto = "fat"`, `codegen-units = 1`), and verify unit tests match dense 8x8 Cholesky reference outputs within `1e-12`.

## 2. Sparse Connected-Component LAPJV Matching

- [x] 2.1 Implement sparse thresholded IoU + optional score fusion, isolated 1-to-1 fast path, connected-component decomposition, and reusable-buffer Jonker-Volgenant (`lapjv` with column reduction + augmenting row reduction) in `src/matching.rs`, and verify unit tests confirm identical optimal total cost against a dense reference solver across empty, sparse, rectangular, and dense overlapping matrices.

## 3. Zero-Allocation Frame Loop & PyO3 Fast Path

- [x] 3.1 Refactor `src/byte_tracker.rs` to use reusable scratch buffers on `BYTETracker`, eliminate per-frame `HashSet` allocations and redundant `STrack` clones, and optimize `src/python.rs` to read C-contiguous NumPy arrays directly via slice; verify `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings -W clippy::pedantic`, `cargo clippy --features python --all-targets -- -D warnings -W clippy::pedantic`, and `cargo test` all pass.

## 4. Benchmark Verification

- [x] 4.1 Rebuild the release wheel via `maturin develop --release` and run the 300-frame Python vs Rust benchmark at `n = 20, 50, 100, 200` objects/frame (plus a dense-overlap stress test), verifying 100x+ speedup over Python `ByteTrack` and matching track counts.
