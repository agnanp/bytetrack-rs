# Design

## Context

See [proposal.md](proposal.md) for motivation. Profiling `bytetrack_rs` on 300-frame synthetic sequences shows:
- `empty_call`: `0.25 us/frame` (PyO3 overhead is negligible)
- `n=20`: `77.8 us/frame` (vs Python `969 us`)
- `n=50`: `468.5 us/frame` (vs Python `2,147 us`)
- `n=100`: `2,850.7 us/frame` (vs Python `4,211 us`)

The `O(N^2.6 - N^3)` blowup comes from `hungarian_square` solving a `(R+C)x(R+C)` dense matrix with `2*(R+C)` heap allocations per call, plus repeated cloning of 650-byte `STrack` structs and per-frame `HashSet` allocations.

## Goals / Non-Goals

**Goals:**
- Sustain 100x+ speedup over Python `ByteTrack` at `n=20`, `n=50`, `n=100`, and `n=200` objects/frame via Python `BYTETracker.update()`.
- Zero algorithmic approximation: exact Kalman math and exact minimum-cost linear assignment.
- Remove `nalgebra` so pure-Rust core has zero third-party dependencies.

**Non-Goals:**
- Detector/ONNX/TensorRT optimization.
- Approximate greedy matching (would diverge from ByteTrack optimal assignment on crowded overlaps).
- Adding new Python API methods (keep existing `BYTETracker.update()` fast and backwards compatible).

## Decisions

### 1. Exact 4x(2x2) block-diagonal Kalman filter
- **Choice:** Represent each track's 8x8 covariance as four independent symmetric 2x2 blocks `[(p_pos, p_pos_vel, p_vel); 4]` corresponding to `(x, vx)`, `(y, vy)`, `(a, va)`, and `(h, vh)`.
- **Proof of exactness:** `initiate` starts with a diagonal covariance; `motion_mat` only couples index `k` with `k + 4`; `motion_cov` is diagonal; `update_mat` observes `0..4` independently; `innovation_cov` is diagonal. By induction, all off-block entries remain identically zero forever.
- **Impact:** `predict` drops from ~1,024 FMAs to ~20 flops; `update` replaces 4x4 Cholesky with 4 scalar divisions (`s = p_pos + r`, `k0 = p_pos / s`, `k1 = p_pos_vel / s`); `STrack` shrinks from ~650 bytes to ~184 bytes; `nalgebra` is dropped completely.

### 2. Sparse edge pruning + 1-to-1 fast path + connected-component LAPJV
- **Choice:** Build sparse adjacency directly during IoU + optional score fusion, skipping any pair where boxes do not overlap (`a[2] <= b[0] || b[2] <= a[0] || a[3] <= b[1] || b[3] <= a[1]`) or `cost > thresh`.
  1. **Zero-edge nodes:** immediately unmatched.
  2. **Isolated 1-to-1 edges:** if row `i` has degree 1 to col `j` and col `j` has degree 1 to row `i`, match `(i, j)` directly (mathematically guaranteed optimal since `cost <= thresh`).
  3. **Connected components:** partition remaining ambiguous nodes via BFS/DFS into independent bipartite subproblems `(rc, cc)` and solve each with Jonker-Volgenant (`lapjv`: column reduction + reduction transfer + augmenting row reduction + shortest augmenting path) using reusable scratch buffers (`MatchingScratch`).
- **Alternative:** Dense `lapjv` on full `(R+C)x(R+C)` matrix without component decomposition — still O((R+C)^2) to fill and scan the extended matrix even when 95% of entries are `1.0`. Combining component decomposition with true `lapjv` gives O(N) on typical scenes AND fast O(K^2–K^3) on worst-case dense crowds.

### 3. Zero-allocation frame loop in `BYTETracker`
- **Choice:** Store reusable `Scratch` buffers (including `MatchingScratch`, `tlbr` buffers, and `Vec<bool>` membership flags) on `BYTETracker`, eliminate `HashSet<u64>` in `joint_stracks`/`sub_stracks`/`remove_duplicate_stracks` (using index-based flags or small linear/sorted checks), and move/swap `STrack` values instead of cloning across every stage.

### 4. Contiguous NumPy slice + release LTO
- **Choice:** In `src/python.rs`, use `arr.as_slice()` fast path for C-contiguous `(N, 5)` arrays (falling back to `view.rows()` for non-contiguous slices), and set `[profile.release] lto = "fat"`, `codegen-units = 1` in `Cargo.toml`.

## Risks / Trade-offs

- **Tie-breaking in exact LAPJV vs dense Hungarian** -> When two assignments have identical cost, either is mathematically optimal; tests verify equal optimal total cost and valid threshold bounds against a brute-force/dense reference solver.
- **Slower release compile time from `lto = "fat"`** -> Negligible (~2-4s) because removing `nalgebra` cuts total crate count dramatically.
