# bytetrack-rs

[![Crates.io](https://img.shields.io/crates/v/bytetrack-rs.svg)](https://crates.io/crates/bytetrack-rs)
[![PyPI](https://img.shields.io/pypi/v/bytetrack-rs.svg)](https://pypi.org/project/bytetrack-rs/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`bytetrack-rs` is a pure Rust implementation of the ByteTrack multi-object
tracker with optional Python bindings via PyO3 and NumPy. The Rust core has
zero third-party runtime dependencies, forbids `unsafe` code when built without
Python bindings, and runs 120x to 160x faster than the reference Python
ByteTrack implementation without approximation.

## Highlights

This crate ports ByteTrack's association and Kalman filtering core while
removing Cython, SciPy, and `lap` build dependencies.

- **Exact 4x(2x2) Kalman filter:** Exploits ByteTrack's block-diagonal
  covariance structure with scalar updates instead of dense 8x8 Cholesky
  solves.
- **Fast linear assignment:** Uses sweep-and-prune IoU extraction, an isolated
  1-to-1 fast path, connected-component decomposition, and a zero-allocation
  Jonker-Volgenant solver.
- **Isolated tracker instances:** Uses a per-tracker ID counter instead of
  global mutable state.
- **Dual Rust and Python API:** Use directly as a Rust crate (`rlib`) or build
  as a Python extension (`cdylib`) with `maturin`.

## Benchmark

These timings measure 300 frames of synthetic multi-object motion, comparing
reference Python ByteTrack against `bytetrack_rs` called from Python.

| Scenario | Python ByteTrack | `bytetrack_rs` | Speedup |
| --- | ---: | ---: | ---: |
| 20 objects/frame | 0.965 ms (1,037 FPS) | 0.0059 ms (168,450 FPS) | 162.5x |
| 50 objects/frame | 2.117 ms (472 FPS) | 0.0132 ms (75,489 FPS) | 159.8x |
| 100 objects/frame | 4.102 ms (244 FPS) | 0.0307 ms (32,596 FPS) | 133.7x |
| 200 objects/frame | 8.894 ms (112 FPS) | 0.0713 ms (14,024 FPS) | 124.7x |
| Dense crowd (50 objects) | 2.067 ms (484 FPS) | 0.0417 ms (23,980 FPS) | 49.6x |

## Installation

Install prebuilt Python wheels from PyPI (Linux, macOS, and Windows for Python
3.9–3.13):

```bash
pip install bytetrack-rs
# or with uv
uv add bytetrack-rs
```

To build from source instead:

```bash
maturin build --release
pip install target/wheels/bytetrack_rs-*.whl
```

## Python usage

Pass a 2D `(N, 5)` `float32` or `float64` NumPy array (contiguous or strided)
of `[x1, y1, x2, y2, score]` detections per frame to `BYTETracker.update()`.

```python
import numpy as np
from bytetrack_rs import BYTETracker

tracker = BYTETracker(
    track_thresh=0.5,
    track_buffer=30,
    match_thresh=0.8,
    frame_rate=30,
    mot20=False,
)

dets = np.array(
    [
        [100.0, 120.0, 180.0, 260.0, 0.91],
        [320.0, 150.0, 390.0, 310.0, 0.84],
    ],
    dtype=np.float32,
)

tracks = tracker.update(dets)
for track in tracks:
    print(track.track_id, track.tlbr, track.tlwh, track.score, track.frame_id)
```

For empty frames, pass `np.empty((0, 5), dtype=np.float32)`. To rescale boxes
from detector input size to original image dimensions, pass
`img_info=(img_h, img_w)` and `img_size=(input_h, input_w)`.

## Rust usage

Add `bytetrack-rs` from crates.io (no `python` feature needed) and call
`BYTETracker::update()` with `&[[f64; 5]]` detections.

```bash
cargo add bytetrack-rs
```

```rust
use bytetrack_rs::{BYTETracker, ByteTrackConfig};

let mut tracker = BYTETracker::new(ByteTrackConfig::default());
let detections = [[100.0, 120.0, 180.0, 260.0, 0.91]];
let tracks = tracker.update(&detections, None, None);
```

## Video tracking example

The repository includes `examples/track_video.py`, which runs an ONNX YOLOv9
model (`model/v9-m.onnx`) with `onnxruntime-gpu` and `bytetrack_rs` without
requiring PyTorch at runtime.

```bash
.venv/bin/python examples/track_video.py \
  --video videos/sample.mp4 \
  --model model/v9-m.onnx \
  --output videos/sample_tracked.mp4
```

## Development

Run the Rust checks, rebuild the Python extension, and run the Python binding
tests before committing changes.

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings -W clippy::pedantic
cargo clippy --features python --all-targets -- -D warnings -W clippy::pedantic
cargo test --locked
maturin develop --release
.venv/bin/python -m unittest discover -s tests -v
```
