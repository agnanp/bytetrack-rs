# Spec Delta

## Purpose

Defines verified Python/NumPy boundary behavior for `bytetrack_rs` and fail-fast output validation in the video tracking example.

## ADDED Requirements

### Requirement: Uniform float32 and float64 NumPy detection ingestion
`BYTETracker.update` SHALL accept both contiguous and non-contiguous (strided/sliced) 2D `float32` and `float64` NumPy arrays of shape `(N, 5)`, apply optional `(img_info, img_size)` rescaling, and reject invalid shapes or dtypes with `ValueError`.

#### Scenario: Contiguous and strided float32/float64 inputs produce consistent tracks
- **WHEN** Python code passes equivalent detections as contiguous `float32`, contiguous `float64`, and non-contiguous strided slices (e.g., `dets[::2]`)
- **THEN** `update` returns valid `STrack` objects with matching track IDs and coordinates

#### Scenario: Empty, invalid shape, or unsupported dtype inputs
- **WHEN** Python code passes an empty `(0, 5)` array, `update` succeeds and returns an empty list; when it passes a non-2D array, wrong column count, or unsupported dtype (e.g., `int32`), `update` raises `ValueError`

#### Scenario: Coordinate rescaling via img_info and img_size
- **WHEN** Python code passes `img_info=(img_h, img_w)` and `img_size=(input_h, input_w)` with positive dimensions
- **THEN** returned track boxes reflect coordinates divided by `min(input_h / img_h, input_w / img_w)`

### Requirement: Demo script fail-fast output writer check
The example video tracking script SHALL verify that the output `VideoWriter` opened successfully before running inference on video frames.

#### Scenario: Unwritable output video path
- **WHEN** the user runs the example script with an `--output` path whose parent directory does not exist or whose writer fails to open
- **THEN** the script immediately raises a `RuntimeError` naming the output path before processing frames
