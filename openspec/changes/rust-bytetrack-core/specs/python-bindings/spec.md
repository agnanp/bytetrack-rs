# Spec Delta

## Purpose

Exposes the Rust ByteTrack tracker core as an importable Python extension module with a clean, NumPy-native API and no Cython or SciPy runtime dependencies.

## ADDED Requirements

### Requirement: Clean Python tracker constructor
The Python module SHALL expose a `BYTETracker` class constructible with explicit optional keyword arguments `track_thresh` (default `0.5`), `track_buffer` (default `30`), `match_thresh` (default `0.8`), `frame_rate` (default `30`), and `mot20` (default `False`).

#### Scenario: Default construction
- **WHEN** Python code calls `BYTETracker()` with no arguments
- **THEN** a tracker instance is created with default thresholds and buffer settings

#### Scenario: Custom parameters
- **WHEN** Python code calls `BYTETracker(track_thresh=0.6, track_buffer=60, match_thresh=0.7, frame_rate=25, mot20=True)`
- **THEN** the tracker uses those exact configuration values

### Requirement: NumPy detection input and track output
`BYTETracker.update(detections, img_info=None, img_size=None)` SHALL accept a 2D NumPy array of shape `(N, 5)` (`[x1, y1, x2, y2, score]`, `float32` or `float64`) and return a list of `STrack` objects exposing read-only `.track_id`, `.tlwh`, `.tlbr`, `.score`, `.frame_id`, and `.is_activated` attributes.

#### Scenario: Valid detections update
- **WHEN** Python code passes a `(N, 5)` `float32` or `float64` NumPy array to `tracker.update(dets)`
- **THEN** it returns a `list[STrack]` containing all active tracks for the current frame

#### Scenario: Empty detections array
- **WHEN** Python code passes an empty `(0, 5)` NumPy array to `tracker.update(dets)`
- **THEN** the tracker advances `frame_id`, updates lost/removed tracks without error, and returns an empty list

#### Scenario: Invalid input shape
- **WHEN** Python code passes an array whose second dimension is not 5 (or is not 2D)
- **THEN** `update` raises a `ValueError` with a clear shape error message
