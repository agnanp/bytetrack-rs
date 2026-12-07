# Spec Delta

## Purpose

Provides a pure Rust ByteTrack multi-object tracking engine that associates frame-by-frame bounding box detections into persistent tracks using an 8D constant-velocity Kalman filter and two-stage IoU matching.

## ADDED Requirements

### Requirement: Two-stage detection association
The tracker SHALL associate detections per frame in two stages: first matching high-score detections (`score > track_thresh`) against active and lost tracks, then matching remaining low-score detections (`0.1 < score < track_thresh`) against unmatched active tracks.

#### Scenario: High-score detection matches existing track
- **WHEN** a frame contains a detection with `score > track_thresh` overlapping an existing active track above the match threshold
- **THEN** the tracker updates that track's Kalman state, preserves its `track_id`, and returns it in the active track list

#### Scenario: Low-score detection recovers occluded track
- **WHEN** an active track has no high-score match in the current frame, and a low-score detection (`0.1 < score < track_thresh`) overlaps its predicted box within IoU distance `<= 0.5`
- **THEN** the tracker updates that track instead of marking it lost and preserves its `track_id`

#### Scenario: Score fusion toggle for MOT20
- **WHEN** `mot20` is `false`
- **THEN** first-stage and unconfirmed IoU distances are fused with detection scores (`1 - iou * score`); when `mot20` is `true`, raw IoU distance (`1 - iou`) is used

### Requirement: Track lifecycle and buffer expiration
The tracker SHALL manage track states across `New`, `Tracked`, `Lost`, and `Removed`, removing lost tracks after `max_time_lost = floor(frame_rate / 30.0 * track_buffer)` frames without a match.

#### Scenario: Unconfirmed track confirmation
- **WHEN** a high-score detection (`score >= track_thresh + 0.1`) creates a new track after frame 1
- **THEN** it starts unconfirmed (`is_activated = false`), is not returned as active until matched in a subsequent frame (within IoU distance `<= 0.7`), and is removed if unmatched

#### Scenario: First-frame track activation
- **WHEN** a high-score detection creates a new track on frame 1
- **THEN** it is immediately activated (`is_activated = true`) and returned in the active track list

#### Scenario: Lost track expiration
- **WHEN** a tracked object is unmatched for more than `max_time_lost` consecutive frames
- **THEN** the tracker transitions it to `Removed` and no longer associates it with future detections

### Requirement: Per-tracker isolated track IDs
Each tracker instance SHALL maintain its own monotonically increasing track ID counter starting at 1, independent of other tracker instances.

#### Scenario: Two independent tracker instances
- **WHEN** two tracker instances process separate video streams concurrently or sequentially
- **THEN** each tracker assigns track IDs starting from 1 without colliding or advancing the other's counter

### Requirement: Optional detection rescaling
When `img_info` `(img_h, img_w)` and `img_size` `(test_h, test_w)` are provided, the tracker SHALL divide input box coordinates by `min(test_h / img_h, test_w / img_w)` before association.

#### Scenario: No rescaling parameters provided
- **WHEN** detections are passed without `img_info` and `img_size`
- **THEN** box coordinates are used as-is without scaling
