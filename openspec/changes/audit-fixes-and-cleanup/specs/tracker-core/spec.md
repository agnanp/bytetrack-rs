# Spec Delta

## Purpose

Defines the core ByteTrack multi-object tracking behavior for multi-frame occlusion recovery, lean track lifecycle states, and verified high-density box association.

## ADDED Requirements

### Requirement: Lost-track Kalman propagation across occluded frames
The tracker SHALL advance the Kalman filter state (predicted position and covariance) of every retained lost track on each frame it remains unmatched, so moving objects coast along their estimated velocity during multi-frame occlusions.

#### Scenario: Moving track recovers after multi-frame occlusion
- **WHEN** an active track moving at constant velocity has no matching detection for 3 consecutive frames (within `max_time_lost`) and a detection then appears at the coasted position
- **THEN** the tracker re-associates the detection with the existing track and preserves its original `track_id`

#### Scenario: Lost track still expires after buffer limit
- **WHEN** a lost track continues advancing without a match for more than `max_time_lost` consecutive frames
- **THEN** the tracker prunes it from retained lost tracks and assigns a new `track_id` if an object later appears at that location

### Requirement: Lean track lifecycle states
The tracker SHALL represent track lifecycle states with `New`, `Tracked`, and `Lost`, pruning expired lost tracks and unmatched unconfirmed tracks directly rather than transitioning them into an unreachable `Removed` state.

#### Scenario: Track transitions through active lifecycle states
- **WHEN** a track is created, confirmed, lost, and later expired
- **THEN** its state transitions across `New`, `Tracked`, and `Lost`, and it is dropped from tracker state upon expiration

### Requirement: High-density sweep-and-prune assignment equivalence
When associating 16 or more detections against existing tracks with `thresh < 1.0`, the sweep-and-prune IoU assignment path SHALL produce the exact same optimal assignment cost (within `1e-12`) and valid matches as a full dense IoU + linear assignment solve.

#### Scenario: 20+ detections with overlapping clusters and disjoint boxes
- **WHEN** association runs on 20 or more tracks and detections containing both overlapping clusters and separated boxes, with or without score fusion
- **THEN** the matched pair count and total assignment cost match the dense reference pipeline within `1e-12`
