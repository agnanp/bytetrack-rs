# Spec Delta

## Purpose

Ensures the Rust ByteTrack engine sustains 100x+ speedup over the reference Python implementation at high object counts (100+ objects/frame) while preserving exact mathematical equivalence with standard ByteTrack association and Kalman filtering.

## ADDED Requirements

### Requirement: Exact numerical equivalence after optimization
The optimized tracker SHALL produce the exact same optimal linear assignment cost and Kalman state updates (within `1e-12` floating-point tolerance) as the full 8x8 Cholesky Kalman filter and dense `(R+C)x(R+C)` extended-cost assignment solver.

#### Scenario: Block-diagonal Kalman update matches dense 8x8 reference
- **WHEN** a track undergoes initiate, predict, and update cycles across multiple frames
- **THEN** its predicted and updated `(x, y, a, h, vx, vy, va, vh)` state matches the dense 8x8 Cholesky Kalman filter within `1e-12`

#### Scenario: Sparse and component-decomposed assignment matches dense LAP
- **WHEN** linear assignment runs on sparse, partially overlapping, or fully dense rectangular cost matrices with a cost threshold
- **THEN** the total matched cost and validity of all matched pairs (`cost <= thresh`) equals the optimal dense assignment solution

### Requirement: High-density scalability
The tracker SHALL scale efficiently to 100+ objects per frame without cubic blowup on typical multi-object tracking scenes.

#### Scenario: 100-object multi-frame benchmark
- **WHEN** 300 frames of 100 moving objects are tracked via the Python `BYTETracker.update()` API
- **THEN** average tracking latency is at least 100x faster than Python `ByteTrack` on the same machine and produces matching track counts

#### Scenario: Dense worst-case overlap
- **WHEN** all tracks overlap multiple detections simultaneously (forming a single connected component)
- **THEN** the assignment solver completes using Jonker-Volgenant column reduction and augmenting row reduction without per-iteration heap allocations
