# Spec Delta

## Purpose

Defines compile-time Kalman state invariants, configuration threshold validation, zero-clone active track access, and repeatable Rust benchmarks for the ByteTrack core.

## ADDED Requirements

### Requirement: Coupled Kalman state representation
`STrack` SHALL store its initialized Kalman filter mean and covariance together as a single optional state so a track cannot hold a mean without a covariance or vice versa.

#### Scenario: Track lifecycle preserves identical box coordinates
- **WHEN** a track is created, activated, predicted, updated, and reactivated
- **THEN** `tlwh()` and `tlbr()` return the exact same coordinates as before without any partially initialized Kalman state

### Requirement: Configuration threshold validation
`ByteTrackConfig::validate()` and `BYTETracker::try_new(config)` SHALL reject non-finite (`NaN`, `inf`) or out-of-range thresholds (`track_thresh` outside `[0.0, 1.0]` or `match_thresh` outside `[0.0, 1.0]`) with a typed `ConfigError`.

#### Scenario: Valid default and custom configs succeed
- **WHEN** a caller validates `ByteTrackConfig::default()` or a custom config with finite thresholds in `[0.0, 1.0]`
- **THEN** `validate()` returns `Ok(())` and `BYTETracker::try_new(config)` returns `Ok(tracker)`

#### Scenario: Invalid thresholds return ConfigError
- **WHEN** a caller passes `track_thresh = f64::NAN`, `track_thresh = -0.1`, `match_thresh = 1.5`, or `f64::INFINITY`
- **THEN** `validate()` and `BYTETracker::try_new(config)` return `Err(ConfigError)` describing the invalid field

### Requirement: Zero-clone active track iteration and move-based pool updates
`BYTETracker` SHALL move tracks out of its internal association pool rather than cloning them on every stage, and SHALL expose `active_tracks(&self) -> impl Iterator<Item = &STrack>` for zero-clone inspection of currently active tracks.

#### Scenario: active_tracks matches update return values
- **WHEN** `tracker.update(dets, None, None)` returns active tracks
- **THEN** `tracker.active_tracks()` yields the exact same track IDs and boxes in the same order without cloning

### Requirement: Repeatable Rust benchmark suite
The workspace SHALL provide a `cargo bench` target using `criterion` (dev-dependency only, zero runtime dependencies added) covering sparse and dense multi-object tracking scenarios.

#### Scenario: Benchmark target compiles and runs
- **WHEN** a developer runs `cargo bench --no-run` (or `cargo bench`)
- **THEN** the benchmark suite compiles cleanly and measures per-frame `BYTETracker::update` latency across multiple object counts
