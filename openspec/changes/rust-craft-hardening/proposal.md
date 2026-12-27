# Proposal

## Why

A Rust idiomatic craft review identified four hardening opportunities: `STrack` stores `mean` and `covariance` as two separate `Option`s that must always be `Some` together, `ByteTrackConfig` accepts `NaN` or out-of-range thresholds silently, `BYTETracker::update` clones `STrack` multiple times per frame instead of moving ownership, and the crate lacks a runnable Rust `cargo bench` target to back its performance claims.

## What Changes

- Combine `mean: Option<Mean>` and `covariance: Option<Covariance>` on `STrack` into a single `kf_state: Option<(Mean, Covariance)>` so half-initialized Kalman states are unrepresentable at compile time.
- Add `ConfigError` and `ByteTrackConfig::validate()` (plus `BYTETracker::try_new(config)`), rejecting non-finite or out-of-range `track_thresh` / `match_thresh` values; validate in `PyBYTETracker::new` and raise `ValueError` on invalid thresholds.
- Replace `strack_pool` clones in `BYTETracker::update` with `Option<STrack>` + `.take()` ownership moves, and add a zero-clone `BYTETracker::active_tracks(&self) -> impl Iterator<Item = &STrack>` accessor for Rust callers.
- Add a `criterion` dev-dependency and `benches/tracker.rs` benchmark suite (20, 50, 100, 200 objects/frame and dense 50-object crowd) while keeping runtime dependencies at zero.

## Capabilities

### New Capabilities
- `tracker-core`: Defines compile-time Kalman state coupling, `ByteTrackConfig` validation (`ConfigError` / `try_new`), zero-clone `active_tracks` iteration, and runnable `cargo bench` verification.
- `python-bindings`: Defines fail-fast `ValueError` validation for invalid `BYTETracker(...)` constructor thresholds.

### Modified Capabilities
<!-- No main specs exist yet under openspec/specs/. -->

## Impact

- `src/byte_tracker.rs`: `kf_state` consolidation, `ConfigError` / `ByteTrackConfig::validate` / `BYTETracker::try_new`, move-based `strack_pool`, `active_tracks()` iterator, and unit tests.
- `src/lib.rs`: Re-export `ConfigError`.
- `src/python.rs`: `PyBYTETracker::new` validates config and returns `PyResult<Self>`.
- `tests/test_python_bindings.py`: Add invalid threshold `ValueError` tests.
- `Cargo.toml` & `benches/tracker.rs`: Add `criterion` dev-dependency and benchmark target (`exclude` `benches/` from published crate).
