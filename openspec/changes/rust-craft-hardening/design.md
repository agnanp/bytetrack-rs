# Design

## Context

See `proposal.md` for motivation and scope. All changes keep the pure Rust crate at zero runtime dependencies (`criterion` is strictly a `[dev-dependencies]` entry) and remain backward-compatible with `BYTETracker::new(config)`.

## Goals / Non-Goals

**Goals:**
- Make half-initialized Kalman state unrepresentable in `STrack`.
- Fail fast on invalid `track_thresh` / `match_thresh` in `ByteTrackConfig::validate()`, `BYTETracker::try_new()`, and `PyBYTETracker::new()`.
- Eliminate per-frame `STrack::clone()` calls inside `BYTETracker::update` and expose `active_tracks()`.
- Provide a runnable `benches/tracker.rs` benchmark suite.

**Non-Goals:**
- Breaking `BYTETracker::new(config)` or `BYTETracker::update(...) -> Vec<STrack>` signatures for existing Rust callers.
- Adding `thiserror` as a runtime dependency — a tiny manual `impl Display + Error for ConfigError` keeps runtime dependencies at zero.

## Decisions

### 1. Coupled Kalman state (`src/byte_tracker.rs`)
- Replace `mean: Option<Mean>` and `covariance: Option<Covariance>` with `kf_state: Option<(Mean, Covariance)>`.
- Update `tlwh`, `predict`, `activate`, `re_activate`, and `update` to destructure `self.kf_state`.

### 2. Zero-dependency `ConfigError` + `validate()` + `try_new()` (`src/byte_tracker.rs`, `src/python.rs`)
- Define `#[derive(Debug, Clone, PartialEq)] pub enum ConfigError { InvalidTrackThresh(f64), InvalidMatchThresh(f64) }` implementing `std::fmt::Display` and `std::error::Error` (no `thiserror` dependency needed).
- `ByteTrackConfig::validate(&self) -> Result<(), ConfigError>` checks `self.track_thresh.is_finite() && (0.0..=1.0).contains(&self.track_thresh)` and the same for `match_thresh`.
- `BYTETracker::try_new(config: ByteTrackConfig) -> Result<Self, ConfigError>` calls `config.validate()?` then `Ok(Self::new(config))`.
- `PyBYTETracker::new(...) -> PyResult<Self>` calls `RustBYTETracker::try_new(config).map_err(|e| PyValueError::new_err(e.to_string()))?`.

### 3. Move-based `strack_pool` + `active_tracks()` (`src/byte_tracker.rs`)
- Store `strack_pool: Vec<Option<STrack>>` (or move via `.take()` after Stage 1, Stage 2, and Step 5) so matched tracks, newly lost tracks, and retained lost tracks are moved instead of cloned.
- Add `pub fn active_tracks(&self) -> impl Iterator<Item = &STrack>` returning `self.tracked_stracks.iter().filter(|t| t.is_activated)`.
- Keep `BYTETracker::update(...) -> Vec<STrack>` intact for API compatibility.

### 4. Criterion benchmark (`Cargo.toml`, `benches/tracker.rs`)
- Add `criterion = "0.5"` under `[dev-dependencies]` and `[[bench]] name = "tracker" harness = false`.
- Add `"benches/"` to `package.exclude` in `Cargo.toml` so published crates stay lean.
- Benchmark 20, 50, 100, and 200 synthetic moving objects/frame plus a 50-object dense crowd.

## Risks / Trade-offs

- **[`Cargo.lock` grows with `criterion` dev-deps]** → `criterion` is only compiled during `cargo bench` / dev builds, never included in `rlib` or `cdylib` wheels, and `Cargo.toml` `exclude` keeps the crates.io tarball unchanged.
