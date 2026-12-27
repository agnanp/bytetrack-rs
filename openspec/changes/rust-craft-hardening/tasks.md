# Tasks

## 1. Coupled Kalman State & Move-Based Pool (`src/byte_tracker.rs`)

- [x] 1.1 Replace `mean: Option<Mean>` and `covariance: Option<Covariance>` on `STrack` with `kf_state: Option<(Mean, Covariance)>` and update all `STrack` methods (`tlwh`, `predict`, `activate`, `re_activate`, `update`); verify with `cargo test --locked`.
- [x] 1.2 Refactor `BYTETracker::update` to store `Option<STrack>` in `strack_pool` and move tracks with `.take()` instead of `.clone()`, and add `pub fn active_tracks(&self) -> impl Iterator<Item = &STrack>` with a unit test confirming `active_tracks()` matches `update()` output; verify with `cargo test --locked`.

## 2. Config Validation (`src/byte_tracker.rs`, `src/lib.rs`, `src/python.rs`)

- [x] 2.1 Add `ConfigError` (with `Display` + `Error`), `ByteTrackConfig::validate()`, and `BYTETracker::try_new(config)` in `src/byte_tracker.rs`, re-export `ConfigError` from `src/lib.rs`, and add unit tests for valid and invalid (`NaN`, `< 0.0`, `> 1.0`, `inf`) thresholds; verify with `cargo test --locked`.
- [x] 2.2 Update `PyBYTETracker::new` in `src/python.rs` to return `PyResult<Self>` using `RustBYTETracker::try_new(config)` (mapping `ConfigError` to `PyValueError`), add invalid-threshold tests to `tests/test_python_bindings.py`, rebuild with `maturin develop --release`, and verify with `.venv/bin/python -m unittest discover -s tests -v`.

## 3. Criterion Benchmark Target (`Cargo.toml`, `benches/tracker.rs`)

- [x] 3.1 Add `criterion = "0.5"` under `[dev-dependencies]`, register `[[bench]] name = "tracker" harness = false`, add `"benches/"` to `package.exclude` in `Cargo.toml`, and create `benches/tracker.rs` covering 20, 50, 100, 200 objects/frame and a 50-object dense crowd; verify with `cargo bench --no-run`.

## 4. Final Verification

- [x] 4.1 Run the full verification suite (`cargo fmt --check`, `cargo clippy --all-targets -- -D warnings -W clippy::pedantic`, `cargo clippy --features python --all-targets -- -D warnings -W clippy::pedantic`, `cargo test --locked`, `cargo bench --no-run`, and `.venv/bin/python -m unittest discover -s tests -v`) and confirm all pass.
