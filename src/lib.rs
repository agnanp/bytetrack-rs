//! Pure Rust `ByteTrack` multi-object tracker with optional Python bindings.

#![cfg_attr(not(feature = "python"), forbid(unsafe_code))]

pub mod basetrack;
pub mod byte_tracker;
pub mod kalman_filter;
pub mod matching;

#[cfg(feature = "python")]
mod python;

pub use basetrack::TrackState;
pub use byte_tracker::{BYTETracker, ByteTrackConfig, ConfigError, STrack};
pub use kalman_filter::KalmanFilter;
