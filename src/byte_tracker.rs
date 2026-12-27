use std::error::Error;
use std::fmt;

use crate::basetrack::TrackState;
use crate::kalman_filter::{Covariance, KalmanFilter, Mean, Measurement};
use crate::matching::{assign_iou_boxes, box_iou, Assignment, MatchingScratch};

/// Error returned when [`ByteTrackConfig`] contains invalid thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfigError {
    InvalidTrackThresh(f64),
    InvalidMatchThresh(f64),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidTrackThresh(v) => {
                write!(f, "track_thresh must be finite and in [0.0, 1.0], got {v}")
            }
            Self::InvalidMatchThresh(v) => {
                write!(f, "match_thresh must be finite and in [0.0, 1.0], got {v}")
            }
        }
    }
}

impl Error for ConfigError {}

/// Configuration for [`BYTETracker`].
#[derive(Debug, Clone, Copy)]
pub struct ByteTrackConfig {
    pub track_thresh: f64,
    pub track_buffer: usize,
    pub match_thresh: f64,
    pub frame_rate: usize,
    pub mot20: bool,
}

impl ByteTrackConfig {
    /// Validate that thresholds are finite and within `[0.0, 1.0]`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `track_thresh` or `match_thresh` is `NaN`,
    /// infinite, or outside `[0.0, 1.0]`.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !self.track_thresh.is_finite() || !(0.0..=1.0).contains(&self.track_thresh) {
            return Err(ConfigError::InvalidTrackThresh(self.track_thresh));
        }
        if !self.match_thresh.is_finite() || !(0.0..=1.0).contains(&self.match_thresh) {
            return Err(ConfigError::InvalidMatchThresh(self.match_thresh));
        }
        Ok(())
    }
}

impl Default for ByteTrackConfig {
    fn default() -> Self {
        Self {
            track_thresh: 0.5,
            track_buffer: 30,
            match_thresh: 0.8,
            frame_rate: 30,
            mot20: false,
        }
    }
}

/// A single tracked object managed by [`BYTETracker`].
#[derive(Debug, Clone)]
pub struct STrack {
    pub track_id: u64,
    pub state: TrackState,
    pub is_activated: bool,
    pub score: f64,
    pub frame_id: usize,
    pub start_frame: usize,
    pub tracklet_len: usize,
    init_tlwh: [f64; 4],
    kf_state: Option<(Mean, Covariance)>,
}

impl STrack {
    #[must_use]
    pub fn new(tlwh: [f64; 4], score: f64) -> Self {
        Self {
            track_id: 0,
            state: TrackState::New,
            is_activated: false,
            score,
            frame_id: 0,
            start_frame: 0,
            tracklet_len: 0,
            init_tlwh: tlwh,
            kf_state: None,
        }
    }

    /// Current bounding box in `(x, y, w, h)` format.
    #[must_use]
    #[inline]
    pub fn tlwh(&self) -> [f64; 4] {
        let Some((mean, _)) = self.kf_state else {
            return self.init_tlwh;
        };
        let w = mean[2] * mean[3];
        let h = mean[3];
        let x = mean[0] - w * 0.5;
        let y = mean[1] - h * 0.5;
        [x, y, w, h]
    }

    /// Current bounding box in `(x1, y1, x2, y2)` format.
    #[must_use]
    #[inline]
    pub fn tlbr(&self) -> [f64; 4] {
        let [x, y, w, h] = self.tlwh();
        [x, y, x + w, y + h]
    }

    #[must_use]
    #[inline]
    pub fn tlwh_to_xyah(tlwh: [f64; 4]) -> Measurement {
        let cx = tlwh[0] + tlwh[2] * 0.5;
        let cy = tlwh[1] + tlwh[3] * 0.5;
        let a = tlwh[2] / tlwh[3];
        let h = tlwh[3];
        [cx, cy, a, h]
    }

    #[must_use]
    #[inline]
    pub fn tlbr_to_tlwh(tlbr: [f64; 4]) -> [f64; 4] {
        [tlbr[0], tlbr[1], tlbr[2] - tlbr[0], tlbr[3] - tlbr[1]]
    }

    #[inline]
    fn predict(&mut self, kf: KalmanFilter) {
        if let Some((mut mean, cov)) = self.kf_state {
            if self.state != TrackState::Tracked {
                mean[7] = 0.0;
            }
            self.kf_state = Some(kf.predict(mean, cov));
        }
    }

    fn activate(&mut self, kf: KalmanFilter, frame_id: usize, track_id: u64) {
        self.track_id = track_id;
        self.kf_state = Some(kf.initiate(Self::tlwh_to_xyah(self.init_tlwh)));
        self.tracklet_len = 0;
        self.state = TrackState::Tracked;
        if frame_id == 1 {
            self.is_activated = true;
        }
        self.frame_id = frame_id;
        self.start_frame = frame_id;
    }

    fn re_activate(&mut self, kf: KalmanFilter, new_track: &STrack, frame_id: usize) {
        if let Some((mean, cov)) = self.kf_state {
            self.kf_state = Some(kf.update(mean, cov, Self::tlwh_to_xyah(new_track.tlwh())));
        }
        self.tracklet_len = 0;
        self.state = TrackState::Tracked;
        self.is_activated = true;
        self.frame_id = frame_id;
        self.score = new_track.score;
    }

    fn update(&mut self, kf: KalmanFilter, new_track: &STrack, frame_id: usize) {
        self.frame_id = frame_id;
        self.tracklet_len += 1;
        if let Some((mean, cov)) = self.kf_state {
            self.kf_state = Some(kf.update(mean, cov, Self::tlwh_to_xyah(new_track.tlwh())));
        }
        self.state = TrackState::Tracked;
        self.is_activated = true;
        self.score = new_track.score;
    }
}

/// Reusable per-frame buffers owned by [`BYTETracker`].
#[derive(Debug, Default, Clone)]
struct TrackerScratch {
    matching: MatchingScratch,
    assign_first: Assignment,
    assign_second: Assignment,
    assign_unc: Assignment,
    tlbr_a: Vec<[f64; 4]>,
    tlbr_b: Vec<[f64; 4]>,
    scores: Vec<f64>,
    r_tracked_indices: Vec<usize>,
    id_set: Vec<u64>,
    dup_a: Vec<bool>,
    dup_b: Vec<bool>,
}

/// Pure Rust `ByteTrack` multi-object tracker.
#[derive(Debug, Clone)]
pub struct BYTETracker {
    config: ByteTrackConfig,
    det_thresh: f64,
    max_time_lost: usize,
    frame_id: usize,
    next_id: u64,
    kalman_filter: KalmanFilter,
    tracked_stracks: Vec<STrack>,
    lost_stracks: Vec<STrack>,
    scratch: TrackerScratch,
}

impl BYTETracker {
    #[must_use]
    pub fn new(config: ByteTrackConfig) -> Self {
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        // Frame rate and track buffer are small non-negative integers.
        let buffer_size =
            ((config.frame_rate as f64 / 30.0) * config.track_buffer as f64).max(0.0) as usize;
        Self {
            det_thresh: config.track_thresh + 0.1,
            max_time_lost: buffer_size,
            config,
            frame_id: 0,
            next_id: 0,
            kalman_filter: KalmanFilter::new(),
            tracked_stracks: Vec::new(),
            lost_stracks: Vec::new(),
            scratch: TrackerScratch::default(),
        }
    }

    /// Construct a tracker after validating [`ByteTrackConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `config.track_thresh` or `config.match_thresh`
    /// is non-finite or outside `[0.0, 1.0]`.
    pub fn try_new(config: ByteTrackConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self::new(config))
    }

    /// Zero-clone iterator over currently activated tracks.
    pub fn active_tracks(&self) -> impl Iterator<Item = &STrack> {
        self.tracked_stracks.iter().filter(|t| t.is_activated)
    }

    fn split_detections(
        &self,
        detections_in: &[[f64; 5]],
        img_info: Option<(f64, f64)>,
        img_size: Option<(f64, f64)>,
    ) -> (Vec<STrack>, Vec<STrack>) {
        let scale = match (img_info, img_size) {
            (Some((img_h, img_w)), Some((size_h, size_w)))
                if img_h > 0.0 && img_w > 0.0 && size_h > 0.0 && size_w > 0.0 =>
            {
                (size_h / img_h).min(size_w / img_w)
            }
            _ => 1.0,
        };
        let inv_scale = 1.0 / scale;

        let mut high = Vec::with_capacity(detections_in.len());
        let mut low = Vec::new();
        for det in detections_in {
            if !det.iter().all(|v| v.is_finite()) {
                continue;
            }
            let score = det[4];
            let tlbr = [
                det[0] * inv_scale,
                det[1] * inv_scale,
                det[2] * inv_scale,
                det[3] * inv_scale,
            ];
            let tlwh = STrack::tlbr_to_tlwh(tlbr);
            if !(tlwh[2] > 0.0 && tlwh[3] > 0.0) {
                continue;
            }
            if score > self.config.track_thresh {
                high.push(STrack::new(tlwh, score));
            } else if score > 0.1 && score < self.config.track_thresh {
                low.push(STrack::new(tlwh, score));
            }
        }
        (high, low)
    }

    /// Update tracker with detections in `[x1, y1, x2, y2, score]` format.
    ///
    /// If both `img_info = (img_h, img_w)` and `img_size = (test_h, test_w)` are provided,
    /// box coordinates are divided by `min(test_h / img_h, test_w / img_w)` before association.
    #[allow(clippy::too_many_lines)]
    // Five sequential ByteTrack association stages are clearest kept together in update().
    pub fn update(
        &mut self,
        detections_in: &[[f64; 5]],
        img_info: Option<(f64, f64)>,
        img_size: Option<(f64, f64)>,
    ) -> Vec<STrack> {
        self.frame_id += 1;
        let frame_id = self.frame_id;
        let kf = self.kalman_filter;

        let (detections, detections_second) =
            self.split_detections(detections_in, img_info, img_size);

        // Move existing tracked_stracks into confirmed vs unconfirmed (zero clone).
        let mut unconfirmed: Vec<Option<STrack>> = Vec::new();
        let mut strack_pool: Vec<Option<STrack>> =
            Vec::with_capacity(self.tracked_stracks.len() + self.lost_stracks.len());
        for track in self.tracked_stracks.drain(..) {
            if track.is_activated {
                strack_pool.push(Some(track));
            } else {
                unconfirmed.push(Some(track));
            }
        }

        // Step 2: First association pool = confirmed tracked + lost (deduplicated by track_id)
        self.scratch.id_set.clear();
        self.scratch.id_set.extend(
            strack_pool
                .iter()
                .filter_map(|t| t.as_ref().map(|s| s.track_id)),
        );
        self.scratch.id_set.sort_unstable();
        for track in self.lost_stracks.drain(..) {
            if self.scratch.id_set.binary_search(&track.track_id).is_err() {
                strack_pool.push(Some(track));
            }
        }

        for track in strack_pool.iter_mut().flatten() {
            track.predict(kf);
        }

        self.scratch.tlbr_a.clear();
        self.scratch.tlbr_a.extend(
            strack_pool
                .iter()
                .filter_map(|t| t.as_ref().map(STrack::tlbr)),
        );
        self.scratch.tlbr_b.clear();
        self.scratch
            .tlbr_b
            .extend(detections.iter().map(STrack::tlbr));
        let scores_opt = if self.config.mot20 {
            None
        } else {
            self.scratch.scores.clear();
            self.scratch
                .scores
                .extend(detections.iter().map(|d| d.score));
            Some(self.scratch.scores.as_slice())
        };
        assign_iou_boxes(
            &self.scratch.tlbr_a,
            &self.scratch.tlbr_b,
            scores_opt,
            self.config.match_thresh,
            &mut self.scratch.matching,
            &mut self.scratch.assign_first,
        );

        let mut next_tracked: Vec<STrack> =
            Vec::with_capacity(strack_pool.len() + detections.len());
        let mut newly_lost: Vec<STrack> = Vec::new();

        for &(itracked, idet) in &self.scratch.assign_first.matches {
            if let Some(mut track) = strack_pool[itracked].take() {
                let det = &detections[idet];
                if track.state == TrackState::Tracked {
                    track.update(kf, det, frame_id);
                } else {
                    track.re_activate(kf, det, frame_id);
                }
                next_tracked.push(track);
            }
        }

        // Step 3: Second association with low-score detections
        self.scratch.r_tracked_indices.clear();
        self.scratch.r_tracked_indices.extend(
            self.scratch
                .assign_first
                .unmatched_a
                .iter()
                .copied()
                .filter(|&i| {
                    strack_pool[i]
                        .as_ref()
                        .is_some_and(|t| t.state == TrackState::Tracked)
                }),
        );

        self.scratch.tlbr_a.clear();
        self.scratch.tlbr_a.extend(
            self.scratch
                .r_tracked_indices
                .iter()
                .filter_map(|&i| strack_pool[i].as_ref().map(STrack::tlbr)),
        );
        self.scratch.tlbr_b.clear();
        self.scratch
            .tlbr_b
            .extend(detections_second.iter().map(STrack::tlbr));
        assign_iou_boxes(
            &self.scratch.tlbr_a,
            &self.scratch.tlbr_b,
            None,
            0.5,
            &mut self.scratch.matching,
            &mut self.scratch.assign_second,
        );

        for &(ir, idet) in &self.scratch.assign_second.matches {
            if let Some(mut track) = strack_pool[self.scratch.r_tracked_indices[ir]].take() {
                track.update(kf, &detections_second[idet], frame_id);
                next_tracked.push(track);
            }
        }
        for &ir in &self.scratch.assign_second.unmatched_a {
            if let Some(mut track) = strack_pool[self.scratch.r_tracked_indices[ir]].take() {
                if track.state != TrackState::Lost {
                    track.state = TrackState::Lost;
                    newly_lost.push(track);
                }
            }
        }

        // Deal with unconfirmed tracks
        self.scratch.tlbr_a.clear();
        self.scratch.tlbr_a.extend(
            unconfirmed
                .iter()
                .filter_map(|t| t.as_ref().map(STrack::tlbr)),
        );
        self.scratch.tlbr_b.clear();
        self.scratch.tlbr_b.extend(
            self.scratch
                .assign_first
                .unmatched_b
                .iter()
                .map(|&i| detections[i].tlbr()),
        );
        let unc_scores = if self.config.mot20 {
            None
        } else {
            self.scratch.scores.clear();
            self.scratch.scores.extend(
                self.scratch
                    .assign_first
                    .unmatched_b
                    .iter()
                    .map(|&i| detections[i].score),
            );
            Some(self.scratch.scores.as_slice())
        };
        assign_iou_boxes(
            &self.scratch.tlbr_a,
            &self.scratch.tlbr_b,
            unc_scores,
            0.7,
            &mut self.scratch.matching,
            &mut self.scratch.assign_unc,
        );

        for &(iu, idet_local) in &self.scratch.assign_unc.matches {
            let det_idx = self.scratch.assign_first.unmatched_b[idet_local];
            if let Some(mut track) = unconfirmed[iu].take() {
                track.update(kf, &detections[det_idx], frame_id);
                next_tracked.push(track);
            }
        }

        // Step 4: Init new stracks
        for &inew_local in &self.scratch.assign_unc.unmatched_b {
            let det_idx = self.scratch.assign_first.unmatched_b[inew_local];
            let mut track = detections[det_idx].clone();
            if track.score < self.det_thresh {
                continue;
            }
            self.next_id += 1;
            let new_id = self.next_id;
            track.activate(kf, frame_id, new_id);
            next_tracked.push(track);
        }

        // Step 5: Retain non-expired unmatched lost tracks (with updated KF state) + newly lost
        let max_time_lost = self.max_time_lost;
        self.scratch.id_set.clear();
        self.scratch
            .id_set
            .extend(next_tracked.iter().map(|t| t.track_id));
        self.scratch.id_set.sort_unstable();

        for &i in &self.scratch.assign_first.unmatched_a {
            if let Some(track) = strack_pool[i].take() {
                if track.state == TrackState::Lost
                    && frame_id.saturating_sub(track.frame_id) <= max_time_lost
                    && self.scratch.id_set.binary_search(&track.track_id).is_err()
                {
                    self.lost_stracks.push(track);
                }
            }
        }
        for track in newly_lost {
            if self.scratch.id_set.binary_search(&track.track_id).is_err() {
                self.lost_stracks.push(track);
            }
        }

        // Remove duplicate tracks with IoU > 0.85 (distance < 0.15) without dense matrix
        remove_duplicate_stracks_in_place(
            &mut next_tracked,
            &mut self.lost_stracks,
            &mut self.scratch,
        );

        self.tracked_stracks = next_tracked;

        self.tracked_stracks
            .iter()
            .filter(|t| t.is_activated)
            .cloned()
            .collect()
    }
}

fn remove_duplicate_stracks_in_place(
    a: &mut Vec<STrack>,
    b: &mut Vec<STrack>,
    scratch: &mut TrackerScratch,
) {
    if a.is_empty() || b.is_empty() {
        return;
    }
    scratch.tlbr_a.clear();
    scratch.tlbr_a.extend(a.iter().map(STrack::tlbr));
    scratch.tlbr_b.clear();
    scratch.tlbr_b.extend(b.iter().map(STrack::tlbr));
    scratch.dup_a.clear();
    scratch.dup_a.resize(a.len(), false);
    scratch.dup_b.clear();
    scratch.dup_b.resize(b.len(), false);

    for (p, ta) in a.iter().enumerate() {
        let ba = &scratch.tlbr_a[p];
        for (q, tb) in b.iter().enumerate() {
            let bb = &scratch.tlbr_b[q];
            if ba[2] <= bb[0] || bb[2] <= ba[0] || ba[3] <= bb[1] || bb[3] <= ba[1] {
                continue;
            }
            if 1.0 - box_iou(ba, bb) < 0.15 {
                let time_p = ta.frame_id.saturating_sub(ta.start_frame);
                let time_q = tb.frame_id.saturating_sub(tb.start_frame);
                if time_p > time_q {
                    scratch.dup_b[q] = true;
                } else {
                    scratch.dup_a[p] = true;
                }
            }
        }
    }

    let mut idx = 0;
    a.retain(|_| {
        let keep = !scratch.dup_a[idx];
        idx += 1;
        keep
    });
    let mut idx_b = 0;
    b.retain(|_| {
        let keep = !scratch.dup_b[idx_b];
        idx_b += 1;
        keep
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_one_activation_and_id_persistence() {
        let mut tracker = BYTETracker::new(ByteTrackConfig::default());
        let f1 = tracker.update(&[[100.0, 100.0, 150.0, 200.0, 0.9]], None, None);
        assert_eq!(f1.len(), 1);
        assert_eq!(f1[0].track_id, 1);
        assert!(f1[0].is_activated);

        let f2 = tracker.update(&[[105.0, 100.0, 155.0, 200.0, 0.85]], None, None);
        assert_eq!(f2.len(), 1);
        assert_eq!(f2[0].track_id, 1);
    }

    #[test]
    fn low_score_detection_recovers_occluded_track() {
        let mut tracker = BYTETracker::new(ByteTrackConfig::default());
        let f1 = tracker.update(&[[100.0, 100.0, 150.0, 200.0, 0.9]], None, None);
        assert_eq!(f1[0].track_id, 1);

        // Score 0.3 is below track_thresh (0.5) but > 0.1 => second-stage association
        let f2 = tracker.update(&[[102.0, 100.0, 152.0, 200.0, 0.3]], None, None);
        assert_eq!(f2.len(), 1);
        assert_eq!(f2[0].track_id, 1);
    }

    #[test]
    fn lost_track_expires_after_buffer() {
        let cfg = ByteTrackConfig {
            track_buffer: 2,
            frame_rate: 30,
            ..Default::default()
        };
        let mut tracker = BYTETracker::new(cfg);
        let f1 = tracker.update(&[[100.0, 100.0, 150.0, 200.0, 0.9]], None, None);
        assert_eq!(f1[0].track_id, 1);

        for _ in 0..4 {
            let empty = tracker.update(&[], None, None);
            assert!(empty.is_empty());
        }

        let _ = tracker.update(&[[100.0, 100.0, 150.0, 200.0, 0.9]], None, None);
        let f_confirm = tracker.update(&[[100.0, 100.0, 150.0, 200.0, 0.9]], None, None);
        assert_eq!(f_confirm.len(), 1);
        assert_eq!(f_confirm[0].track_id, 2);
    }

    #[test]
    fn separate_tracker_instances_have_isolated_ids() {
        let mut t1 = BYTETracker::new(ByteTrackConfig::default());
        let mut t2 = BYTETracker::new(ByteTrackConfig::default());
        let r1 = t1.update(&[[10.0, 10.0, 50.0, 50.0, 0.9]], None, None);
        let r2 = t2.update(&[[10.0, 10.0, 50.0, 50.0, 0.9]], None, None);
        assert_eq!(r1[0].track_id, 1);
        assert_eq!(r2[0].track_id, 1);
    }

    #[test]
    fn degenerate_boxes_and_zero_scale_are_ignored() {
        let mut tracker = BYTETracker::new(ByteTrackConfig::default());
        let res = tracker.update(
            &[
                [10.0, 10.0, 10.0, 50.0, 0.9],          // zero width
                [10.0, 50.0, 50.0, 10.0, 0.9],          // negative height
                [f64::NAN, 10.0, 50.0, 50.0, 0.9],      // NaN coordinate
                [10.0, 10.0, f64::INFINITY, 50.0, 0.9], // infinite coordinate
            ],
            Some((0.0, 0.0)),
            Some((0.0, 0.0)),
        );
        assert!(res.is_empty());
    }

    #[test]
    fn moving_track_recovers_after_multi_frame_occlusion() {
        let mut tracker = BYTETracker::new(ByteTrackConfig::default());
        // Establish constant rightward motion (+20 px/frame) on a 40x80 box.
        for step in 0..6 {
            let x = 100.0 + f64::from(step) * 20.0;
            let tracks = tracker.update(&[[x, 100.0, x + 40.0, 180.0, 0.9]], None, None);
            assert_eq!(tracks.len(), 1);
            assert_eq!(tracks[0].track_id, 1);
        }

        // Occlude for 3 consecutive frames; box coasts +60 px while lost.
        for _ in 0..3 {
            let empty = tracker.update(&[], None, None);
            assert!(empty.is_empty());
        }

        // Reappear at step 9 (x = 100 + 9*20 = 280), well beyond the step-5 box [200, 240].
        let recovered = tracker.update(&[[280.0, 100.0, 320.0, 180.0, 0.9]], None, None);
        assert_eq!(recovered.len(), 1);
        assert_eq!(recovered[0].track_id, 1);
    }

    #[test]
    fn config_validation_rejects_invalid_thresholds() {
        assert!(BYTETracker::try_new(ByteTrackConfig::default()).is_ok());

        for bad in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let cfg_t = ByteTrackConfig {
                track_thresh: bad,
                ..Default::default()
            };
            assert!(matches!(
                BYTETracker::try_new(cfg_t),
                Err(ConfigError::InvalidTrackThresh(_))
            ));

            let cfg_m = ByteTrackConfig {
                match_thresh: bad,
                ..Default::default()
            };
            assert!(matches!(
                BYTETracker::try_new(cfg_m),
                Err(ConfigError::InvalidMatchThresh(_))
            ));
        }
    }

    #[test]
    fn active_tracks_iterator_matches_update_output() {
        let mut tracker = BYTETracker::new(ByteTrackConfig::default());
        let returned = tracker.update(
            &[
                [10.0, 10.0, 50.0, 50.0, 0.9],
                [200.0, 200.0, 240.0, 240.0, 0.85],
            ],
            None,
            None,
        );
        let iter_ids: Vec<u64> = tracker.active_tracks().map(|t| t.track_id).collect();
        let ret_ids: Vec<u64> = returned.iter().map(|t| t.track_id).collect();
        assert_eq!(iter_ids, ret_ids);
    }
}
