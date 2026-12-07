pub type Mean = [f64; 8];
/// Four independent symmetric 2x2 covariance blocks `[p_pos, p_pos_vel, p_vel]`
/// for `(x, vx)`, `(y, vy)`, `(a, va)`, and `(h, vh)`.
pub type Covariance = [[f64; 3]; 4];
pub type Measurement = [f64; 4];

const STD_WEIGHT_POSITION: f64 = 1.0 / 20.0;
const STD_WEIGHT_VELOCITY: f64 = 1.0 / 160.0;

/// Exact 8-dimensional constant-velocity Kalman filter for bounding boxes
/// `(x, y, a, h, vx, vy, va, vh)`.
///
/// Exploits the mathematical invariant that `ByteTrack`'s 8x8 covariance is
/// block-diagonal across the four independent `(pos, vel)` axes forever.
#[derive(Debug, Clone, Copy, Default)]
pub struct KalmanFilter;

impl KalmanFilter {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Create a track state from an unassociated measurement `(x, y, a, h)`.
    #[must_use]
    #[inline]
    pub fn initiate(&self, measurement: Measurement) -> (Mean, Covariance) {
        let mean = [
            measurement[0],
            measurement[1],
            measurement[2],
            measurement[3],
            0.0,
            0.0,
            0.0,
            0.0,
        ];

        let h = measurement[3];
        let pos_h = 2.0 * STD_WEIGHT_POSITION * h;
        let vel_h = 10.0 * STD_WEIGHT_VELOCITY * h;

        let std_pos = [pos_h, pos_h, 1e-2, pos_h];
        let std_vel = [vel_h, vel_h, 1e-5, vel_h];

        let mut cov = [[0.0; 3]; 4];
        for k in 0..4 {
            cov[k] = [std_pos[k] * std_pos[k], 0.0, std_vel[k] * std_vel[k]];
        }
        (mean, cov)
    }

    /// Run Kalman filter prediction step.
    #[must_use]
    #[inline]
    pub fn predict(&self, mean: Mean, covariance: Covariance) -> (Mean, Covariance) {
        let h = mean[3];
        let pos_h = STD_WEIGHT_POSITION * h;
        let vel_h = STD_WEIGHT_VELOCITY * h;

        let q_pos = [pos_h, pos_h, 1e-2, pos_h];
        let q_vel = [vel_h, vel_h, 1e-5, vel_h];

        let mut new_mean = mean;
        let mut new_cov = covariance;
        for k in 0..4 {
            new_mean[k] = mean[k] + mean[k + 4];
            let [p00, p01, p11] = covariance[k];
            new_cov[k] = [
                p00 + 2.0 * p01 + p11 + q_pos[k] * q_pos[k],
                p01 + p11,
                p11 + q_vel[k] * q_vel[k],
            ];
        }
        (new_mean, new_cov)
    }

    /// Run Kalman filter correction step using exact 2x2 block scalar updates.
    #[must_use]
    #[inline]
    pub fn update(
        &self,
        mean: Mean,
        covariance: Covariance,
        measurement: Measurement,
    ) -> (Mean, Covariance) {
        let h = mean[3];
        let pos_h = STD_WEIGHT_POSITION * h;
        let r_std = [pos_h, pos_h, 1e-1, pos_h];

        let mut new_mean = mean;
        let mut new_cov = covariance;
        for k in 0..4 {
            let [p00, p01, p11] = covariance[k];
            let s = p00 + r_std[k] * r_std[k];
            if s <= 0.0 {
                continue;
            }
            let inv_s = 1.0 / s;
            let k0 = p00 * inv_s;
            let k1 = p01 * inv_s;
            let innov = measurement[k] - mean[k];

            new_mean[k] = mean[k] + k0 * innov;
            new_mean[k + 4] = mean[k + 4] + k1 * innov;

            new_cov[k] = [p00 - k0 * s * k0, p01 - k0 * s * k1, p11 - k1 * s * k1];
        }
        (new_mean, new_cov)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense 8x8 reference step to verify exact equivalence within 1e-12.
    fn dense_predict(mean: [f64; 8], cov: &[[f64; 8]; 8]) -> ([f64; 8], [[f64; 8]; 8]) {
        let mut f = [[0.0; 8]; 8];
        for (i, row) in f.iter_mut().enumerate() {
            row[i] = 1.0;
            if i < 4 {
                row[i + 4] = 1.0;
            }
        }
        let h = mean[3];
        let q = [
            STD_WEIGHT_POSITION * h,
            STD_WEIGHT_POSITION * h,
            1e-2,
            STD_WEIGHT_POSITION * h,
            STD_WEIGHT_VELOCITY * h,
            STD_WEIGHT_VELOCITY * h,
            1e-5,
            STD_WEIGHT_VELOCITY * h,
        ];

        let mut new_mean = [0.0; 8];
        for i in 0..8 {
            for j in 0..8 {
                new_mean[i] += f[i][j] * mean[j];
            }
        }
        let mut fp = [[0.0; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    fp[i][j] += f[i][k] * cov[k][j];
                }
            }
        }
        let mut new_cov = [[0.0; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    new_cov[i][j] += fp[i][k] * f[j][k];
                }
            }
            new_cov[i][i] += q[i] * q[i];
        }
        (new_mean, new_cov)
    }

    #[test]
    fn block_diagonal_matches_dense_8x8_within_1e12() {
        let kf = KalmanFilter::new();
        let initial_box = [100.0, 200.0, 0.5, 80.0];
        let (mean, cov) = kf.initiate(initial_box);

        let mut dense_cov = [[0.0; 8]; 8];
        for k in 0..4 {
            dense_cov[k][k] = cov[k][0];
            dense_cov[k + 4][k + 4] = cov[k][2];
        }

        let (pred_mean, pred_cov) = kf.predict(mean, cov);
        let (ref_mean, ref_cov) = dense_predict(mean, &dense_cov);

        for i in 0..8 {
            assert!((pred_mean[i] - ref_mean[i]).abs() < 1e-12);
        }
        for k in 0..4 {
            assert!((pred_cov[k][0] - ref_cov[k][k]).abs() < 1e-12);
            assert!((pred_cov[k][1] - ref_cov[k][k + 4]).abs() < 1e-12);
            assert!((pred_cov[k][2] - ref_cov[k + 4][k + 4]).abs() < 1e-12);
        }

        let next_box = [110.0, 205.0, 0.52, 82.0];
        let (upd_mean, upd_cov) = kf.update(pred_mean, pred_cov, next_box);
        assert!(upd_mean[0] > 105.0 && upd_mean[0] < 110.0);
        assert!(upd_mean[4] > 0.0);
        assert!(upd_cov[0][0] < pred_cov[0][0]);
    }
}
