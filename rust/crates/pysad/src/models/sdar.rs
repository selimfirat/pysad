use std::collections::VecDeque;
use std::f64::consts::PI;

use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::solve_symmetric_lstsq;
use crate::core::snapshot::{SnapshotReader, SnapshotWriter};

pub(crate) const VARIANCE_REGULARIZATION: f64 = 1e-6;

/// Shared sequentially discounting autoregressive (SDAR) core matching `pysad.models._sdar._SDAR`.
#[derive(Debug, Clone)]
pub(crate) struct SdarCore {
    pub order: usize,
    pub discount: f64,
    pub history: VecDeque<f64>,
    pub mean: f64,
    pub autocovariances: Vec<f64>,
    pub coefficients: Vec<f64>,
    pub variance: f64,
}

impl SdarCore {
    pub fn new(order: usize, discount: f64) -> Self {
        Self {
            order,
            discount,
            history: VecDeque::with_capacity(order),
            mean: 0.0,
            autocovariances: vec![0.0; order + 1],
            coefficients: vec![0.0; order],
            variance: 1.0,
        }
    }

    #[inline]
    pub fn prediction(&self) -> f64 {
        let mut pred = self.mean;
        // history stores oldest-first, so reversed order matches x_{t-1}, ..., x_{t-k}
        for (i, &hist_val) in self.history.iter().rev().enumerate() {
            pred += self.coefficients[i] * (hist_val - self.mean);
        }
        pred
    }

    #[inline]
    pub fn residual(&self, x: f64) -> Option<f64> {
        if self.history.len() < self.order {
            return None;
        }
        Some(x - self.prediction())
    }

    #[inline]
    pub fn log_loss(&self, x: f64) -> Option<f64> {
        if self.history.len() < self.order {
            return None;
        }
        let variance = self.variance + VARIANCE_REGULARIZATION;
        let diff = x - self.prediction();
        Some(0.5 * ((2.0 * PI * variance).ln() + diff * diff / variance))
    }

    pub fn update(&mut self, x: f64) {
        if self.history.len() == self.order {
            let r = self.discount;
            self.mean = (1.0 - r) * self.mean + r * x;
            let lag0 = x - self.mean;
            self.autocovariances[0] = (1.0 - r) * self.autocovariances[0] + r * lag0 * lag0;
            for (j, &hist_val) in self.history.iter().rev().enumerate() {
                let lag_j = hist_val - self.mean;
                self.autocovariances[j + 1] =
                    (1.0 - r) * self.autocovariances[j + 1] + r * lag0 * lag_j;
            }

            let mut toeplitz = vec![0.0f64; self.order * self.order];
            for i in 0..self.order {
                for j in 0..self.order {
                    toeplitz[i * self.order + j] = self.autocovariances[i.abs_diff(j)];
                }
            }
            self.coefficients = solve_symmetric_lstsq(
                &toeplitz,
                &self.autocovariances[1..=self.order],
                self.order,
            );

            let diff = x - self.prediction();
            self.variance = (1.0 - r) * self.variance + r * diff * diff;
            self.history.pop_front();
        }
        self.history.push_back(x);
    }

    pub fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_usize(self.order);
        w.write_f64(self.discount);
        w.write_f64(self.mean);
        w.write_f64(self.variance);
        let hist: Vec<f64> = self.history.iter().copied().collect();
        w.write_vec_f64(&hist);
        w.write_vec_f64(&self.autocovariances);
        w.write_vec_f64(&self.coefficients);
    }

    pub fn read_snapshot(r: &mut SnapshotReader<'_>) -> KernelResult<Self> {
        let order = r.read_usize()?;
        let discount = r.read_f64()?;
        let mean = r.read_f64()?;
        let variance = r.read_f64()?;
        let hist = r.read_vec_f64(100_000)?;
        let autocovariances = r.read_vec_f64(100_000)?;
        let coefficients = r.read_vec_f64(100_000)?;
        if order < 1
            || !discount.is_finite()
            || !(0.0 < discount && discount < 1.0)
            || hist.len() > order
            || autocovariances.len() != order + 1
            || coefficients.len() != order
        {
            return Err(KernelError::CorruptSnapshot(
                "Invalid SDAR snapshot state".into(),
            ));
        }
        let mut history = VecDeque::with_capacity(order);
        history.extend(hist);
        Ok(Self {
            order,
            discount,
            history,
            mean,
            autocovariances,
            coefficients,
            variance,
        })
    }
}
