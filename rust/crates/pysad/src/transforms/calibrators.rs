use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::absad::brentq;
use crate::models::htm::erfc_nonneg_f64;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct GaussianTailCalibratorEngine {
    pub window_size: Option<usize>,
    pub short_window_size: usize,
    count: usize,
    mean: f64,
    m2: f64,
    var_window: VecDeque<f64>,
    short_window: VecDeque<f64>,
}

impl Default for GaussianTailCalibratorEngine {
    fn default() -> Self {
        Self::new(Some(8000), 10).expect("default GaussianTail config is valid")
    }
}

impl GaussianTailCalibratorEngine {
    pub fn new(window_size: Option<usize>, short_window_size: usize) -> KernelResult<Self> {
        if let Some(w) = window_size {
            if w < 1 {
                return Err(KernelError::InvalidArgument(
                    "window_size must be a positive integer.".into(),
                ));
            }
        }
        if short_window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "short_window_size must be a positive integer.".into(),
            ));
        }
        Ok(Self {
            window_size,
            short_window_size,
            count: 0,
            mean: 0.0,
            m2: 0.0,
            var_window: VecDeque::with_capacity(window_size.unwrap_or(0).min(1024)),
            short_window: VecDeque::with_capacity(short_window_size),
        })
    }

    fn update_variance(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    fn remove_variance(&mut self, value: f64) {
        self.count -= 1;
        if self.count == 0 {
            self.mean = 0.0;
            self.m2 = 0.0;
            return;
        }
        let delta = value - self.mean;
        self.mean -= delta / (self.count as f64);
        self.m2 = (self.m2 - delta * (value - self.mean)).max(0.0);
    }

    #[inline]
    fn calibrate(&self, short_mean: f64) -> f64 {
        let var = if self.count > 0 {
            self.m2 / (self.count as f64)
        } else {
            0.0
        };
        if var <= 0.0 {
            let tol = 1e-15 * short_mean.abs().max(self.mean.abs());
            if (short_mean - self.mean).abs() <= tol {
                return 0.5;
            }
            return if short_mean > self.mean { 1.0 } else { 0.0 };
        }
        let std = var.sqrt();
        let z = (short_mean - self.mean) / std;
        1.0 - 0.5 * erfc_nonneg_f64(z / std::f64::consts::SQRT_2)
    }

    pub fn fit_scalar(&mut self, score: f64) {
        self.update_variance(score);
        if let Some(w) = self.window_size {
            self.var_window.push_back(score);
            if self.var_window.len() > w {
                if let Some(old) = self.var_window.pop_front() {
                    self.remove_variance(old);
                }
            }
        }
        if self.short_window.len() == self.short_window_size {
            self.short_window.pop_front();
        }
        self.short_window.push_back(score);
    }

    pub fn transform_scalar(&self, score: f64) -> f64 {
        if self.short_window.is_empty() {
            return 0.0;
        }
        let short_mean = if self.short_window_size == 1 {
            score
        } else {
            let take = (self.short_window_size - 1).min(self.short_window.len());
            let skip = self.short_window.len() - take;
            let prev_sum: f64 = self.short_window.iter().skip(skip).sum();
            (prev_sum + score) / ((take + 1) as f64)
        };
        self.calibrate(short_mean)
    }

    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        self.fit_scalar(score);
        let sum: f64 = self.short_window.iter().sum();
        self.calibrate(sum / (self.short_window.len() as f64))
    }

    pub fn fit_batch(&mut self, scores: &[f64]) {
        for &s in scores {
            self.fit_scalar(s);
        }
    }

    pub fn transform_batch(&self, scores: &[f64], out: &mut [f64]) {
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = self.transform_scalar(s);
        }
    }

    pub fn fit_transform_batch(&mut self, scores: &[f64], out: &mut [f64]) {
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = self.fit_transform_scalar(s);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_option_usize(self.window_size);
        w.write_usize(self.short_window_size);
        w.write_usize(self.count);
        w.write_f64(self.mean);
        w.write_f64(self.m2);
        let vw: Vec<f64> = self.var_window.iter().copied().collect();
        w.write_vec_f64(&vw);
        let sw: Vec<f64> = self.short_window.iter().copied().collect();
        w.write_vec_f64(&sw);
        w.finish(ModelTag::GaussianTailCalibrator)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::GaussianTailCalibrator)?;
        let window_size = r.read_option_usize()?;
        let short_window_size = r.read_usize()?;
        let count = r.read_usize()?;
        let mean = r.read_f64()?;
        let m2 = r.read_f64()?;
        let vw = r.read_vec_f64(50_000_000)?;
        let sw = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            short_window_size,
            count,
            mean,
            m2,
            var_window: VecDeque::from(vw),
            short_window: VecDeque::from(sw),
        })
    }
}

#[derive(Debug, Clone)]
pub struct AnomalyLikelihoodCalibratorEngine {
    pub learning_period: usize,
    pub num_estimation_samples: usize,
    pub window_size: usize,
    pub reestimation_period: usize,
    pub short_window_size: usize,
    scores: Vec<f64>,
    short_window: VecDeque<f64>,
    pub num_scores: usize,
    pub mean: f64,
    pub std: f64,
}

impl Default for AnomalyLikelihoodCalibratorEngine {
    fn default() -> Self {
        Self::new(288, 100, 8640, 100, 10).expect("default AnomalyLikelihood config is valid")
    }
}

impl AnomalyLikelihoodCalibratorEngine {
    pub fn new(
        learning_period: usize,
        num_estimation_samples: usize,
        window_size: usize,
        reestimation_period: usize,
        short_window_size: usize,
    ) -> KernelResult<Self> {
        if window_size < num_estimation_samples {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least num_estimation_samples.".into(),
            ));
        }
        if reestimation_period < 1 || short_window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "reestimation_period and short_window_size must be >= 1.".into(),
            ));
        }
        Ok(Self {
            learning_period,
            num_estimation_samples,
            window_size,
            reestimation_period,
            short_window_size,
            scores: Vec::with_capacity(window_size.min(8640)),
            short_window: VecDeque::with_capacity(short_window_size),
            num_scores: 0,
            mean: 0.0,
            std: 0.0,
        })
    }

    #[inline]
    fn tail(&self, average: f64) -> f64 {
        0.5 * erfc_nonneg_f64((average - self.mean).abs() / (self.std * std::f64::consts::SQRT_2))
    }

    fn fit_gaussian(&mut self) {
        let ordered: Vec<f64> = if self.num_scores < self.window_size {
            self.scores.clone()
        } else {
            let start = self.num_scores % self.window_size;
            let mut v = Vec::with_capacity(self.window_size);
            v.extend_from_slice(&self.scores[start..]);
            v.extend_from_slice(&self.scores[..start]);
            v
        };
        let evicted = self.num_scores.saturating_sub(self.window_size);
        let skip = self.learning_period.saturating_sub(evicted);
        if ordered.len() <= skip {
            self.mean = 0.5;
            self.std = 1e3;
            return;
        }
        let sw = self.short_window_size;
        let m = ordered.len();
        let mut running_sum = 0.0;
        let mut avgs = Vec::with_capacity(m - skip);
        for (i, &val) in ordered.iter().enumerate() {
            running_sum += val;
            if i >= sw {
                running_sum -= ordered[i - sw];
            }
            if i >= skip {
                let denom = (i + 1).min(sw) as f64;
                avgs.push(running_sum / denom);
            }
        }
        let cnt = avgs.len() as f64;
        let avg_mean = avgs.iter().sum::<f64>() / cnt;
        let avg_var = avgs
            .iter()
            .map(|&v| {
                let d = v - avg_mean;
                d * d
            })
            .sum::<f64>()
            / cnt;
        self.mean = avg_mean.max(0.03);
        self.std = avg_var.max(0.0003).sqrt();
    }

    pub fn fit_scalar(&mut self, score: f64) {
        if self.window_size > 0 {
            let pos = self.num_scores % self.window_size;
            if self.scores.len() < self.window_size {
                self.scores.push(score);
            } else {
                self.scores[pos] = score;
            }
        }
        if self.short_window.len() == self.short_window_size {
            self.short_window.pop_front();
        }
        self.short_window.push_back(score);
        self.num_scores += 1;

        let num_init = self.learning_period + self.num_estimation_samples;
        if self.num_scores == num_init
            || (self.num_scores > num_init && self.num_scores.is_multiple_of(self.reestimation_period))
        {
            self.fit_gaussian();
        }
    }

    pub fn transform_scalar(&self, score: f64) -> f64 {
        if self.num_scores < self.learning_period + self.num_estimation_samples {
            return 0.5;
        }
        let total: f64 = self.short_window.iter().sum();
        let prev_tail = self.tail(total / (self.short_window.len() as f64));
        let mut t = if self.short_window.len() == self.short_window_size {
            let base = total - self.short_window[0];
            self.tail((base + score) / (self.short_window_size as f64))
        } else {
            self.tail((total + score) / ((self.short_window.len() + 1) as f64))
        };
        if t <= 1e-5 && prev_tail <= 1e-5 {
            t = 1e-3;
        }
        1.0 - t
    }

    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        let out = self.transform_scalar(score);
        self.fit_scalar(score);
        out
    }

    pub fn fit_batch(&mut self, scores: &[f64]) {
        for &s in scores {
            self.fit_scalar(s);
        }
    }

    pub fn transform_batch(&self, scores: &[f64], out: &mut [f64]) {
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = self.transform_scalar(s);
        }
    }

    pub fn fit_transform_batch(&mut self, scores: &[f64], out: &mut [f64]) {
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = self.fit_transform_scalar(s);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.learning_period);
        w.write_usize(self.num_estimation_samples);
        w.write_usize(self.window_size);
        w.write_usize(self.reestimation_period);
        w.write_usize(self.short_window_size);
        w.write_vec_f64(&self.scores);
        let sw: Vec<f64> = self.short_window.iter().copied().collect();
        w.write_vec_f64(&sw);
        w.write_usize(self.num_scores);
        w.write_f64(self.mean);
        w.write_f64(self.std);
        w.finish(ModelTag::AnomalyLikelihoodCalibrator)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::AnomalyLikelihoodCalibrator)?;
        let learning_period = r.read_usize()?;
        let num_estimation_samples = r.read_usize()?;
        let window_size = r.read_usize()?;
        let reestimation_period = r.read_usize()?;
        let short_window_size = r.read_usize()?;
        let scores = r.read_vec_f64(50_000_000)?;
        let sw = r.read_vec_f64(50_000_000)?;
        let num_scores = r.read_usize()?;
        let mean = r.read_f64()?;
        let std = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            learning_period,
            num_estimation_samples,
            window_size,
            reestimation_period,
            short_window_size,
            scores,
            short_window: VecDeque::from(sw),
            num_scores,
            mean,
            std,
        })
    }
}

fn geomspace(start: f64, end: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let ratio = end / start;
    let denom = (num - 1) as f64;
    let mut out = Vec::with_capacity(num);
    for i in 0..num {
        if i == 0 {
            out.push(start);
        } else if i == num - 1 {
            out.push(end);
        } else {
            out.push(start * ratio.powf((i as f64) / denom));
        }
    }
    out
}

fn gpd_log_likelihood(peaks: &[f64], gamma: f64, sigma: f64) -> f64 {
    let n_f = peaks.len() as f64;
    if gamma == 0.0 {
        return -n_f * sigma.ln() - peaks.iter().sum::<f64>() / sigma;
    }
    let sum_log: f64 = peaks.iter().map(|&p| (gamma / sigma * p).ln_1p()).sum();
    -n_f * sigma.ln() - (1.0 + 1.0 / gamma) * sum_log
}

fn grimshaw(peaks: &[f64]) -> (f64, f64) {
    let n = peaks.len();
    let n_f = n as f64;
    let mean = peaks.iter().sum::<f64>() / n_f;
    let low = peaks.iter().copied().fold(f64::INFINITY, f64::min);
    let high = peaks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !high.is_finite() || high <= 0.0 || !mean.is_finite() {
        return (0.0, mean);
    }

    let w_fn = |x: f64| -> f64 {
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for &p in peaks {
            let xy = x * p;
            s1 += 1.0 / (1.0 + xy);
            s2 += xy.ln_1p();
        }
        (s1 / n_f) * (1.0 + s2 / n_f) - 1.0
    };

    let left = geomspace(1e-6, 0.5, 20);
    let right = geomspace(0.5, 1e-6, 20);
    let mut neg_grid = Vec::with_capacity(39);
    for &v in &left {
        neg_grid.push(-v / high);
    }
    for &v in right.iter().skip(1) {
        neg_grid.push(-(1.0 - v) / high);
    }

    let mut grids = vec![neg_grid];
    let raw_upper = 2.0 * (mean - low) / (low * low);
    let upper = raw_upper.min(1e12 / high);
    if upper.is_finite() && upper > 1e-6 / high {
        grids.push(geomspace(1e-6 / high, upper, 40));
    }

    let mut best_candidate = (0.0, mean);
    let mut best_ll = gpd_log_likelihood(peaks, best_candidate.0, best_candidate.1);

    for grid in &grids {
        let values: Vec<f64> = grid.iter().map(|&gx| w_fn(gx)).collect();
        for i in 0..grid.len().saturating_sub(1) {
            let v0 = values[i];
            let v1 = values[i + 1];
            if v0.is_finite() && v1.is_finite() && v0.signum() != v1.signum() {
                let x = brentq(&w_fn, grid[i], grid[i + 1], 2e-12, 100);
                let gamma = peaks.iter().map(|&p| (x * p).ln_1p()).sum::<f64>() / n_f;
                let sigma = gamma / x;
                let ll = gpd_log_likelihood(peaks, gamma, sigma);
                if ll > best_ll || best_ll.is_nan() {
                    best_ll = ll;
                    best_candidate = (gamma, sigma);
                }
            }
        }
    }
    best_candidate
}

#[derive(Debug, Clone)]
pub struct SpotCalibratorEngine {
    pub q: f64,
    pub num_init: usize,
    pub level: f64,
    pub depth: usize,
    pub max_peaks: usize,
    window: VecDeque<f64>,
    init_scores: Vec<f64>,
    peaks: VecDeque<f64>,
    pub num_peaks: usize,
    pub num_scores: usize,
    pub t: f64,
    pub z_q: f64,
    pub gamma: f64,
    pub sigma: f64,
}

impl Default for SpotCalibratorEngine {
    fn default() -> Self {
        Self::new(1e-4, 1000, 0.98, 0, 1000).expect("default SPOT config is valid")
    }
}

impl SpotCalibratorEngine {
    pub fn new(
        q: f64,
        num_init: usize,
        level: f64,
        depth: usize,
        max_peaks: usize,
    ) -> KernelResult<Self> {
        if !(q > 0.0 && q < 1.0 - level) {
            return Err(KernelError::InvalidArgument(
                "q must be between 0 and 1 - level.".into(),
            ));
        }
        Ok(Self {
            q,
            num_init,
            level,
            depth,
            max_peaks,
            window: VecDeque::with_capacity(depth.min(1024)),
            init_scores: Vec::new(),
            peaks: VecDeque::with_capacity(max_peaks.min(1024)),
            num_peaks: 0,
            num_scores: 0,
            t: f64::INFINITY,
            z_q: f64::INFINITY,
            gamma: 0.0,
            sigma: 0.0,
        })
    }

    #[inline]
    fn baseline(&self) -> f64 {
        if self.window.is_empty() {
            0.0
        } else {
            self.window.iter().sum::<f64>() / (self.window.len() as f64)
        }
    }

    pub fn threshold(&self) -> f64 {
        self.z_q + self.baseline()
    }

    pub fn peaks_vec(&self) -> Vec<f64> {
        self.peaks.iter().copied().collect()
    }

    fn fit_gpd(&mut self) {
        if self.peaks.is_empty() {
            return;
        }
        let peaks_vec: Vec<f64> = self.peaks.iter().copied().collect();
        let (gamma, sigma) = grimshaw(&peaks_vec);
        self.gamma = gamma;
        self.sigma = sigma;
        let ratio = self.q * (self.num_scores as f64) / (self.num_peaks as f64);
        self.z_q = if self.gamma == 0.0 {
            self.t - self.sigma * ratio.ln()
        } else {
            self.t + self.sigma / self.gamma * (ratio.powf(-self.gamma) - 1.0)
        };
    }

    fn initialize(&mut self) {
        let mut sorted = self.init_scores.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let n = sorted.len();
        self.t = if n == 1 {
            sorted[0]
        } else {
            let pos = ((n - 1) as f64) * self.level;
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            let frac = pos - (lo as f64);
            sorted[lo] * (1.0 - frac) + sorted[hi] * frac
        };
        let scores = std::mem::take(&mut self.init_scores);
        let mut cnt = 0usize;
        for s in scores {
            if s > self.t {
                if self.max_peaks > 0 {
                    if self.peaks.len() == self.max_peaks {
                        self.peaks.pop_front();
                    }
                    self.peaks.push_back(s - self.t);
                }
                cnt += 1;
            }
        }
        self.num_peaks = cnt;
        self.num_scores = n;
        self.fit_gpd();
    }

    pub fn fit_scalar(&mut self, score: f64) {
        if self.window.len() < self.depth {
            self.window.push_back(score);
            return;
        }
        let x = score - self.baseline();
        if self.t == f64::INFINITY {
            self.init_scores.push(x);
            if self.init_scores.len() == self.num_init {
                self.initialize();
            }
        } else if x > self.z_q {
            return;
        } else {
            self.num_scores += 1;
            if x > self.t {
                if self.max_peaks > 0 {
                    if self.peaks.len() == self.max_peaks {
                        self.peaks.pop_front();
                    }
                    self.peaks.push_back(x - self.t);
                }
                self.num_peaks += 1;
                self.fit_gpd();
            }
        }
        if self.depth > 0 {
            if self.window.len() == self.depth {
                self.window.pop_front();
            }
            self.window.push_back(score);
        }
    }

    pub fn transform_scalar(&self, score: f64) -> f64 {
        let excess = score - self.baseline() - self.t;
        if excess.is_nan() || excess <= 0.0 {
            return 0.0;
        }
        if self.num_peaks == 0 {
            return 1.0;
        }
        let tail = if self.gamma == 0.0 {
            (-excess / self.sigma).exp()
        } else {
            let base = 1.0 + self.gamma * excess / self.sigma;
            if base > 0.0 {
                base.powf(-1.0 / self.gamma)
            } else {
                0.0
            }
        };
        1.0 - (self.num_peaks as f64) / (self.num_scores as f64) * tail
    }

    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        let out = self.transform_scalar(score);
        self.fit_scalar(score);
        out
    }

    pub fn fit_batch(&mut self, scores: &[f64]) {
        for &s in scores {
            self.fit_scalar(s);
        }
    }

    pub fn transform_batch(&self, scores: &[f64], out: &mut [f64]) {
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = self.transform_scalar(s);
        }
    }

    pub fn fit_transform_batch(&mut self, scores: &[f64], out: &mut [f64]) {
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = self.fit_transform_scalar(s);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.q);
        w.write_usize(self.num_init);
        w.write_f64(self.level);
        w.write_usize(self.depth);
        w.write_usize(self.max_peaks);
        let win: Vec<f64> = self.window.iter().copied().collect();
        w.write_vec_f64(&win);
        w.write_vec_f64(&self.init_scores);
        let pks: Vec<f64> = self.peaks.iter().copied().collect();
        w.write_vec_f64(&pks);
        w.write_usize(self.num_peaks);
        w.write_usize(self.num_scores);
        w.write_f64(self.t);
        w.write_f64(self.z_q);
        w.write_f64(self.gamma);
        w.write_f64(self.sigma);
        w.finish(ModelTag::SpotCalibrator)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::SpotCalibrator)?;
        let q = r.read_f64()?;
        let num_init = r.read_usize()?;
        let level = r.read_f64()?;
        let depth = r.read_usize()?;
        let max_peaks = r.read_usize()?;
        let win = r.read_vec_f64(50_000_000)?;
        let init_scores = r.read_vec_f64(50_000_000)?;
        let pks = r.read_vec_f64(50_000_000)?;
        let num_peaks = r.read_usize()?;
        let num_scores = r.read_usize()?;
        let t = r.read_f64()?;
        let z_q = r.read_f64()?;
        let gamma = r.read_f64()?;
        let sigma = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            q,
            num_init,
            level,
            depth,
            max_peaks,
            window: VecDeque::from(win),
            init_scores,
            peaks: VecDeque::from(pks),
            num_peaks,
            num_scores,
            t,
            z_q,
            gamma,
            sigma,
        })
    }
}

#[derive(Debug, Clone)]
pub struct ConformalTsfmCalibratorEngine {
    pub alpha: f64,
    pub gamma: f64,
    pub window_size: usize,
    pub method: String,
    pub momentum_bw: f64,
    pub clip_alpha: bool,
    window: VecDeque<f64>,
    sorted: Vec<f64>,
    pub alpha_t: f64,
    weighted_err_sum: f64,
    weight_sum: f64,
}

impl Default for ConformalTsfmCalibratorEngine {
    fn default() -> Self {
        Self::new(0.1, 0.05, 500, "simple", 0.95, true)
            .expect("default ConformalTSFM config is valid")
    }
}

impl ConformalTsfmCalibratorEngine {
    pub fn new(
        alpha: f64,
        gamma: f64,
        window_size: usize,
        method: &str,
        momentum_bw: f64,
        clip_alpha: bool,
    ) -> KernelResult<Self> {
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(KernelError::InvalidArgument(
                "alpha must be in (0, 1).".into(),
            ));
        }
        if gamma <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "gamma must be positive.".into(),
            ));
        }
        if window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 1.".into(),
            ));
        }
        if method != "simple" && method != "momentum" {
            return Err(KernelError::InvalidArgument(format!(
                "method must be 'simple' or 'momentum', got '{method}'."
            )));
        }
        if !(momentum_bw > 0.0 && momentum_bw < 1.0) {
            return Err(KernelError::InvalidArgument(
                "momentum_bw must be in (0, 1).".into(),
            ));
        }
        Ok(Self {
            alpha,
            gamma,
            window_size,
            method: method.to_owned(),
            momentum_bw,
            clip_alpha,
            window: VecDeque::with_capacity(window_size.min(1024)),
            sorted: Vec::with_capacity(window_size.min(1024)),
            alpha_t: alpha,
            weighted_err_sum: 0.0,
            weight_sum: 0.0,
        })
    }

    pub fn threshold(&self) -> f64 {
        let n = self.sorted.len();
        if n == 0 {
            return 0.0;
        }
        let q_level = (1.0 - self.alpha_t).clamp(0.0, 1.0);
        let idx = ((q_level * (n as f64)).ceil() as isize - 1).clamp(0, (n as isize) - 1) as usize;
        self.sorted[idx]
    }

    #[inline]
    fn miscoverage(&self, score: f64, qhat: f64) -> f64 {
        if self.alpha_t >= 1.0 {
            return 1.0;
        }
        if self.alpha_t <= 0.0 {
            return 0.0;
        }
        if score > qhat { 1.0 } else { 0.0 }
    }

    fn update_alpha(&mut self, err_t: f64) {
        if self.method == "simple" {
            self.alpha_t += self.gamma * (self.alpha - err_t);
        } else {
            self.weighted_err_sum = self.momentum_bw * self.weighted_err_sum + err_t;
            self.weight_sum = self.momentum_bw * self.weight_sum + 1.0;
            let weighted_err = self.weighted_err_sum / self.weight_sum;
            self.alpha_t += self.gamma * (self.alpha - weighted_err);
        }
        if self.clip_alpha {
            self.alpha_t = self.alpha_t.clamp(0.0, 1.0);
        }
    }

    fn push_sorted(&mut self, score: f64) {
        if self.window.len() == self.window_size {
            if let Some(old) = self.window.pop_front() {
                if !old.is_nan() {
                    let pos = self.sorted.partition_point(|&v| v < old);
                    if pos < self.sorted.len() && self.sorted[pos] == old {
                        self.sorted.remove(pos);
                    }
                }
            }
        }
        self.window.push_back(score);
        if !score.is_nan() {
            let pos = self.sorted.partition_point(|&v| v < score);
            self.sorted.insert(pos, score);
        }
    }

    pub fn fit_scalar(&mut self, score: f64) {
        let qhat = self.threshold();
        let err_t = self.miscoverage(score, qhat);
        self.update_alpha(err_t);
        self.push_sorted(score);
    }

    pub fn transform_scalar(&self, score: f64) -> f64 {
        let n = self.window.len();
        if n == 0 || score.is_nan() {
            return 0.0;
        }
        (self.sorted.partition_point(|&v| v < score) as f64) / (n as f64)
    }

    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        let out = self.transform_scalar(score);
        self.fit_scalar(score);
        out
    }

    pub fn fit_batch(&mut self, scores: &[f64]) {
        for &s in scores {
            self.fit_scalar(s);
        }
    }

    pub fn transform_batch(&self, scores: &[f64], out: &mut [f64]) {
        let n = self.window.len();
        if n == 0 || self.sorted.is_empty() {
            out.fill(0.0);
            return;
        }
        let n_f = n as f64;
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = if s.is_nan() {
                0.0
            } else {
                (self.sorted.partition_point(|&v| v < s) as f64) / n_f
            };
        }
    }

    pub fn fit_transform_batch(&mut self, scores: &[f64], out: &mut [f64]) {
        for (dst, &s) in out.iter_mut().zip(scores.iter()) {
            *dst = self.fit_transform_scalar(s);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.alpha);
        w.write_f64(self.gamma);
        w.write_usize(self.window_size);
        w.write_str(&self.method);
        w.write_f64(self.momentum_bw);
        w.write_bool(self.clip_alpha);
        let win: Vec<f64> = self.window.iter().copied().collect();
        w.write_vec_f64(&win);
        w.write_vec_f64(&self.sorted);
        w.write_f64(self.alpha_t);
        w.write_f64(self.weighted_err_sum);
        w.write_f64(self.weight_sum);
        w.finish(ModelTag::ConformalTsfmCalibrator)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ConformalTsfmCalibrator)?;
        let alpha = r.read_f64()?;
        let gamma = r.read_f64()?;
        let window_size = r.read_usize()?;
        let method_bytes = r.read_bytes(1024)?;
        let method = String::from_utf8(method_bytes)
            .map_err(|_| KernelError::CorruptSnapshot("Invalid UTF-8 method".into()))?;
        let momentum_bw = r.read_f64()?;
        let clip_alpha = r.read_bool()?;
        let win = r.read_vec_f64(50_000_000)?;
        let sorted = r.read_vec_f64(50_000_000)?;
        let alpha_t = r.read_f64()?;
        let weighted_err_sum = r.read_f64()?;
        let weight_sum = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            alpha,
            gamma,
            window_size,
            method,
            momentum_bw,
            clip_alpha,
            window: VecDeque::from(win),
            sorted,
            alpha_t,
            weighted_err_sum,
            weight_sum,
        })
    }
}

#[cfg(feature = "python")]
macro_rules! impl_py_scalar_calibrator {
    ($py_name:ident, $rs_name:ident, $export:literal) => {
        impl $py_name {
            fn fit_batch_inner(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
                let arr = scores.as_array();
                if let Some(sl) = arr.as_slice() {
                    py.detach(|| self.inner.fit_batch(sl));
                } else {
                    let v: Vec<f64> = arr.iter().copied().collect();
                    py.detach(|| self.inner.fit_batch(&v));
                }
            }

            fn transform_batch_inner<'py>(
                &self,
                py: Python<'py>,
                scores: PyReadonlyArray1<'_, f64>,
            ) -> Bound<'py, PyArray1<f64>> {
                let arr = scores.as_array();
                let owned;
                let sl = if let Some(s) = arr.as_slice() {
                    s
                } else {
                    owned = arr.iter().copied().collect::<Vec<f64>>();
                    &owned
                };
                let mut out = vec![0.0f64; sl.len()];
                py.detach(|| self.inner.transform_batch(sl, &mut out));
                out.into_pyarray(py)
            }

            fn fit_transform_batch_inner<'py>(
                &mut self,
                py: Python<'py>,
                scores: PyReadonlyArray1<'_, f64>,
            ) -> Bound<'py, PyArray1<f64>> {
                let arr = scores.as_array();
                let owned;
                let sl = if let Some(s) = arr.as_slice() {
                    s
                } else {
                    owned = arr.iter().copied().collect::<Vec<f64>>();
                    &owned
                };
                let mut out = vec![0.0f64; sl.len()];
                py.detach(|| self.inner.fit_transform_batch(sl, &mut out));
                out.into_pyarray(py)
            }
        }
    };
}

#[cfg(feature = "python")]
#[pyclass(name = "GaussianTailCalibratorEngine", module = "pysad_kernels")]
pub struct PyGaussianTailCalibratorEngine {
    pub inner: GaussianTailCalibratorEngine,
}

#[cfg(feature = "python")]
impl_py_scalar_calibrator!(
    PyGaussianTailCalibratorEngine,
    GaussianTailCalibratorEngine,
    "GaussianTailCalibratorEngine"
);

#[cfg(feature = "python")]
#[pymethods]
impl PyGaussianTailCalibratorEngine {
    #[new]
    #[pyo3(signature = (window_size=None, short_window_size=10))]
    fn new(window_size: Option<usize>, short_window_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: GaussianTailCalibratorEngine::new(window_size, short_window_size)?,
        })
    }

    fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
        self.fit_batch_inner(py, scores);
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.transform_batch_inner(py, scores)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.fit_transform_batch_inner(py, scores)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: GaussianTailCalibratorEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = GaussianTailCalibratorEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "AnomalyLikelihoodCalibratorEngine", module = "pysad_kernels")]
pub struct PyAnomalyLikelihoodCalibratorEngine {
    pub inner: AnomalyLikelihoodCalibratorEngine,
}

#[cfg(feature = "python")]
impl_py_scalar_calibrator!(
    PyAnomalyLikelihoodCalibratorEngine,
    AnomalyLikelihoodCalibratorEngine,
    "AnomalyLikelihoodCalibratorEngine"
);

#[cfg(feature = "python")]
#[pymethods]
impl PyAnomalyLikelihoodCalibratorEngine {
    #[new]
    #[pyo3(signature = (learning_period=288, num_estimation_samples=100, window_size=8640, reestimation_period=100, short_window_size=10))]
    fn new(
        learning_period: usize,
        num_estimation_samples: usize,
        window_size: usize,
        reestimation_period: usize,
        short_window_size: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: AnomalyLikelihoodCalibratorEngine::new(
                learning_period,
                num_estimation_samples,
                window_size,
                reestimation_period,
                short_window_size,
            )?,
        })
    }

    #[getter]
    fn num_scores(&self) -> usize {
        self.inner.num_scores
    }

    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean
    }

    #[getter]
    fn std(&self) -> f64 {
        self.inner.std
    }

    fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
        self.fit_batch_inner(py, scores);
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.transform_batch_inner(py, scores)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.fit_transform_batch_inner(py, scores)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: AnomalyLikelihoodCalibratorEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = AnomalyLikelihoodCalibratorEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SpotCalibratorEngine", module = "pysad_kernels")]
pub struct PySpotCalibratorEngine {
    pub inner: SpotCalibratorEngine,
}

#[cfg(feature = "python")]
impl_py_scalar_calibrator!(PySpotCalibratorEngine, SpotCalibratorEngine, "SpotCalibratorEngine");

#[cfg(feature = "python")]
#[pymethods]
impl PySpotCalibratorEngine {
    #[new]
    #[pyo3(signature = (q=1e-4, num_init=1000, level=0.98, depth=0, max_peaks=1000))]
    fn new(
        q: f64,
        num_init: usize,
        level: f64,
        depth: usize,
        max_peaks: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SpotCalibratorEngine::new(q, num_init, level, depth, max_peaks)?,
        })
    }

    #[getter]
    fn t(&self) -> f64 {
        self.inner.t
    }

    #[getter]
    fn z_q(&self) -> f64 {
        self.inner.z_q
    }

    #[getter]
    fn gamma(&self) -> f64 {
        self.inner.gamma
    }

    #[getter]
    fn sigma(&self) -> f64 {
        self.inner.sigma
    }

    #[getter]
    fn num_peaks(&self) -> usize {
        self.inner.num_peaks
    }

    #[getter]
    fn num_scores(&self) -> usize {
        self.inner.num_scores
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }

    fn peaks_values(&self) -> Vec<f64> {
        self.inner.peaks_vec()
    }

    fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
        self.fit_batch_inner(py, scores);
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.transform_batch_inner(py, scores)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.fit_transform_batch_inner(py, scores)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: SpotCalibratorEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SpotCalibratorEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ConformalTsfmCalibratorEngine", module = "pysad_kernels")]
pub struct PyConformalTsfmCalibratorEngine {
    pub inner: ConformalTsfmCalibratorEngine,
}

#[cfg(feature = "python")]
impl_py_scalar_calibrator!(
    PyConformalTsfmCalibratorEngine,
    ConformalTsfmCalibratorEngine,
    "ConformalTsfmCalibratorEngine"
);

#[cfg(feature = "python")]
#[pymethods]
impl PyConformalTsfmCalibratorEngine {
    #[new]
    #[pyo3(signature = (alpha=0.1, gamma=0.05, window_size=500, method="simple", momentum_bw=0.95, clip_alpha=true))]
    fn new(
        alpha: f64,
        gamma: f64,
        window_size: usize,
        method: &str,
        momentum_bw: f64,
        clip_alpha: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ConformalTsfmCalibratorEngine::new(
                alpha,
                gamma,
                window_size,
                method,
                momentum_bw,
                clip_alpha,
            )?,
        })
    }

    #[getter]
    fn alpha_t(&self) -> f64 {
        self.inner.alpha_t
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }

    fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
        self.fit_batch_inner(py, scores);
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.transform_batch_inner(py, scores)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.fit_transform_batch_inner(py, scores)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: ConformalTsfmCalibratorEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ConformalTsfmCalibratorEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrators_parity_and_snapshot_roundtrip() {
        let mut gt = GaussianTailCalibratorEngine::new(Some(10), 1).unwrap();
        let vals = [0.1, 0.2, 0.1, 0.9];
        let mut outs = Vec::new();
        for &v in &vals {
            outs.push(gt.fit_transform_scalar(v));
        }
        assert!((outs[0] - 0.5).abs() < 1e-12);
        assert!(outs[3] > 0.95);
        let gt2 = GaussianTailCalibratorEngine::from_bytes(&gt.to_bytes()).unwrap();
        assert!((gt.transform_scalar(0.5) - gt2.transform_scalar(0.5)).abs() < 1e-12);

        let mut al = AnomalyLikelihoodCalibratorEngine::new(2, 2, 4, 2, 2).unwrap();
        assert_eq!(al.fit_transform_scalar(0.1), 0.5);
        let _ = al.fit_transform_scalar(0.1);
        let _ = al.fit_transform_scalar(0.1);
        let _ = al.fit_transform_scalar(0.1);
        assert!(al.fit_transform_scalar(0.9) > 0.99);
        let al2 = AnomalyLikelihoodCalibratorEngine::from_bytes(&al.to_bytes()).unwrap();
        assert_eq!(al.transform_scalar(0.5), al2.transform_scalar(0.5));

        let mut sp = SpotCalibratorEngine::new(0.05, 5, 0.8, 0, 100).unwrap();
        for &v in &[0.1, 0.2, 0.3, 0.4, 1.0] {
            let _ = sp.fit_transform_scalar(v);
        }
        assert!(sp.fit_transform_scalar(2.0) > 0.95);
        let sp2 = SpotCalibratorEngine::from_bytes(&sp.to_bytes()).unwrap();
        assert_eq!(sp.transform_scalar(1.5), sp2.transform_scalar(1.5));

        let mut ts = ConformalTsfmCalibratorEngine::new(0.1, 0.05, 10, "simple", 0.95, true).unwrap();
        assert_eq!(ts.fit_transform_scalar(0.1), 0.0);
        assert_eq!(ts.fit_transform_scalar(0.2), 1.0);
        let ts2 = ConformalTsfmCalibratorEngine::from_bytes(&ts.to_bytes()).unwrap();
        assert_eq!(ts.transform_scalar(0.15), ts2.transform_scalar(0.15));
    }
}
