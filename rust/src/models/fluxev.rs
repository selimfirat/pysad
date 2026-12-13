use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct FluxEvEngine {
    pub window_size: usize,
    pub period: Option<usize>,
    pub num_periods: usize,
    pub drift: usize,
    pub calibration_size: usize,
    pub alpha: f64,
    pub risk: f64,
    weights: Vec<f64>,
    values: VecDeque<f64>,
    errors: VecDeque<f64>,
    fluctuations: Vec<f64>,
    lags: Vec<usize>,
    warmup: usize,
    calibration: Vec<f64>,
    count: usize,
    num_normal: usize,
    num_peaks: usize,
    peak_mean: f64,
    peak_m2: f64,
    initial_threshold: f64,
    pub threshold: f64,
}

impl FluxEvEngine {
    pub fn new(
        window_size: usize,
        period: Option<usize>,
        num_periods: usize,
        drift: usize,
        calibration_size: usize,
        alpha: f64,
        risk: f64,
    ) -> KernelResult<Self> {
        if window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 1.".into(),
            ));
        }
        if let Some(p) = period {
            if num_periods < 2 || drift >= p {
                return Err(KernelError::InvalidArgument(
                    "num_periods must be at least 2 and 0 <= drift < period.".into(),
                ));
            }
        }
        if alpha <= 0.0 || alpha > 1.0 || risk <= 0.0 || risk >= 0.02 || alpha.is_nan() || risk.is_nan() {
            return Err(KernelError::InvalidArgument(
                "alpha must be in (0, 1] and risk must be in (0, 0.02).".into(),
            ));
        }
        if calibration_size < 1 {
            return Err(KernelError::InvalidArgument(
                "calibration_size must be >= 1.".into(),
            ));
        }
        let mut weights = Vec::with_capacity(window_size);
        let mut wsum = 0.0f64;
        for k in (0..window_size).rev() {
            let w = (1.0 - alpha).powi(k as i32);
            weights.push(w);
            wsum += w;
        }
        for w in &mut weights {
            *w /= wsum;
        }

        let mut warmup = 2 * window_size;
        let mut fluctuations = Vec::new();
        let mut lags = Vec::new();
        if let Some(p) = period {
            let fsize = p * (num_periods - 1) + drift;
            fluctuations = vec![f64::NAN; fsize];
            lags.reserve((num_periods - 1) * (2 * drift + 1));
            for per in 1..num_periods {
                let base = per * p;
                for d_off in -(drift as isize)..=(drift as isize) {
                    lags.push((base as isize + d_off) as usize);
                }
            }
            warmup += fsize;
        }

        Ok(Self {
            window_size,
            period,
            num_periods,
            drift,
            calibration_size,
            alpha,
            risk,
            weights,
            values: VecDeque::with_capacity(window_size),
            errors: VecDeque::with_capacity(window_size),
            fluctuations,
            lags,
            warmup,
            calibration: Vec::new(),
            count: 0,
            num_normal: 0,
            num_peaks: 0,
            peak_mean: 0.0,
            peak_m2: 0.0,
            initial_threshold: 0.0,
            threshold: f64::INFINITY,
        })
    }

    #[inline]
    fn deque_std(q: &VecDeque<f64>, extra: Option<f64>) -> f64 {
        let extra_cnt = usize::from(extra.is_some());
        let n = q.len() + extra_cnt;
        if n == 0 {
            return 0.0;
        }
        let mut sum = extra.unwrap_or(0.0);
        for &v in q {
            sum += v;
        }
        let mean = sum / (n as f64);
        let mut sq = if let Some(ev) = extra {
            let d = ev - mean;
            d * d
        } else {
            0.0
        };
        for &v in q {
            let d = v - mean;
            sq += d * d;
        }
        (sq / (n as f64)).sqrt()
    }

    #[inline]
    fn features(&self, x: f64) -> (f64, f64, f64) {
        if self.count < self.window_size {
            return (0.0, 0.0, 0.0);
        }
        let mut pred = 0.0f64;
        for (&v, &w) in self.values.iter().zip(self.weights.iter()) {
            pred += v * w;
        }
        let error = x - pred;
        if self.count < 2 * self.window_size {
            return (error, 0.0, 0.0);
        }
        let std_with = Self::deque_std(&self.errors, Some(error));
        let std_without = Self::deque_std(&self.errors, None);
        let fluctuation = (std_with - std_without).max(0.0);
        if self.count < self.warmup {
            return (error, fluctuation, 0.0);
        }
        if self.period.is_none() {
            return (error, fluctuation, fluctuation);
        }
        let fsize = self.fluctuations.len();
        let mut baseline = 0.0f64;
        for &lag in &self.lags {
            let slot = (self.count as isize - lag as isize).rem_euclid(fsize as isize) as usize;
            let v = self.fluctuations[slot];
            if !v.is_nan() && v > baseline {
                baseline = v;
            }
        }
        (error, fluctuation, (fluctuation - baseline).max(0.0))
    }

    #[inline]
    fn add_peak(&mut self, peak: f64) {
        self.num_peaks += 1;
        let delta = peak - self.peak_mean;
        self.peak_mean += delta / (self.num_peaks as f64);
        self.peak_m2 += delta * (peak - self.peak_mean);
    }

    fn update_threshold(&mut self) {
        self.threshold = self.initial_threshold;
        if self.num_peaks == 0 {
            return;
        }
        let mean = self.peak_mean;
        let variance = if self.num_peaks > 1 {
            self.peak_m2 / ((self.num_peaks - 1) as f64)
        } else {
            0.0
        };
        let (shape, scale) = if variance > 0.0 {
            let ratio = mean * mean / variance;
            ((1.0 - ratio) / 2.0, mean * (1.0 + ratio) / 2.0)
        } else {
            (0.0, mean)
        };
        let log_ratio = ((self.num_normal as f64) * self.risk / (self.num_peaks as f64)).ln();
        if log_ratio >= 0.0 {
            return;
        }
        let excess = if shape.abs() < 1e-8 {
            -scale * log_ratio
        } else {
            scale * (-shape * log_ratio).exp_m1() / shape
        };
        self.threshold += excess.max(0.0);
    }

    fn fit_threshold(&mut self, score: f64) {
        if self.count < self.warmup {
            return;
        }
        if self.num_normal == 0 {
            self.calibration.push(score);
            if self.calibration.len() < self.calibration_size {
                return;
            }
            let mut sorted = self.calibration.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let pos = 0.98 * ((sorted.len() - 1) as f64);
            let lo = pos.floor() as usize;
            let hi = pos.ceil() as usize;
            let frac = pos - (lo as f64);
            self.initial_threshold = sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
            self.num_normal = self.calibration_size;
            let cal = std::mem::take(&mut self.calibration);
            for value in cal {
                if value > self.initial_threshold {
                    self.add_peak(value - self.initial_threshold);
                }
            }
            self.update_threshold();
            return;
        }
        if score > self.threshold {
            return;
        }
        self.num_normal += 1;
        if score > self.initial_threshold {
            self.add_peak(score - self.initial_threshold);
            self.update_threshold();
        }
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, x: f64) -> f64 {
        let (error, fluctuation, score) = self.features(x);
        let alarm = score > self.threshold;
        self.fit_threshold(score);
        if self.values.len() == self.window_size {
            self.values.pop_front();
        }
        self.values.push_back(x);
        if self.count >= self.window_size {
            if self.errors.len() == self.window_size {
                self.errors.pop_front();
            }
            self.errors.push_back(error);
        }
        if self.period.is_some() && self.count >= 2 * self.window_size {
            let fsize = self.fluctuations.len();
            let slot = self.count % fsize;
            self.fluctuations[slot] = if alarm { f64::NAN } else { fluctuation };
        }
        self.count += 1;
        score
    }

    #[inline]
    pub fn fit_scalar(&mut self, x: f64) {
        let _ = self.fit_score_scalar(x);
    }

    #[inline]
    pub fn score_scalar(&self, x: f64) -> f64 {
        self.features(x).2
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        match self.period {
            Some(p) => {
                w.write_bool(true);
                w.write_usize(p);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.num_periods);
        w.write_usize(self.drift);
        w.write_usize(self.calibration_size);
        w.write_f64(self.alpha);
        w.write_f64(self.risk);
        let v: Vec<f64> = self.values.iter().copied().collect();
        let e: Vec<f64> = self.errors.iter().copied().collect();
        w.write_vec_f64(&v);
        w.write_vec_f64(&e);
        w.write_vec_f64(&self.fluctuations);
        w.write_vec_f64(&self.calibration);
        w.write_usize(self.count);
        w.write_usize(self.num_normal);
        w.write_usize(self.num_peaks);
        w.write_f64(self.peak_mean);
        w.write_f64(self.peak_m2);
        w.write_f64(self.initial_threshold);
        w.write_f64(self.threshold);
        w.finish(ModelTag::FluxEv)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::FluxEv)?;
        let window_size = r.read_usize()?;
        let period = if r.read_bool()? {
            Some(r.read_usize()?)
        } else {
            None
        };
        let num_periods = r.read_usize()?;
        let drift = r.read_usize()?;
        let calibration_size = r.read_usize()?;
        let alpha = r.read_f64()?;
        let risk = r.read_f64()?;
        let v = r.read_vec_f64(10_000_000)?;
        let e = r.read_vec_f64(10_000_000)?;
        let fluctuations = r.read_vec_f64(50_000_000)?;
        let calibration = r.read_vec_f64(50_000_000)?;
        let count = r.read_usize()?;
        let num_normal = r.read_usize()?;
        let num_peaks = r.read_usize()?;
        let peak_mean = r.read_f64()?;
        let peak_m2 = r.read_f64()?;
        let initial_threshold = r.read_f64()?;
        let threshold = r.read_f64()?;
        r.finish()?;
        let mut eng = Self::new(
            window_size,
            period,
            num_periods,
            drift,
            calibration_size,
            alpha,
            risk,
        )?;
        eng.values = VecDeque::from(v);
        eng.errors = VecDeque::from(e);
        eng.fluctuations = fluctuations;
        eng.calibration = calibration;
        eng.count = count;
        eng.num_normal = num_normal;
        eng.num_peaks = num_peaks;
        eng.peak_mean = peak_mean;
        eng.peak_m2 = peak_m2;
        eng.initial_threshold = initial_threshold;
        eng.threshold = threshold;
        Ok(eng)
    }
}

impl StreamingDetector for FluxEvEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "FluxEV expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "FluxEV expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.score_scalar(x[0]))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "FluxEV expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.fit_score_scalar(x[0]))
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if d != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "FluxEV expects 1 feature, got {d}"
            )));
        }
        for i in 0..n {
            out[i] = self.fit_score_scalar(x[i]);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "FluxEvEngine", module = "pysad_kernels")]
pub struct PyFluxEvEngine {
    pub inner: FluxEvEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyFluxEvEngine {
    #[new]
    #[pyo3(signature = (window_size=10, period=Some(24), num_periods=7, drift=2, calibration_size=1000, alpha=0.2, risk=0.001))]
    fn new(
        window_size: usize,
        period: Option<usize>,
        num_periods: usize,
        drift: usize,
        calibration_size: usize,
        alpha: f64,
        risk: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: FluxEvEngine::new(
                window_size,
                period,
                num_periods,
                drift,
                calibration_size,
                alpha,
                risk,
            )?,
        })
    }

    fn fit_scalar(&mut self, x: f64) {
        self.inner.fit_scalar(x);
    }

    fn score_scalar(&self, x: f64) -> f64 {
        self.inner.score_scalar(x)
    }

    fn fit_score_scalar(&mut self, x: f64) -> f64 {
        self.inner.fit_score_scalar(x)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("FluxEV expects 1 feature".into()).into());
        }
        self.inner.fit_scalar(arr[0]);
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("FluxEV expects 1 feature".into()).into());
        }
        Ok(self.inner.score_scalar(arr[0]))
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("FluxEV expects 1 feature".into()).into());
        }
        Ok(self.inner.fit_score_scalar(arr[0]))
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n];
        py.detach(|| self.inner.fit_score_batch(sl, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: FluxEvEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = FluxEvEngine::from_bytes(state)?;
        Ok(())
    }
}
