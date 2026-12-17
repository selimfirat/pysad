use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const SMOOTHING_WINDOW: f64 = 0.05;

fn smooth_circular(values: &[f64], offset: usize) -> Vec<f64> {
    let p = values.len();
    let w = 2 * offset + 1;
    let inv_w = 1.0 / w as f64;
    let mut out = vec![0.0f64; p];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for j in 0..w {
            let idx = (i + p - (offset % p) + j) % p;
            sum += values[idx];
        }
        *slot = sum * inv_w;
    }
    out
}

#[derive(Debug, Clone)]
pub struct HoltWintersEngine {
    pub period: usize,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    pub delta: f64,
    pub window_size: usize,
    pub threshold: usize,
    pub intercept: Option<f64>,
    pub slope: f64,
    seasonal: Vec<f64>,
    deviation: Vec<f64>,
    pub num_values: usize,
    violations: VecDeque<bool>,
}

impl Default for HoltWintersEngine {
    fn default() -> Self {
        Self::new(10, 0.1, 0.0035, 0.1, 2.0, 9, 7).expect("default HoltWinters config is valid")
    }
}

impl HoltWintersEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        period: usize,
        alpha: f64,
        beta: f64,
        gamma: f64,
        delta: f64,
        window_size: usize,
        threshold: usize,
    ) -> KernelResult<Self> {
        if period < 1 {
            return Err(KernelError::InvalidArgument(
                "period must be at least 1.".into(),
            ));
        }
        for (name, val) in [("alpha", alpha), ("beta", beta), ("gamma", gamma)] {
            if !val.is_finite() || !(0.0 < val && val < 1.0) {
                return Err(KernelError::InvalidArgument(format!(
                    "{name} must be in (0, 1), got {val}."
                )));
            }
        }
        if !delta.is_finite() || delta <= 0.0 {
            return Err(KernelError::InvalidArgument(format!(
                "delta must be greater than 0, got {delta}."
            )));
        }
        if window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 1.".into(),
            ));
        }
        if threshold < 1 {
            return Err(KernelError::InvalidArgument(
                "threshold must be at least 1.".into(),
            ));
        }
        if threshold > window_size {
            return Err(KernelError::InvalidArgument(format!(
                "threshold must be at most window_size ({window_size}), got {threshold}."
            )));
        }
        let cap = window_size - 1;
        Ok(Self {
            period,
            alpha,
            beta,
            gamma,
            delta,
            window_size,
            threshold,
            intercept: None,
            slope: 0.0,
            seasonal: vec![f64::NAN; period],
            deviation: vec![f64::NAN; period],
            num_values: 0,
            violations: VecDeque::with_capacity(cap),
        })
    }

    #[inline]
    fn forecast(&self, x: f64) -> (Option<f64>, bool) {
        let k = self.num_values % self.period;
        let Some(intercept) = self.intercept else {
            return (None, false);
        };
        let seasonal = self.seasonal[k];
        if seasonal.is_nan() {
            return (None, false);
        }
        let forecast = intercept + self.slope + seasonal;
        let deviation = self.deviation[k];
        let violation = (x - forecast).abs() > self.delta * deviation;
        (Some(forecast), violation)
    }

    pub fn fit_scalar(&mut self, x: f64) -> KernelResult<()> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "HoltWinters does not accept NaN inputs",
            ));
        }
        let intercept_val = match self.intercept {
            Some(v) => v,
            None => {
                self.intercept = Some(x);
                x
            }
        };
        let (forecast, violation) = self.forecast(x);
        let k = self.num_values % self.period;
        match forecast {
            None => {
                self.seasonal[k] = x - intercept_val;
            }
            Some(fc) => {
                let previous = intercept_val;
                let new_intercept =
                    self.alpha * (x - self.seasonal[k]) + (1.0 - self.alpha) * (previous + self.slope);
                self.intercept = Some(new_intercept);
                self.slope = self.beta * (new_intercept - previous) + (1.0 - self.beta) * self.slope;
                self.seasonal[k] =
                    self.gamma * (x - new_intercept) + (1.0 - self.gamma) * self.seasonal[k];
                let err = (x - fc).abs();
                if self.deviation[k].is_nan() {
                    self.deviation[k] = err;
                } else {
                    self.deviation[k] = self.gamma * err + (1.0 - self.gamma) * self.deviation[k];
                }
            }
        }

        let cap = self.window_size - 1;
        if cap > 0 {
            if self.violations.len() == cap {
                self.violations.pop_front();
            }
            self.violations.push_back(violation);
        }
        self.num_values += 1;
        let offset = (SMOOTHING_WINDOW / 2.0 * self.period as f64) as usize;
        if offset > 0 && self.num_values % self.period == 0 {
            self.seasonal = smooth_circular(&self.seasonal, offset);
            if self.deviation.iter().all(|v| !v.is_nan()) {
                self.deviation = smooth_circular(&self.deviation, offset);
            }
        }
        Ok(())
    }

    pub fn score_scalar(&self, x: f64) -> KernelResult<f64> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "HoltWinters does not accept NaN inputs",
            ));
        }
        let (_, violation) = self.forecast(x);
        let past_violations = self.violations.iter().filter(|&&b| b).count();
        let num_violations = past_violations + usize::from(violation);
        Ok(if num_violations >= self.threshold {
            num_violations as f64
        } else {
            0.0
        })
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, x: f64) -> KernelResult<f64> {
        let score = self.score_scalar(x)?;
        self.fit_scalar(x)?;
        Ok(score)
    }

    pub fn seasonal_slice(&self) -> &[f64] {
        &self.seasonal
    }

    pub fn deviation_slice(&self) -> &[f64] {
        &self.deviation
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.period);
        w.write_f64(self.alpha);
        w.write_f64(self.beta);
        w.write_f64(self.gamma);
        w.write_f64(self.delta);
        w.write_usize(self.window_size);
        w.write_usize(self.threshold);
        w.write_option_f64(self.intercept);
        w.write_f64(self.slope);
        w.write_vec_f64(&self.seasonal);
        w.write_vec_f64(&self.deviation);
        w.write_usize(self.num_values);
        let viol_u8: Vec<u8> = self.violations.iter().map(|&b| u8::from(b)).collect();
        w.write_bytes(&viol_u8);
        w.finish(ModelTag::HoltWinters)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::HoltWinters)?;
        let period = r.read_usize()?;
        let alpha = r.read_f64()?;
        let beta = r.read_f64()?;
        let gamma = r.read_f64()?;
        let delta = r.read_f64()?;
        let window_size = r.read_usize()?;
        let threshold = r.read_usize()?;
        let intercept = r.read_option_f64()?;
        let slope = r.read_f64()?;
        let seasonal = r.read_vec_f64(1_000_000)?;
        let deviation = r.read_vec_f64(1_000_000)?;
        let num_values = r.read_usize()?;
        let viol_bytes = r.read_bytes(1_000_000)?;
        r.finish()?;

        let mut eng = Self::new(period, alpha, beta, gamma, delta, window_size, threshold)?;
        if seasonal.len() != eng.period
            || deviation.len() != eng.period
            || viol_bytes.len() > eng.window_size - 1
        {
            return Err(KernelError::CorruptSnapshot(
                "Invalid HoltWinters snapshot state".into(),
            ));
        }
        eng.intercept = intercept;
        eng.slope = slope;
        eng.seasonal = seasonal;
        eng.deviation = deviation;
        eng.num_values = num_values;
        eng.violations.extend(viol_bytes.into_iter().map(|b| b != 0));
        Ok(eng)
    }
}

impl StreamingDetector for HoltWintersEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "HoltWinters expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "HoltWinters expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "HoltWinters expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "HoltWintersEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyHoltWintersEngine {
    pub(crate) inner: HoltWintersEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyHoltWintersEngine {
    #[new]
    #[pyo3(signature = (period=10, alpha=0.1, beta=0.0035, gamma=0.1, delta=2.0, window_size=9, threshold=7))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        period: usize,
        alpha: f64,
        beta: f64,
        gamma: f64,
        delta: f64,
        window_size: usize,
        threshold: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: HoltWintersEngine::new(
                period,
                alpha,
                beta,
                gamma,
                delta,
                window_size,
                threshold,
            )?,
        })
    }

    #[getter]
    fn intercept(&self) -> Option<f64> {
        self.inner.intercept
    }

    #[getter]
    fn slope(&self) -> f64 {
        self.inner.slope
    }

    fn seasonal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.seasonal_slice())
    }

    fn deviation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.deviation_slice())
    }

    fn fit_scalar(&mut self, value: f64) -> PyResult<()> {
        Ok(self.inner.fit_scalar(value)?)
    }

    fn score_scalar(&self, value: f64) -> PyResult<f64> {
        Ok(self.inner.score_scalar(value)?)
    }

    fn fit_score_scalar(&mut self, value: f64) -> PyResult<f64> {
        Ok(self.inner.fit_score_scalar(value)?)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "HoltWinters")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "HoltWinters")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "HoltWinters")
    }

    fn fit_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_batch_f64(py, x, |sl, n, d| self.inner.fit_batch(sl, n, d))
    }

    fn score_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f64(&self.inner, py, x)
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f64(&mut self.inner, py, x)
    }

    fn score_batch_f32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f32(&self.inner, py, x)
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: HoltWintersEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = HoltWintersEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holt_winters_discrimination_and_snapshot() {
        let mut eng = HoltWintersEngine::new(8, 0.1, 0.0035, 0.1, 2.0, 2, 1).unwrap();
        for i in 0..32 {
            let v = (2.0 * std::f64::consts::PI * (i % 8) as f64 / 8.0).sin();
            let s = eng.fit_score_scalar(v).unwrap();
            assert!(s.is_finite());
        }
        assert_eq!(eng.score_scalar(0.0).unwrap(), 0.0);
        assert!(eng.score_scalar(10.0).unwrap() >= 1.0);

        let snap = eng.to_bytes();
        let restored = HoltWintersEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(10.0).unwrap(), restored.score_scalar(10.0).unwrap());
    }
}
