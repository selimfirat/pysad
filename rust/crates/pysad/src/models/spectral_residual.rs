use std::fmt;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const EPS: f64 = 1e-8;

#[derive(Clone)]
pub struct SpectralResidualEngine {
    pub window_size: usize,
    pub filter_size: usize,
    pub num_average_points: usize,
    pub num_estimated_points: usize,
    pub num_gradient_points: usize,
    /// Doubled ring buffer of capacity `window_size - 1` for contiguous history slice.
    buf: Vec<f64>,
    head: usize,
    pub num_values: usize,
    fft_fwd: Arc<dyn Fft<f64>>,
    fft_inv: Arc<dyn Fft<f64>>,
}

impl fmt::Debug for SpectralResidualEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpectralResidualEngine")
            .field("window_size", &self.window_size)
            .field("filter_size", &self.filter_size)
            .field("num_average_points", &self.num_average_points)
            .field("num_estimated_points", &self.num_estimated_points)
            .field("num_gradient_points", &self.num_gradient_points)
            .field("num_values", &self.num_values)
            .finish()
    }
}

impl Default for SpectralResidualEngine {
    fn default() -> Self {
        Self::new(64, 3, 21, 5, 5).expect("default SpectralResidual config is valid")
    }
}

impl SpectralResidualEngine {
    pub fn new(
        window_size: usize,
        filter_size: usize,
        num_average_points: usize,
        num_estimated_points: usize,
        num_gradient_points: usize,
    ) -> KernelResult<Self> {
        if filter_size < 1 {
            return Err(KernelError::InvalidArgument(
                "filter_size must be at least 1.".into(),
            ));
        }
        if num_average_points < 1 {
            return Err(KernelError::InvalidArgument(
                "num_average_points must be at least 1.".into(),
            ));
        }
        if num_estimated_points < 1 {
            return Err(KernelError::InvalidArgument(
                "num_estimated_points must be at least 1.".into(),
            ));
        }
        if num_gradient_points < 1 {
            return Err(KernelError::InvalidArgument(
                "num_gradient_points must be at least 1.".into(),
            ));
        }
        let min_win = num_gradient_points.max(num_average_points) + 1;
        if window_size < min_win {
            return Err(KernelError::InvalidArgument(format!(
                "window_size must be at least {min_win}, got {window_size}."
            )));
        }

        let cap = window_size - 1;
        let total_len = window_size + num_estimated_points;
        let mut planner = FftPlanner::<f64>::new();
        let fft_fwd = planner.plan_fft_forward(total_len);
        let fft_inv = planner.plan_fft_inverse(total_len);

        Ok(Self {
            window_size,
            filter_size,
            num_average_points,
            num_estimated_points,
            num_gradient_points,
            buf: vec![0.0; 2 * cap],
            head: 0,
            num_values: 0,
            fft_fwd,
            fft_inv,
        })
    }

    #[inline]
    fn history_slice(&self) -> &[f64] {
        let cap = self.window_size - 1;
        let start = if self.num_values < cap { 0 } else { self.head };
        &self.buf[start..start + self.num_values]
    }

    #[inline]
    pub fn fit_scalar(&mut self, value: f64) -> KernelResult<()> {
        if value.is_nan() {
            return Err(KernelError::NanInput(
                "SpectralResidual does not accept NaN inputs",
            ));
        }
        let cap = self.window_size - 1;
        if self.num_values < cap {
            self.buf[self.num_values] = value;
            self.buf[cap + self.num_values] = value;
            self.num_values += 1;
            self.head = self.num_values % cap;
        } else {
            self.buf[self.head] = value;
            self.buf[cap + self.head] = value;
            self.head = (self.head + 1) % cap;
        }
        Ok(())
    }

    pub fn score_scalar(&self, value: f64) -> KernelResult<f64> {
        if value.is_nan() {
            return Err(KernelError::NanInput(
                "SpectralResidual does not accept NaN inputs",
            ));
        }
        let n = self.window_size;
        let cap = n - 1;
        if self.num_values < cap {
            return Ok(0.0);
        }

        let total_len = n + self.num_estimated_points;
        let mut spectrum = Vec::with_capacity(total_len);
        for &v in self.history_slice() {
            spectrum.push(Complex::new(v, 0.0));
        }
        spectrum.push(Complex::new(value, 0.0));

        let m = self.num_gradient_points;
        let mut grad_sum = 0.0f64;
        for i in 1..=m {
            grad_sum += (value - spectrum[n - 1 - i].re) / i as f64;
        }
        let gradient = grad_sum / m as f64;
        let est = spectrum[n - m].re + (m as f64) * gradient;
        spectrum.resize(total_len, Complex::new(est, 0.0));

        self.fft_fwd.process(&mut spectrum);

        let mut amplitudes = Vec::with_capacity(total_len);
        let mut log_amplitudes = Vec::with_capacity(total_len);
        for &c in &spectrum {
            let amp = c.norm();
            amplitudes.push(amp);
            log_amplitudes.push(if amp > EPS { amp.ln() } else { 0.0 });
        }

        let mut running_sum = 0.0f64;
        for (idx, c) in spectrum.iter_mut().enumerate() {
            running_sum += log_amplitudes[idx];
            if idx >= self.filter_size {
                running_sum -= log_amplitudes[idx - self.filter_size];
            }
            let denom = (idx + 1).min(self.filter_size) as f64;
            let avg = running_sum / denom;
            let amp = amplitudes[idx];
            if amp > EPS {
                let scale = (log_amplitudes[idx] - avg).exp() / amp;
                *c *= scale;
            } else {
                *c = Complex::new(0.0, 0.0);
            }
        }

        self.fft_inv.process(&mut spectrum);
        let inv_scale = 1.0 / total_len as f64;

        let mut preceding_sum = 0.0f64;
        let start = n - 1 - self.num_average_points;
        for c in &spectrum[start..n - 1] {
            preceding_sum += c.norm() * inv_scale;
        }
        let preceding = preceding_sum / self.num_average_points as f64;
        let current = spectrum[n - 1].norm() * inv_scale;
        Ok((current - preceding) / preceding.max(EPS))
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, value: f64) -> KernelResult<f64> {
        let score = self.score_scalar(value)?;
        self.fit_scalar(value)?;
        Ok(score)
    }

    pub fn values_vec(&self) -> Vec<f64> {
        let cap = self.window_size - 1;
        let mut out = vec![0.0; cap];
        let hist = self.history_slice();
        out[..hist.len()].copy_from_slice(hist);
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_usize(self.filter_size);
        w.write_usize(self.num_average_points);
        w.write_usize(self.num_estimated_points);
        w.write_usize(self.num_gradient_points);
        w.write_usize(self.head);
        w.write_usize(self.num_values);
        w.write_vec_f64(&self.buf);
        w.finish(ModelTag::SpectralResidual)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::SpectralResidual)?;
        let window_size = r.read_usize()?;
        let filter_size = r.read_usize()?;
        let num_average_points = r.read_usize()?;
        let num_estimated_points = r.read_usize()?;
        let num_gradient_points = r.read_usize()?;
        let head = r.read_usize()?;
        let num_values = r.read_usize()?;
        let buf = r.read_vec_f64(10_000_000)?;
        r.finish()?;

        let mut eng = Self::new(
            window_size,
            filter_size,
            num_average_points,
            num_estimated_points,
            num_gradient_points,
        )?;
        let cap = eng.window_size - 1;
        if buf.len() != 2 * cap || num_values > cap || head >= cap {
            return Err(KernelError::CorruptSnapshot(
                "Invalid SpectralResidual snapshot state".into(),
            ));
        }
        eng.head = head;
        eng.num_values = num_values;
        eng.buf = buf;
        Ok(eng)
    }
}

impl StreamingDetector for SpectralResidualEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SpectralResidual expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SpectralResidual expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SpectralResidual expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SpectralResidualEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PySpectralResidualEngine {
    pub(crate) inner: SpectralResidualEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySpectralResidualEngine {
    #[new]
    #[pyo3(signature = (window_size=64, filter_size=3, num_average_points=21, num_estimated_points=5, num_gradient_points=5))]
    fn new(
        window_size: usize,
        filter_size: usize,
        num_average_points: usize,
        num_estimated_points: usize,
        num_gradient_points: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SpectralResidualEngine::new(
                window_size,
                filter_size,
                num_average_points,
                num_estimated_points,
                num_gradient_points,
            )?,
        })
    }

    #[getter]
    fn num_values(&self) -> usize {
        self.inner.num_values
    }

    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.values_vec())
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "SpectralResidual")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "SpectralResidual")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "SpectralResidual")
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
            inner: SpectralResidualEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SpectralResidualEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rng::Mt19937;

    #[test]
    fn spectral_residual_discrimination_and_snapshot() {
        let mut eng = SpectralResidualEngine::new(32, 3, 8, 5, 4).unwrap();
        let mut rng = Mt19937::from_seed(5);
        for _ in 0..32 {
            let s = eng.fit_score_partial(&[rng.standard_normal() * 0.1]).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_scalar(0.0).unwrap();
        let s_anom = eng.score_scalar(5.0).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = SpectralResidualEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(1.5).unwrap(), restored.score_scalar(1.5).unwrap());
    }
}
