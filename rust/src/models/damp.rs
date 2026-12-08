use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

/// Exact port of `matrix_profile._nearest_distance(series, query)` matching STUMPY's `egress` rule.
pub fn nearest_distance(series: &[f64], query: &[f64]) -> f64 {
    let m = query.len();
    if series.len() < m {
        return 0.0;
    }
    let m_f = m as f64;
    let q_mean = query.iter().sum::<f64>() / m_f;
    let mut q_min = f64::INFINITY;
    let mut q_max = f64::NEG_INFINITY;
    let mut q_var_sum = 0.0f64;
    let mut q_centered = vec![0.0f64; m];
    for (i, &qv) in query.iter().enumerate() {
        if qv < q_min {
            q_min = qv;
        }
        if qv > q_max {
            q_max = qv;
        }
        let qc = qv - q_mean;
        q_centered[i] = qc;
        q_var_sum += qc * qc;
    }
    let q_std = (q_var_sum / m_f).sqrt();
    let q_const = (q_max == q_min) || (q_std == 0.0);

    // Precompute shifted series variance + min/max via sliding blocks or direct per-window pass.
    // Using O(N) prefix sums for mean/sq + shifted series dot with q_centered gives exact stability.
    let n = series.len();
    let num_windows = n - m + 1;
    let mut best_sq = f64::INFINITY;

    // Pre-shift series by q_mean to avoid catastrophic cancellation, just like matrix_profile.py.
    for start in 0..num_windows {
        let w = &series[start..start + m];
        let mut s_min = f64::INFINITY;
        let mut s_max = f64::NEG_INFINITY;
        let mut w_sum = 0.0f64;
        let mut dot = 0.0f64;
        for j in 0..m {
            let v = w[j];
            if v < s_min {
                s_min = v;
            }
            if v > s_max {
                s_max = v;
            }
            w_sum += v;
            dot += (v - q_mean) * q_centered[j];
        }
        let w_mean = w_sum / m_f;
        let mut w_var_sum = 0.0f64;
        for &v in w {
            let d = v - w_mean;
            w_var_sum += d * d;
        }
        let w_std = (w_var_sum / m_f).sqrt();
        let w_const = (s_max == s_min) || (w_std == 0.0);

        let sq = if w_const && q_const {
            0.0
        } else if w_const || q_const {
            m_f
        } else {
            let corr = dot / (m_f * w_std * q_std);
            let clamped = if corr.is_finite() { corr.min(1.0) } else { 0.0 };
            2.0 * m_f * (1.0 - clamped)
        };
        if sq < best_sq {
            best_sq = sq;
        }
    }
    best_sq.max(0.0).sqrt()
}

#[derive(Debug, Clone, Default)]
pub struct DampEngine {
    pub window_length: usize,
    pub history_size: usize,
    pub probationary_period: usize,
    pub initial_prefix: usize,
    cap: usize,
    /// Doubled ring buffer `[cap | cap]` so any slice of up to `cap` items is contiguous in memory!
    buf: Vec<f64>,
    head: usize,
    num_values: usize,
    pub best_so_far: f64,
}

impl DampEngine {
    pub fn new(
        window_length: usize,
        history_size: usize,
        probationary_period: Option<usize>,
    ) -> KernelResult<Self> {
        if window_length < 2 {
            return Err(KernelError::InvalidArgument(
                "window_length must be >= 2".into(),
            ));
        }
        if history_size < window_length - 1 {
            return Err(KernelError::InvalidArgument(
                "history_size must be >= window_length - 1".into(),
            ));
        }
        let prob = probationary_period.unwrap_or(4 * window_length);
        if prob < 2 * window_length - 2 {
            return Err(KernelError::InvalidArgument(
                "probationary_period must be >= 2 * window_length - 2".into(),
            ));
        }
        let bit_len = (usize::BITS - (window_length - 1).leading_zeros()) as usize;
        let initial_prefix = 1usize << bit_len;
        let cap = history_size + window_length - 1;
        Ok(Self {
            window_length,
            history_size,
            probationary_period: prob,
            initial_prefix,
            cap,
            buf: vec![0.0f64; 2 * cap],
            head: 0,
            num_values: 0,
            best_so_far: 0.0,
        })
    }

    #[inline]
    fn active_history(&self) -> &[f64] {
        let n = self.num_values.min(self.cap);
        let start = if self.num_values < self.cap {
            0
        } else {
            self.head
        };
        &self.buf[start..start + n]
    }

    #[inline]
    fn push_value(&mut self, value: f64) {
        if self.num_values < self.cap {
            let idx = self.num_values;
            self.buf[idx] = value;
            self.buf[idx + self.cap] = value;
        } else {
            let idx = self.head;
            self.buf[idx] = value;
            self.buf[idx + self.cap] = value;
            self.head = (self.head + 1) % self.cap;
        }
        self.num_values += 1;
    }

    pub fn backward_processing(&self, value: f64) -> f64 {
        if self.num_values < self.probationary_period {
            return 0.0;
        }
        let hist = self.active_history();
        let n = hist.len();
        let end = n + 2 - self.window_length;
        let mut query = Vec::with_capacity(self.window_length);
        query.extend_from_slice(&hist[end - 1..n]);
        query.push(value);

        let mut prefix = self.initial_prefix;
        while end > prefix {
            let distance = nearest_distance(&hist[end - prefix..end], &query);
            if distance < self.best_so_far {
                return distance;
            }
            prefix *= 2;
        }
        nearest_distance(&hist[..end], &query)
    }

    #[inline]
    pub fn fit_scalar(&mut self, value: f64) {
        let score = self.backward_processing(value);
        if score > self.best_so_far {
            self.best_so_far = score;
        }
        self.push_value(value);
    }

    #[inline]
    pub fn score_scalar(&self, value: f64) -> f64 {
        self.backward_processing(value)
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, value: f64) -> f64 {
        let score = self.backward_processing(value);
        if score > self.best_so_far {
            self.best_so_far = score;
        }
        self.push_value(value);
        score
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_length);
        w.write_usize(self.history_size);
        w.write_usize(self.probationary_period);
        w.write_usize(self.cap);
        w.write_usize(self.head);
        w.write_usize(self.num_values);
        w.write_f64(self.best_so_far);
        w.write_vec_f64(&self.buf);
        w.finish(ModelTag::Damp)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Damp)?;
        let window_length = r.read_usize()?;
        let history_size = r.read_usize()?;
        let probationary_period = r.read_usize()?;
        let cap = r.read_usize()?;
        let head = r.read_usize()?;
        let num_values = r.read_usize()?;
        let best_so_far = r.read_f64()?;
        let buf = r.read_vec_f64(100_000_000)?;
        r.finish()?;
        let mut eng = Self::new(window_length, history_size, Some(probationary_period))?;
        if cap != eng.cap || buf.len() != 2 * cap {
            return Err(KernelError::CorruptSnapshot("Invalid DAMP buffer shape".into()));
        }
        eng.head = head;
        eng.num_values = num_values;
        eng.best_so_far = best_so_far;
        eng.buf = buf;
        Ok(eng)
    }
}

impl StreamingDetector for DampEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "DAMP expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "DAMP expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.score_scalar(x[0]))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "DAMP expects 1 feature, got {}",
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
                "DAMP expects 1 feature, got {d}"
            )));
        }
        for i in 0..n {
            out[i] = self.fit_score_scalar(x[i]);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "DampEngine", module = "pysad_kernels")]
pub struct PyDampEngine {
    pub inner: DampEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyDampEngine {
    #[new]
    #[pyo3(signature = (window_length=10, history_size=10000, probationary_period=None))]
    fn new(
        window_length: usize,
        history_size: usize,
        probationary_period: Option<usize>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: DampEngine::new(window_length, history_size, probationary_period)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("DAMP expects 1 feature".into()).into());
        }
        self.inner.fit_scalar(arr[0]);
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("DAMP expects 1 feature".into()).into());
        }
        Ok(self.inner.score_scalar(arr[0]))
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("DAMP expects 1 feature".into()).into());
        }
        Ok(self.inner.fit_score_scalar(arr[0]))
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

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let slice = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n];
        py.detach(|| self.inner.fit_score_batch(slice, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
    }

    #[getter]
    fn best_so_far(&self) -> f64 {
        self.inner.best_so_far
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
            inner: DampEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = DampEngine::from_bytes(state)?;
        Ok(())
    }
}
