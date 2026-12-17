use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::damp::nearest_distance;
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct MatrixProfileEngine {
    pub window_length: usize,
    pub exclusion_zone: usize,
    pub history_size: usize,
    /// Doubled ring buffer `[history_size | history_size]` for O(1) contiguous window views.
    buf: Vec<f64>,
    head: usize,
    pub num_values: usize,
}

impl Default for MatrixProfileEngine {
    fn default() -> Self {
        Self::new(4, 1000).expect("default MatrixProfile config is valid")
    }
}

impl MatrixProfileEngine {
    pub fn new(window_length: usize, history_size: usize) -> KernelResult<Self> {
        if window_length < 2 {
            return Err(KernelError::InvalidArgument(
                "window_length must be at least 2.".into(),
            ));
        }
        let exclusion_zone = window_length.div_ceil(2);
        let min_hist = window_length + exclusion_zone;
        if history_size < min_hist {
            return Err(KernelError::InvalidArgument(format!(
                "history_size must be at least {min_hist}, got {history_size}."
            )));
        }
        Ok(Self {
            window_length,
            exclusion_zone,
            history_size,
            buf: vec![0.0; 2 * history_size],
            head: 0,
            num_values: 0,
        })
    }

    #[inline]
    fn start_idx(&self) -> usize {
        if self.num_values < self.history_size {
            0
        } else {
            self.head
        }
    }

    #[inline]
    pub fn history_slice(&self) -> &[f64] {
        let s = self.start_idx();
        &self.buf[s..s + self.num_values]
    }

    #[inline]
    pub fn push_value(&mut self, value: f64) {
        let cap = self.history_size;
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
    }

    #[inline]
    pub fn fit_scalar(&mut self, value: f64) -> KernelResult<()> {
        if value.is_nan() {
            return Err(KernelError::NanInput(
                "MatrixProfile does not accept NaN inputs".into(),
            ));
        }
        self.push_value(value);
        Ok(())
    }

    #[inline]
    pub fn score_scalar(&self, value: f64) -> KernelResult<f64> {
        if value.is_nan() {
            return Err(KernelError::NanInput(
                "MatrixProfile does not accept NaN inputs".into(),
            ));
        }
        let m = self.window_length;
        let needed = m + self.exclusion_zone;
        if self.num_values + 1 < needed {
            return Ok(0.0);
        }
        let num_neighbors = self.num_values + 1 - needed;
        let series_len = num_neighbors + m - 1;
        let hist = self.history_slice();
        let mut query = Vec::with_capacity(m);
        query.extend_from_slice(&hist[self.num_values - (m - 1)..self.num_values]);
        query.push(value);
        Ok(nearest_distance(&hist[..series_len], &query))
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, value: f64) -> KernelResult<f64> {
        let score = self.score_scalar(value)?;
        self.push_value(value);
        Ok(score)
    }

    pub fn values_vec(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.history_size];
        let hist = self.history_slice();
        out[..hist.len()].copy_from_slice(hist);
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_length);
        w.write_usize(self.history_size);
        w.write_usize(self.head);
        w.write_usize(self.num_values);
        w.write_vec_f64(&self.buf);
        w.finish(ModelTag::MatrixProfile)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::MatrixProfile)?;
        let window_length = r.read_usize()?;
        let history_size = r.read_usize()?;
        let head = r.read_usize()?;
        let num_values = r.read_usize()?;
        let buf = r.read_vec_f64(100_000_000)?;
        r.finish()?;

        let mut eng = Self::new(window_length, history_size)?;
        if buf.len() != 2 * eng.history_size || num_values > eng.history_size || head >= eng.history_size {
            return Err(KernelError::CorruptSnapshot(
                "Invalid MatrixProfile snapshot state".into(),
            ));
        }
        eng.head = head;
        eng.num_values = num_values;
        eng.buf = buf;
        Ok(eng)
    }
}

impl StreamingDetector for MatrixProfileEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "MatrixProfile expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "MatrixProfile expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "MatrixProfile expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "MatrixProfileEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyMatrixProfileEngine {
    pub(crate) inner: MatrixProfileEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMatrixProfileEngine {
    #[new]
    #[pyo3(signature = (window_length=4, history_size=1000))]
    fn new(window_length: usize, history_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: MatrixProfileEngine::new(window_length, history_size)?,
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "MatrixProfile")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "MatrixProfile")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "MatrixProfile")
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
            inner: MatrixProfileEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = MatrixProfileEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_profile_discord_and_snapshot() {
        let mut eng = MatrixProfileEngine::new(4, 24).unwrap();
        let cycle = [0.0, 1.0, 0.0, -1.0];
        for i in 0..24 {
            let s = eng.fit_score_partial(&[cycle[i % 4]]).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_partial(&[0.0]).unwrap();
        let s_anom = eng.score_partial(&[5.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = MatrixProfileEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(0.5).unwrap(), restored.score_scalar(0.5).unwrap());
    }
}
