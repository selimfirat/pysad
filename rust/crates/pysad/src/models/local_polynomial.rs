use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::solve_lstsq;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct LocalPolynomialEngine {
    pub window_size: usize,
    pub degree: usize,
    buf: Vec<f64>,
    head: usize,
    pub count: usize,
    coeffs: Option<Vec<f64>>,
}

impl Default for LocalPolynomialEngine {
    fn default() -> Self {
        Self::new(50, 1).expect("default LocalPolynomialDetector config is valid")
    }
}

impl LocalPolynomialEngine {
    pub fn new(window_size: usize, degree: usize) -> KernelResult<Self> {
        if window_size < 3 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 3.".into(),
            ));
        }
        if degree < 1 {
            return Err(KernelError::InvalidArgument(
                "degree must be at least 1.".into(),
            ));
        }
        Ok(Self {
            window_size,
            degree,
            buf: vec![0.0; 2 * window_size],
            head: 0,
            count: 0,
            coeffs: None,
        })
    }

    #[inline]
    fn history_slice(&self) -> &[f64] {
        let start = if self.count < self.window_size {
            0
        } else {
            self.head
        };
        &self.buf[start..start + self.count]
    }

    fn fit_polynomial(&mut self) {
        let data = self.history_slice();
        let n = data.len();
        if n < self.degree + 2 {
            self.coeffs = None;
            return;
        }
        let m_rows = n - 1;
        let n_cols = self.degree + 1;
        let mut a = vec![0.0f64; m_rows * n_cols];
        for i in 0..m_rows {
            let x_i = data[i];
            let mut pow = 1.0;
            for k in 0..n_cols {
                a[i * n_cols + k] = pow;
                pow *= x_i;
            }
        }
        let coeffs = solve_lstsq(&a, &data[1..n], m_rows, n_cols);
        self.coeffs = Some(coeffs);
    }

    #[inline]
    fn predict(&self, x: f64) -> f64 {
        let Some(coeffs) = &self.coeffs else {
            return x;
        };
        let mut result = 0.0;
        for &c in coeffs.iter().rev() {
            result = result * x + c;
        }
        result
    }

    #[inline]
    pub fn fit_scalar(&mut self, value: f64) -> KernelResult<()> {
        if value.is_nan() {
            return Err(KernelError::NanInput(
                "LocalPolynomialDetector does not accept NaN inputs",
            ));
        }
        let cap = self.window_size;
        if self.count < cap {
            self.buf[self.count] = value;
            self.buf[cap + self.count] = value;
            self.count += 1;
            self.head = self.count % cap;
        } else {
            self.buf[self.head] = value;
            self.buf[cap + self.head] = value;
            self.head = (self.head + 1) % cap;
        }
        self.fit_polynomial();
        Ok(())
    }

    #[inline]
    pub fn score_scalar(&self, value: f64) -> KernelResult<f64> {
        if value.is_nan() {
            return Err(KernelError::NanInput(
                "LocalPolynomialDetector does not accept NaN inputs",
            ));
        }
        if self.count < self.degree + 2 || self.coeffs.is_none() {
            return Ok(0.0);
        }
        let last_value = *self.history_slice().last().unwrap();
        let pred = self.predict(last_value);
        let err = value - pred;
        Ok(err * err)
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, value: f64) -> KernelResult<f64> {
        let score = self.score_scalar(value)?;
        self.fit_scalar(value)?;
        Ok(score)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_usize(self.degree);
        w.write_usize(self.head);
        w.write_usize(self.count);
        w.write_vec_f64(&self.buf);
        match &self.coeffs {
            Some(c) => {
                w.write_bool(true);
                w.write_vec_f64(c);
            }
            None => w.write_bool(false),
        }
        w.finish(ModelTag::LocalPolynomial)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::LocalPolynomial)?;
        let window_size = r.read_usize()?;
        let degree = r.read_usize()?;
        let head = r.read_usize()?;
        let count = r.read_usize()?;
        let buf = r.read_vec_f64(10_000_000)?;
        let has_coeffs = r.read_bool()?;
        let coeffs = if has_coeffs {
            Some(r.read_vec_f64(10_000)?)
        } else {
            None
        };
        r.finish()?;

        let mut eng = Self::new(window_size, degree)?;
        if buf.len() != 2 * eng.window_size || count > eng.window_size || head >= eng.window_size {
            return Err(KernelError::CorruptSnapshot(
                "Invalid LocalPolynomial snapshot state".into(),
            ));
        }
        if let Some(ref c) = coeffs {
            if c.len() != eng.degree + 1 {
                return Err(KernelError::CorruptSnapshot(
                    "Invalid LocalPolynomial coefficients length".into(),
                ));
            }
        }
        eng.head = head;
        eng.count = count;
        eng.buf = buf;
        eng.coeffs = coeffs;
        Ok(eng)
    }
}

impl StreamingDetector for LocalPolynomialEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "LocalPolynomialDetector expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "LocalPolynomialDetector expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "LocalPolynomialDetector expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "LocalPolynomialEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyLocalPolynomialEngine {
    pub(crate) inner: LocalPolynomialEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyLocalPolynomialEngine {
    #[new]
    #[pyo3(signature = (window_size=50, degree=1))]
    fn new(window_size: usize, degree: usize) -> PyResult<Self> {
        Ok(Self {
            inner: LocalPolynomialEngine::new(window_size, degree)?,
        })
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "LocalPolynomialDetector")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "LocalPolynomialDetector")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "LocalPolynomialDetector")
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
            inner: LocalPolynomialEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = LocalPolynomialEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_polynomial_discrimination_and_snapshot() {
        let mut eng = LocalPolynomialEngine::new(15, 1).unwrap();
        for i in 0..20 {
            let s = eng.fit_score_scalar(i as f64 * 0.1).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_scalar(2.0).unwrap();
        let s_anom = eng.score_scalar(10.0).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = LocalPolynomialEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(3.0).unwrap(), restored.score_scalar(3.0).unwrap());
    }
}
