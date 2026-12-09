use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct TedaEngine {
    pub count: usize,
    pub mean: Vec<f64>,
    pub variance: f64,
    pub num_features: usize,
}

impl TedaEngine {
    pub fn new() -> Self {
        Self {
            count: 0,
            mean: Vec::new(),
            variance: 0.0,
            num_features: 0,
        }
    }

    #[inline]
    fn updated_stats(&self, x: &[f64]) -> (usize, f64, f64) {
        let k = self.count + 1;
        let k_f = k as f64;
        let mut sq_dist = 0.0f64;
        if self.count == 0 {
            return (1, 0.0, 0.0);
        }
        for (j, &xv) in x.iter().enumerate() {
            let m_new = self.mean[j] + (xv - self.mean[j]) / k_f;
            let diff = xv - m_new;
            sq_dist += diff * diff;
        }
        let variance = if k > 1 {
            ((k - 1) as f64) / k_f * self.variance + sq_dist / ((k - 1) as f64)
        } else {
            0.0
        };
        (k, variance, sq_dist)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.count);
        w.write_usize(self.num_features);
        w.write_f64(self.variance);
        w.write_vec_f64(&self.mean);
        w.finish(ModelTag::Teda)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Teda)?;
        let count = r.read_usize()?;
        let num_features = r.read_usize()?;
        let variance = r.read_f64()?;
        let mean = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Ok(Self {
            count,
            mean,
            variance,
            num_features,
        })
    }
}

impl Default for TedaEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingDetector for TedaEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.count == 0 {
            self.num_features = d;
            self.mean = x.to_vec();
            self.count = 1;
            self.variance = 0.0;
            return Ok(());
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let k = self.count + 1;
        let k_f = k as f64;
        let mut sq_dist = 0.0f64;
        for (j, &xv) in x.iter().enumerate() {
            let m_new = self.mean[j] + (xv - self.mean[j]) / k_f;
            self.mean[j] = m_new;
            let diff = xv - m_new;
            sq_dist += diff * diff;
        }
        self.variance = ((k - 1) as f64) / k_f * self.variance + sq_dist / ((k - 1) as f64);
        self.count = k;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if self.count == 0 {
            return Ok(0.0);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let (_, variance, sq_dist) = self.updated_stats(x);
        Ok(if variance > 0.0 {
            sq_dist / variance
        } else {
            0.0
        })
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            out[i] = self.score_partial(row)?;
            self.fit_partial(row)?;
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "TedaEngine", module = "pysad_kernels")]
pub struct PyTedaEngine {
    pub inner: TedaEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyTedaEngine {
    #[new]
    fn new() -> Self {
        Self {
            inner: TedaEngine::new(),
        }
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if let Some(sl) = arr.as_slice() {
            self.inner.fit_partial(sl)?;
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.fit_partial(&v)?;
        }
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        let s = if let Some(sl) = arr.as_slice() {
            self.inner.score_partial(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.score_partial(&v)?
        };
        Ok(s)
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        let s = if let Some(sl) = arr.as_slice() {
            self.inner.fit_score_partial(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.fit_score_partial(&v)?
        };
        Ok(s)
    }

    fn fit_scalar(&mut self, x: f64) -> PyResult<()> {
        self.inner.fit_partial(&[x]).map_err(Into::into)
    }

    fn score_scalar(&self, x: f64) -> PyResult<f64> {
        self.inner.score_partial(&[x]).map_err(Into::into)
    }

    fn fit_score_scalar(&mut self, x: f64) -> PyResult<f64> {
        self.inner.fit_score_partial(&[x]).map_err(Into::into)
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

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    #[getter]
    fn variance(&self) -> f64 {
        self.inner.variance
    }

    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.mean.clone().into_pyarray(py)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: TedaEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = TedaEngine::from_bytes(state)?;
        Ok(())
    }
}
