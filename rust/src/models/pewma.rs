const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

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
pub struct PewmaEngine {
    pub alpha: f64,
    pub beta: f64,
    pub t_period: usize,
    pub count: usize,
    pub s1: f64,
    pub s2: f64,
}

impl PewmaEngine {
    pub fn new(alpha: f64, beta: f64, t_period: usize) -> KernelResult<Self> {
        if !(0.0..=1.0).contains(&alpha) || !(0.0..=1.0).contains(&beta) {
            return Err(KernelError::InvalidArgument(
                "alpha and beta must be in [0, 1]".into(),
            ));
        }
        if t_period < 1 {
            return Err(KernelError::InvalidArgument(
                "training_period must be >= 1".into(),
            ));
        }
        Ok(Self {
            alpha,
            beta,
            t_period,
            count: 0,
            s1: 0.0,
            s2: 0.0,
        })
    }

    #[inline]
    fn z(&self, x: f64) -> f64 {
        let var = self.s2 - self.s1 * self.s1;
        if var > 0.0 {
            (x - self.s1) / var.sqrt()
        } else {
            0.0
        }
    }

    #[inline]
    fn step_fit(&mut self, x: f64) {
        self.count += 1;
        let weight = if self.count <= self.t_period {
            1.0 - 1.0 / (self.count as f64)
        } else {
            let z = self.z(x);
            let p = (-0.5 * z * z).exp() * FRAC_1_SQRT_2PI;
            (1.0 - self.beta * p) * self.alpha
        };
        self.s1 = weight * self.s1 + (1.0 - weight) * x;
        self.s2 = weight * self.s2 + (1.0 - weight) * x * x;
    }

    pub fn fit_scalar(&mut self, x: f64) {
        self.step_fit(x);
    }

    #[inline]
    pub fn score_scalar(&self, x: f64) -> f64 {
        self.z(x).abs()
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, x: f64) -> f64 {
        let s = self.score_scalar(x);
        self.step_fit(x);
        s
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.alpha);
        w.write_f64(self.beta);
        w.write_usize(self.t_period);
        w.write_usize(self.count);
        w.write_f64(self.s1);
        w.write_f64(self.s2);
        w.finish(ModelTag::Pewma)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Pewma)?;
        let alpha = r.read_f64()?;
        let beta = r.read_f64()?;
        let t_period = r.read_usize()?;
        let count = r.read_usize()?;
        let s1 = r.read_f64()?;
        let s2 = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            alpha,
            beta,
            t_period,
            count,
            s1,
            s2,
        })
    }
}

impl StreamingDetector for PewmaEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "PEWMA expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "PEWMA expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.score_scalar(x[0]))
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
                "PEWMA expects 1 feature, got {d}"
            )));
        }
        for i in 0..n {
            out[i] = self.fit_score_scalar(x[i]);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "PewmaEngine", module = "pysad_kernels")]
pub struct PyPewmaEngine {
    pub inner: PewmaEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyPewmaEngine {
    #[new]
    #[pyo3(signature = (alpha=0.99, beta=1.0, training_period=14))]
    fn new(alpha: f64, beta: f64, training_period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: PewmaEngine::new(alpha, beta, training_period)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("PEWMA expects 1 feature".into()).into());
        }
        self.inner.fit_scalar(arr[0]);
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("PEWMA expects 1 feature".into()).into());
        }
        Ok(self.inner.score_scalar(arr[0]))
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("PEWMA expects 1 feature".into()).into());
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

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }
    #[getter]
    fn s1(&self) -> f64 {
        self.inner.s1
    }
    #[getter]
    fn s2(&self) -> f64 {
        self.inner.s2
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: PewmaEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = PewmaEngine::from_bytes(state)?;
        Ok(())
    }
}
