use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::sdar::SdarCore;
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct StreamingAutoregressiveEngine {
    pub order: usize,
    pub discount: f64,
    model: SdarCore,
}

impl Default for StreamingAutoregressiveEngine {
    fn default() -> Self {
        Self::new(1, 0.01).expect("default StreamingAutoregressiveDetector config is valid")
    }
}

impl StreamingAutoregressiveEngine {
    pub fn new(order: usize, discount: f64) -> KernelResult<Self> {
        if order < 1 {
            return Err(KernelError::InvalidArgument(
                "order must be at least 1.".into(),
            ));
        }
        if !discount.is_finite() || !(0.0 < discount && discount < 1.0) {
            return Err(KernelError::InvalidArgument(format!(
                "discount must be in (0, 1), got {discount}."
            )));
        }
        Ok(Self {
            order,
            discount,
            model: SdarCore::new(order, discount),
        })
    }

    #[inline]
    pub fn fit_scalar(&mut self, x: f64) -> KernelResult<()> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "StreamingAutoregressiveDetector does not accept NaN inputs",
            ));
        }
        self.model.update(x);
        Ok(())
    }

    #[inline]
    pub fn score_scalar(&self, x: f64) -> KernelResult<f64> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "StreamingAutoregressiveDetector does not accept NaN inputs",
            ));
        }
        Ok(self.model.residual(x).map_or(0.0, f64::abs))
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, x: f64) -> KernelResult<f64> {
        let score = self.score_scalar(x)?;
        self.fit_scalar(x)?;
        Ok(score)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.order);
        w.write_f64(self.discount);
        self.model.write_snapshot(&mut w);
        w.finish(ModelTag::StreamingAutoregressive)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::StreamingAutoregressive)?;
        let order = r.read_usize()?;
        let discount = r.read_f64()?;
        let model = SdarCore::read_snapshot(&mut r)?;
        r.finish()?;

        let mut eng = Self::new(order, discount)?;
        if model.order != order {
            return Err(KernelError::CorruptSnapshot(
                "Invalid StreamingAutoregressive snapshot state".into(),
            ));
        }
        eng.model = model;
        Ok(eng)
    }
}

impl StreamingDetector for StreamingAutoregressiveEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "StreamingAutoregressiveDetector expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "StreamingAutoregressiveDetector expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "StreamingAutoregressiveDetector expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StreamingAutoregressiveEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyStreamingAutoregressiveEngine {
    pub(crate) inner: StreamingAutoregressiveEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStreamingAutoregressiveEngine {
    #[new]
    #[pyo3(signature = (order=1, discount=0.01))]
    fn new(order: usize, discount: f64) -> PyResult<Self> {
        Ok(Self {
            inner: StreamingAutoregressiveEngine::new(order, discount)?,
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "StreamingAutoregressiveDetector")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "StreamingAutoregressiveDetector")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(
            &mut self.inner,
            x,
            "StreamingAutoregressiveDetector",
        )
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
            inner: StreamingAutoregressiveEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = StreamingAutoregressiveEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rng::Mt19937;

    #[test]
    fn streaming_ar_discrimination_and_snapshot() {
        let mut eng = StreamingAutoregressiveEngine::new(2, 0.05).unwrap();
        let mut rng = Mt19937::from_seed(3);
        for _ in 0..40 {
            let s = eng.fit_score_partial(&[rng.standard_normal() * 0.1]).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_scalar(0.0).unwrap();
        let s_anom = eng.score_scalar(5.0).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = StreamingAutoregressiveEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(1.5).unwrap(), restored.score_scalar(1.5).unwrap());
    }
}
