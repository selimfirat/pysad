use std::collections::VecDeque;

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
pub struct ChangeFinderEngine {
    pub order: usize,
    pub discount: f64,
    pub window_size: usize,
    pub change_point: bool,
    outlier_model: SdarCore,
    change_model: SdarCore,
    outlier_scores: VecDeque<f64>,
    change_scores: VecDeque<f64>,
}

impl Default for ChangeFinderEngine {
    fn default() -> Self {
        Self::new(1, 0.01, 5, true).expect("default ChangeFinder config is valid")
    }
}

impl ChangeFinderEngine {
    pub fn new(
        order: usize,
        discount: f64,
        window_size: usize,
        change_point: bool,
    ) -> KernelResult<Self> {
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
        if window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 1.".into(),
            ));
        }
        let cap = window_size - 1;
        Ok(Self {
            order,
            discount,
            window_size,
            change_point,
            outlier_model: SdarCore::new(order, discount),
            change_model: SdarCore::new(order, discount),
            outlier_scores: VecDeque::with_capacity(cap),
            change_scores: VecDeque::with_capacity(cap),
        })
    }

    fn losses(&self, x: f64) -> (Option<f64>, Option<f64>, Option<f64>) {
        let outlier = self.outlier_model.log_loss(x);
        let cap = self.window_size - 1;
        let Some(out_val) = outlier else {
            return (None, None, None);
        };
        if self.outlier_scores.len() < cap {
            return (Some(out_val), None, None);
        }
        let smoothed = (self.outlier_scores.iter().sum::<f64>() + out_val) / self.window_size as f64;
        let change = self.change_model.log_loss(smoothed);
        (Some(out_val), Some(smoothed), change)
    }

    fn push_bounded(buf: &mut VecDeque<f64>, val: f64, cap: usize) {
        if cap == 0 {
            return;
        }
        if buf.len() == cap {
            buf.pop_front();
        }
        buf.push_back(val);
    }

    #[inline]
    pub fn fit_scalar(&mut self, x: f64) -> KernelResult<()> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "ChangeFinder does not accept NaN inputs",
            ));
        }
        let (outlier, smoothed, change) = self.losses(x);
        self.outlier_model.update(x);
        let cap = self.window_size - 1;
        if let Some(out_val) = outlier {
            Self::push_bounded(&mut self.outlier_scores, out_val, cap);
        }
        if let Some(sm) = smoothed {
            self.change_model.update(sm);
        }
        if let Some(chg) = change {
            Self::push_bounded(&mut self.change_scores, chg, cap);
        }
        Ok(())
    }

    #[inline]
    pub fn score_scalar(&self, x: f64) -> KernelResult<f64> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "ChangeFinder does not accept NaN inputs",
            ));
        }
        let (outlier, _, change) = self.losses(x);
        if !self.change_point {
            return Ok(outlier.unwrap_or(0.0));
        }
        let cap = self.window_size - 1;
        let Some(chg) = change else {
            return Ok(0.0);
        };
        if self.change_scores.len() < cap {
            return Ok(0.0);
        }
        Ok((self.change_scores.iter().sum::<f64>() + chg) / self.window_size as f64)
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
        w.write_usize(self.window_size);
        w.write_bool(self.change_point);
        self.outlier_model.write_snapshot(&mut w);
        self.change_model.write_snapshot(&mut w);
        let out_vec: Vec<f64> = self.outlier_scores.iter().copied().collect();
        let chg_vec: Vec<f64> = self.change_scores.iter().copied().collect();
        w.write_vec_f64(&out_vec);
        w.write_vec_f64(&chg_vec);
        w.finish(ModelTag::ChangeFinder)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ChangeFinder)?;
        let order = r.read_usize()?;
        let discount = r.read_f64()?;
        let window_size = r.read_usize()?;
        let change_point = r.read_bool()?;
        let outlier_model = SdarCore::read_snapshot(&mut r)?;
        let change_model = SdarCore::read_snapshot(&mut r)?;
        let out_vec = r.read_vec_f64(1_000_000)?;
        let chg_vec = r.read_vec_f64(1_000_000)?;
        r.finish()?;

        let mut eng = Self::new(order, discount, window_size, change_point)?;
        let cap = eng.window_size - 1;
        if outlier_model.order != order
            || change_model.order != order
            || out_vec.len() > cap
            || chg_vec.len() > cap
        {
            return Err(KernelError::CorruptSnapshot(
                "Invalid ChangeFinder snapshot state".into(),
            ));
        }
        eng.outlier_model = outlier_model;
        eng.change_model = change_model;
        eng.outlier_scores.extend(out_vec);
        eng.change_scores.extend(chg_vec);
        Ok(eng)
    }
}

impl StreamingDetector for ChangeFinderEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "ChangeFinder expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "ChangeFinder expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "ChangeFinder expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ChangeFinderEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyChangeFinderEngine {
    pub(crate) inner: ChangeFinderEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyChangeFinderEngine {
    #[new]
    #[pyo3(signature = (order=1, discount=0.01, window_size=5, change_point=true))]
    fn new(order: usize, discount: f64, window_size: usize, change_point: bool) -> PyResult<Self> {
        Ok(Self {
            inner: ChangeFinderEngine::new(order, discount, window_size, change_point)?,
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "ChangeFinder")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "ChangeFinder")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "ChangeFinder")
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
            inner: ChangeFinderEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ChangeFinderEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::rng::Mt19937;

    #[test]
    fn change_finder_discrimination_and_snapshot() {
        let mut eng = ChangeFinderEngine::new(2, 0.1, 4, true).unwrap();
        let mut rng = Mt19937::from_seed(7);
        for _ in 0..30 {
            let s = eng.fit_score_partial(&[rng.standard_normal() * 0.1]).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_scalar(0.0).unwrap();
        let s_anom = eng.score_scalar(8.0).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = ChangeFinderEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(1.0).unwrap(), restored.score_scalar(1.0).unwrap());
    }
}
