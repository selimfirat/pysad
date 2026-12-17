use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::dot_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct CostSensitiveStreamEngine {
    pub cost_ratio: f64,
    pub learning_rate: f64,
    weights: Option<Vec<f64>>,
}

impl Default for CostSensitiveStreamEngine {
    fn default() -> Self {
        Self::new(1000.0, 0.01).expect("default CostSensitiveStreamModel config is valid")
    }
}

impl CostSensitiveStreamEngine {
    pub fn new(cost_ratio: f64, learning_rate: f64) -> KernelResult<Self> {
        if !cost_ratio.is_finite() || cost_ratio <= 0.0 {
            return Err(KernelError::InvalidArgument(format!(
                "cost_ratio must be positive, got {cost_ratio}."
            )));
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(KernelError::InvalidArgument(format!(
                "learning_rate must be positive, got {learning_rate}."
            )));
        }
        Ok(Self {
            cost_ratio,
            learning_rate,
            weights: None,
        })
    }

    pub fn fit_partial_labeled(&mut self, x: &[f64], y: Option<i64>) -> KernelResult<()> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput(
                    "CostSensitiveStreamModel does not accept NaN inputs",
                ));
            }
        }
        let (signed_label, cost_weight) = match y {
            None | Some(0) => (-1.0, 1.0),
            Some(1) => (1.0, self.cost_ratio),
            Some(other) => {
                return Err(KernelError::InvalidArgument(format!(
                    "y must be 0, 1, or None, got {other}."
                )));
            }
        };
        let weights = match &mut self.weights {
            Some(w) => {
                if x.len() != w.len() {
                    return Err(KernelError::ShapeMismatch(format!(
                        "CostSensitiveStreamModel expects {} features, got {}",
                        w.len(),
                        x.len()
                    )));
                }
                w
            }
            None => self.weights.insert(vec![0.0; x.len()]),
        };
        let margin = signed_label * dot_f64(weights, x);
        if margin < 1.0 {
            let step = self.learning_rate * cost_weight * signed_label;
            for (w, &xi) in weights.iter_mut().zip(x.iter()) {
                *w += step * xi;
            }
        }
        Ok(())
    }

    pub fn fit_score_partial_labeled(&mut self, x: &[f64], y: Option<i64>) -> KernelResult<f64> {
        let score = self.score_partial(x)?;
        self.fit_partial_labeled(x, y)?;
        Ok(score)
    }

    pub fn fit_batch_labeled(&mut self, x: &[f64], y: &[i64], n: usize, d: usize) -> KernelResult<()> {
        if y.len() != n {
            return Err(KernelError::ShapeMismatch(
                "X and y must have the same length.".into(),
            ));
        }
        for i in 0..n {
            self.fit_partial_labeled(&x[i * d..(i + 1) * d], Some(y[i]))?;
        }
        Ok(())
    }

    pub fn fit_score_batch_labeled(
        &mut self,
        x: &[f64],
        y: &[i64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if y.len() != n {
            return Err(KernelError::ShapeMismatch(
                "X and y must have the same length.".into(),
            ));
        }
        for i in 0..n {
            out[i] = self.fit_score_partial_labeled(&x[i * d..(i + 1) * d], Some(y[i]))?;
        }
        Ok(())
    }

    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.cost_ratio);
        w.write_f64(self.learning_rate);
        match &self.weights {
            Some(ws) => {
                w.write_bool(true);
                w.write_vec_f64(ws);
            }
            None => w.write_bool(false),
        }
        w.finish(ModelTag::CostSensitiveStream)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::CostSensitiveStream)?;
        let cost_ratio = r.read_f64()?;
        let learning_rate = r.read_f64()?;
        let has_w = r.read_bool()?;
        let weights = if has_w {
            Some(r.read_vec_f64(10_000_000)?)
        } else {
            None
        };
        r.finish()?;
        let mut eng = Self::new(cost_ratio, learning_rate)?;
        eng.weights = weights;
        Ok(eng)
    }
}

impl StreamingDetector for CostSensitiveStreamEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.fit_partial_labeled(x, None)
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput(
                    "CostSensitiveStreamModel does not accept NaN inputs",
                ));
            }
        }
        let Some(weights) = &self.weights else {
            return Ok(0.0);
        };
        if x.len() != weights.len() {
            return Err(KernelError::ShapeMismatch(format!(
                "CostSensitiveStreamModel expects {} features, got {}",
                weights.len(),
                x.len()
            )));
        }
        Ok(dot_f64(weights, x))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "CostSensitiveStreamEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyCostSensitiveStreamEngine {
    pub(crate) inner: CostSensitiveStreamEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyCostSensitiveStreamEngine {
    #[new]
    #[pyo3(signature = (cost_ratio=1000.0, learning_rate=0.01))]
    fn new(cost_ratio: f64, learning_rate: f64) -> PyResult<Self> {
        Ok(Self {
            inner: CostSensitiveStreamEngine::new(cost_ratio, learning_rate)?,
        })
    }

    fn weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner.weights().map(|w| PyArray1::from_slice(py, w))
    }

    #[pyo3(signature = (x, y=None))]
    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>, y: Option<i64>) -> PyResult<()> {
        let arr = x.as_array();
        if let Some(sl) = arr.as_slice() {
            crate::models::ensure_no_nan(sl, "CostSensitiveStreamModel")?;
            self.inner.fit_partial_labeled(sl, y)?;
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            crate::models::ensure_no_nan(&v, "CostSensitiveStreamModel")?;
            self.inner.fit_partial_labeled(&v, y)?;
        }
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "CostSensitiveStreamModel")
    }

    #[pyo3(signature = (x, y=None))]
    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>, y: Option<i64>) -> PyResult<f64> {
        let arr = x.as_array();
        let s = if let Some(sl) = arr.as_slice() {
            crate::models::ensure_no_nan(sl, "CostSensitiveStreamModel")?;
            self.inner.fit_score_partial_labeled(sl, y)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            crate::models::ensure_no_nan(&v, "CostSensitiveStreamModel")?;
            self.inner.fit_score_partial_labeled(&v, y)?
        };
        Ok(s)
    }

    fn fit_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_batch_f64(py, x, |sl, n, d| self.inner.fit_batch(sl, n, d))
    }

    fn fit_batch_labeled(
        &mut self,
        py: Python<'_>,
        x: PyReadonlyArray2<'_, f64>,
        y: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<()> {
        let y_arr = y.as_array();
        let y_owned;
        let y_sl = if let Some(s) = y_arr.as_slice() {
            s
        } else {
            y_owned = y_arr.iter().copied().collect::<Vec<i64>>();
            &y_owned
        };
        crate::models::py_fit_batch_f64(py, x, |sl, n, d| {
            self.inner.fit_batch_labeled(sl, y_sl, n, d)
        })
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

    fn fit_score_batch_labeled<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
        y: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x_arr = x.as_array();
        let (n, d) = x_arr.dim();
        let x_owned;
        let x_sl = if let Some(s) = x_arr.as_slice() {
            s
        } else {
            x_owned = x_arr.iter().copied().collect::<Vec<f64>>();
            &x_owned
        };
        let y_arr = y.as_array();
        let y_owned;
        let y_sl = if let Some(s) = y_arr.as_slice() {
            s
        } else {
            y_owned = y_arr.iter().copied().collect::<Vec<i64>>();
            &y_owned
        };
        let mut out = vec![0.0f64; n];
        py.detach(|| self.inner.fit_score_batch_labeled(x_sl, y_sl, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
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
            inner: CostSensitiveStreamEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = CostSensitiveStreamEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_sensitive_discrimination_and_snapshot() {
        let mut eng = CostSensitiveStreamEngine::new(10.0, 0.1).unwrap();
        for _ in 0..5 {
            eng.fit_partial_labeled(&[-1.0, 0.0], Some(0)).unwrap();
            eng.fit_partial_labeled(&[1.0, 0.0], Some(1)).unwrap();
        }
        assert!(eng.score_partial(&[1.0, 0.0]).unwrap() > eng.score_partial(&[-1.0, 0.0]).unwrap());

        let snap = eng.to_bytes();
        let restored = CostSensitiveStreamEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.5, 0.2]).unwrap(),
            restored.score_partial(&[0.5, 0.2]).unwrap()
        );
    }
}
