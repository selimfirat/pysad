use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::dot_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct ZeroShotEmbeddingEngine {
    pub num_anchors: usize,
    pub embedding_dim: usize,
    pub temperature: f64,
    pub normalize: bool,
    raw_anchors: Vec<f64>,
    norm_anchors: Vec<f64>,
}

impl Default for ZeroShotEmbeddingEngine {
    fn default() -> Self {
        Self::new(&[1.0, 0.0, 0.0, 1.0], 2, 2, 1.0, true)
            .expect("default ZeroShotEmbeddingDetector config is valid")
    }
}

impl ZeroShotEmbeddingEngine {
    pub fn new(
        anchors: &[f64],
        num_anchors: usize,
        embedding_dim: usize,
        temperature: f64,
        normalize: bool,
    ) -> KernelResult<Self> {
        if num_anchors < 1 || embedding_dim < 1 {
            return Err(KernelError::InvalidArgument(
                "semantic_anchors must be non-empty 2D array.".into(),
            ));
        }
        let expected = num_anchors
            .checked_mul(embedding_dim)
            .ok_or_else(|| KernelError::InvalidArgument("Anchor size overflow.".into()))?;
        if anchors.len() != expected {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {expected} anchor values, got {}.",
                anchors.len()
            )));
        }
        if !temperature.is_finite() || temperature == 0.0 {
            return Err(KernelError::InvalidArgument(format!(
                "temperature must be finite and non-zero, got {temperature}."
            )));
        }
        let mut norm_anchors = anchors.to_vec();
        if normalize {
            for row in norm_anchors.chunks_exact_mut(embedding_dim) {
                let nrm = dot_f64(row, row).sqrt();
                if nrm > 0.0 {
                    let inv = 1.0 / nrm;
                    for v in row {
                        *v *= inv;
                    }
                }
            }
        }
        Ok(Self {
            num_anchors,
            embedding_dim,
            temperature,
            normalize,
            raw_anchors: anchors.to_vec(),
            norm_anchors,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_anchors);
        w.write_usize(self.embedding_dim);
        w.write_f64(self.temperature);
        w.write_bool(self.normalize);
        w.write_vec_f64(&self.raw_anchors);
        w.finish(ModelTag::ZeroShotEmbedding)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ZeroShotEmbedding)?;
        let num_anchors = r.read_usize()?;
        let embedding_dim = r.read_usize()?;
        let temperature = r.read_f64()?;
        let normalize = r.read_bool()?;
        let raw_anchors = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Self::new(&raw_anchors, num_anchors, embedding_dim, temperature, normalize)
    }
}

impl StreamingDetector for ZeroShotEmbeddingEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput(
                    "ZeroShotEmbeddingDetector does not accept NaN inputs",
                ));
            }
        }
        if x.len() != self.embedding_dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Semantic anchors dimension ({}) does not match input embedding dimension ({}).",
                self.embedding_dim,
                x.len()
            )));
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput(
                    "ZeroShotEmbeddingDetector does not accept NaN inputs",
                ));
            }
        }
        if x.len() != self.embedding_dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Semantic anchors dimension ({}) does not match input embedding dimension ({}).",
                self.embedding_dim,
                x.len()
            )));
        }

        let inv_x = if self.normalize {
            let nrm = dot_f64(x, x).sqrt();
            if nrm > 0.0 {
                1.0 / nrm
            } else {
                1.0
            }
        } else {
            1.0
        };
        let inv_t = inv_x / self.temperature;

        let mut max_logit = f64::NEG_INFINITY;
        let mut logits = Vec::with_capacity(self.num_anchors);
        for row in self.norm_anchors.chunks_exact(self.embedding_dim) {
            let logit = dot_f64(row, x) * inv_t;
            if logit > max_logit {
                max_logit = logit;
            }
            logits.push(logit);
        }
        let mut sum_exp = 0.0f64;
        for logit in logits {
            sum_exp += (logit - max_logit).exp();
        }
        Ok(-1.0 / sum_exp)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ZeroShotEmbeddingEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyZeroShotEmbeddingEngine {
    pub(crate) inner: ZeroShotEmbeddingEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyZeroShotEmbeddingEngine {
    #[new]
    #[pyo3(signature = (anchors=None, temperature=1.0, normalize=true))]
    fn new(
        anchors: Option<PyReadonlyArray2<'_, f64>>,
        temperature: f64,
        normalize: bool,
    ) -> PyResult<Self> {
        let Some(anchors) = anchors else {
            return Ok(Self {
                inner: ZeroShotEmbeddingEngine::default(),
            });
        };
        let arr = anchors.as_array();
        let (num_anchors, embedding_dim) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        Ok(Self {
            inner: ZeroShotEmbeddingEngine::new(
                sl,
                num_anchors,
                embedding_dim,
                temperature,
                normalize,
            )?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "ZeroShotEmbeddingDetector")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "ZeroShotEmbeddingDetector")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(
            &mut self.inner,
            x,
            "ZeroShotEmbeddingDetector",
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
            inner: ZeroShotEmbeddingEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ZeroShotEmbeddingEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_shot_embedding_discrimination_and_snapshot() {
        let eng = ZeroShotEmbeddingEngine::new(&[1.0, 0.0, 0.0, 1.0], 2, 2, 1.0, true).unwrap();
        let s_norm = eng.score_partial(&[1.0, 0.0]).unwrap();
        let s_anom = eng.score_partial(&[-1.0, -1.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = ZeroShotEmbeddingEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.5, 0.5]).unwrap(),
            restored.score_partial(&[0.5, 0.5]).unwrap()
        );
    }
}
