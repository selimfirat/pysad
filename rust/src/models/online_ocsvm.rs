use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct OnlineOcsvmEngine {
    pub nu: f64,
    pub learning_rate: f64,
    pub gamma_opt: Option<f64>,
    pub window_size: usize,
    pub gamma: f64,
    pub rho: f64,
    pub num_seen: usize,
    pub num_features: usize,
    support_vectors: Vec<f64>, // (window_size, d)
    alphas: Vec<f64>,          // (window_size)
}

impl OnlineOcsvmEngine {
    pub fn new(
        nu: f64,
        learning_rate: f64,
        gamma: Option<f64>,
        window_size: usize,
    ) -> KernelResult<Self> {
        if window_size == 0 || !(0.0 < nu && nu <= 1.0) || !(0.0 < learning_rate && learning_rate < 1.0)
        {
            return Err(KernelError::InvalidArgument(
                "Invalid OnlineOneClassSVM hyperparameters".into(),
            ));
        }
        Ok(Self {
            nu,
            learning_rate,
            gamma_opt: gamma,
            window_size,
            gamma: gamma.unwrap_or(0.0),
            rho: 0.0,
            num_seen: 0,
            num_features: 0,
            support_vectors: Vec::new(),
            alphas: Vec::new(),
        })
    }

    #[inline]
    fn decision(&self, x: &[f64]) -> f64 {
        if self.num_seen == 0 {
            return 0.0;
        }
        let d = self.num_features;
        let neg_gamma = -self.gamma;
        let limit = self.num_seen.min(self.window_size);
        let mut sum = 0.0f64;
        for i in 0..limit {
            let a = self.alphas[i];
            if a != 0.0 {
                let d2 = sq_dist_f64(&self.support_vectors[i * d..(i + 1) * d], x);
                sum += a * (neg_gamma * d2).exp();
            }
        }
        sum
    }

    fn fit_with_decision(&mut self, x: &[f64], decision: f64) {
        let d = x.len();
        if self.num_seen == 0 {
            self.num_features = d;
            self.gamma = self.gamma_opt.unwrap_or(2.0 / (d as f64));
            self.support_vectors = vec![0.0f64; self.window_size * d];
            self.alphas = vec![0.0f64; self.window_size];
        }
        let decay = 1.0 - self.learning_rate;
        let limit = self.num_seen.min(self.window_size);
        for a in &mut self.alphas[..limit] {
            *a *= decay;
        }
        let slot = self.num_seen % self.window_size;
        if decision < self.rho {
            self.support_vectors[slot * d..(slot + 1) * d].copy_from_slice(x);
            self.alphas[slot] = self.learning_rate;
            self.rho -= self.learning_rate * (1.0 - self.nu);
        } else {
            self.alphas[slot] = 0.0;
            self.rho += self.learning_rate * self.nu;
        }
        self.num_seen += 1;
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.nu);
        w.write_f64(self.learning_rate);
        match self.gamma_opt {
            Some(g) => {
                w.write_bool(true);
                w.write_f64(g);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.window_size);
        w.write_f64(self.gamma);
        w.write_f64(self.rho);
        w.write_usize(self.num_seen);
        w.write_usize(self.num_features);
        w.write_vec_f64(&self.support_vectors);
        w.write_vec_f64(&self.alphas);
        w.finish(ModelTag::OnlineOcsvm)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::OnlineOcsvm)?;
        let nu = r.read_f64()?;
        let learning_rate = r.read_f64()?;
        let gamma_opt = if r.read_bool()? { Some(r.read_f64()?) } else { None };
        let window_size = r.read_usize()?;
        let gamma = r.read_f64()?;
        let rho = r.read_f64()?;
        let num_seen = r.read_usize()?;
        let num_features = r.read_usize()?;
        let support_vectors = r.read_vec_f64(100_000_000)?;
        let alphas = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Ok(Self {
            nu,
            learning_rate,
            gamma_opt,
            window_size,
            gamma,
            rho,
            num_seen,
            num_features,
            support_vectors,
            alphas,
        })
    }
}

impl StreamingDetector for OnlineOcsvmEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if self.num_seen > 0 && x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let dec = self.decision(x);
        self.fit_with_decision(x, dec);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_seen > 0 && x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        Ok(self.rho - self.decision(x))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if self.num_seen > 0 && x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let dec = self.decision(x);
        let s = self.rho - dec;
        self.fit_with_decision(x, dec);
        Ok(s)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "OnlineOcsvmEngine", module = "pysad_kernels")]
pub struct PyOnlineOcsvmEngine {
    pub inner: OnlineOcsvmEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyOnlineOcsvmEngine {
    #[new]
    #[pyo3(signature = (nu=0.5, learning_rate=0.01, gamma=None, window_size=1000))]
    fn new(nu: f64, learning_rate: f64, gamma: Option<f64>, window_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: OnlineOcsvmEngine::new(nu, learning_rate, gamma, window_size)?,
        })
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
    fn rho(&self) -> f64 {
        self.inner.rho
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: OnlineOcsvmEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = OnlineOcsvmEngine::from_bytes(state)?;
        Ok(())
    }
}
