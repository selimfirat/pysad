use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const COVARIANCE_REGULARIZATION: f64 = 1e-6;

#[derive(Debug, Clone, Default)]
pub struct SmartSifterEngine {
    pub num_components: usize,
    pub discount: f64,
    pub alpha: f64,
    pub num_features: usize,
    pub initialized: bool,
    weights: Vec<f64>,
    means: Vec<f64>,       // (k, d)
    covariances: Vec<f64>, // (k, d, d)
    chol: Vec<f64>,        // (k, d, d) lower-triangular Cholesky factors
    log_norms: Vec<f64>,   // (k,)
    rng: Mt19937,
}

#[inline]
fn cholesky_factorize_one(
    cov: &[f64],
    d: usize,
    chol_out: &mut [f64],
) -> KernelResult<f64> {
    let mut log_det_half = 0.0f64;
    for i in 0..d {
        let mut diag = cov[i * d + i] + COVARIANCE_REGULARIZATION;
        for m in 0..i {
            let l_im = chol_out[i * d + m];
            diag -= l_im * l_im;
        }
        if !diag.is_finite() || diag <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "SmartSifter covariance matrix is not positive definite.".into(),
            ));
        }
        let l_ii = diag.sqrt();
        chol_out[i * d + i] = l_ii;
        log_det_half += l_ii.ln();
        let inv_diag = 1.0 / l_ii;
        for row in (i + 1)..d {
            let mut sum = cov[row * d + i];
            for m in 0..i {
                sum -= chol_out[row * d + m] * chol_out[i * d + m];
            }
            chol_out[row * d + i] = sum * inv_diag;
        }
    }
    let norm = -0.5 * (d as f64) * (2.0 * std::f64::consts::PI).ln() - log_det_half;
    Ok(norm)
}

#[inline]
fn logsumexp(xs: &[f64]) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &v in xs {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return max_v;
    }
    let mut sum = 0.0f64;
    for &v in xs {
        sum += (v - max_v).exp();
    }
    max_v + sum.ln()
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn score_from_params(
    x: &[f64],
    k: usize,
    d: usize,
    weights: &[f64],
    means: &[f64],
    chol: &[f64],
    log_norms: &[f64],
    log_joint_out: &mut [f64],
    z_buf: &mut [f64],
) -> f64 {
    let dd = d * d;
    for c in 0..k {
        let mu = &means[c * d..(c + 1) * d];
        let l_mat = &chol[c * dd..(c + 1) * dd];
        let mut sq = 0.0f64;
        for i in 0..d {
            let mut rhs = x[i] - mu[i];
            let l_row = &l_mat[i * d..i * d + i];
            for j in 0..i {
                rhs -= l_row[j] * z_buf[j];
            }
            let zi = rhs / l_mat[i * d + i];
            z_buf[i] = zi;
            sq += zi * zi;
        }
        log_joint_out[c] = weights[c].ln() + log_norms[c] - 0.5 * sq;
    }
    -logsumexp(log_joint_out)
}

struct InitGaussianParams {
    weights: Vec<f64>,
    means: Vec<f64>,
    covariances: Vec<f64>,
    chol: Vec<f64>,
    log_norms: Vec<f64>,
}

impl SmartSifterEngine {
    pub fn new(
        num_components: usize,
        discount: f64,
        alpha: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        if num_components == 0 {
            return Err(KernelError::InvalidArgument(
                "num_components must be >= 1.".into(),
            ));
        }
        if !discount.is_finite() || discount <= 0.0 || discount >= 1.0 {
            return Err(KernelError::InvalidArgument(
                "discount must be in (0, 1).".into(),
            ));
        }
        let prod = alpha * discount;
        if !alpha.is_finite() || !(0.0..=1.0).contains(&prod) {
            return Err(KernelError::InvalidArgument(
                "alpha * discount must be in [0, 1].".into(),
            ));
        }
        Ok(Self {
            num_components,
            discount,
            alpha,
            num_features: 0,
            initialized: false,
            weights: Vec::new(),
            means: Vec::new(),
            covariances: Vec::new(),
            chol: Vec::new(),
            log_norms: Vec::new(),
            rng: Mt19937::from_seed(seed),
        })
    }

    fn init_params(
        k: usize,
        d: usize,
        rng: &mut Mt19937,
    ) -> KernelResult<InitGaussianParams> {
        let weights = vec![1.0 / (k as f64); k];
        let means: Vec<f64> = (0..(k * d)).map(|_| rng.next_f64()).collect();
        let mut covariances = vec![0.0f64; k * d * d];
        let mut chol = vec![0.0f64; k * d * d];
        let mut log_norms = vec![0.0f64; k];
        let init_var = 1.0 / 12.0;
        let dd = d * d;
        for c in 0..k {
            let cov = &mut covariances[c * dd..(c + 1) * dd];
            for i in 0..d {
                cov[i * d + i] = init_var;
            }
            log_norms[c] = cholesky_factorize_one(cov, d, &mut chol[c * dd..(c + 1) * dd])?;
        }
        Ok(InitGaussianParams {
            weights,
            means,
            covariances,
            chol,
            log_norms,
        })
    }

    fn ensure_initialized(&mut self, d: usize) -> KernelResult<()> {
        if self.initialized {
            if d != self.num_features {
                return Err(KernelError::ShapeMismatch(format!(
                    "Expected {} features, got {d}",
                    self.num_features
                )));
            }
            return Ok(());
        }
        if d == 0 {
            return Err(KernelError::InvalidArgument(
                "Input instance must have at least 1 feature.".into(),
            ));
        }
        let init = Self::init_params(self.num_components, d, &mut self.rng)?;
        self.num_features = d;
        self.weights = init.weights;
        self.means = init.means;
        self.covariances = init.covariances;
        self.chol = init.chol;
        self.log_norms = init.log_norms;
        self.initialized = true;
        Ok(())
    }

    fn update(&mut self, x: &[f64], log_joint: &[f64], diffs_buf: &mut [f64]) -> KernelResult<()> {
        let r = self.discount;
        let k = self.num_components;
        let d = self.num_features;
        let dd = d * d;
        let lse = logsumexp(log_joint);
        let smooth = self.alpha * r;
        let base_gamma = smooth / (k as f64);

        for c in 0..k {
            let post = (log_joint[c] - lse).exp();
            let gamma = (1.0 - smooth) * post + base_gamma;
            let wt = (1.0 - r) * self.weights[c] + r * gamma;
            self.weights[c] = wt;
            let w = r * gamma / wt;
            let mu = &mut self.means[c * d..(c + 1) * d];
            for i in 0..d {
                let diff = x[i] - mu[i];
                diffs_buf[i] = diff;
                mu[i] += w * diff;
            }
            let one_minus_w = 1.0 - w;
            let w_scale = w * one_minus_w;
            let cov = &mut self.covariances[c * dd..(c + 1) * dd];
            for i in 0..d {
                let di = w_scale * diffs_buf[i];
                for j in 0..=i {
                    let v = one_minus_w * cov[i * d + j] + di * diffs_buf[j];
                    cov[i * d + j] = v;
                    cov[j * d + i] = v;
                }
            }
            self.log_norms[c] =
                cholesky_factorize_one(cov, d, &mut self.chol[c * dd..(c + 1) * dd])?;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_components);
        w.write_f64(self.discount);
        w.write_f64(self.alpha);
        w.write_usize(self.num_features);
        w.write_bool(self.initialized);
        w.write_vec_f64(&self.weights);
        w.write_vec_f64(&self.means);
        w.write_vec_f64(&self.covariances);
        w.write_vec_f64(&self.chol);
        w.write_vec_f64(&self.log_norms);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::SmartSifter)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::SmartSifter)?;
        let num_components = r.read_usize()?;
        let discount = r.read_f64()?;
        let alpha = r.read_f64()?;
        let num_features = r.read_usize()?;
        let initialized = r.read_bool()?;
        let weights = r.read_vec_f64(1_000_000)?;
        let means = r.read_vec_f64(20_000_000)?;
        let covariances = r.read_vec_f64(20_000_000)?;
        let chol = r.read_vec_f64(20_000_000)?;
        let log_norms = r.read_vec_f64(1_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            num_components,
            discount,
            alpha,
            num_features,
            initialized,
            weights,
            means,
            covariances,
            chol,
            log_norms,
            rng,
        })
    }
}

impl StreamingDetector for SmartSifterEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.ensure_initialized(x.len())?;
        let mut lj = vec![0.0f64; self.num_components];
        let mut z_buf = vec![0.0f64; self.num_features];
        let _ = score_from_params(
            x,
            self.num_components,
            self.num_features,
            &self.weights,
            &self.means,
            &self.chol,
            &self.log_norms,
            &mut lj,
            &mut z_buf,
        );
        self.update(x, &lj, &mut z_buf)
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let k = self.num_components;
        let d = x.len();
        let mut lj = vec![0.0f64; k];
        let mut z_buf = vec![0.0f64; d];
        if !self.initialized {
            if d == 0 {
                return Err(KernelError::InvalidArgument(
                    "Input instance must have at least 1 feature.".into(),
                ));
            }
            // Match Python's init without mutating &self so score_partial remains side-effect free.
            let mut rng = self.rng.clone();
            let init = Self::init_params(k, d, &mut rng)?;
            return Ok(score_from_params(
                x,
                k,
                d,
                &init.weights,
                &init.means,
                &init.chol,
                &init.log_norms,
                &mut lj,
                &mut z_buf,
            ));
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        Ok(score_from_params(
            x,
            k,
            d,
            &self.weights,
            &self.means,
            &self.chol,
            &self.log_norms,
            &mut lj,
            &mut z_buf,
        ))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        self.ensure_initialized(x.len())?;
        let mut lj = vec![0.0f64; self.num_components];
        let mut z_buf = vec![0.0f64; self.num_features];
        let score = score_from_params(
            x,
            self.num_components,
            self.num_features,
            &self.weights,
            &self.means,
            &self.chol,
            &self.log_norms,
            &mut lj,
            &mut z_buf,
        );
        self.update(x, &lj, &mut z_buf)?;
        Ok(score)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SmartSifterEngine", module = "pysad_kernels")]
pub struct PySmartSifterEngine {
    pub inner: SmartSifterEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySmartSifterEngine {
    #[new]
    #[pyo3(signature = (num_components=2, discount=0.01, alpha=2.0, seed=0))]
    fn new(num_components: usize, discount: f64, alpha: f64, seed: u32) -> PyResult<Self> {
        Ok(Self {
            inner: SmartSifterEngine::new(num_components, discount, alpha, seed)?,
        })
    }

    #[pyo3(signature = (keys, pos, has_gauss=0, gauss=0.0))]
    fn set_mt_state(
        &mut self,
        keys: Vec<u32>,
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> PyResult<()> {
        self.inner.rng = Mt19937::from_state_slice(&keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "SmartSifter")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "SmartSifter")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "SmartSifter")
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

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    fn score_batch_f32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f32(&self.inner, py, x)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: SmartSifterEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SmartSifterEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_sifter_fit_score_and_snapshot() {
        let mut eng = SmartSifterEngine::new(2, 0.05, 2.0, 42).unwrap();
        let s0 = eng.score_partial(&[0.0, 0.0, 0.0]).unwrap();
        assert!(s0.is_finite());

        let mut rng = Mt19937::from_seed(3);
        for _ in 0..40 {
            let x = [
                rng.standard_normal() * 0.2,
                rng.standard_normal() * 0.2,
                rng.standard_normal() * 0.2,
            ];
            assert!(eng.fit_score_partial(&x).unwrap().is_finite());
        }
        let s_norm = eng.score_partial(&[0.0, 0.0, 0.0]).unwrap();
        let s_anom = eng.score_partial(&[10.0, 10.0, 10.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = SmartSifterEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.5, -0.5, 0.1]).unwrap(),
            restored.score_partial(&[0.5, -0.5, 0.1]).unwrap()
        );
    }
}
