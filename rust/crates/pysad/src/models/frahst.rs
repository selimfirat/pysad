use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::{dot_f64, solve_linear_system};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct FrahstEngine {
    pub alpha: f64,
    pub energy_low: f64,
    pub energy_high: f64,
    pub dim: usize,
    pub rank: usize,
    /// Column-major orthonormal basis of shape `(dim, rank)`.
    basis: Vec<f64>,
    /// Row-major `S` matrix of shape `(rank, rank)`.
    s_mat: Vec<f64>,
    pub energy: f64,
    pub captured_energy: f64,
    pub count: usize,
    pub last_increase: usize,
    rng: Mt19937,
}

impl Default for FrahstEngine {
    fn default() -> Self {
        Self::new(0.96, 0.96, 0.98, 0).expect("default FRAHST config is valid")
    }
}

type FrahstStep = (Vec<f64>, Vec<f64>, usize, f64, f64, bool);

impl FrahstEngine {
    pub fn new(alpha: f64, energy_low: f64, energy_high: f64, seed: u32) -> KernelResult<Self> {
        Self::new_with_rng(alpha, energy_low, energy_high, Mt19937::from_seed(seed))
    }

    pub fn new_with_rng(
        alpha: f64,
        energy_low: f64,
        energy_high: f64,
        rng: Mt19937,
    ) -> KernelResult<Self> {
        if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
            return Err(KernelError::InvalidArgument(
                "alpha must be between zero and one.".into(),
            ));
        }
        if !energy_low.is_finite()
            || !energy_high.is_finite()
            || !(0.0 < energy_low && energy_low < energy_high && energy_high < 1.0)
        {
            return Err(KernelError::InvalidArgument(
                "Energy fractions must satisfy 0 < energy_low < energy_high < 1.".into(),
            ));
        }
        Ok(Self {
            alpha,
            energy_low,
            energy_high,
            dim: 0,
            rank: 1,
            basis: Vec::new(),
            s_mat: vec![1e-4],
            energy: 0.0,
            captured_energy: 0.0,
            count: 0,
            last_increase: 0,
            rng,
        })
    }

    pub fn set_mt_state(
        &mut self,
        keys: &[u32],
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> KernelResult<()> {
        self.rng = Mt19937::from_state_slice(keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    pub fn basis_row_major(&self) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f64; self.dim * self.rank];
        for r in 0..self.dim {
            for c in 0..self.rank {
                out[r * self.rank + c] = self.basis[c * self.dim + r];
            }
        }
        out
    }

    fn reflect(
        dim: usize,
        rank: usize,
        x: &[f64],
        q: &mut [f64],
        h: &[f64],
        s_mat: &mut [f64],
        residual_energy: f64,
    ) -> KernelResult<()> {
        let root = residual_energy.sqrt();
        let mut s_t = vec![0.0f64; rank * rank];
        for r in 0..rank {
            for c in 0..rank {
                s_t[c * rank + r] = s_mat[r * rank + c];
            }
        }
        let rhs: Vec<f64> = h.iter().map(|&hi| root * hi).collect();
        let b = solve_linear_system(&s_t, &rhs, rank)
            .ok_or_else(|| KernelError::InvalidArgument("Singular S matrix in FRAHST".into()))?;
        let b_norm = b.iter().map(|&v| v * v).sum::<f64>().sqrt();
        let length = 1.0_f64.hypot(b_norm);
        let phi = (0.5 + 0.5 / length).sqrt();
        let delta = phi / root;
        let v: Vec<f64> = b
            .iter()
            .map(|&bi| -(bi / length) / (2.0 * phi))
            .collect();

        for i in 0..rank {
            let vi_over_delta = v[i] / delta;
            for j in 0..rank {
                s_mat[i * rank + j] -= vi_over_delta * h[j];
            }
        }
        let mut coeff = vec![0.0f64; rank];
        for j in 0..rank {
            coeff[j] = delta * h[j] - v[j];
        }
        for d_idx in 0..dim {
            let mut q_dot = 0.0;
            for (j, &cj) in coeff.iter().enumerate() {
                q_dot += q[j * dim + d_idx] * cj;
            }
            let e_d = delta * x[d_idx] - q_dot;
            for (j, &vj) in v.iter().enumerate() {
                q[j * dim + d_idx] -= 2.0 * e_d * vj;
            }
        }
        Ok(())
    }

    fn step(&self, x: &[f64]) -> KernelResult<FrahstStep> {
        let d = self.dim;
        let r = self.rank;
        let mut h = vec![0.0f64; r];
        for (j, hj) in h.iter_mut().enumerate() {
            *hj = dot_f64(&self.basis[j * d..(j + 1) * d], x);
        }
        let energy_in = dot_f64(x, x);
        let captured_in = dot_f64(&h, &h);
        let residual_energy = energy_in - captured_in;
        let tolerance = f64::EPSILON.sqrt() * energy_in;
        if energy_in == 0.0 {
            return Ok((
                self.basis.clone(),
                self.s_mat.clone(),
                r,
                self.energy,
                self.captured_energy,
                false,
            ));
        }

        let mut q = self.basis.clone();
        let mut s_mat = vec![0.0f64; r * r];
        for i in 0..r {
            for j in 0..r {
                s_mat[i * r + j] = self.alpha * self.s_mat[i * r + j] + h[i] * h[j];
            }
        }
        if residual_energy > tolerance {
            Self::reflect(d, r, x, &mut q, &h, &mut s_mat, residual_energy)?;
        }

        let energy_out = self.alpha * self.energy + energy_in;
        let captured_out = self.alpha * self.captured_energy + captured_in;
        let mut rank_out = r;
        let mut increase = false;

        if captured_out < self.energy_low * energy_out && r < d {
            let mut residual = x.to_vec();
            for j in 0..r {
                let col = &q[j * d..(j + 1) * d];
                let proj = dot_f64(col, x);
                for (rd, &qd) in residual.iter_mut().zip(col.iter()) {
                    *rd -= qd * proj;
                }
            }
            // Second projection removes rounding error before normalization.
            for j in 0..r {
                let col = &q[j * d..(j + 1) * d];
                let proj = dot_f64(col, &residual);
                for (rd, &qd) in residual.iter_mut().zip(col.iter()) {
                    *rd -= qd * proj;
                }
            }
            let len_sq = dot_f64(&residual, &residual);
            if len_sq > tolerance {
                let inv_len = 1.0 / len_sq.sqrt();
                q.reserve(d);
                for &rd in &residual {
                    q.push(rd * inv_len);
                }
                let nr = r + 1;
                let mut expanded = vec![0.0f64; nr * nr];
                for i in 0..r {
                    expanded[i * nr..i * nr + r].copy_from_slice(&s_mat[i * r..(i + 1) * r]);
                }
                expanded[r * nr + r] = len_sq;
                s_mat = expanded;
                rank_out = nr;
                increase = true;
            }
        } else if captured_out > self.energy_high * energy_out && r > 1 {
            let nr = r - 1;
            q.truncate(nr * d);
            let mut shrunk = vec![0.0f64; nr * nr];
            for i in 0..nr {
                shrunk[i * nr..(i + 1) * nr].copy_from_slice(&s_mat[i * r..i * r + nr]);
            }
            s_mat = shrunk;
            rank_out = nr;
        }

        Ok((q, s_mat, rank_out, energy_out, captured_out, increase))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.alpha);
        w.write_f64(self.energy_low);
        w.write_f64(self.energy_high);
        w.write_usize(self.dim);
        w.write_usize(self.rank);
        w.write_vec_f64(&self.basis);
        w.write_vec_f64(&self.s_mat);
        w.write_f64(self.energy);
        w.write_f64(self.captured_energy);
        w.write_usize(self.count);
        w.write_usize(self.last_increase);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Frahst)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Frahst)?;
        let alpha = r.read_f64()?;
        let energy_low = r.read_f64()?;
        let energy_high = r.read_f64()?;
        let dim = r.read_usize()?;
        let rank = r.read_usize()?;
        let basis = r.read_vec_f64(10_000_000)?;
        let s_mat = r.read_vec_f64(1_000_000)?;
        let energy = r.read_f64()?;
        let captured_energy = r.read_f64()?;
        let count = r.read_usize()?;
        let last_increase = r.read_usize()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;

        let mut eng = Self::new_with_rng(alpha, energy_low, energy_high, rng)?;
        let expected_basis = dim
            .checked_mul(rank)
            .ok_or_else(|| KernelError::CorruptSnapshot("FRAHST basis overflow".into()))?;
        let expected_s = rank
            .checked_mul(rank)
            .ok_or_else(|| KernelError::CorruptSnapshot("FRAHST S matrix overflow".into()))?;
        if rank == 0
            || (dim > 0 && rank > dim)
            || basis.len() != expected_basis
            || s_mat.len() != expected_s
        {
            return Err(KernelError::CorruptSnapshot(
                "Invalid FRAHST snapshot state".into(),
            ));
        }
        eng.dim = dim;
        eng.rank = rank;
        eng.basis = basis;
        eng.s_mat = s_mat;
        eng.energy = energy;
        eng.captured_energy = captured_energy;
        eng.count = count;
        eng.last_increase = last_increase;
        Ok(eng)
    }
}

impl StreamingDetector for FrahstEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput("FRAHST does not accept NaN inputs"));
            }
        }
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch(
                "FRAHST requires at least 1 feature.".into(),
            ));
        }
        if self.dim == 0 {
            let d = x.len();
            let mut col = Vec::with_capacity(d);
            for _ in 0..d {
                col.push(self.rng.standard_normal());
            }
            let nrm = dot_f64(&col, &col).sqrt();
            if nrm > 0.0 {
                let inv = 1.0 / nrm;
                for v in &mut col {
                    *v *= inv;
                }
            }
            self.dim = d;
            self.basis = col;
        } else if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "FRAHST expects {} features, got {}",
                self.dim,
                x.len()
            )));
        }

        let (q, s_mat, rank_out, energy_out, captured_out, increase) = self.step(x)?;
        self.basis = q;
        self.s_mat = s_mat;
        self.rank = rank_out;
        self.energy = energy_out;
        self.captured_energy = captured_out;
        self.count += 1;
        if increase {
            self.last_increase = self.count;
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput("FRAHST does not accept NaN inputs"));
            }
        }
        if self.dim == 0 {
            return Ok(0.0);
        }
        if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "FRAHST expects {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        if self.count <= self.last_increase {
            return Ok(0.0);
        }
        let increase = self.step(x)?.5;
        Ok(if increase { 1.0 } else { 0.0 })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "FrahstEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyFrahstEngine {
    pub(crate) inner: FrahstEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyFrahstEngine {
    #[new]
    #[pyo3(signature = (alpha=0.96, energy_low=0.96, energy_high=0.98, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        alpha: f64,
        energy_low: f64,
        energy_high: f64,
        seed: u32,
        mt_keys: Option<Vec<u32>>,
        mt_pos: usize,
        mt_has_gauss: i32,
        mt_gauss: f64,
    ) -> PyResult<Self> {
        let rng = match mt_keys {
            Some(keys) => Mt19937::from_state_slice(&keys, mt_pos, mt_has_gauss, mt_gauss)?,
            None => Mt19937::from_seed(seed),
        };
        Ok(Self {
            inner: FrahstEngine::new_with_rng(alpha, energy_low, energy_high, rng)?,
        })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    #[getter]
    fn last_increase(&self) -> usize {
        self.inner.last_increase
    }

    #[getter]
    fn energy(&self) -> f64 {
        self.inner.energy
    }

    #[getter]
    fn captured_energy(&self) -> f64 {
        self.inner.captured_energy
    }

    fn basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.basis_row_major())
    }

    fn set_mt_state(
        &mut self,
        keys: Vec<u32>,
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> PyResult<()> {
        Ok(self.inner.set_mt_state(&keys, pos, has_gauss, gauss)?)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "FRAHST")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "FRAHST")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "FRAHST")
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
            inner: FrahstEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = FrahstEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frahst_subspace_shift_and_snapshot() {
        let mut eng = FrahstEngine::new(0.96, 0.96, 0.98, 0).unwrap();
        for _ in 0..10 {
            let s = eng.fit_score_partial(&[1.0, 0.0, 0.0]).unwrap();
            assert!(s == 0.0 || s == 1.0);
        }
        assert!(eng.score_partial(&[0.0, 5.0, 0.0]).unwrap() >= eng.score_partial(&[1.0, 0.0, 0.0]).unwrap());

        let snap = eng.to_bytes();
        let restored = FrahstEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.0, 5.0, 0.0]).unwrap(),
            restored.score_partial(&[0.0, 5.0, 0.0]).unwrap()
        );
    }
}
