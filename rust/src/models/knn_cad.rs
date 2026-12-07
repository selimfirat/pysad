use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::invert_matrix;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const KNNCAD_DIM: usize = 19;
const KNNCAD_K: usize = 27;
const KNNCAD_MIN_PROB: usize = KNNCAD_DIM + KNNCAD_K + 2; // 48

#[derive(Debug, Clone)]
pub struct KnnCadEngine {
    pub probationary_period: usize,
    recent: VecDeque<f64>,
    training: VecDeque<[f64; KNNCAD_DIM]>,
    calibration: VecDeque<[f64; KNNCAD_DIM]>,
    scores: VecDeque<f64>,
    record_count: usize,
    pred: i64,
    sigma: [f64; KNNCAD_DIM * KNNCAD_DIM],
    to_init: bool,
}

impl Default for KnnCadEngine {
    fn default() -> Self {
        Self {
            probationary_period: 48,
            recent: VecDeque::new(),
            training: VecDeque::new(),
            calibration: VecDeque::new(),
            scores: VecDeque::new(),
            record_count: 0,
            pred: -1,
            sigma: [0.0f64; KNNCAD_DIM * KNNCAD_DIM],
            to_init: true,
        }
    }
}

impl KnnCadEngine {
    pub fn new(probationary_period: usize) -> KernelResult<Self> {
        if probationary_period < KNNCAD_MIN_PROB {
            return Err(KernelError::InvalidArgument(format!(
                "probationary_period must be >= {KNNCAD_MIN_PROB}"
            )));
        }
        let mut sigma = [0.0f64; KNNCAD_DIM * KNNCAD_DIM];
        for i in 0..KNNCAD_DIM {
            sigma[i * KNNCAD_DIM + i] = 1.0;
        }
        Ok(Self {
            probationary_period,
            recent: VecDeque::with_capacity(KNNCAD_DIM - 1),
            training: VecDeque::with_capacity(probationary_period),
            calibration: VecDeque::with_capacity(probationary_period),
            scores: VecDeque::with_capacity(probationary_period),
            record_count: 0,
            pred: -1,
            sigma,
            to_init: true,
        })
    }

    #[inline]
    fn make_shingle(&self, val: f64) -> [f64; KNNCAD_DIM] {
        let mut out = [0.0f64; KNNCAD_DIM];
        for (i, &v) in self.recent.iter().enumerate() {
            out[i] = v;
        }
        out[KNNCAD_DIM - 1] = val;
        out
    }

    fn compute_sigma_at(&self, record_count: usize) -> [f64; KNNCAD_DIM * KNNCAD_DIM] {
        let ost = record_count % self.probationary_period;
        if ost == 0 || ost == (self.probationary_period / 2) {
            let mut xtx = [0.0f64; KNNCAD_DIM * KNNCAD_DIM];
            for row in &self.training {
                for i in 0..KNNCAD_DIM {
                    let xi = row[i];
                    for j in i..KNNCAD_DIM {
                        xtx[i * KNNCAD_DIM + j] += xi * row[j];
                    }
                }
            }
            for i in 0..KNNCAD_DIM {
                for j in 0..i {
                    xtx[i * KNNCAD_DIM + j] = xtx[j * KNNCAD_DIM + i];
                }
            }
            if let Some(inv) = invert_matrix(&xtx, KNNCAD_DIM) {
                let mut out = [0.0f64; KNNCAD_DIM * KNNCAD_DIM];
                out.copy_from_slice(&inv);
                return out;
            }
        }
        self.sigma
    }

    fn ncm(&self, item: &[f64; KNNCAD_DIM], sigma: &[f64; KNNCAD_DIM * KNNCAD_DIM], item_in_array: bool) -> f64 {
        let n = self.training.len();
        let mut arr = Vec::with_capacity(n);
        for tr in &self.training {
            let mut diff = [0.0f64; KNNCAD_DIM];
            for j in 0..KNNCAD_DIM {
                diff[j] = tr[j] - item[j];
            }
            // (diff @ sigma) @ diff
            let mut q = 0.0f64;
            for j in 0..KNNCAD_DIM {
                let mut row_dot = 0.0f64;
                for c in 0..KNNCAD_DIM {
                    row_dot += diff[c] * sigma[c * KNNCAD_DIM + j];
                }
                q += row_dot * diff[j];
            }
            arr.push(q);
        }
        let take = (KNNCAD_K + usize::from(item_in_array)).min(n);
        if take == 0 {
            return 0.0;
        }
        arr.select_nth_unstable_by(take - 1, |a, b| a.total_cmp(b));
        arr[..take].iter().sum()
    }

    fn build_calibration_scores(&self, sigma: &[f64; KNNCAD_DIM * KNNCAD_DIM]) -> VecDeque<f64> {
        let mut s = VecDeque::with_capacity(self.training.len());
        for tr in &self.training {
            s.push_back(self.ncm(tr, sigma, true));
        }
        s
    }

    fn fit_internal(&mut self, value: f64, precomputed_ncm: Option<f64>) {
        if self.to_init {
            self.to_init = false;
        }
        let full = self.recent.len() == KNNCAD_DIM - 1;
        let new_item = if full { Some(self.make_shingle(value)) } else { None };
        if self.recent.len() == KNNCAD_DIM - 1 {
            self.recent.pop_front();
        }
        self.recent.push_back(value);
        self.record_count += 1;
        if !full {
            return;
        }
        let item = new_item.unwrap();
        if self.record_count < self.probationary_period {
            self.training.push_back(item);
        } else {
            self.sigma = self.compute_sigma_at(self.record_count);
            if self.scores.is_empty() {
                self.scores = self.build_calibration_scores(&self.sigma);
            }
            let new_score = precomputed_ncm.unwrap_or_else(|| self.ncm(&item, &self.sigma, false));
            if self.record_count >= 2 * self.probationary_period {
                self.training.pop_front();
                if let Some(old_cal) = self.calibration.pop_front() {
                    self.training.push_back(old_cal);
                }
            }
            self.scores.pop_front();
            self.calibration.push_back(item);
            self.scores.push_back(new_score);
        }
    }

    fn score_internal(&self, value: f64) -> (f64, Option<f64>) {
        if self.to_init || self.recent.len() < KNNCAD_DIM - 1 {
            return (0.0, None);
        }
        let rc = self.record_count + 1;
        if rc < self.probationary_period {
            return (0.0, None);
        }
        let new_item = self.make_shingle(value);
        let sigma = self.compute_sigma_at(rc);
        let new_score = self.ncm(&new_item, &sigma, false);
        if self.scores.is_empty() {
            let cal_scores = self.build_calibration_scores(&sigma);
            let cnt = cal_scores.iter().filter(|&&v| v < new_score).count();
            return ((cnt as f64) / (cal_scores.len() as f64), Some(new_score));
        }
        let cnt = self.scores.iter().filter(|&&v| v < new_score).count();
        ((cnt as f64) / (self.scores.len() as f64), Some(new_score))
    }

    pub fn fit_scalar(&mut self, value: f64) {
        self.fit_internal(value, None);
    }

    pub fn score_scalar(&self, value: f64) -> f64 {
        self.score_internal(value).0
    }

    pub fn fit_score_scalar(&mut self, value: f64) -> f64 {
        let (score, ncm_opt) = self.score_internal(value);
        self.fit_internal(value, ncm_opt);
        if self.pred > 0 {
            self.pred -= 1;
            return 0.5;
        } else if score >= 0.9965 {
            self.pred = (self.probationary_period / 5) as i64;
        }
        score
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.probationary_period);
        w.write_usize(self.record_count);
        w.write_i64(self.pred);
        w.write_bool(self.to_init);
        w.write_vec_f64(&self.sigma);
        let rec: Vec<f64> = self.recent.iter().copied().collect();
        w.write_vec_f64(&rec);
        let sc: Vec<f64> = self.scores.iter().copied().collect();
        w.write_vec_f64(&sc);
        w.write_usize(self.training.len());
        for row in &self.training {
            w.write_vec_f64(row);
        }
        w.write_usize(self.calibration.len());
        for row in &self.calibration {
            w.write_vec_f64(row);
        }
        w.finish(ModelTag::KnnCad)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::KnnCad)?;
        let probationary_period = r.read_usize()?;
        let record_count = r.read_usize()?;
        let pred = r.read_i64()?;
        let to_init = r.read_bool()?;
        let sig_v = r.read_vec_f64(1024)?;
        if sig_v.len() != KNNCAD_DIM * KNNCAD_DIM {
            return Err(KernelError::CorruptSnapshot("Invalid sigma len".into()));
        }
        let mut sigma = [0.0f64; KNNCAD_DIM * KNNCAD_DIM];
        sigma.copy_from_slice(&sig_v);
        let recent = VecDeque::from(r.read_vec_f64(KNNCAD_DIM)?);
        let scores = VecDeque::from(r.read_vec_f64(10_000_000)?);
        let nt = r.read_usize()?;
        let mut training = VecDeque::with_capacity(nt);
        for _ in 0..nt {
            let v = r.read_vec_f64(KNNCAD_DIM)?;
            if v.len() != KNNCAD_DIM {
                return Err(KernelError::CorruptSnapshot("Invalid training row".into()));
            }
            let mut arr = [0.0f64; KNNCAD_DIM];
            arr.copy_from_slice(&v);
            training.push_back(arr);
        }
        let nc = r.read_usize()?;
        let mut calibration = VecDeque::with_capacity(nc);
        for _ in 0..nc {
            let v = r.read_vec_f64(KNNCAD_DIM)?;
            if v.len() != KNNCAD_DIM {
                return Err(KernelError::CorruptSnapshot("Invalid calibration row".into()));
            }
            let mut arr = [0.0f64; KNNCAD_DIM];
            arr.copy_from_slice(&v);
            calibration.push_back(arr);
        }
        r.finish()?;
        Ok(Self {
            probationary_period,
            recent,
            training,
            calibration,
            scores,
            record_count,
            pred,
            sigma,
            to_init,
        })
    }
}

impl StreamingDetector for KnnCadEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "KNNCAD expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "KNNCAD expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.score_scalar(x[0]))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "KNNCAD expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.fit_score_scalar(x[0]))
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
                "KNNCAD expects 1 feature, got {d}"
            )));
        }
        for i in 0..n {
            out[i] = self.fit_score_scalar(x[i]);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "KnnCadEngine", module = "pysad_kernels")]
pub struct PyKnnCadEngine {
    pub inner: KnnCadEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKnnCadEngine {
    #[new]
    #[pyo3(signature = (probationary_period=150))]
    fn new(probationary_period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: KnnCadEngine::new(probationary_period)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("KNNCAD expects 1 feature".into()).into());
        }
        self.inner.fit_scalar(arr[0]);
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("KNNCAD expects 1 feature".into()).into());
        }
        Ok(self.inner.score_scalar(arr[0]))
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("KNNCAD expects 1 feature".into()).into());
        }
        Ok(self.inner.fit_score_scalar(arr[0]))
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: KnnCadEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = KnnCadEngine::from_bytes(state)?;
        Ok(())
    }
}
