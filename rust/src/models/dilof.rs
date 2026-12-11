use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::incremental_lof::{IncrementalLofEngine, LOF_EPS};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const DILOF_LR: f64 = 0.3;
const DILOF_DECAY: f64 = 0.95;
const DILOF_ITERS: usize = 20;
const DILOF_LAMBDA: f64 = 0.001;
const DILOF_MAX_EXP_LOF: f64 = 50.0;

#[inline]
fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

#[derive(Debug, Clone, Default)]
pub struct DilofEngine {
    pub lof: IncrementalLofEngine,
    pub threshold: Option<f64>,
    last_outlier: Option<Vec<f64>>,
    last_outlier_lof: f64,
}

impl DilofEngine {
    pub fn new(
        num_neighbors: usize,
        window_size: usize,
        threshold: Option<f64>,
    ) -> KernelResult<Self> {
        if window_size < 2 * num_neighbors + 2 {
            return Err(KernelError::InvalidArgument(format!(
                "window_size must be at least 2 * num_neighbors + 2 = {}",
                2 * num_neighbors + 2
            )));
        }
        Ok(Self {
            lof: IncrementalLofEngine::new(num_neighbors, window_size)?,
            threshold,
            last_outlier: None,
            last_outlier_lof: 0.0,
        })
    }

    fn skips(&self, x: &[f64]) -> bool {
        let Some(ref last) = self.last_outlier else {
            return false;
        };
        let n = self.lof.num_instances;
        let k = self.lof.num_neighbors;
        if n == 0 || last.len() != x.len() {
            return false;
        }
        let mut nn_sum = 0.0f64;
        for i in 0..n {
            let mut m = f64::INFINITY;
            for t in 0..k {
                let d = self.lof.neighbor_dists[i * k + t];
                if d < m {
                    m = d;
                }
            }
            nn_sum += m;
        }
        let mean_nn_dist = nn_sum / (n as f64);
        sq_dist_f64(x, last).sqrt() < mean_nn_dist
    }

    fn summarize(&mut self) {
        let k = self.lof.num_neighbors;
        let w = self.lof.window_size;
        let d = self.lof.num_features;
        let half = w / 2;
        let size = half / 2;

        let lofs: Vec<f64> = (0..half).map(|i| self.lof.lof_of_slot(i)).collect();
        let mut dists = vec![0.0f64; half * half];
        let mut max_dists = vec![0.0f64; half];
        for i in 0..half {
            let xi = &self.lof.x_buf[i * d..(i + 1) * d];
            let mut mx = 0.0f64;
            for j in (i + 1)..half {
                let dv = sq_dist_f64(xi, &self.lof.x_buf[j * d..(j + 1) * d]).sqrt();
                dists[i * half + j] = dv;
                dists[j * half + i] = dv;
                if dv > mx {
                    mx = dv;
                }
            }
            for j in 0..i {
                let dv = dists[i * half + j];
                if dv > mx {
                    mx = dv;
                }
            }
            max_dists[i] = mx;
        }

        let mut neighbors = vec![0usize; half * k];
        let mut kth = vec![0usize; half];
        let mut k_dists = vec![0.0f64; half];
        for i in 0..half {
            let mut row: Vec<(f64, usize)> = (0..half)
                .map(|j| {
                    let dv = if i == j { f64::INFINITY } else { dists[i * half + j] };
                    (dv, j)
                })
                .collect();
            row.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            let mut max_d = -1.0f64;
            let mut max_nb = 0usize;
            for t in 0..k {
                let (dv, nb) = row[t];
                neighbors[i * k + t] = nb;
                if dv > max_d {
                    max_d = dv;
                    max_nb = nb;
                }
            }
            k_dists[i] = max_d;
            kth[i] = max_nb;
        }

        let floored_k_dists: Vec<f64> = (0..half)
            .map(|i| k_dists[i] + if max_dists[i] > 0.0 { LOF_EPS * max_dists[i] } else { 1.0 })
            .collect();

        let shares: Vec<f64> = lofs.iter().map(|&v| sigmoid(v).exp()).collect();
        let share_sum: f64 = shares.iter().sum();
        let mut neighbor_shares = vec![0.0f64; half];
        let mut ns_sum = 0.0f64;
        for i in 0..half {
            let mut s = 0.0f64;
            for t in 0..k {
                s += shares[neighbors[i * k + t]];
            }
            neighbor_shares[i] = s;
            ns_sum += s;
        }
        let mean_ns = ns_sum / (half as f64);

        let self_ratios: Vec<f64> = (0..half)
            .map(|i| {
                (k_dists[i] + (neighbor_shares[i] / share_sum) * (max_dists[i] - k_dists[i]))
                    / floored_k_dists[i]
            })
            .collect();

        for i in 0..half {
            if neighbor_shares[i] > mean_ns {
                let lo = k_dists[i];
                let hi = 2.0 * shares[i] * lo;
                for j in 0..half {
                    let dij = dists[i * half + j];
                    if dij > lo && dij < hi {
                        kth[i] = j;
                        break;
                    }
                }
            }
        }
        let kth_ratios: Vec<f64> = (0..half)
            .map(|i| dists[i * half + kth[i]] / floored_k_dists[i])
            .collect();
        let shape: Vec<f64> = lofs
            .iter()
            .map(|&v| v.min(DILOF_MAX_EXP_LOF).exp())
            .collect();

        let mut y = vec![0.5f64; half];
        let mut lr = DILOF_LR;
        let mut grads = vec![0.0f64; half];
        for _ in 0..DILOF_ITERS {
            lr *= DILOF_DECAY;
            grads.fill(0.0);
            let mut y_sum = 0.0f64;
            for i in 0..half {
                grads[kth[i]] += y[i] * kth_ratios[i];
                y_sum += y[i];
            }
            let pen = DILOF_LAMBDA * (y_sum - (size as f64));
            for i in 0..half {
                let g = grads[i]
                    + self_ratios[i]
                    - shape[i]
                    + pen
                    + 2.0 * ((y[i] - 1.0).max(0.0) + y[i].min(0.0));
                y[i] -= lr * g;
            }
        }

        let mut ranked: Vec<(usize, f64)> = y.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut summary: Vec<usize> = ranked[..size].iter().map(|v| v.0).collect();
        summary.sort_unstable();

        let n_kept = summary.len() + (w - half);
        let mut kept_buf = vec![0.0f64; n_kept * d];
        let mut out_idx = 0usize;
        for &src in &summary {
            kept_buf[out_idx * d..(out_idx + 1) * d]
                .copy_from_slice(&self.lof.x_buf[src * d..(src + 1) * d]);
            out_idx += 1;
        }
        for src in half..w {
            kept_buf[out_idx * d..(out_idx + 1) * d]
                .copy_from_slice(&self.lof.x_buf[src * d..(src + 1) * d]);
            out_idx += 1;
        }
        self.lof.x_buf[..n_kept * d].copy_from_slice(&kept_buf);
        self.lof.num_instances = n_kept;
        self.lof.next = n_kept;
        let all: Vec<usize> = (0..n_kept).collect();
        self.lof.update_neighbors(&all, None);
        self.lof.update_reach_dists(&all);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        let lof_bytes = self.lof.to_bytes();
        w.write_bytes(&lof_bytes);
        match self.threshold {
            Some(th) => {
                w.write_bool(true);
                w.write_f64(th);
            }
            None => w.write_bool(false),
        }
        match &self.last_outlier {
            Some(lo) => {
                w.write_bool(true);
                w.write_vec_f64(lo);
            }
            None => w.write_bool(false),
        }
        w.write_f64(self.last_outlier_lof);
        w.finish(ModelTag::Dilof)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Dilof)?;
        let lof_bytes = r.read_bytes(100_000_000)?;
        let lof = IncrementalLofEngine::from_bytes(&lof_bytes)?;
        let threshold = if r.read_bool()? {
            Some(r.read_f64()?)
        } else {
            None
        };
        let last_outlier = if r.read_bool()? {
            Some(r.read_vec_f64(1_000_000)?)
        } else {
            None
        };
        let last_outlier_lof = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            lof,
            threshold,
            last_outlier,
            last_outlier_lof,
        })
    }
}

impl StreamingDetector for DilofEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if self.skips(x) {
            self.last_outlier = Some(x.to_vec());
            return Ok(());
        }
        self.last_outlier = None;

        let p = self.lof.next;
        let d = x.len();
        if self.lof.num_instances == 0 && self.lof.num_features == 0 {
            self.lof.num_features = d;
            self.lof.x_buf = vec![0.0f64; self.lof.window_size * d];
        } else if d != self.lof.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.lof.num_features
            )));
        }
        self.lof.x_buf[p * d..(p + 1) * d].copy_from_slice(x);
        self.lof.next = (p + 1) % self.lof.window_size;
        self.lof.num_instances += 1;
        let n = self.lof.num_instances;
        let k = self.lof.num_neighbors;
        if n == k + 1 {
            let all: Vec<usize> = (0..n).collect();
            self.lof.update_neighbors(&all, None);
            self.lof.update_reach_dists(&all);
        } else if n > k + 1 {
            self.lof.insert_slot(p);
        }

        if let Some(th) = self.threshold {
            if n > k {
                let lof_val = self.lof.lof_of_slot(p);
                if lof_val > th {
                    self.last_outlier = Some(x.to_vec());
                    self.last_outlier_lof = lof_val;
                }
            }
        }
        if n == self.lof.window_size {
            self.summarize();
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let score = self.lof.score_partial(x)?;
        if self.skips(x) {
            Ok(score.max(self.last_outlier_lof))
        } else {
            Ok(score)
        }
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "DilofEngine", module = "pysad_kernels")]
pub struct PyDilofEngine {
    pub inner: DilofEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyDilofEngine {
    #[new]
    #[pyo3(signature = (num_neighbors=8, window_size=400, threshold=Some(1.5)))]
    fn new(num_neighbors: usize, window_size: usize, threshold: Option<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: DilofEngine::new(num_neighbors, window_size, threshold)?,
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
    fn num_instances(&self) -> usize {
        self.inner.lof.num_instances
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: DilofEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = DilofEngine::from_bytes(state)?;
        Ok(())
    }
}
