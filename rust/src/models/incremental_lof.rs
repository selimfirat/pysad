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

pub(crate) const LOF_EPS: f64 = 1e-10;

#[derive(Debug, Clone, Default)]
pub struct IncrementalLofEngine {
    pub num_neighbors: usize,
    pub window_size: usize,
    pub num_instances: usize,
    pub num_features: usize,
    pub(crate) next: usize,
    pub(crate) x_buf: Vec<f64>,          // (window_size, d)
    pub(crate) neighbors: Vec<usize>,    // (window_size, k)
    pub(crate) neighbor_dists: Vec<f64>, // (window_size, k)
    pub(crate) k_dists: Vec<f64>,        // (window_size)
    pub(crate) reach_dists: Vec<f64>,    // (window_size)
}

impl IncrementalLofEngine {
    pub fn new(num_neighbors: usize, window_size: usize) -> KernelResult<Self> {
        if window_size < num_neighbors + 2 {
            return Err(KernelError::InvalidArgument(format!(
                "window_size must be >= num_neighbors + 2 ({})",
                num_neighbors + 2
            )));
        }
        Ok(Self {
            num_neighbors,
            window_size,
            num_instances: 0,
            num_features: 0,
            next: 0,
            x_buf: Vec::new(),
            neighbors: vec![0usize; window_size * num_neighbors],
            neighbor_dists: vec![0.0f64; window_size * num_neighbors],
            k_dists: vec![0.0f64; window_size],
            reach_dists: vec![0.0f64; window_size],
        })
    }

    pub(crate) fn update_neighbors(&mut self, indices: &[usize], exclude: Option<usize>) {
        let n = self.num_instances;
        let k = self.num_neighbors;
        let d = self.num_features;
        let mut pairs = vec![(0.0f64, 0usize); n];
        for &slot in indices {
            let xs = &self.x_buf[slot * d..(slot + 1) * d];
            for j in 0..n {
                pairs[j] = if j == slot || exclude == Some(j) {
                    (f64::INFINITY, j)
                } else {
                    (sq_dist_f64(xs, &self.x_buf[j * d..(j + 1) * d]).sqrt(), j)
                };
            }
            pairs.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            let mut max_d = 0.0f64;
            for t in 0..k {
                let (dv, j) = pairs[t];
                self.neighbors[slot * k + t] = j;
                self.neighbor_dists[slot * k + t] = dv;
                if dv > max_d {
                    max_d = dv;
                }
            }
            self.k_dists[slot] = max_d;
        }
    }

    pub(crate) fn update_reach_dists(&mut self, indices: &[usize]) {
        let k = self.num_neighbors;
        for &slot in indices {
            let mut sum = 0.0f64;
            for t in 0..k {
                let nb = self.neighbors[slot * k + t];
                let kd = self.k_dists[nb];
                let nd = self.neighbor_dists[slot * k + t];
                sum += if kd > nd { kd } else { nd };
            }
            self.reach_dists[slot] = sum / (k as f64);
        }
    }

    fn reverse_neighbors(&self, updated: &[usize]) -> Vec<usize> {
        let k = self.num_neighbors;
        let mut set = updated.to_vec();
        for &u in updated {
            for t in 0..k {
                let q = self.neighbors[u * k + t];
                let q_nbs = &self.neighbors[q * k..(q + 1) * k];
                if q_nbs.contains(&u) {
                    set.push(q);
                }
            }
        }
        set.sort_unstable();
        set.dedup();
        set
    }

    pub(crate) fn insert_slot(&mut self, p: usize) {
        let n = self.num_instances;
        let k = self.num_neighbors;
        let d = self.num_features;
        let xp = self.x_buf[p * d..(p + 1) * d].to_vec();
        let mut pairs = Vec::with_capacity(n);
        let mut updated = Vec::new();
        for j in 0..n {
            if j == p {
                pairs.push((f64::INFINITY, j));
                continue;
            }
            let dist = sq_dist_f64(&xp, &self.x_buf[j * d..(j + 1) * d]).sqrt();
            pairs.push((dist, j));
            if dist < self.k_dists[j] {
                let nbs_d = &mut self.neighbor_dists[j * k..(j + 1) * k];
                let mut far_t = 0usize;
                let mut far_d = nbs_d[0];
                for (t, &dv) in nbs_d.iter().enumerate().skip(1) {
                    if dv > far_d {
                        far_d = dv;
                        far_t = t;
                    }
                }
                self.neighbors[j * k + far_t] = p;
                nbs_d[far_t] = dist;
                let mut new_max = 0.0f64;
                for &v in nbs_d.iter() {
                    if v > new_max {
                        new_max = v;
                    }
                }
                self.k_dists[j] = new_max;
                updated.push(j);
            }
        }
        pairs.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        let mut p_max = 0.0f64;
        for t in 0..k {
            let (dv, j) = pairs[t];
            self.neighbors[p * k + t] = j;
            self.neighbor_dists[p * k + t] = dv;
            if dv > p_max {
                p_max = dv;
            }
        }
        self.k_dists[p] = p_max;
        let mut to_update = self.reverse_neighbors(&updated);
        to_update.push(p);
        to_update.sort_unstable();
        to_update.dedup();
        self.update_reach_dists(&to_update);
    }

    fn delete_slot(&mut self, p: usize) {
        let k = self.num_neighbors;
        let mut updated = Vec::new();
        for i in 0..self.num_instances {
            if i == p {
                continue;
            }
            if self.neighbors[i * k..(i + 1) * k].contains(&p) {
                updated.push(i);
            }
        }
        self.update_neighbors(&updated, Some(p));
        let mut lrds = self.reverse_neighbors(&updated);
        lrds.retain(|&idx| idx != p);
        self.update_reach_dists(&lrds);
    }

    pub(crate) fn lof_of_slot(&self, slot: usize) -> f64 {
        let k = self.num_neighbors;
        let reach = self.reach_dists[slot];
        let mut max_nb_reach = 0.0f64;
        for t in 0..k {
            let r = self.reach_dists[self.neighbors[slot * k + t]];
            if r > max_nb_reach {
                max_nb_reach = r;
            }
        }
        let largest = reach.max(max_nb_reach);
        let floor = if largest > 0.0 { LOF_EPS * largest } else { 1.0 };
        let mut inv_mean = 0.0f64;
        for t in 0..k {
            inv_mean += 1.0 / (self.reach_dists[self.neighbors[slot * k + t]] + floor);
        }
        inv_mean /= k as f64;
        (reach + floor) * inv_mean
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_neighbors);
        w.write_usize(self.window_size);
        w.write_usize(self.num_instances);
        w.write_usize(self.num_features);
        w.write_usize(self.next);
        w.write_vec_f64(&self.x_buf);
        w.write_vec_usize(&self.neighbors);
        w.write_vec_f64(&self.neighbor_dists);
        w.write_vec_f64(&self.k_dists);
        w.write_vec_f64(&self.reach_dists);
        w.finish(ModelTag::IncrementalLof)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::IncrementalLof)?;
        let num_neighbors = r.read_usize()?;
        let window_size = r.read_usize()?;
        let num_instances = r.read_usize()?;
        let num_features = r.read_usize()?;
        let next = r.read_usize()?;
        let x_buf = r.read_vec_f64(100_000_000)?;
        let neighbors = r.read_vec_usize(100_000_000)?;
        let neighbor_dists = r.read_vec_f64(100_000_000)?;
        let k_dists = r.read_vec_f64(10_000_000)?;
        let reach_dists = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Ok(Self {
            num_neighbors,
            window_size,
            num_instances,
            num_features,
            next,
            x_buf,
            neighbors,
            neighbor_dists,
            k_dists,
            reach_dists,
        })
    }
}

impl StreamingDetector for IncrementalLofEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_instances == 0 && self.num_features == 0 {
            self.num_features = d;
            self.x_buf = vec![0.0f64; self.window_size * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        let p = self.next;
        if self.num_instances == self.window_size {
            self.delete_slot(p);
        }
        self.x_buf[p * d..(p + 1) * d].copy_from_slice(x);
        self.next = (p + 1) % self.window_size;
        if self.num_instances < self.window_size {
            self.num_instances += 1;
        }
        let n = self.num_instances;
        let k = self.num_neighbors;
        if n == k + 1 {
            let all: Vec<usize> = (0..n).collect();
            self.update_neighbors(&all, None);
            self.update_reach_dists(&all);
        } else if n > k + 1 {
            self.insert_slot(p);
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let n = self.num_instances;
        let k = self.num_neighbors;
        if n <= k {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let mut pairs: Vec<(f64, usize)> = (0..n)
            .map(|i| (sq_dist_f64(x, &self.x_buf[i * d..(i + 1) * d]).sqrt(), i))
            .collect();
        pairs.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));

        let mut reach_sum = 0.0f64;
        let mut max_nb_reach = 0.0f64;
        for &(dist, nb) in &pairs[..k] {
            let kd = self.k_dists[nb];
            reach_sum += if kd > dist { kd } else { dist };
            let r = self.reach_dists[nb];
            if r > max_nb_reach {
                max_nb_reach = r;
            }
        }
        let reach = reach_sum / (k as f64);
        let largest = reach.max(max_nb_reach);
        let floor = if largest > 0.0 { LOF_EPS * largest } else { 1.0 };
        let mut inv_mean = 0.0f64;
        for &(_, nb) in &pairs[..k] {
            inv_mean += 1.0 / (self.reach_dists[nb] + floor);
        }
        inv_mean /= k as f64;
        Ok((reach + floor) * inv_mean)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "IncrementalLofEngine", module = "pysad_kernels")]
pub struct PyIncrementalLofEngine {
    pub inner: IncrementalLofEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyIncrementalLofEngine {
    #[new]
    #[pyo3(signature = (num_neighbors=10, window_size=1000))]
    fn new(num_neighbors: usize, window_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: IncrementalLofEngine::new(num_neighbors, window_size)?,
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: IncrementalLofEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = IncrementalLofEngine::from_bytes(state)?;
        Ok(())
    }
}
