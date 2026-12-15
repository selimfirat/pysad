use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::{dot_f64, sq_dist_f64};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const MIN_BANDWIDTH: f64 = 1e-12;

#[derive(Debug, Clone, Default)]
pub struct KelosEngine {
    pub window_size: usize,
    pub radius: f64,
    pub num_neighbors: usize,
    pub num_features: usize,
    points: Vec<f64>,
    labels: Vec<usize>,
    counts: Vec<i64>,
    sums: Vec<f64>,
    num: usize,
    next: usize,
}

impl KelosEngine {
    pub fn new(window_size: usize, radius: f64, num_neighbors: usize) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be a positive integer.".into(),
            ));
        }
        Ok(Self {
            window_size,
            radius,
            num_neighbors,
            num_features: 0,
            points: Vec::new(),
            labels: vec![0usize; window_size],
            counts: vec![0i64; window_size],
            sums: Vec::new(),
            num: 0,
            next: 0,
        })
    }

    fn insert_into(
        &self,
        x: &[f64],
        counts: &mut [i64],
        sums: &mut [f64],
    ) -> usize {
        let d = self.num_features;
        if self.num == self.window_size {
            let oldest = self.labels[self.next];
            counts[oldest] -= 1;
            if counts[oldest] == 0 {
                sums[oldest * d..(oldest + 1) * d].fill(0.0);
            } else {
                let expired = &self.points[self.next * d..(self.next + 1) * d];
                let sum_slice = &mut sums[oldest * d..(oldest + 1) * d];
                for j in 0..d {
                    sum_slice[j] -= expired[j];
                }
            }
        }
        let mut free_slot = None;
        let mut best_cluster = None;
        let mut best_dist = f64::INFINITY;
        for c in 0..self.window_size {
            let cnt = counts[c];
            if cnt == 0 {
                if free_slot.is_none() {
                    free_slot = Some(c);
                }
                continue;
            }
            let inv = 1.0 / (cnt as f64);
            let s_slice = &sums[c * d..(c + 1) * d];
            let mut sq = 0.0f64;
            for j in 0..d {
                let diff = s_slice[j] * inv - x[j];
                sq += diff * diff;
            }
            let dist = sq.sqrt();
            if dist < best_dist {
                best_dist = dist;
                best_cluster = Some(c);
            }
        }
        let cluster = if let Some(c) = best_cluster {
            if best_dist < self.radius {
                c
            } else {
                free_slot.expect("free slot must exist")
            }
        } else {
            free_slot.expect("free slot must exist")
        };
        counts[cluster] += 1;
        let sum_slice = &mut sums[cluster * d..(cluster + 1) * d];
        for j in 0..d {
            sum_slice[j] += x[j];
        }
        cluster
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_f64(self.radius);
        w.write_usize(self.num_neighbors);
        w.write_usize(self.num_features);
        w.write_usize(self.num);
        w.write_usize(self.next);
        w.write_vec_f64(&self.points);
        w.write_vec_usize(&self.labels);
        w.write_vec_i64(&self.counts);
        w.write_vec_f64(&self.sums);
        w.finish(ModelTag::Kelos)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Kelos)?;
        let window_size = r.read_usize()?;
        let radius = r.read_f64()?;
        let num_neighbors = r.read_usize()?;
        let num_features = r.read_usize()?;
        let num = r.read_usize()?;
        let next = r.read_usize()?;
        let points = r.read_vec_f64(100_000_000)?;
        let labels = r.read_vec_usize(20_000_000)?;
        let counts = r.read_vec_i64(20_000_000)?;
        let sums = r.read_vec_f64(100_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            radius,
            num_neighbors,
            num_features,
            points,
            labels,
            counts,
            sums,
            num,
            next,
        })
    }
}

impl StreamingDetector for KelosEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.points = vec![0.0f64; self.window_size * d];
            self.sums = vec![0.0f64; self.window_size * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        let mut counts = std::mem::take(&mut self.counts);
        let mut sums = std::mem::take(&mut self.sums);
        let cluster = self.insert_into(x, &mut counts, &mut sums);
        self.counts = counts;
        self.sums = sums;
        self.labels[self.next] = cluster;
        self.points[self.next * d..(self.next + 1) * d].copy_from_slice(x);
        self.next = (self.next + 1) % self.window_size;
        self.num = (self.num + 1).min(self.window_size);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_features == 0 {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }

        let mut counts = self.counts.clone();
        let mut sums = self.sums.clone();
        self.insert_into(x, &mut counts, &mut sums);

        let mut weights = Vec::new();
        let mut centers = Vec::new();
        for c in 0..self.window_size {
            if counts[c] > 0 {
                let wt = counts[c] as f64;
                weights.push(wt);
                let s = &sums[c * d..(c + 1) * d];
                for j in 0..d {
                    centers.push(s[j] / wt - x[j]);
                }
            }
        }
        let m = weights.len();
        let k = self.num_neighbors.min(m);
        if k == 0 {
            return Ok(0.0);
        }

        let mut sq_norms: Vec<(f64, usize)> = (0..m)
            .map(|c| {
                let row = &centers[c * d..(c + 1) * d];
                (dot_f64(row, row), c)
            })
            .collect();
        if k < m {
            sq_norms.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        }

        let mut log_densities = Vec::with_capacity(k + 1);
        let mut neigh = Vec::with_capacity(m);
        let mut omega = vec![0.0f64; k];
        let mut offsets = vec![0.0f64; d];
        let inv_exp = -1.0 / ((d + 1) as f64);
        let factor = 1.06 * (k as f64).powf(inv_exp);
        let ln_sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt().ln();

        for row_idx in 0..=k {
            let p_slice: &[f64] = if row_idx == 0 {
                &[]
            } else {
                let c_idx = sq_norms[row_idx - 1].1;
                &centers[c_idx * d..(c_idx + 1) * d]
            };

            neigh.clear();
            for j in 0..m {
                let c_row = &centers[j * d..(j + 1) * d];
                let d2 = if row_idx == 0 {
                    sq_norms
                        .iter()
                        .find(|&&(_, idx)| idx == j)
                        .map_or_else(|| dot_f64(c_row, c_row), |&(v, _)| v)
                } else {
                    sq_dist_f64(c_row, p_slice)
                };
                neigh.push((d2, j));
            }
            if k < m {
                neigh.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            }

            let mut w_sum = 0.0f64;
            for idx in 0..k {
                let w = weights[neigh[idx].1];
                omega[idx] = w;
                w_sum += w;
            }
            for w in &mut omega {
                *w /= w_sum;
            }

            offsets.fill(0.0);
            let mut mean_sq = 0.0f64;
            for idx in 0..k {
                let (d2, c_idx) = neigh[idx];
                let w = omega[idx];
                mean_sq += w * d2;
                let c_row = &centers[c_idx * d..(c_idx + 1) * d];
                for j in 0..d {
                    offsets[j] += w * c_row[j];
                }
            }
            if row_idx > 0 {
                for j in 0..d {
                    offsets[j] -= p_slice[j];
                }
            }
            let variance = (mean_sq - dot_f64(&offsets, &offsets)).max(0.0);
            let bw = (factor * variance.sqrt()).max(MIN_BANDWIDTH);
            let inv_2bw2 = -0.5 / (bw * bw);

            let mut max_e = f64::NEG_INFINITY;
            for &(d2, _) in &neigh[..k] {
                let e = d2 * inv_2bw2;
                if e > max_e {
                    max_e = e;
                }
            }
            let mut sum_w_exp = 0.0f64;
            for idx in 0..k {
                sum_w_exp += omega[idx] * (neigh[idx].0 * inv_2bw2 - max_e).exp();
            }
            let lse = max_e + sum_w_exp.ln();
            log_densities.push(lse - (ln_sqrt_2pi + bw.ln()));
        }

        let max_ld = log_densities.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        let d0 = (log_densities[0] - max_ld).exp();
        let mut tail = Vec::with_capacity(k);
        for &ld in &log_densities[1..] {
            let v = (ld - max_ld).exp();
            sum += v;
            tail.push(v);
        }
        let mean = sum / (k as f64);
        let mut var = 0.0f64;
        for &v in &tail {
            let diff = v - mean;
            var += diff * diff;
        }
        let spread = (var / (k as f64)).sqrt();
        if spread == 0.0 {
            return Ok(0.0);
        }
        Ok((mean - d0) / spread)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "KelosEngine", module = "pysad_kernels")]
pub struct PyKelosEngine {
    pub inner: KelosEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKelosEngine {
    #[new]
    #[pyo3(signature = (window_size=1000, radius=0.5, num_neighbors=100))]
    fn new(window_size: usize, radius: f64, num_neighbors: usize) -> PyResult<Self> {
        Ok(Self {
            inner: KelosEngine::new(window_size, radius, num_neighbors)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "KELOS")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "KELOS")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "KELOS")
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: KelosEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = KelosEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kelos_smoke_and_roundtrip() {
        let mut eng = KelosEngine::new(20, 0.5, 3).unwrap();
        assert_eq!(eng.score_partial(&[0.1, 0.2]).unwrap(), 0.0);
        for i in 0..30 {
            let s = eng.fit_score_partial(&[(i % 5) as f64 * 0.2, ((i * 2) % 4) as f64 * 0.2]).unwrap();
            assert!(s.is_finite());
        }
        let cloned = KelosEngine::from_bytes(&eng.to_bytes()).unwrap();
        assert!((eng.score_partial(&[3.0, 3.0]).unwrap() - cloned.score_partial(&[3.0, 3.0]).unwrap()).abs() < 1e-12);
    }
}
