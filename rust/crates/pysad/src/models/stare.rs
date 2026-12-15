use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const MIN_BANDWIDTH: f64 = 0.001;

#[derive(Debug, Clone)]
struct KernelCenter {
    cell: Vec<i64>,
    center: Vec<f64>,
    error: f64,
    total_weight: f64,
    max_dist: f64,
    log_density: f64,
}

#[derive(Debug, Clone, Default)]
pub struct StareEngine {
    pub window_size: usize,
    pub slide_size: usize,
    pub num_neighbors: usize,
    pub cell_size: f64,
    pub skip_threshold: f64,
    pub num_features: usize,
    slides: VecDeque<Vec<(Vec<i64>, i64)>>,
    weights: BTreeMap<Vec<i64>, i64>,
    kernels: HashMap<Vec<i64>, KernelCenter>,
    cur_slide: HashMap<Vec<i64>, i64>,
    slide_len: usize,
    // Sorted active state after each completed slide:
    cells_list: Vec<Vec<i64>>,
    centers_flat: Vec<f64>,
    weights_vec: Vec<f64>,
}

impl StareEngine {
    pub fn new(
        window_size: usize,
        slide_size: usize,
        num_neighbors: usize,
        cell_size: f64,
        skip_threshold: f64,
    ) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be a positive integer.".into(),
            ));
        }
        if slide_size == 0 || window_size % slide_size != 0 {
            return Err(KernelError::InvalidArgument(format!(
                "window_size must be a multiple of slide_size {slide_size}, got {window_size}."
            )));
        }
        Ok(Self {
            window_size,
            slide_size,
            num_neighbors,
            cell_size,
            skip_threshold,
            num_features: 0,
            slides: VecDeque::new(),
            weights: BTreeMap::new(),
            kernels: HashMap::new(),
            cur_slide: HashMap::new(),
            slide_len: 0,
            cells_list: Vec::new(),
            centers_flat: Vec::new(),
            weights_vec: Vec::new(),
        })
    }

    #[inline]
    fn cell_of(&self, x: &[f64]) -> Vec<i64> {
        let scale = self.cell_size / (x.len() as f64).sqrt();
        x.iter().map(|&v| (v / scale).floor() as i64).collect()
    }

    fn nearest_cells(&self, cell: &[i64]) -> Vec<usize> {
        let m = self.cells_list.len();
        let d = self.num_features;
        let mut dists: Vec<(f64, usize)> = (0..m)
            .map(|idx| {
                let c = &self.cells_list[idx];
                let mut sq = 0.0f64;
                for j in 0..d {
                    let diff = (c[j] - cell[j]) as f64;
                    sq += diff * diff;
                }
                (sq.sqrt(), idx)
            })
            .collect();
        dists.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let k = self.num_neighbors.min(m);
        dists.into_iter().take(k).map(|(_, idx)| idx).collect()
    }

    fn log_density_for(&self, x: &[f64], nearest: &[usize], norm_weights: &[f64]) -> f64 {
        let d = self.num_features;
        let k = nearest.len();
        let mut dists = vec![0.0f64; k * d];
        let mut bandwidth = vec![0.0f64; d];
        for (i, &c_idx) in nearest.iter().enumerate() {
            let center = &self.centers_flat[c_idx * d..(c_idx + 1) * d];
            let w = norm_weights[i];
            for j in 0..d {
                let dist = (center[j] - x[j]).abs();
                dists[i * d + j] = dist;
                bandwidth[j] += w * dist;
            }
        }
        let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();
        let mut const_terms = vec![0.0f64; d];
        for j in 0..d {
            if bandwidth[j] <= 0.0 {
                bandwidth[j] = MIN_BANDWIDTH;
            }
            const_terms[j] = (sqrt_2pi * bandwidth[j]).ln();
        }
        let mut row_sums = vec![0.0f64; k];
        let mut max_rs = f64::NEG_INFINITY;
        for i in 0..k {
            let mut s = 0.0f64;
            for j in 0..d {
                let z = dists[i * d + j] / bandwidth[j];
                s += -0.5 * z * z - const_terms[j];
            }
            row_sums[i] = s;
            if s > max_rs {
                max_rs = s;
            }
        }
        let mut w_exp = 0.0f64;
        for i in 0..k {
            w_exp += norm_weights[i] * (row_sums[i] - max_rs).exp();
        }
        max_rs + w_exp.ln()
    }

    fn slide_window(&mut self) {
        let expired = if self.slides.len() == self.window_size / self.slide_size {
            self.slides.pop_front().unwrap_or_default()
        } else {
            Vec::new()
        };
        let slide_vec: Vec<(Vec<i64>, i64)> = self
            .cur_slide
            .drain()
            .collect();
        self.slides.push_back(slide_vec.clone());

        let mut net: HashMap<Vec<i64>, i64> = HashMap::new();
        for (cell, cnt) in slide_vec {
            *net.entry(cell).or_insert(0) += cnt;
        }
        for (cell, cnt) in expired {
            *net.entry(cell).or_insert(0) -= cnt;
        }
        let mut changed: Vec<(Vec<i64>, i64)> = Vec::new();
        for (cell, delta) in net {
            if delta == 0 {
                continue;
            }
            let entry = self.weights.entry(cell.clone()).or_insert(0);
            *entry += delta;
            if *entry == 0 {
                self.weights.remove(&cell);
                self.kernels.remove(&cell);
            }
            changed.push((cell, delta));
        }
        if changed.is_empty() {
            return;
        }

        let d = self.num_features;
        for kernel in self.kernels.values_mut() {
            let mut abs_sum = 0.0f64;
            for (c_cell, delta) in &changed {
                let mut sq = 0.0f64;
                for j in 0..d {
                    let diff = (c_cell[j] - kernel.cell[j]) as f64;
                    sq += diff * diff;
                }
                if sq.sqrt() <= kernel.max_dist {
                    abs_sum += delta.abs() as f64;
                }
            }
            kernel.error += abs_sum / kernel.total_weight;
        }

        let scale = self.cell_size / (d as f64).sqrt();
        self.cells_list.clear();
        self.centers_flat.clear();
        self.weights_vec.clear();
        for (cell, &wt) in &self.weights {
            for &coord in cell {
                self.centers_flat.push(((coord as f64) + 0.5) * scale);
            }
            self.cells_list.push(cell.clone());
            self.weights_vec.push(wt as f64);
        }

        let m = self.cells_list.len();
        let mut updates: Vec<(usize, KernelCenter)> = Vec::new();
        for idx in 0..m {
            let cell = &self.cells_list[idx];
            let needs_update = match self.kernels.get(cell) {
                None => true,
                Some(k) => k.error > self.skip_threshold,
            };
            if !needs_update {
                continue;
            }
            let nearest = self.nearest_cells(cell);
            let mut total_wt = 0.0f64;
            let mut max_d = 0.0f64;
            let mut norm_w = Vec::with_capacity(nearest.len());
            for &ni in &nearest {
                let w = self.weights_vec[ni];
                total_wt += w;
                norm_w.push(w);
                let nc = &self.cells_list[ni];
                let mut sq = 0.0f64;
                for j in 0..d {
                    let diff = (nc[j] - cell[j]) as f64;
                    sq += diff * diff;
                }
                let dist = sq.sqrt();
                if dist > max_d {
                    max_d = dist;
                }
            }
            for w in &mut norm_w {
                *w /= total_wt;
            }
            let center = self.centers_flat[idx * d..(idx + 1) * d].to_vec();
            let max_dist = if nearest.len() == self.num_neighbors {
                max_d
            } else {
                f64::INFINITY
            };
            let ld = self.log_density_for(&center, &nearest, &norm_w);
            updates.push((
                idx,
                KernelCenter {
                    cell: cell.clone(),
                    center,
                    error: 0.0,
                    total_weight: total_wt,
                    max_dist,
                    log_density: ld,
                },
            ));
        }
        for (_, kc) in updates {
            self.kernels.insert(kc.cell.clone(), kc);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_usize(self.slide_size);
        w.write_usize(self.num_neighbors);
        w.write_f64(self.cell_size);
        w.write_f64(self.skip_threshold);
        w.write_usize(self.num_features);
        w.write_usize(self.slide_len);
        w.write_usize(self.slides.len());
        for sl in &self.slides {
            w.write_usize(sl.len());
            for (cell, cnt) in sl {
                w.write_vec_i64(cell);
                w.write_i64(*cnt);
            }
        }
        w.write_usize(self.cur_slide.len());
        for (cell, &cnt) in &self.cur_slide {
            w.write_vec_i64(cell);
            w.write_i64(cnt);
        }
        w.write_usize(self.weights.len());
        for (cell, &wt) in &self.weights {
            w.write_vec_i64(cell);
            w.write_i64(wt);
        }
        w.write_usize(self.kernels.len());
        for kc in self.kernels.values() {
            w.write_vec_i64(&kc.cell);
            w.write_vec_f64(&kc.center);
            w.write_f64(kc.error);
            w.write_f64(kc.total_weight);
            w.write_f64(kc.max_dist);
            w.write_f64(kc.log_density);
        }
        w.finish(ModelTag::Stare)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Stare)?;
        let window_size = r.read_usize()?;
        let slide_size = r.read_usize()?;
        let num_neighbors = r.read_usize()?;
        let cell_size = r.read_f64()?;
        let skip_threshold = r.read_f64()?;
        let num_features = r.read_usize()?;
        let slide_len = r.read_usize()?;
        let n_slides = r.read_usize()?;
        let mut slides = VecDeque::with_capacity(n_slides);
        for _ in 0..n_slides {
            let n_entries = r.read_usize()?;
            let mut entries = Vec::with_capacity(n_entries);
            for _ in 0..n_entries {
                let cell = r.read_vec_i64(100_000)?;
                let cnt = r.read_i64()?;
                entries.push((cell, cnt));
            }
            slides.push_back(entries);
        }
        let n_cur = r.read_usize()?;
        let mut cur_slide = HashMap::with_capacity(n_cur);
        for _ in 0..n_cur {
            let cell = r.read_vec_i64(100_000)?;
            let cnt = r.read_i64()?;
            cur_slide.insert(cell, cnt);
        }
        let n_weights = r.read_usize()?;
        let mut weights = BTreeMap::new();
        for _ in 0..n_weights {
            let cell = r.read_vec_i64(100_000)?;
            let wt = r.read_i64()?;
            weights.insert(cell, wt);
        }
        let n_kernels = r.read_usize()?;
        let mut kernels = HashMap::with_capacity(n_kernels);
        for _ in 0..n_kernels {
            let cell = r.read_vec_i64(100_000)?;
            let center = r.read_vec_f64(100_000)?;
            let error = r.read_f64()?;
            let total_weight = r.read_f64()?;
            let max_dist = r.read_f64()?;
            let log_density = r.read_f64()?;
            kernels.insert(
                cell.clone(),
                KernelCenter {
                    cell,
                    center,
                    error,
                    total_weight,
                    max_dist,
                    log_density,
                },
            );
        }
        r.finish()?;
        let d = num_features;
        let scale = if d > 0 { cell_size / (d as f64).sqrt() } else { 0.0 };
        let mut cells_list = Vec::with_capacity(weights.len());
        let mut centers_flat = Vec::with_capacity(weights.len() * d);
        let mut weights_vec = Vec::with_capacity(weights.len());
        for (cell, &wt) in &weights {
            for &coord in cell {
                centers_flat.push(((coord as f64) + 0.5) * scale);
            }
            cells_list.push(cell.clone());
            weights_vec.push(wt as f64);
        }
        Ok(Self {
            window_size,
            slide_size,
            num_neighbors,
            cell_size,
            skip_threshold,
            num_features,
            slides,
            weights,
            kernels,
            cur_slide,
            slide_len,
            cells_list,
            centers_flat,
            weights_vec,
        })
    }
}

impl StreamingDetector for StareEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let cell = self.cell_of(x);
        *self.cur_slide.entry(cell).or_insert(0) += 1;
        self.slide_len += 1;
        if self.slide_len == self.slide_size {
            self.slide_window();
            self.slide_len = 0;
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_features > 0 && x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        if self.kernels.is_empty() {
            return Ok(0.0);
        }
        let cell = self.cell_of(x);
        let nearest = self.nearest_cells(&cell);
        let k = nearest.len();
        let mut total_w = 0.0f64;
        let mut norm_w = Vec::with_capacity(k);
        let mut lds = Vec::with_capacity(k + 1);
        for &ni in &nearest {
            let w = self.weights_vec[ni];
            total_w += w;
            norm_w.push(w);
            lds.push(self.kernels[&self.cells_list[ni]].log_density);
        }
        for w in &mut norm_w {
            *w /= total_w;
        }
        lds.push(self.log_density_for(x, &nearest, &norm_w));
        let max_ld = lds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let dx = (lds[k] - max_ld).exp();
        let mut sum = 0.0f64;
        let mut vals = Vec::with_capacity(k);
        for &ld in &lds[..k] {
            let v = (ld - max_ld).exp();
            sum += v;
            vals.push(v);
        }
        let mean = sum / (k as f64);
        let mut var = 0.0f64;
        for &v in &vals {
            let diff = v - mean;
            var += diff * diff;
        }
        let spread = (var / (k as f64)).sqrt();
        if spread == 0.0 {
            return Ok(0.0);
        }
        Ok((mean - dx) / spread)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StareEngine", module = "pysad_kernels")]
pub struct PyStareEngine {
    pub inner: StareEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStareEngine {
    #[new]
    #[pyo3(signature = (window_size=1000, slide_size=50, num_neighbors=10, cell_size=0.1, skip_threshold=0.1))]
    fn new(
        window_size: usize,
        slide_size: usize,
        num_neighbors: usize,
        cell_size: f64,
        skip_threshold: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: StareEngine::new(window_size, slide_size, num_neighbors, cell_size, skip_threshold)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "STARE")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "STARE")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "STARE")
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
            inner: StareEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = StareEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stare_smoke_and_roundtrip() {
        let mut eng = StareEngine::new(20, 5, 3, 0.4, 0.1).unwrap();
        for i in 0..35 {
            let s = eng.fit_score_partial(&[(i % 5) as f64 * 0.2, ((i * 2) % 4) as f64 * 0.25]).unwrap();
            assert!(s.is_finite());
        }
        let cloned = StareEngine::from_bytes(&eng.to_bytes()).unwrap();
        assert!((eng.score_partial(&[3.0, 3.0]).unwrap() - cloned.score_partial(&[3.0, 3.0]).unwrap()).abs() < 1e-12);
    }
}
