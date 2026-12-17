use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

#[derive(Debug, Clone)]
pub struct PcbIsolationForestEngine {
    pub num_trees: usize,
    pub window_size: usize,
    pub stat_size: usize,
    pub alpha: f64,
    threshold: f64,
    depth_limit: usize,
    cap_nodes: usize,
    pub dim: usize,
    pub count: usize,
    window: Vec<f64>,
    performance_counters: Vec<i64>,
    features: Vec<i64>,
    left: Vec<i64>,
    right: Vec<i64>,
    splits: Vec<f64>,
    paths: Vec<f64>,
    n_samples: Vec<i64>,
    sizes: Vec<i64>,
    correction: Vec<f64>,
    pub rng: Mt19937,
}

impl Default for PcbIsolationForestEngine {
    fn default() -> Self {
        Self::new(100, 200, 30, 0.01, 0).expect("default PCBIsolationForest config is valid")
    }
}

fn build_correction(window_size: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; window_size + 1];
    if window_size >= 2 {
        c[2] = 1.0;
    }
    for (n, slot) in c.iter_mut().enumerate().skip(3) {
        let nf = n as f64;
        *slot = 2.0 * ((nf - 1.0).ln() + EULER_GAMMA) - 2.0 * (nf - 1.0) / nf;
    }
    c
}

impl PcbIsolationForestEngine {
    pub fn new(
        num_trees: usize,
        window_size: usize,
        stat_size: usize,
        alpha: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::new_with_rng(
            num_trees,
            window_size,
            stat_size,
            alpha,
            Mt19937::from_seed(seed),
        )
    }

    pub fn new_with_rng(
        num_trees: usize,
        window_size: usize,
        stat_size: usize,
        alpha: f64,
        rng: Mt19937,
    ) -> KernelResult<Self> {
        if num_trees < 1 {
            return Err(KernelError::InvalidArgument(
                "num_trees must be positive.".into(),
            ));
        }
        if stat_size < 1 {
            return Err(KernelError::InvalidArgument(
                "stat_size must be positive.".into(),
            ));
        }
        if window_size < 2 * stat_size {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 2 * stat_size.".into(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(KernelError::InvalidArgument(
                "alpha must be in (0, 1).".into(),
            ));
        }
        let threshold = (-alpha.ln() / (stat_size as f64)).sqrt();
        let depth_limit = (window_size as f64).log2().ceil() as usize;
        let cap_nodes = 2 * window_size - 1;
        let total = num_trees * cap_nodes;
        let correction = build_correction(window_size);
        Ok(Self {
            num_trees,
            window_size,
            stat_size,
            alpha,
            threshold,
            depth_limit,
            cap_nodes,
            dim: 0,
            count: 0,
            window: Vec::new(),
            performance_counters: vec![0; num_trees],
            features: vec![0; total],
            left: vec![0; total],
            right: vec![0; total],
            splits: vec![0.0; total],
            paths: vec![0.0; total],
            n_samples: vec![0; total],
            sizes: vec![0; num_trees],
            correction,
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

    fn check_input(&self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch(
                "PCBIsolationForest input must have at least 1 feature".into(),
            ));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::NanInput(
                "PCBIsolationForest does not accept NaN inputs",
            ));
        }
        if self.dim > 0 && x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "PCBIsolationForest expected {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        Ok(())
    }

    fn build_node(
        &mut self,
        tree_idx: usize,
        node_idx: usize,
        depth: usize,
        rows: &[usize],
        cand_buf: &mut [usize],
    ) -> usize {
        let off = tree_idx * self.cap_nodes + node_idx;
        let n = rows.len();
        self.n_samples[off] = n as i64;
        self.paths[off] = (depth as f64) + self.correction[n];

        if depth >= self.depth_limit || n <= 1 {
            self.features[off] = 0;
            self.left[off] = -1;
            self.right[off] = -1;
            self.splits[off] = 0.0;
            return node_idx + 1;
        }

        let d = self.dim;
        for (i, slot) in cand_buf.iter_mut().enumerate() {
            *slot = i;
        }
        let mut rem = d;
        let mut chosen_feat: Option<usize> = None;
        let mut split_lo = 0.0f64;
        let mut split_hi = 0.0f64;
        while rem > 0 {
            let pick = self.rng.randint_usize(0, rem);
            let f = cand_buf[pick];
            cand_buf[pick] = cand_buf[rem - 1];
            rem -= 1;

            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &row in rows {
                let v = self.window[row * d + f];
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            if lo < hi {
                chosen_feat = Some(f);
                split_lo = lo;
                split_hi = hi;
                break;
            }
        }

        let Some(f) = chosen_feat else {
            self.features[off] = 0;
            self.left[off] = -1;
            self.right[off] = -1;
            self.splits[off] = 0.0;
            return node_idx + 1;
        };

        let thr = split_lo + (split_hi - split_lo) * self.rng.next_f64();
        let mut left_rows = Vec::with_capacity(n);
        let mut right_rows = Vec::with_capacity(n);
        for &row in rows {
            if self.window[row * d + f] <= thr {
                left_rows.push(row);
            } else {
                right_rows.push(row);
            }
        }
        if left_rows.is_empty() || right_rows.is_empty() {
            self.features[off] = 0;
            self.left[off] = -1;
            self.right[off] = -1;
            self.splits[off] = 0.0;
            return node_idx + 1;
        }

        let left_id = node_idx + 1;
        let right_id = self.build_node(tree_idx, left_id, depth + 1, &left_rows, cand_buf);
        let end_id = self.build_node(tree_idx, right_id, depth + 1, &right_rows, cand_buf);
        self.features[off] = f as i64;
        self.splits[off] = thr;
        self.left[off] = left_id as i64;
        self.right[off] = right_id as i64;
        end_id
    }

    fn build_trees_all(&mut self, rebuild_negative_only: bool) {
        let rows: Vec<usize> = (0..self.window_size).collect();
        let mut cand_buf = vec![0usize; self.dim];
        for i in 0..self.num_trees {
            if rebuild_negative_only && self.performance_counters[i] >= 0 {
                continue;
            }
            let size = self.build_node(i, 0, 0, &rows, &mut cand_buf);
            self.sizes[i] = size as i64;
        }
    }

    fn drift(&mut self) -> bool {
        let d = self.dim;
        let w = self.window_size;
        let s = self.stat_size;
        let older_pool = w - s;
        let mut recent_col = vec![0.0f64; s];
        let mut older_col = vec![0.0f64; s];

        for j in 0..d {
            for (k, slot) in recent_col.iter_mut().enumerate() {
                *slot = self.window[(w - s + k) * d + j];
            }
            recent_col.sort_by(|a, b| a.total_cmp(b));
            let rows = self.rng.choice_without_replacement(older_pool, s);
            for (&r, slot) in rows.iter().zip(older_col.iter_mut()) {
                *slot = self.window[r * d + j];
            }
            older_col.sort_by(|a, b| a.total_cmp(b));

            let mut max_gap = 0usize;
            let mut idx_a = 0usize;
            let mut idx_b = 0usize;
            while idx_a < s || idx_b < s {
                let next_val = if idx_b >= s || (idx_a < s && older_col[idx_a] <= recent_col[idx_b]) {
                    older_col[idx_a]
                } else {
                    recent_col[idx_b]
                };
                while idx_a < s && older_col[idx_a] <= next_val {
                    idx_a += 1;
                }
                while idx_b < s && recent_col[idx_b] <= next_val {
                    idx_b += 1;
                }
                let gap = idx_a.abs_diff(idx_b);
                if gap > max_gap {
                    max_gap = gap;
                }
            }
            if (max_gap as f64) / (s as f64) > self.threshold {
                return true;
            }
        }
        false
    }

    #[inline]
    fn tree_scores(&self, x: &[f64], out: &mut [f64]) {
        let denom = self.correction[self.window_size];
        for (i, slot) in out.iter_mut().enumerate() {
            let base = i * self.cap_nodes;
            let mut node = 0usize;
            while self.left[base + node] >= 0 {
                let f = self.features[base + node] as usize;
                node = if x[f] <= self.splits[base + node] {
                    self.left[base + node] as usize
                } else {
                    self.right[base + node] as usize
                };
            }
            *slot = (-self.paths[base + node] / denom).exp2();
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_trees);
        w.write_usize(self.window_size);
        w.write_usize(self.stat_size);
        w.write_f64(self.alpha);
        w.write_usize(self.dim);
        w.write_usize(self.count);
        w.write_vec_f64(&self.window);
        w.write_vec_i64(&self.performance_counters);
        w.write_vec_i64(&self.features);
        w.write_vec_i64(&self.left);
        w.write_vec_i64(&self.right);
        w.write_vec_f64(&self.splits);
        w.write_vec_f64(&self.paths);
        w.write_vec_i64(&self.n_samples);
        w.write_vec_i64(&self.sizes);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::PcbIsolationForest)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::PcbIsolationForest)?;
        let num_trees = r.read_usize()?;
        let window_size = r.read_usize()?;
        let stat_size = r.read_usize()?;
        let alpha = r.read_f64()?;
        let dim = r.read_usize()?;
        let count = r.read_usize()?;
        let window = r.read_vec_f64(50_000_000)?;
        let performance_counters = r.read_vec_i64(1_000_000)?;
        let features = r.read_vec_i64(50_000_000)?;
        let left = r.read_vec_i64(50_000_000)?;
        let right = r.read_vec_i64(50_000_000)?;
        let splits = r.read_vec_f64(50_000_000)?;
        let paths = r.read_vec_f64(50_000_000)?;
        let n_samples = r.read_vec_i64(50_000_000)?;
        let sizes = r.read_vec_i64(1_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;

        let mut eng = Self::new_with_rng(num_trees, window_size, stat_size, alpha, rng)?;
        let total = eng.num_trees * eng.cap_nodes;
        if count > eng.window_size
            || (dim == 0 && !window.is_empty())
            || (dim > 0 && window.len() != eng.window_size * dim)
            || performance_counters.len() != eng.num_trees
            || features.len() != total
            || left.len() != total
            || right.len() != total
            || splits.len() != total
            || paths.len() != total
            || n_samples.len() != total
            || sizes.len() != eng.num_trees
        {
            return Err(KernelError::CorruptSnapshot(
                "Invalid PCBIsolationForest snapshot state".into(),
            ));
        }
        eng.dim = dim;
        eng.count = count;
        eng.window = window;
        eng.performance_counters = performance_counters;
        eng.features = features;
        eng.left = left;
        eng.right = right;
        eng.splits = splits;
        eng.paths = paths;
        eng.n_samples = n_samples;
        eng.sizes = sizes;
        Ok(eng)
    }

    fn push_and_learn(&mut self, x: &[f64], precomputed_scores: Option<&[f64]>) -> KernelResult<()> {
        let d = self.dim;
        if self.count < self.window_size {
            self.window[self.count * d..(self.count + 1) * d].copy_from_slice(x);
            self.count += 1;
            if self.count == self.window_size {
                self.build_trees_all(false);
            }
            return Ok(());
        }

        let mut local_scores;
        let scores: &[f64] = match precomputed_scores {
            Some(s) => s,
            None => {
                local_scores = vec![0.0f64; self.num_trees];
                self.tree_scores(x, &mut local_scores);
                &local_scores
            }
        };
        let mean = scores.iter().sum::<f64>() / (self.num_trees as f64);
        let high_ensemble = mean > 0.5;
        for (cnt, &sc) in self.performance_counters.iter_mut().zip(scores.iter()) {
            let agree = if high_ensemble { sc > 0.5 } else { sc < 0.5 };
            *cnt += if agree { 1 } else { -1 };
        }
        let w = self.window_size;
        self.window.copy_within(d..w * d, 0);
        self.window[(w - 1) * d..w * d].copy_from_slice(x);

        if self.drift() {
            self.build_trees_all(true);
            self.performance_counters.fill(0);
        }
        Ok(())
    }
}

impl StreamingDetector for PcbIsolationForestEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.check_input(x)?;
        if self.dim == 0 {
            self.dim = x.len();
            self.window = vec![0.0; self.window_size * self.dim];
        }
        self.push_and_learn(x, None)
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        self.check_input(x)?;
        if self.count < self.window_size {
            return Ok(0.0);
        }
        let mut scores = vec![0.0f64; self.num_trees];
        self.tree_scores(x, &mut scores);
        Ok(scores.iter().sum::<f64>() / (self.num_trees as f64))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        self.check_input(x)?;
        if self.dim == 0 {
            self.dim = x.len();
            self.window = vec![0.0; self.window_size * self.dim];
        }
        if self.count < self.window_size {
            self.push_and_learn(x, None)?;
            return Ok(0.0);
        }
        let mut scores = vec![0.0f64; self.num_trees];
        self.tree_scores(x, &mut scores);
        let mean = scores.iter().sum::<f64>() / (self.num_trees as f64);
        self.push_and_learn(x, Some(&scores))?;
        Ok(mean)
    }
}

#[cfg(feature = "python")]
type TreesTuple<'py> = (
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<i64>>,
    Bound<'py, PyArray1<i64>>,
);

#[cfg(feature = "python")]
#[pyclass(name = "PcbIsolationForestEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyPcbIsolationForestEngine {
    pub(crate) inner: PcbIsolationForestEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyPcbIsolationForestEngine {
    #[new]
    #[pyo3(signature = (num_trees=100, window_size=200, stat_size=30, alpha=0.01, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_trees: usize,
        window_size: usize,
        stat_size: usize,
        alpha: f64,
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
            inner: PcbIsolationForestEngine::new_with_rng(
                num_trees,
                window_size,
                stat_size,
                alpha,
                rng,
            )?,
        })
    }

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    fn performance_counters<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, &self.inner.performance_counters)
    }

    fn window<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        if self.inner.dim == 0 {
            return Ok(None);
        }
        let arr = PyArray1::from_slice(py, &self.inner.window)
            .reshape([self.inner.window_size, self.inner.dim])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()))?;
        Ok(Some(arr))
    }

    fn get_trees<'py>(&self, py: Python<'py>) -> PyResult<TreesTuple<'py>> {
        let nt = self.inner.num_trees;
        let cap = self.inner.cap_nodes;
        let features = PyArray1::from_slice(py, &self.inner.features)
            .reshape([nt, cap])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()))?;
        let left = PyArray1::from_slice(py, &self.inner.left)
            .reshape([nt, cap])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()))?;
        let right = PyArray1::from_slice(py, &self.inner.right)
            .reshape([nt, cap])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()))?;
        let splits = PyArray1::from_slice(py, &self.inner.splits)
            .reshape([nt, cap])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()))?;
        let paths = PyArray1::from_slice(py, &self.inner.paths)
            .reshape([nt, cap])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()))?;
        let n_samples = PyArray1::from_slice(py, &self.inner.n_samples)
            .reshape([nt, cap])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()))?;
        let sizes = PyArray1::from_slice(py, &self.inner.sizes);
        Ok((features, left, right, splits, paths, n_samples, sizes))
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "PCBIsolationForest")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "PCBIsolationForest")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "PCBIsolationForest")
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
            inner: PcbIsolationForestEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = PcbIsolationForestEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcb_isolation_forest_drift_and_snapshot() {
        let mut eng = PcbIsolationForestEngine::new(10, 20, 5, 0.05, 42).unwrap();
        let mut rng = Mt19937::from_seed(3);
        for i in 0..30 {
            let shift = if i >= 22 { 6.0 } else { 0.0 };
            let x = [
                shift + rng.standard_normal() * 0.2,
                shift + rng.standard_normal() * 0.2,
                shift + rng.standard_normal() * 0.2,
            ];
            let s = eng.fit_score_partial(&x).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_partial(&[6.0, 6.0, 6.0]).unwrap();
        let s_anom = eng.score_partial(&[-10.0, 10.0, -10.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = PcbIsolationForestEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[1.0, 1.0, 1.0]).unwrap(),
            restored.score_partial(&[1.0, 1.0, 1.0]).unwrap()
        );
    }
}
