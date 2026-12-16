use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct RsForestEngine {
    pub window_size: usize,
    pub num_trees: usize,
    pub max_depth: usize,
    pub node_size_limit: usize,
    pub num_splits: usize,
    pub num_nodes: usize,
    pub num_features: usize,
    pub initial_window: Vec<f64>,
    pub num_initial: usize,
    pub num_recorded: usize,
    pub built: bool,
    pub split_features: Vec<usize>,
    pub split_points: Vec<f64>,
    pub node_weights: Vec<f64>,
    pub reference_profile: Vec<usize>,
    pub latest_profile: Vec<usize>,
    pub rng: Mt19937,
}

impl RsForestEngine {
    pub fn new(
        window_size: usize,
        num_trees: usize,
        max_depth: usize,
        node_size_limit: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::validate_params(window_size, num_trees, max_depth)?;
        let num_splits = (1usize << max_depth) - 1;
        let num_nodes = 2 * num_splits + 1;
        Ok(Self {
            window_size,
            num_trees,
            max_depth,
            node_size_limit,
            num_splits,
            num_nodes,
            num_features: 0,
            initial_window: Vec::new(),
            num_initial: 0,
            num_recorded: 0,
            built: false,
            split_features: Vec::new(),
            split_points: Vec::new(),
            node_weights: Vec::new(),
            reference_profile: Vec::new(),
            latest_profile: Vec::new(),
            rng: Mt19937::from_seed(seed),
        })
    }

    fn validate_params(window_size: usize, num_trees: usize, max_depth: usize) -> KernelResult<()> {
        if window_size == 0 || num_trees == 0 || max_depth == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size, num_trees, and max_depth must be >= 1".into(),
            ));
        }
        if max_depth > 24 {
            return Err(KernelError::InvalidArgument(
                "max_depth must be <= 24".into(),
            ));
        }
        Ok(())
    }

    fn build(&mut self) {
        let n = self.window_size;
        let d = self.num_features;
        let m = n * 9 / 10;

        let mut lower = vec![0.0f64; d];
        let mut upper = vec![0.0f64; d];
        let mut col = vec![0.0f64; n];
        for f in 0..d {
            let mut sum = 0.0f64;
            for (slot, row) in col.iter_mut().zip(self.initial_window.chunks_exact(d)) {
                let v = row[f];
                *slot = v;
                sum += v;
            }
            let mean = sum / (n as f64);
            let mut var = 0.0f64;
            for &v in &col {
                let diff = v - mean;
                var += diff * diff;
            }
            let sigma = (var / (n as f64)).sqrt();
            col.sort_by(|a, b| a.total_cmp(b));
            let mut best_j = 0usize;
            let mut best_width = f64::INFINITY;
            for j in 0..(n - m) {
                let w = col[j + m] - col[j];
                if w < best_width {
                    best_width = w;
                    best_j = j;
                }
            }
            lower[f] = col[best_j] - 3.0 * sigma;
            upper[f] = col[best_j + m] + 3.0 * sigma;
        }

        let total_splits = self.num_trees * self.num_splits;
        self.split_features = Vec::with_capacity(total_splits);
        for _ in 0..total_splits {
            self.split_features.push(self.rng.randint_usize(0, d));
        }
        let mut ratios = Vec::with_capacity(total_splits);
        for _ in 0..total_splits {
            ratios.push(self.rng.next_f64());
        }

        self.split_points = vec![0.0f64; total_splits];
        let total_nodes = self.num_trees * self.num_nodes;
        let mut log_volumes = vec![0.0f64; total_nodes];

        for t in 0..self.num_trees {
            let sp_base = t * self.num_splits;
            let nd_base = t * self.num_nodes;
            let mut cur_low = lower.clone();
            let mut cur_high = upper.clone();
            self.fill_tree_splits(
                sp_base,
                nd_base,
                0,
                0,
                &ratios,
                &mut cur_low,
                &mut cur_high,
                &mut log_volumes,
            );
        }

        self.node_weights = log_volumes
            .iter()
            .map(|&lv| (-lv).exp() / (n as f64))
            .collect();
        self.reference_profile = vec![0usize; total_nodes];
        self.latest_profile = vec![0usize; total_nodes];

        for row in self.initial_window.chunks_exact(d) {
            for t in 0..self.num_trees {
                let sp_base = t * self.num_splits;
                let nd_base = t * self.num_nodes;
                let mut node = 0usize;
                self.reference_profile[nd_base] += 1;
                for _ in 0..self.max_depth {
                    let feat = self.split_features[sp_base + node];
                    let goes_right = row[feat] >= self.split_points[sp_base + node];
                    node = 2 * node + 1 + usize::from(goes_right);
                    self.reference_profile[nd_base + node] += 1;
                }
            }
        }

        self.initial_window = Vec::new();
        self.built = true;
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_tree_splits(
        &mut self,
        sp_base: usize,
        nd_base: usize,
        node: usize,
        depth: usize,
        ratios: &[f64],
        cur_low: &mut [f64],
        cur_high: &mut [f64],
        log_volumes: &mut [f64],
    ) {
        if depth >= self.max_depth {
            return;
        }
        let q = self.split_features[sp_base + node];
        let low = cur_low[q];
        let high = cur_high[q];
        let r = ratios[sp_base + node];
        let sp = low + r * (high - low);
        self.split_points[sp_base + node] = sp;
        let lv = log_volumes[nd_base + node];
        log_volumes[nd_base + 2 * node + 1] = lv + r.ln();
        log_volumes[nd_base + 2 * node + 2] = lv + (-r).ln_1p();

        cur_high[q] = sp;
        self.fill_tree_splits(
            sp_base,
            nd_base,
            2 * node + 1,
            depth + 1,
            ratios,
            cur_low,
            cur_high,
            log_volumes,
        );
        cur_high[q] = high;

        cur_low[q] = sp;
        self.fill_tree_splits(
            sp_base,
            nd_base,
            2 * node + 2,
            depth + 1,
            ratios,
            cur_low,
            cur_high,
            log_volumes,
        );
        cur_low[q] = low;
    }

    fn fit_path(&mut self, x: &[f64], y: Option<i64>) {
        if y != Some(1) {
            for t in 0..self.num_trees {
                let sp_base = t * self.num_splits;
                let nd_base = t * self.num_nodes;
                let mut node = 0usize;
                self.latest_profile[nd_base] += 1;
                for _ in 0..self.max_depth {
                    let feat = self.split_features[sp_base + node];
                    let goes_right = x[feat] >= self.split_points[sp_base + node];
                    node = 2 * node + 1 + usize::from(goes_right);
                    self.latest_profile[nd_base + node] += 1;
                }
            }
        }
        self.num_recorded += 1;
        if self.num_recorded == self.window_size {
            std::mem::swap(&mut self.reference_profile, &mut self.latest_profile);
            self.latest_profile.fill(0);
            self.num_recorded = 0;
        }
    }

    pub fn fit_partial_with_label(&mut self, x: &[f64], y: Option<i64>) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if !self.built {
            if y == Some(1) {
                return Ok(());
            }
            if self.num_features == 0 {
                self.num_features = d;
                self.initial_window = Vec::with_capacity(self.window_size * d);
            } else if d != self.num_features {
                return Err(KernelError::ShapeMismatch(format!(
                    "Expected {} features, got {d}",
                    self.num_features
                )));
            }
            self.initial_window.extend_from_slice(x);
            self.num_initial += 1;
            if self.num_initial == self.window_size {
                self.build();
            }
            return Ok(());
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        self.fit_path(x, y);
        Ok(())
    }

    pub fn fit_score_partial_with_label(
        &mut self,
        x: &[f64],
        y: Option<i64>,
    ) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if !self.built {
            self.fit_partial_with_label(x, y)?;
            return Ok(0.0);
        }
        let score = self.score_partial(x)?;
        self.fit_path(x, y);
        Ok(score)
    }

    pub fn fit_score_batch_with_labels(
        &mut self,
        x: &[f64],
        y: Option<&[i64]>,
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        match y {
            None => self.fit_score_batch(x, n, d, out),
            Some(labels) => {
                if labels.len() != n {
                    return Err(KernelError::InvalidArgument(
                        "X and y must have the same length.".into(),
                    ));
                }
                if n == 0 {
                    return Ok(());
                }
                if d == 0 {
                    return Err(KernelError::ShapeMismatch("Empty point".into()));
                }
                for (dst, (row, &label)) in out
                    .iter_mut()
                    .zip(x.chunks_exact(d).zip(labels.iter()))
                {
                    *dst = self.fit_score_partial_with_label(row, Some(label))?;
                }
                Ok(())
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_usize(self.num_trees);
        w.write_usize(self.max_depth);
        w.write_usize(self.node_size_limit);
        w.write_usize(self.num_features);
        w.write_usize(self.num_initial);
        w.write_usize(self.num_recorded);
        w.write_bool(self.built);
        w.write_vec_f64(&self.initial_window);
        w.write_vec_usize(&self.split_features);
        w.write_vec_f64(&self.split_points);
        w.write_vec_f64(&self.node_weights);
        w.write_vec_usize(&self.reference_profile);
        w.write_vec_usize(&self.latest_profile);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::RsForest)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::RsForest)?;
        let window_size = r.read_usize()?;
        let num_trees = r.read_usize()?;
        let max_depth = r.read_usize()?;
        Self::validate_params(window_size, num_trees, max_depth)?;
        let num_splits = (1usize << max_depth) - 1;
        let num_nodes = 2 * num_splits + 1;
        let node_size_limit = r.read_usize()?;
        let num_features = r.read_usize()?;
        let num_initial = r.read_usize()?;
        let num_recorded = r.read_usize()?;
        let built = r.read_bool()?;
        let initial_window = r.read_vec_f64(100_000_000)?;
        let split_features = r.read_vec_usize(100_000_000)?;
        let split_points = r.read_vec_f64(100_000_000)?;
        let node_weights = r.read_vec_f64(100_000_000)?;
        let reference_profile = r.read_vec_usize(100_000_000)?;
        let latest_profile = r.read_vec_usize(100_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            window_size,
            num_trees,
            max_depth,
            node_size_limit,
            num_splits,
            num_nodes,
            num_features,
            initial_window,
            num_initial,
            num_recorded,
            built,
            split_features,
            split_points,
            node_weights,
            reference_profile,
            latest_profile,
            rng,
        })
    }
}

impl StreamingDetector for RsForestEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.fit_partial_with_label(x, None)
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if !self.built {
            return Ok(0.0);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let mut density_sum = 0.0f64;
        for t in 0..self.num_trees {
            let sp_base = t * self.num_splits;
            let nd_base = t * self.num_nodes;
            let mut node = 0usize;
            let mut depth = 0usize;
            loop {
                let count = self.reference_profile[nd_base + node];
                if count <= self.node_size_limit || depth == self.max_depth {
                    density_sum += (count as f64) * self.node_weights[nd_base + node];
                    break;
                }
                let feat = self.split_features[sp_base + node];
                let goes_right = x[feat] >= self.split_points[sp_base + node];
                node = 2 * node + 1 + usize::from(goes_right);
                depth += 1;
            }
        }
        Ok(-(density_sum / (self.num_trees as f64)))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "RsForestEngine", module = "pysad_kernels")]
pub struct PyRsForestEngine {
    pub inner: RsForestEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRsForestEngine {
    #[new]
    #[pyo3(signature = (window_size=512, num_trees=30, max_depth=15, node_size_limit=10, seed=0))]
    fn new(
        window_size: usize,
        num_trees: usize,
        max_depth: usize,
        node_size_limit: usize,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: RsForestEngine::new(
                window_size,
                num_trees,
                max_depth,
                node_size_limit,
                seed,
            )?,
        })
    }

    #[getter]
    fn num_initial(&self) -> usize {
        self.inner.num_initial
    }

    #[getter]
    fn num_recorded(&self) -> usize {
        self.inner.num_recorded
    }

    #[getter]
    fn built(&self) -> bool {
        self.inner.built
    }

    #[getter]
    fn num_features(&self) -> usize {
        self.inner.num_features
    }

    #[getter]
    fn split_features<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        self.inner.split_features.clone().into_pyarray(py)
    }

    #[getter]
    fn split_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.split_points.clone().into_pyarray(py)
    }

    #[getter]
    fn node_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.node_weights.clone().into_pyarray(py)
    }

    #[getter]
    fn reference_profile<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        self.inner.reference_profile.clone().into_pyarray(py)
    }

    #[getter]
    fn latest_profile<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<usize>> {
        self.inner.latest_profile.clone().into_pyarray(py)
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

    #[pyo3(signature = (x, y=None))]
    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>, y: Option<i64>) -> PyResult<()> {
        let arr = x.as_array();
        if let Some(sl) = arr.as_slice() {
            crate::models::ensure_no_nan(sl, "RSForest")?;
            self.inner.fit_partial_with_label(sl, y)?;
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            crate::models::ensure_no_nan(&v, "RSForest")?;
            self.inner.fit_partial_with_label(&v, y)?;
        }
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "RSForest")
    }

    #[pyo3(signature = (x, y=None))]
    fn fit_score_partial(
        &mut self,
        x: PyReadonlyArray1<'_, f64>,
        y: Option<i64>,
    ) -> PyResult<f64> {
        let arr = x.as_array();
        let s = if let Some(sl) = arr.as_slice() {
            crate::models::ensure_no_nan(sl, "RSForest")?;
            self.inner.fit_score_partial_with_label(sl, y)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            crate::models::ensure_no_nan(&v, "RSForest")?;
            self.inner.fit_score_partial_with_label(&v, y)?
        };
        Ok(s)
    }

    #[pyo3(signature = (x, y=None))]
    fn fit_batch(
        &mut self,
        py: Python<'_>,
        x: PyReadonlyArray2<'_, f64>,
        y: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<()> {
        let y_owned: Option<Vec<i64>> = y.map(|arr| arr.as_array().iter().copied().collect());
        crate::models::py_fit_batch_f64(py, x, |sl, n, d| {
            let mut out = vec![0.0f64; n];
            self.inner
                .fit_score_batch_with_labels(sl, y_owned.as_deref(), n, d, &mut out)
        })
    }

    fn score_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f64(&self.inner, py, x)
    }

    #[pyo3(signature = (x, y=None))]
    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
        y: Option<PyReadonlyArray1<'_, i64>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let slice = if let Some(sl) = arr.as_slice() {
            sl
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let y_owned: Option<Vec<i64>> = y.map(|y_arr| y_arr.as_array().iter().copied().collect());
        let mut out = vec![0.0f64; n];
        py.detach(|| {
            self.inner
                .fit_score_batch_with_labels(slice, y_owned.as_deref(), n, d, &mut out)
        })?;
        Ok(out.into_pyarray(py))
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: RsForestEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = RsForestEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rs_forest_warmup_scoring_swap_and_snapshot() {
        let mut eng = RsForestEngine::new(8, 5, 4, 2, 7).unwrap();
        assert_eq!(eng.score_partial(&[0.0, 0.0]).unwrap(), 0.0);

        for i in 0..20 {
            let a = ((i % 5) as f64 - 2.0) * 0.05;
            let b = ((i % 4) as f64 - 1.5) * 0.05;
            let s = eng.fit_score_partial(&[a, b]).unwrap();
            assert!(s.is_finite());
        }
        assert!(eng.built);
        let s_in = eng.score_partial(&[0.0, 0.0]).unwrap();
        let s_out = eng.score_partial(&[50.0, -50.0]).unwrap();
        assert!(s_out > s_in);

        let snap = eng.to_bytes();
        let restored = RsForestEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.3, 0.15]).unwrap(),
            restored.score_partial(&[0.3, 0.15]).unwrap()
        );
    }

    #[test]
    fn rs_forest_skips_anomalies_during_initial_and_profile() {
        let mut eng = RsForestEngine::new(4, 3, 3, 1, 0).unwrap();
        eng.fit_partial_with_label(&[100.0, 100.0], Some(1)).unwrap();
        assert_eq!(eng.num_initial, 0);
        for i in 0..4 {
            eng.fit_partial_with_label(&[i as f64, 0.0], Some(0)).unwrap();
        }
        assert!(eng.built);
        eng.fit_partial_with_label(&[50.0, 50.0], Some(1)).unwrap();
        assert_eq!(eng.num_recorded, 1);
        assert_eq!(eng.latest_profile[0], 0);
    }
}
