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
pub struct StreamingRhfEngine {
    pub window_size: usize,
    pub num_trees: usize,
    pub height: usize,
    pub num_splits: usize,
    pub num_leaves: usize,
    pub buffer_size: usize,
    pub r_seeds: Vec<f64>,
    pub split_atts: Vec<i64>,
    pub split_values: Vec<f64>,
    pub leaf_counts: Vec<usize>,
    pub leaf_members: Vec<usize>,
    pub node_moments: Vec<f64>,
    pub window_buffer: Vec<f64>,
    pub point_count: usize,
    pub n_active: usize,
    pub forest_built: bool,
    pub num_features: usize,
}

impl StreamingRhfEngine {
    pub fn new(
        window_size: usize,
        num_trees: usize,
        height: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::validate_params(window_size, num_trees, height)?;
        let num_splits = (1usize << height) - 1;
        let total = num_trees * num_splits * 2;
        let mut rng = Mt19937::from_seed(seed);
        let mut r_seeds = Vec::with_capacity(total);
        for _ in 0..total {
            r_seeds.push(rng.next_f64());
        }
        for v in &mut r_seeds {
            if *v <= 0.0 {
                *v = rng.next_f64();
            }
        }
        Self::from_r_seeds(window_size, num_trees, height, r_seeds)
    }

    pub fn from_r_seeds(
        window_size: usize,
        num_trees: usize,
        height: usize,
        r_seeds: Vec<f64>,
    ) -> KernelResult<Self> {
        Self::validate_params(window_size, num_trees, height)?;
        let num_splits = (1usize << height) - 1;
        let num_leaves = 1usize << height;
        let buffer_size = 2 * window_size;
        let expected_seeds = num_trees * num_splits * 2;
        if r_seeds.len() != expected_seeds {
            return Err(KernelError::InvalidArgument(format!(
                "Expected {expected_seeds} r_seeds entries, got {}",
                r_seeds.len()
            )));
        }
        Ok(Self {
            window_size,
            num_trees,
            height,
            num_splits,
            num_leaves,
            buffer_size,
            r_seeds,
            split_atts: vec![-1i64; num_trees * num_splits],
            split_values: vec![0.0f64; num_trees * num_splits],
            leaf_counts: vec![0usize; num_trees * num_leaves],
            leaf_members: vec![0usize; num_trees * num_leaves * buffer_size],
            node_moments: Vec::new(),
            window_buffer: Vec::new(),
            point_count: 0,
            n_active: 0,
            forest_built: false,
            num_features: 0,
        })
    }

    fn validate_params(window_size: usize, num_trees: usize, height: usize) -> KernelResult<()> {
        if window_size == 0 || num_trees == 0 || height == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size, num_trees, and height must be >= 1".into(),
            ));
        }
        if height > 24 {
            return Err(KernelError::InvalidArgument(
                "height must be <= 24".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn leaf_index(&self, node_id: usize, depth: usize) -> usize {
        let raw = if node_id >= self.num_splits {
            node_id
        } else {
            (1usize << (self.height - depth)) * (node_id + 1) - 1
        };
        raw - self.num_splits
    }

    #[inline]
    fn moment_offset(&self, tree: usize, node_id: usize) -> usize {
        (tree * self.num_splits + node_id) * 5 * self.num_features
    }

    fn allocate_window_buffer(&mut self, num_features: usize) {
        self.num_features = num_features;
        self.window_buffer = vec![0.0f64; self.buffer_size * num_features];
        self.node_moments = vec![0.0f64; self.num_trees * self.num_splits * 5 * num_features];
    }

    fn feature_log_kurtosis(&self, slots: &[usize], out: &mut [f64]) {
        let d = self.num_features;
        let n = slots.len() as f64;
        let mut mean = vec![0.0f64; d];
        for &slot in slots {
            let row = &self.window_buffer[slot * d..(slot + 1) * d];
            for (m, &v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut m2 = vec![0.0f64; d];
        let mut m4 = vec![0.0f64; d];
        for &slot in slots {
            let row = &self.window_buffer[slot * d..(slot + 1) * d];
            for ((&v, &mu), (m2v, m4v)) in row
                .iter()
                .zip(mean.iter())
                .zip(m2.iter_mut().zip(m4.iter_mut()))
            {
                let diff = v - mu;
                let diff2 = diff * diff;
                *m2v += diff2;
                *m4v += diff2 * diff2;
            }
        }
        for (dst, (&m2v, &m4v)) in out.iter_mut().zip(m2.iter().zip(m4.iter())) {
            let kurt = if m2v > 0.0 {
                (n * m4v) / (m2v * m2v)
            } else {
                0.0
            };
            *dst = (kurt + 1.0).ln();
        }
    }

    fn log_kurtosis_from_moments(&self, tree: usize, node_id: usize, out: &mut [f64]) {
        let d = self.num_features;
        let base = self.moment_offset(tree, node_id);
        let n = self.node_moments[base];
        let m2 = &self.node_moments[base + 2 * d..base + 3 * d];
        let m4 = &self.node_moments[base + 4 * d..base + 5 * d];
        for (dst, (&m2v, &m4v)) in out.iter_mut().zip(m2.iter().zip(m4.iter())) {
            let denom = m2v * m2v;
            let kurt = if n > 0.0
                && m2v > 0.0
                && m4v > 0.0
                && denom > 0.0
                && denom.is_finite()
                && m4v.is_finite()
            {
                let k = (n * m4v) / denom;
                if k.is_finite() {
                    k
                } else {
                    0.0
                }
            } else {
                0.0
            };
            *dst = (kurt + 1.0).ln();
        }
    }

    fn select_split(
        &self,
        tree: usize,
        node_id: usize,
        slots: &[usize],
        log_kurt: &[f64],
        ks: f64,
    ) -> (usize, f64, f64, f64) {
        let d = self.num_features;
        let seed_base = (tree * self.num_splits + node_id) * 2;
        let seed0 = self.r_seeds[seed_base];
        let seed1 = self.r_seeds[seed_base + 1];
        let r_a = seed0 * ks;
        let mut feature = 0usize;
        let mut cumul = 0.0f64;
        for (f, &lk) in log_kurt.iter().enumerate() {
            cumul += lk;
            if r_a <= cumul {
                feature = f;
                break;
            }
        }
        let mut a_min = f64::INFINITY;
        let mut a_max = f64::NEG_INFINITY;
        for &slot in slots {
            let v = self.window_buffer[slot * d + feature];
            if v < a_min {
                a_min = v;
            }
            if v > a_max {
                a_max = v;
            }
        }
        let split_value = if a_max <= a_min {
            a_min
        } else {
            a_min + seed1 * (a_max - a_min)
        };
        (feature, split_value, a_min, a_max)
    }

    fn fill_leaf(&mut self, tree: usize, node_id: usize, depth: usize, slots: &[usize]) {
        let leaf_idx = self.leaf_index(node_id, depth);
        let count = slots.len();
        self.leaf_counts[tree * self.num_leaves + leaf_idx] = count;
        let mem_start = (tree * self.num_leaves + leaf_idx) * self.buffer_size;
        self.leaf_members[mem_start..mem_start + count].copy_from_slice(slots);
    }

    fn collect_subtree_slots(&self, tree: usize, node_id: usize, depth: usize) -> Vec<usize> {
        let split_base = tree * self.num_splits;
        let mut stack = vec![(node_id, depth)];
        let mut buf = Vec::with_capacity(self.n_active.max(1));
        while let Some((nid, d)) = stack.pop() {
            if nid >= self.num_splits || self.split_atts[split_base + nid] == -1 {
                let leaf_idx = self.leaf_index(nid, d);
                let count = self.leaf_counts[tree * self.num_leaves + leaf_idx];
                if count > 0 {
                    let mem_start = (tree * self.num_leaves + leaf_idx) * self.buffer_size;
                    buf.extend_from_slice(&self.leaf_members[mem_start..mem_start + count]);
                }
            } else {
                stack.push((2 * nid + 2, d + 1));
                stack.push((2 * nid + 1, d + 1));
            }
        }
        buf
    }

    fn rht(&mut self, tree: usize, node_id: usize, depth: usize, slots: &[usize]) {
        let d = self.num_features;
        let npts = slots.len();
        let internal = node_id < self.num_splits;
        let split_idx = tree * self.num_splits + node_id;

        if npts == 1 || depth == self.height {
            if internal {
                self.split_atts[split_idx] = -1;
            }
            self.fill_leaf(tree, node_id, depth, slots);
            return;
        }

        let mut log_kurt = vec![0.0f64; d];
        self.feature_log_kurtosis(slots, &mut log_kurt);
        let ks: f64 = log_kurt.iter().sum();
        if !ks.is_finite() || ks <= 0.0 {
            if internal {
                self.split_atts[split_idx] = -1;
            }
            self.fill_leaf(tree, node_id, depth, slots);
            return;
        }

        let (feature, split_value, a_min, a_max) =
            self.select_split(tree, node_id, slots, &log_kurt, ks);
        if !(a_min < split_value && split_value < a_max) {
            if internal {
                self.split_atts[split_idx] = -1;
            }
            self.fill_leaf(tree, node_id, depth, slots);
            return;
        }

        let mut left_slots = Vec::with_capacity(npts);
        let mut right_slots = Vec::with_capacity(npts);
        for &slot in slots {
            if self.window_buffer[slot * d + feature] <= split_value {
                left_slots.push(slot);
            } else {
                right_slots.push(slot);
            }
        }
        if left_slots.is_empty() || right_slots.is_empty() {
            self.split_atts[split_idx] = -1;
            self.fill_leaf(tree, node_id, depth, slots);
            return;
        }

        self.split_atts[split_idx] = feature as i64;
        self.split_values[split_idx] = split_value;
        self.rht(tree, 2 * node_id + 1, depth + 1, &left_slots);
        self.rht(tree, 2 * node_id + 2, depth + 1, &right_slots);

        if internal {
            let n_f = npts as f64;
            let base = self.moment_offset(tree, node_id);
            let mut mean = vec![0.0f64; d];
            for &slot in slots {
                let row = &self.window_buffer[slot * d..(slot + 1) * d];
                for (m, &v) in mean.iter_mut().zip(row) {
                    *m += v;
                }
            }
            for m in &mut mean {
                *m /= n_f;
            }
            let mut m2 = vec![0.0f64; d];
            let mut m3 = vec![0.0f64; d];
            let mut m4 = vec![0.0f64; d];
            for &slot in slots {
                let row = &self.window_buffer[slot * d..(slot + 1) * d];
                for ((&v, &mu), ((m2v, m3v), m4v)) in row
                    .iter()
                    .zip(mean.iter())
                    .zip(m2.iter_mut().zip(m3.iter_mut()).zip(m4.iter_mut()))
                {
                    let diff = v - mu;
                    let diff2 = diff * diff;
                    *m2v += diff2;
                    *m3v += diff2 * diff;
                    *m4v += diff2 * diff2;
                }
            }
            self.node_moments[base..base + d].fill(n_f);
            self.node_moments[base + d..base + 2 * d].copy_from_slice(&mean);
            self.node_moments[base + 2 * d..base + 3 * d].copy_from_slice(&m2);
            self.node_moments[base + 3 * d..base + 4 * d].copy_from_slice(&m3);
            self.node_moments[base + 4 * d..base + 5 * d].copy_from_slice(&m4);
        }
    }

    fn build_forest(&mut self) {
        let initial_slots: Vec<usize> = (0..self.window_size).collect();
        let per_tree = self.num_splits * 5 * self.num_features;
        for tree in 0..self.num_trees {
            self.node_moments[tree * per_tree..(tree + 1) * per_tree].fill(0.0);
            self.rht(tree, 0, 0, &initial_slots);
        }
        self.n_active = self.window_size;
        self.forest_built = true;
    }

    fn reset_forest(&mut self) {
        let start = self.point_count - self.window_size;
        let slots: Vec<usize> = (start..self.point_count)
            .map(|p| p % self.buffer_size)
            .collect();
        let per_tree_moments = self.num_splits * 5 * self.num_features;
        for tree in 0..self.num_trees {
            self.split_atts[tree * self.num_splits..(tree + 1) * self.num_splits].fill(-1);
            self.leaf_counts[tree * self.num_leaves..(tree + 1) * self.num_leaves].fill(0);
            self.node_moments[tree * per_tree_moments..(tree + 1) * per_tree_moments].fill(0.0);
            self.rht(tree, 0, 0, &slots);
        }
        self.n_active = self.window_size;
    }

    fn updated_split_feature_from_moments(
        &self,
        tree: usize,
        node_id: usize,
        fallback: usize,
        log_kurt_buf: &mut [f64],
    ) -> usize {
        let base = self.moment_offset(tree, node_id);
        if self.node_moments[base] <= 0.0 {
            return fallback;
        }
        self.log_kurtosis_from_moments(tree, node_id, log_kurt_buf);
        let ks: f64 = log_kurt_buf.iter().sum();
        if !ks.is_finite() || ks <= 0.0 {
            return fallback;
        }
        let r_a = self.r_seeds[(tree * self.num_splits + node_id) * 2] * ks;
        let mut cumul = 0.0f64;
        for (f, &lk) in log_kurt_buf.iter().enumerate() {
            cumul += lk;
            if r_a <= cumul {
                return f;
            }
        }
        fallback
    }

    fn add_point_to_moments(&mut self, tree: usize, node_id: usize, x: &[f64]) {
        let d = self.num_features;
        let base = self.moment_offset(tree, node_id);
        let n1 = self.node_moments[base];
        let n = n1 + 1.0;
        self.node_moments[base..base + d].fill(n);
        let (left, m4_slice) = self.node_moments[base..base + 5 * d].split_at_mut(4 * d);
        let (left2, m3_slice) = left.split_at_mut(3 * d);
        let (left3, m2_slice) = left2.split_at_mut(2 * d);
        let mean_slice = &mut left3[d..2 * d];
        for (&xv, ((mu, m2v), (m3v, m4v))) in x.iter().zip(
            mean_slice
                .iter_mut()
                .zip(m2_slice.iter_mut())
                .zip(m3_slice.iter_mut().zip(m4_slice.iter_mut())),
        ) {
            let delta = xv - *mu;
            let delta_n = delta / n;
            let term1 = delta * delta_n * n1;
            let m2 = *m2v;
            let m3 = *m3v;
            *mu += delta_n;
            *m4v += delta_n * (delta_n * (term1 * (n * n - 3.0 * n + 3.0) + 6.0 * m2) - 4.0 * m3);
            *m3v = m3 + delta_n * (term1 * (n - 2.0) - 3.0 * m2);
            *m2v = m2 + term1;
        }
    }

    fn insert(&mut self, tree: usize, x: &[f64], slot: usize, log_kurt_buf: &mut [f64]) {
        let mut node_id = 0usize;
        let mut depth = 0usize;
        let split_base = tree * self.num_splits;

        while node_id < self.num_splits && self.split_atts[split_base + node_id] != -1 {
            let feature = self.split_atts[split_base + node_id] as usize;
            let split_value = self.split_values[split_base + node_id];

            self.add_point_to_moments(tree, node_id, x);

            if self.updated_split_feature_from_moments(tree, node_id, feature, log_kurt_buf)
                != feature
            {
                let mut all_slots = self.collect_subtree_slots(tree, node_id, depth);
                all_slots.push(slot);
                self.rht(tree, node_id, depth, &all_slots);
                return;
            }

            node_id = 2 * node_id + if x[feature] <= split_value { 1 } else { 2 };
            depth += 1;
        }

        let leaf_idx = self.leaf_index(node_id, depth);
        let count = self.leaf_counts[tree * self.num_leaves + leaf_idx];
        let mem_start = (tree * self.num_leaves + leaf_idx) * self.buffer_size;
        if depth < self.height {
            let mut all_slots = Vec::with_capacity(count + 1);
            all_slots.extend_from_slice(&self.leaf_members[mem_start..mem_start + count]);
            all_slots.push(slot);
            self.rht(tree, node_id, depth, &all_slots);
        } else {
            self.leaf_counts[tree * self.num_leaves + leaf_idx] = count + 1;
            self.leaf_members[mem_start + count] = slot;
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_usize(self.num_trees);
        w.write_usize(self.height);
        w.write_usize(self.point_count);
        w.write_usize(self.n_active);
        w.write_bool(self.forest_built);
        w.write_usize(self.num_features);
        w.write_vec_f64(&self.r_seeds);
        w.write_vec_i64(&self.split_atts);
        w.write_vec_f64(&self.split_values);
        w.write_vec_usize(&self.leaf_counts);
        w.write_vec_usize(&self.leaf_members);
        w.write_vec_f64(&self.node_moments);
        w.write_vec_f64(&self.window_buffer);
        w.finish(ModelTag::StreamingRhf)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::StreamingRhf)?;
        let window_size = r.read_usize()?;
        let num_trees = r.read_usize()?;
        let height = r.read_usize()?;
        Self::validate_params(window_size, num_trees, height)?;
        let num_splits = (1usize << height) - 1;
        let num_leaves = 1usize << height;
        let buffer_size = 2 * window_size;
        let point_count = r.read_usize()?;
        let n_active = r.read_usize()?;
        let forest_built = r.read_bool()?;
        let num_features = r.read_usize()?;
        let r_seeds = r.read_vec_f64(10_000_000)?;
        let split_atts = r.read_vec_i64(10_000_000)?;
        let split_values = r.read_vec_f64(10_000_000)?;
        let leaf_counts = r.read_vec_usize(10_000_000)?;
        let leaf_members = r.read_vec_usize(100_000_000)?;
        let node_moments = r.read_vec_f64(100_000_000)?;
        let window_buffer = r.read_vec_f64(100_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            num_trees,
            height,
            num_splits,
            num_leaves,
            buffer_size,
            r_seeds,
            split_atts,
            split_values,
            leaf_counts,
            leaf_members,
            node_moments,
            window_buffer,
            point_count,
            n_active,
            forest_built,
            num_features,
        })
    }
}

impl StreamingDetector for StreamingRhfEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if !self.forest_built {
            if self.num_features == 0 {
                self.allocate_window_buffer(d);
            } else if d != self.num_features {
                return Err(KernelError::ShapeMismatch(format!(
                    "Expected {} features, got {d}",
                    self.num_features
                )));
            }
            let slot = self.point_count;
            self.window_buffer[slot * d..(slot + 1) * d].copy_from_slice(x);
            self.point_count += 1;
            if self.point_count == self.window_size {
                self.build_forest();
            }
            return Ok(());
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let slot = self.point_count % self.buffer_size;
        self.window_buffer[slot * d..(slot + 1) * d].copy_from_slice(x);
        self.point_count += 1;
        self.n_active += 1;
        let mut log_kurt_buf = vec![0.0f64; d];
        for tree in 0..self.num_trees {
            self.insert(tree, x, slot, &mut log_kurt_buf);
        }
        if self.n_active == 2 * self.window_size {
            self.reset_forest();
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if !self.forest_built || self.n_active == 0 {
            return Ok(0.0);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let n = self.n_active as f64;
        let mut total = 0.0f64;
        for tree in 0..self.num_trees {
            let split_base = tree * self.num_splits;
            let mut node_id = 0usize;
            let mut depth = 0usize;
            while node_id < self.num_splits && self.split_atts[split_base + node_id] != -1 {
                let feature = self.split_atts[split_base + node_id] as usize;
                let split_value = self.split_values[split_base + node_id];
                node_id = 2 * node_id + if x[feature] <= split_value { 1 } else { 2 };
                depth += 1;
            }
            let leaf_idx = self.leaf_index(node_id, depth);
            let count = self.leaf_counts[tree * self.num_leaves + leaf_idx].max(1);
            total += (n / (count as f64)).ln();
        }
        Ok(total)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StreamingRhfEngine", module = "pysad_kernels")]
pub struct PyStreamingRhfEngine {
    pub inner: StreamingRhfEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStreamingRhfEngine {
    #[new]
    #[pyo3(signature = (window_size=50, num_trees=50, height=5, seed=0))]
    fn new(window_size: usize, num_trees: usize, height: usize, seed: u32) -> PyResult<Self> {
        Ok(Self {
            inner: StreamingRhfEngine::new(window_size, num_trees, height, seed)?,
        })
    }

    #[classmethod]
    fn from_r_seeds(
        _cls: &Bound<'_, PyType>,
        window_size: usize,
        num_trees: usize,
        height: usize,
        r_seeds: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        let arr = r_seeds.as_array();
        let seeds: Vec<f64> = if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        };
        Ok(Self {
            inner: StreamingRhfEngine::from_r_seeds(window_size, num_trees, height, seeds)?,
        })
    }

    #[getter]
    fn point_count(&self) -> usize {
        self.inner.point_count
    }

    #[getter]
    fn n_active(&self) -> usize {
        self.inner.n_active
    }

    #[getter]
    fn forest_built(&self) -> bool {
        self.inner.forest_built
    }

    #[getter]
    fn num_features(&self) -> usize {
        self.inner.num_features
    }

    #[getter]
    fn split_atts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner.split_atts.clone().into_pyarray(py)
    }

    #[getter]
    fn split_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.split_values.clone().into_pyarray(py)
    }

    #[getter]
    fn leaf_counts<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        self.inner
            .leaf_counts
            .iter()
            .map(|&v| v as i64)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "StreamingRHF")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "StreamingRHF")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "StreamingRHF")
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: StreamingRhfEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = StreamingRhfEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_rhf_warmup_reset_and_snapshot() {
        let mut eng = StreamingRhfEngine::new(20, 8, 3, 42).unwrap();
        assert_eq!(eng.score_partial(&[0.0, 0.0, 0.0]).unwrap(), 0.0);

        for i in 0..45 {
            let f = i as f64;
            let s = if i % 2 == 0 {
                eng.fit_score_partial(&[0.0, 0.0, 0.0]).unwrap()
            } else {
                eng.fit_score_partial(&[0.1 * f.sin(), 0.1 * f.cos(), 0.05 * (2.0 * f).sin()])
                    .unwrap()
            };
            assert!(s.is_finite());
        }
        assert!(eng.forest_built);
        let s_norm = eng.score_partial(&[0.0, 0.0, 0.0]).unwrap();
        let s_anom = eng.score_partial(&[100.0, -50.0, 80.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = StreamingRhfEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[10.0, 2.0, -3.0]).unwrap(),
            restored.score_partial(&[10.0, 2.0, -3.0]).unwrap()
        );
    }

    #[test]
    fn streaming_rhf_validates_inputs() {
        assert!(StreamingRhfEngine::new(0, 5, 3, 0).is_err());
        assert!(StreamingRhfEngine::new(5, 0, 3, 0).is_err());
        assert!(StreamingRhfEngine::new(5, 5, 0, 0).is_err());

        let mut eng = StreamingRhfEngine::new(4, 4, 3, 1).unwrap();
        assert!(eng.fit_partial(&[]).is_err());
        eng.fit_partial(&[1.0, 2.0]).unwrap();
        assert!(eng.fit_partial(&[1.0]).is_err());
        for i in 0..4 {
            eng.fit_partial(&[i as f64, (i * 2) as f64]).unwrap();
        }
        assert!(eng.score_partial(&[1.0]).is_err());
    }
}
