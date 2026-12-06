use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::{matmul_nt, sq_dist_f64};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
struct CoresetLevel {
    points: Vec<f64>,
    weights: Vec<f64>,
    n: usize,
}

#[derive(Debug, Clone, Default)]
pub struct StreamKmPlusPlusEngine {
    pub num_clusters: usize,
    pub coreset_size: usize,
    pub num_iterations: usize,
    pub n_max: usize,
    pub max_levels: usize,
    pub num_features: usize,
    buffer: Vec<f64>,
    num_buffered: usize,
    levels: Vec<Option<CoresetLevel>>,
    pub centers: Vec<f64>,
    pub num_centers: usize,
    rng: Mt19937,
}

impl StreamKmPlusPlusEngine {
    pub fn new(
        num_clusters: usize,
        coreset_size: usize,
        num_iterations: usize,
        n_max: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        if num_clusters == 0 {
            return Err(KernelError::InvalidArgument(
                "num_clusters must be >= 1".into(),
            ));
        }
        if coreset_size == 0 {
            return Err(KernelError::InvalidArgument(
                "coreset_size must be >= 1".into(),
            ));
        }
        if n_max == 0 {
            return Err(KernelError::InvalidArgument("n_max must be >= 1".into()));
        }
        let max_levels = ((n_max as f64).log2().ceil() as usize).max(1);
        Ok(Self {
            num_clusters,
            coreset_size,
            num_iterations,
            n_max,
            max_levels,
            num_features: 0,
            buffer: Vec::new(),
            num_buffered: 0,
            levels: vec![None; max_levels],
            centers: Vec::new(),
            num_centers: 0,
            rng: Mt19937::from_seed(seed),
        })
    }

    fn choice_weighted(&mut self, weights: &[f64]) -> usize {
        let mut total = 0.0f64;
        for &w in weights {
            if w > 0.0 && w.is_finite() {
                total += w;
            }
        }
        if total <= 0.0 || !total.is_finite() {
            return self.rng.randint_usize(0, weights.len());
        }
        let u = self.rng.next_f64();
        let mut cum = 0.0f64;
        for (idx, &w) in weights.iter().enumerate() {
            if w > 0.0 && w.is_finite() {
                cum += w / total;
                if cum > u {
                    return idx;
                }
            }
        }
        weights.len() - 1
    }

    fn coreset(&mut self, points: &[f64], weights: &[f64], n: usize) -> CoresetLevel {
        let d = self.num_features;
        if n <= self.coreset_size {
            return CoresetLevel {
                points: points[..n * d].to_vec(),
                weights: weights[..n].to_vec(),
                n,
            };
        }

        // Flat tree of nodes: each node holds point indices `indices`, `rep` vector (d), `total_weight`, `cost`, `left`, `right`.
        struct Node {
            indices: Vec<usize>,
            rep: Vec<f64>,
            total_weight: f64,
            cost: f64,
            left: Option<usize>,
            right: Option<usize>,
        }

        let first = self.choice_weighted(weights);
        let first_rep = points[first * d..(first + 1) * d].to_vec();
        let mut init_cost = 0.0;
        let mut init_tw = 0.0;
        for i in 0..n {
            let w = weights[i];
            init_tw += w;
            init_cost += w * sq_dist_f64(&points[i * d..(i + 1) * d], &first_rep);
        }

        let mut nodes = Vec::with_capacity(2 * self.coreset_size);
        nodes.push(Node {
            indices: (0..n).collect(),
            rep: first_rep,
            total_weight: init_tw,
            cost: init_cost,
            left: None,
            right: None,
        });

        let mut splits_left = self.coreset_size - 1;
        let mut path = Vec::with_capacity(self.coreset_size);
        let mut leaf_dists = Vec::new();
        let mut leaf_probs = Vec::new();

        while splits_left > 0 {
            path.clear();
            let mut curr = 0usize;
            let mut stopped = false;
            loop {
                path.push(curr);
                match (nodes[curr].left, nodes[curr].right) {
                    (Some(l), Some(r)) => {
                        if nodes[curr].cost <= 0.0 {
                            stopped = true;
                            break;
                        }
                        if self.rng.next_f64() < nodes[l].cost / nodes[curr].cost {
                            curr = l;
                        } else {
                            curr = r;
                        }
                    }
                    _ => break,
                }
            }
            if stopped || nodes[curr].indices.is_empty() {
                break;
            }

            let leaf_idx_list = std::mem::take(&mut nodes[curr].indices);
            let leaf_len = leaf_idx_list.len();
            leaf_dists.clear();
            leaf_probs.clear();
            let mut total_prob = 0.0;
            for &pi in &leaf_idx_list {
                let d2 = sq_dist_f64(&points[pi * d..(pi + 1) * d], &nodes[curr].rep);
                let pr = weights[pi] * d2;
                leaf_dists.push(d2);
                leaf_probs.push(pr);
                total_prob += pr;
            }
            if !total_prob.is_finite() || total_prob <= 0.0 {
                nodes[curr].indices = leaf_idx_list;
                break;
            }

            let pick_pos = self.choice_weighted(&leaf_probs);
            let new_pt_idx = leaf_idx_list[pick_pos];
            let new_rep = points[new_pt_idx * d..(new_pt_idx + 1) * d].to_vec();

            let mut left_indices = Vec::new();
            let mut right_indices = Vec::new();
            let mut lw = 0.0;
            let mut lc = 0.0;
            let mut rw = 0.0;
            let mut rc = 0.0;

            for pos in 0..leaf_len {
                let pi = leaf_idx_list[pos];
                let d_old = leaf_dists[pos];
                let d_new = sq_dist_f64(&points[pi * d..(pi + 1) * d], &new_rep);
                let w = weights[pi];
                if d_old < d_new {
                    left_indices.push(pi);
                    lw += w;
                    lc += w * d_old;
                } else {
                    right_indices.push(pi);
                    rw += w;
                    rc += w * d_new;
                }
            }

            let old_rep = nodes[curr].rep.clone();
            let l_id = nodes.len();
            nodes.push(Node {
                indices: left_indices,
                rep: old_rep,
                total_weight: lw,
                cost: lc,
                left: None,
                right: None,
            });
            let r_id = nodes.len();
            nodes.push(Node {
                indices: right_indices,
                rep: new_rep,
                total_weight: rw,
                cost: rc,
                left: None,
                right: None,
            });
            nodes[curr].left = Some(l_id);
            nodes[curr].right = Some(r_id);
            nodes[curr].cost = lc + rc;

            for &anc in path.iter().rev().skip(1) {
                if let (Some(l), Some(r)) = (nodes[anc].left, nodes[anc].right) {
                    nodes[anc].cost = nodes[l].cost + nodes[r].cost;
                }
            }
            splits_left -= 1;
        }

        let mut out_points = Vec::with_capacity(self.coreset_size * d);
        let mut out_weights = Vec::with_capacity(self.coreset_size);
        let mut stack = vec![0usize];
        while let Some(nid) = stack.pop() {
            match (nodes[nid].left, nodes[nid].right) {
                (Some(l), Some(r)) => {
                    stack.push(l);
                    stack.push(r);
                }
                _ => {
                    out_points.extend_from_slice(&nodes[nid].rep);
                    out_weights.push(nodes[nid].total_weight);
                }
            }
        }
        let out_n = out_weights.len();
        CoresetLevel {
            points: out_points,
            weights: out_weights,
            n: out_n,
        }
    }

    fn insert_level(&mut self, mut current: CoresetLevel) {
        let mut level = 0usize;
        loop {
            if level >= self.max_levels {
                if let Some(mut top) = self.levels[self.max_levels - 1].take() {
                    top.points.extend_from_slice(&current.points);
                    top.weights.extend_from_slice(&current.weights);
                    top.n += current.n;
                    self.levels[self.max_levels - 1] =
                        Some(self.coreset(&top.points, &top.weights, top.n));
                } else {
                    self.levels[self.max_levels - 1] = Some(current);
                }
                return;
            }
            match self.levels[level].take() {
                None => {
                    self.levels[level] = Some(current);
                    return;
                }
                Some(mut existing) => {
                    existing.points.extend_from_slice(&current.points);
                    existing.weights.extend_from_slice(&current.weights);
                    existing.n += current.n;
                    current = self.coreset(&existing.points, &existing.weights, existing.n);
                    level += 1;
                }
            }
        }
    }

    fn union(&self) -> (Vec<f64>, Vec<f64>, usize) {
        let d = self.num_features;
        let mut total_n = self.num_buffered;
        for c in self.levels.iter().flatten() {
            total_n += c.n;
        }
        let mut pts = Vec::with_capacity(total_n * d);
        let mut wts = Vec::with_capacity(total_n);
        if self.num_buffered > 0 {
            pts.extend_from_slice(&self.buffer[..self.num_buffered * d]);
            wts.resize(self.num_buffered, 1.0);
        }
        for c in self.levels.iter().flatten() {
            pts.extend_from_slice(&c.points);
            wts.extend_from_slice(&c.weights);
        }
        (pts, wts, total_n)
    }

    fn kmeans_once(&mut self, points: &[f64], weights: &[f64], n: usize) -> (Vec<f64>, usize, f64) {
        let d = self.num_features;
        let k = self.num_clusters.min(n);
        let mut centers = Vec::with_capacity(k * d);
        for _ in 0..k {
            centers.extend_from_slice(&points[..d]);
        }

        let sq_norms: Vec<f64> = (0..n)
            .map(|i| {
                let row = &points[i * d..(i + 1) * d];
                row.iter().map(|v| v * v).sum()
            })
            .collect();
        let mut min_dists = vec![f64::INFINITY; n];

        let mut probs = vec![0.0f64; n];
        for j in 0..k {
            if j == 0 {
                let mut non_dummy = 0usize;
                for &w in weights {
                    if w > 0.0 {
                        non_dummy += 1;
                    }
                }
                if non_dummy == 0 {
                    probs.fill(1.0 / (n as f64));
                } else {
                    let p = 1.0 / (non_dummy as f64);
                    for i in 0..n {
                        probs[i] = if weights[i] > 0.0 { p } else { 0.0 };
                    }
                }
            } else {
                let mut total = 0.0;
                for i in 0..n {
                    probs[i] = weights[i] * min_dists[i];
                    total += probs[i];
                }
                if !total.is_finite() || total <= 0.0 {
                    break;
                }
            }
            let idx = self.choice_weighted(&probs);
            centers[j * d..(j + 1) * d].copy_from_slice(&points[idx * d..(idx + 1) * d]);
            let c_row = &centers[j * d..(j + 1) * d];
            for i in 0..n {
                let dist = sq_dist_f64(&points[i * d..(i + 1) * d], c_row);
                if dist < min_dists[i] {
                    min_dists[i] = dist;
                }
            }
        }

        // Lloyd iterations
        let mut dists = vec![0.0f64; n * k];
        let mut c_norms = vec![0.0f64; k];
        let mut sums = vec![0.0f64; k * d];
        let mut counts = vec![0.0f64; k];
        let mut new_centers = vec![0.0f64; k * d];
        let mut nearest = vec![0usize; n];

        for _ in 0..self.num_iterations {
            for j in 0..k {
                let row = &centers[j * d..(j + 1) * d];
                c_norms[j] = row.iter().map(|v| v * v).sum();
            }
            matmul_nt(points, &centers, &mut dists, n, d, k);

            sums.fill(0.0);
            counts.fill(0.0);
            for i in 0..n {
                let sn = sq_norms[i];
                let mut best_j = 0usize;
                let mut best_d = f64::INFINITY;
                for j in 0..k {
                    let val = (sn - 2.0 * dists[i * k + j] + c_norms[j]).max(0.0);
                    if val < best_d {
                        best_d = val;
                        best_j = j;
                    }
                }
                nearest[i] = best_j;
                let w = weights[i];
                counts[best_j] += w;
                let p_row = &points[i * d..(i + 1) * d];
                let s_row = &mut sums[best_j * d..(best_j + 1) * d];
                for m in 0..d {
                    s_row[m] += w * p_row[m];
                }
            }

            new_centers.copy_from_slice(&centers);
            for j in 0..k {
                if counts[j] > 0.0 {
                    let inv = 1.0 / counts[j];
                    for m in 0..d {
                        new_centers[j * d + m] = sums[j * d + m] * inv;
                    }
                }
            }
            if new_centers == centers {
                break;
            }
            centers.copy_from_slice(&new_centers);
        }

        // Weighted cost
        for j in 0..k {
            let row = &centers[j * d..(j + 1) * d];
            c_norms[j] = row.iter().map(|v| v * v).sum();
        }
        matmul_nt(points, &centers, &mut dists, n, d, k);
        let mut cost = 0.0;
        for i in 0..n {
            let sn = sq_norms[i];
            let mut best_d = f64::INFINITY;
            for j in 0..k {
                let val = (sn - 2.0 * dists[i * k + j] + c_norms[j]).max(0.0);
                if val < best_d {
                    best_d = val;
                }
            }
            cost += weights[i] * best_d;
        }
        (centers, k, cost)
    }

    fn kmeans_best5(&mut self, points: &[f64], weights: &[f64], n: usize) -> (Vec<f64>, usize) {
        let (mut best_c, mut best_k, mut best_cost) = self.kmeans_once(points, weights, n);
        for _ in 0..4 {
            let (c, k, cost) = self.kmeans_once(points, weights, n);
            if cost < best_cost {
                best_c = c;
                best_k = k;
                best_cost = cost;
            }
        }
        (best_c, best_k)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_clusters);
        w.write_usize(self.coreset_size);
        w.write_usize(self.num_iterations);
        w.write_usize(self.n_max);
        w.write_usize(self.max_levels);
        w.write_usize(self.num_features);
        w.write_usize(self.num_buffered);
        w.write_vec_f64(&self.buffer);
        w.write_usize(self.levels.len());
        for lv in &self.levels {
            match lv {
                None => w.write_bool(false),
                Some(c) => {
                    w.write_bool(true);
                    w.write_usize(c.n);
                    w.write_vec_f64(&c.points);
                    w.write_vec_f64(&c.weights);
                }
            }
        }
        w.write_usize(self.num_centers);
        w.write_vec_f64(&self.centers);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::StreamKmPlusPlus)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::StreamKmPlusPlus)?;
        let num_clusters = r.read_usize()?;
        let coreset_size = r.read_usize()?;
        let num_iterations = r.read_usize()?;
        let n_max = r.read_usize()?;
        let max_levels = r.read_usize()?;
        let num_features = r.read_usize()?;
        let num_buffered = r.read_usize()?;
        let buffer = r.read_vec_f64(50_000_000)?;
        let n_lv = r.read_usize()?;
        if n_lv > 128 {
            return Err(KernelError::CorruptSnapshot("Too many levels".into()));
        }
        let mut levels = Vec::with_capacity(n_lv);
        for _ in 0..n_lv {
            if r.read_bool()? {
                let n = r.read_usize()?;
                let points = r.read_vec_f64(50_000_000)?;
                let weights = r.read_vec_f64(10_000_000)?;
                levels.push(Some(CoresetLevel { points, weights, n }));
            } else {
                levels.push(None);
            }
        }
        let num_centers = r.read_usize()?;
        let centers = r.read_vec_f64(50_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            num_clusters,
            coreset_size,
            num_iterations,
            n_max,
            max_levels,
            num_features,
            buffer,
            num_buffered,
            levels,
            centers,
            num_centers,
            rng,
        })
    }
}

impl StreamingDetector for StreamKmPlusPlusEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.iter().any(|v| !v.is_finite()) {
            return Ok(());
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.buffer = vec![0.0f64; self.coreset_size * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        let slot = self.num_buffered * d;
        self.buffer[slot..slot + d].copy_from_slice(x);
        self.num_buffered += 1;

        if self.num_buffered == self.coreset_size {
            let buf_pts = self.buffer.clone();
            let buf_wts = vec![1.0f64; self.coreset_size];
            let cs = self.coreset(&buf_pts, &buf_wts, self.coreset_size);
            self.insert_level(cs);
            self.num_buffered = 0;
        }

        let (pts, wts, un) = self.union();
        let cs = self.coreset(&pts, &wts, un);
        let (centers, k) = self.kmeans_best5(&cs.points, &cs.weights, cs.n);
        self.centers = centers;
        self.num_centers = k;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_centers == 0 {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let mut min_sq = f64::INFINITY;
        for c in 0..self.num_centers {
            let d2 = sq_dist_f64(&self.centers[c * d..(c + 1) * d], x);
            if d2 < min_sq {
                min_sq = d2;
            }
        }
        Ok(min_sq.sqrt())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StreamKmPlusPlusEngine", module = "pysad_kernels")]
pub struct PyStreamKmPlusPlusEngine {
    pub inner: StreamKmPlusPlusEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStreamKmPlusPlusEngine {
    #[new]
    #[pyo3(signature = (num_clusters=2, coreset_size=50, num_iterations=10, n_max=1000000, seed=0))]
    fn new(
        num_clusters: usize,
        coreset_size: usize,
        num_iterations: usize,
        n_max: usize,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: StreamKmPlusPlusEngine::new(
                num_clusters,
                coreset_size,
                num_iterations,
                n_max,
                seed,
            )?,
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

    fn centers<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = self.inner.num_features;
        let k = self.inner.num_centers;
        if d == 0 {
            return PyArray1::<f64>::from_slice(py, &[]).reshape([0, 0]);
        }
        PyArray1::from_slice(py, &self.inner.centers).reshape([k, d])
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: StreamKmPlusPlusEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = StreamKmPlusPlusEngine::from_bytes(state)?;
        Ok(())
    }
}
