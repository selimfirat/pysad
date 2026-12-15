use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const FANOUT: usize = 3;
const CAP: usize = FANOUT + 1;
const MIN_VARIANCE: f64 = 1e-50;
const VARIANCE_RTOL: f64 = 1e-12;
const SPLITS: [([usize; 2], [usize; 2]); 3] = [
    ([0, 1], [2, 3]),
    ([0, 2], [1, 3]),
    ([0, 3], [1, 2]),
];

#[derive(Debug, Clone)]
struct ClusNode {
    n: [f64; CAP],
    ls: Vec<f64>,
    ss: Vec<f64>,
    is_leaf: bool,
    children: [usize; CAP],
    size: usize,
    ts: usize,
}

impl ClusNode {
    fn new(d: usize, ts: usize, is_leaf: bool) -> Self {
        Self {
            n: [0.0; CAP],
            ls: vec![0.0; CAP * d],
            ss: vec![0.0; CAP * d],
            is_leaf,
            children: [0; CAP],
            size: 0,
            ts,
        }
    }

    fn closest(&self, x: &[f64], d: usize) -> usize {
        let mut best_idx = 0usize;
        let mut best_sq = f64::INFINITY;
        for j in 0..self.size {
            let nj = self.n[j].max(f64::MIN_POSITIVE);
            let row = &self.ls[j * d..(j + 1) * d];
            let mut sq = 0.0f64;
            for f in 0..d {
                let diff = row[f] / nj - x[f];
                sq += diff * diff;
            }
            if sq < best_sq {
                best_sq = sq;
                best_idx = j;
            }
        }
        best_idx
    }

    fn append(&mut self, n_val: f64, ls_val: &[f64], ss_val: &[f64], child: Option<usize>, d: usize) {
        let idx = self.size;
        self.n[idx] = n_val;
        self.ls[idx * d..(idx + 1) * d].copy_from_slice(ls_val);
        self.ss[idx * d..(idx + 1) * d].copy_from_slice(ss_val);
        if let Some(ch) = child {
            self.children[idx] = ch;
        }
        self.size += 1;
    }

    fn remove(&mut self, j: usize, d: usize) {
        let last = self.size - 1;
        self.n[j] = self.n[last];
        if j != last {
            let (left, right) = if j < last { (j, last) } else { (last, j) };
            let (ls_a, ls_b) = self.ls.split_at_mut(right * d);
            ls_a[left * d..(left + 1) * d].copy_from_slice(&ls_b[..d]);
            let (ss_a, ss_b) = self.ss.split_at_mut(right * d);
            ss_a[left * d..(left + 1) * d].copy_from_slice(&ss_b[..d]);
            if !self.is_leaf {
                self.children[j] = self.children[last];
            }
        }
        self.size = last;
    }

    fn totals(&self, d: usize) -> (f64, Vec<f64>, Vec<f64>) {
        let mut n_sum = 0.0f64;
        let mut ls_sum = vec![0.0f64; d];
        let mut ss_sum = vec![0.0f64; d];
        for j in 0..self.size {
            n_sum += self.n[j];
            for f in 0..d {
                ls_sum[f] += self.ls[j * d + f];
                ss_sum[f] += self.ss[j * d + f];
            }
        }
        (n_sum, ls_sum, ss_sum)
    }

    fn entry_dists(&self, d: usize) -> [f64; CAP * CAP] {
        let mut means = vec![0.0f64; self.size * d];
        for j in 0..self.size {
            let nj = self.n[j].max(f64::MIN_POSITIVE);
            for f in 0..d {
                means[j * d + f] = self.ls[j * d + f] / nj;
            }
        }
        let mut out = [0.0f64; CAP * CAP];
        for a in 0..self.size {
            for b in 0..self.size {
                let mut sq = 0.0f64;
                for f in 0..d {
                    let diff = means[a * d + f] - means[b * d + f];
                    sq += diff * diff;
                }
                out[a * CAP + b] = sq.sqrt();
            }
        }
        out
    }
}

#[derive(Debug, Clone, Default)]
pub struct AnyOutEngine {
    pub depth: Option<usize>,
    pub use_density: bool,
    pub max_height: usize,
    pub decay: f64,
    pub snapshot_interval: usize,
    pub num_features: usize,
    nodes: Vec<ClusNode>,
    root: Option<usize>,
    origin: Vec<f64>,
    pub height: usize,
    time: usize,
}

impl AnyOutEngine {
    pub fn new(
        depth: Option<usize>,
        outlier_score: &str,
        max_height: usize,
        decay: f64,
        snapshot_interval: usize,
    ) -> KernelResult<Self> {
        let use_density = match outlier_score {
            "mean" => false,
            "density" => true,
            _ => {
                return Err(KernelError::InvalidArgument(
                    "outlier_score must be 'mean' or 'density'.".into(),
                ));
            }
        };
        Ok(Self {
            depth,
            use_density,
            max_height,
            decay,
            snapshot_interval,
            num_features: 0,
            nodes: Vec::new(),
            root: None,
            origin: Vec::new(),
            height: 1,
            time: 0,
        })
    }

    #[inline]
    fn decay_node(&mut self, node_idx: usize) {
        let dt = (self.time - self.nodes[node_idx].ts) as f64;
        let factor = 2.0_f64.powf(-self.decay * dt);
        let node = &mut self.nodes[node_idx];
        for v in &mut node.n {
            *v *= factor;
        }
        for v in &mut node.ls {
            *v *= factor;
        }
        for v in &mut node.ss {
            *v *= factor;
        }
        node.ts = self.time;
    }

    fn merge_closest(&mut self, node_idx: usize) {
        let d = self.num_features;
        let dists = self.nodes[node_idx].entry_dists(d);
        let sz = self.nodes[node_idx].size;
        let mut best_a = 0usize;
        let mut best_b = 1usize;
        let mut best_val = f64::INFINITY;
        for a in 0..sz {
            for b in (a + 1)..sz {
                let v = dists[a * CAP + b];
                if v < best_val {
                    best_val = v;
                    best_a = a;
                    best_b = b;
                }
            }
        }
        let node = &mut self.nodes[node_idx];
        node.n[best_a] += node.n[best_b];
        for f in 0..d {
            node.ls[best_a * d + f] += node.ls[best_b * d + f];
            node.ss[best_a * d + f] += node.ss[best_b * d + f];
        }
        node.remove(best_b, d);
    }

    fn split_node(&mut self, node_idx: usize) -> usize {
        let d = self.num_features;
        let dists = self.nodes[node_idx].entry_dists(d);
        let mut best_cost = f64::INFINITY;
        let mut keep = [0usize; 2];
        let mut move_grp = [2usize; 2];
        for &(g0, g1) in &SPLITS {
            let cost = dists[g0[0] * CAP + g0[1]] + dists[g1[0] * CAP + g1[1]];
            if cost < best_cost {
                best_cost = cost;
                keep = g0;
                move_grp = g1;
            }
        }
        let is_leaf = self.nodes[node_idx].is_leaf;
        let ts = self.nodes[node_idx].ts;
        let mut sibling = ClusNode::new(d, ts, is_leaf);
        {
            let node = &self.nodes[node_idx];
            for &j in &move_grp {
                let ch = if !is_leaf { Some(node.children[j]) } else { None };
                sibling.append(
                    node.n[j],
                    &node.ls[j * d..(j + 1) * d],
                    &node.ss[j * d..(j + 1) * d],
                    ch,
                    d,
                );
            }
        }
        let sib_idx = self.nodes.len();
        self.nodes.push(sibling);

        let order = [keep[0], keep[1], move_grp[0], move_grp[1]];
        let old = self.nodes[node_idx].clone();
        let node = &mut self.nodes[node_idx];
        for (dst, &src) in order.iter().enumerate() {
            node.n[dst] = old.n[src];
            node.ls[dst * d..(dst + 1) * d].copy_from_slice(&old.ls[src * d..(src + 1) * d]);
            node.ss[dst * d..(dst + 1) * d].copy_from_slice(&old.ss[src * d..(src + 1) * d]);
        }
        if !is_leaf {
            node.children[0] = old.children[keep[0]];
            node.children[1] = old.children[keep[1]];
        }
        node.size = 2;
        sib_idx
    }

    fn overflow(&mut self, mut node_idx: usize, path: &[(usize, usize)]) {
        let d = self.num_features;
        let threshold = 2.0_f64.powf(-self.decay * (self.snapshot_interval as f64));
        let can_split = self.height < self.max_height
            || path.iter().any(|&(p, _)| {
                let pn = &self.nodes[p];
                pn.size < FANOUT || pn.n[..pn.size].iter().copied().fold(f64::INFINITY, f64::min) < threshold
            });
        let mut level = path.len();
        while self.nodes[node_idx].size > FANOUT {
            let mut j = 0usize;
            let mut min_n = f64::INFINITY;
            for (idx, &v) in self.nodes[node_idx].n.iter().enumerate() {
                if v < min_n {
                    min_n = v;
                    j = idx;
                }
            }
            if min_n < threshold {
                let drop_n = self.nodes[node_idx].n[j];
                let drop_ls = self.nodes[node_idx].ls[j * d..(j + 1) * d].to_vec();
                let drop_ss = self.nodes[node_idx].ss[j * d..(j + 1) * d].to_vec();
                for &(p_idx, entry_i) in &path[..level] {
                    let parent = &mut self.nodes[p_idx];
                    parent.n[entry_i] -= drop_n;
                    for f in 0..d {
                        parent.ls[entry_i * d + f] -= drop_ls[f];
                        parent.ss[entry_i * d + f] -= drop_ss[f];
                    }
                }
                self.nodes[node_idx].remove(j, d);
                return;
            }
            if !can_split {
                self.merge_closest(node_idx);
                return;
            }
            let sib_idx = self.split_node(node_idx);
            let (n_a, ls_a, ss_a) = self.nodes[node_idx].totals(d);
            let (n_b, ls_b, ss_b) = self.nodes[sib_idx].totals(d);
            let ts = self.nodes[node_idx].ts;
            if level == 0 {
                let mut new_root = ClusNode::new(d, ts, false);
                new_root.append(n_a, &ls_a, &ss_a, Some(node_idx), d);
                new_root.append(n_b, &ls_b, &ss_b, Some(sib_idx), d);
                let new_root_idx = self.nodes.len();
                self.nodes.push(new_root);
                self.root = Some(new_root_idx);
                self.height += 1;
                return;
            }
            let (parent_idx, entry_i) = path[level - 1];
            let parent = &mut self.nodes[parent_idx];
            parent.n[entry_i] = n_a;
            parent.ls[entry_i * d..(entry_i + 1) * d].copy_from_slice(&ls_a);
            parent.ss[entry_i * d..(entry_i + 1) * d].copy_from_slice(&ss_a);
            parent.append(n_b, &ls_b, &ss_b, Some(sib_idx), d);
            node_idx = parent_idx;
            level -= 1;
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_option_usize(self.depth);
        w.write_bool(self.use_density);
        w.write_usize(self.max_height);
        w.write_f64(self.decay);
        w.write_usize(self.snapshot_interval);
        w.write_usize(self.num_features);
        w.write_option_usize(self.root);
        w.write_vec_f64(&self.origin);
        w.write_usize(self.height);
        w.write_usize(self.time);
        w.write_usize(self.nodes.len());
        for nd in &self.nodes {
            for &v in &nd.n {
                w.write_f64(v);
            }
            w.write_vec_f64(&nd.ls);
            w.write_vec_f64(&nd.ss);
            w.write_bool(nd.is_leaf);
            for &c in &nd.children {
                w.write_usize(c);
            }
            w.write_usize(nd.size);
            w.write_usize(nd.ts);
        }
        w.finish(ModelTag::AnyOut)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::AnyOut)?;
        let depth = r.read_option_usize()?;
        let use_density = r.read_bool()?;
        let max_height = r.read_usize()?;
        let decay = r.read_f64()?;
        let snapshot_interval = r.read_usize()?;
        let num_features = r.read_usize()?;
        let root = r.read_option_usize()?;
        let origin = r.read_vec_f64(1_000_000)?;
        let height = r.read_usize()?;
        let time = r.read_usize()?;
        let n_nodes = r.read_usize()?;
        if n_nodes > 50_000_000 {
            return Err(KernelError::CorruptSnapshot("node count overflow".into()));
        }
        let mut nodes = Vec::with_capacity(n_nodes);
        for _ in 0..n_nodes {
            let mut n = [0.0f64; CAP];
            for slot in &mut n {
                *slot = r.read_f64()?;
            }
            let ls = r.read_vec_f64(10_000_000)?;
            let ss = r.read_vec_f64(10_000_000)?;
            let is_leaf = r.read_bool()?;
            let mut children = [0usize; CAP];
            for c in &mut children {
                *c = r.read_usize()?;
            }
            let size = r.read_usize()?;
            let ts = r.read_usize()?;
            nodes.push(ClusNode {
                n,
                ls,
                ss,
                is_leaf,
                children,
                size,
                ts,
            });
        }
        r.finish()?;
        Ok(Self {
            depth,
            use_density,
            max_height,
            decay,
            snapshot_interval,
            num_features,
            nodes,
            root,
            origin,
            height,
            time,
        })
    }
}

impl StreamingDetector for AnyOutEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.origin = x.to_vec();
            let root = ClusNode::new(d, self.time, true);
            self.nodes.push(root);
            self.root = Some(0);
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        let mut rel = Vec::with_capacity(d);
        let mut rel_sq = Vec::with_capacity(d);
        for f in 0..d {
            let v = x[f] - self.origin[f];
            rel.push(v);
            rel_sq.push(v * v);
        }

        let mut path: Vec<(usize, usize)> = Vec::new();
        let mut cur = self.root.expect("root exists");
        self.decay_node(cur);
        while !self.nodes[cur].is_leaf {
            let i = self.nodes[cur].closest(&rel, d);
            let next_child = {
                let nd = &mut self.nodes[cur];
                nd.n[i] += 1.0;
                for f in 0..d {
                    nd.ls[i * d + f] += rel[f];
                    nd.ss[i * d + f] += rel_sq[f];
                }
                nd.children[i]
            };
            path.push((cur, i));
            cur = next_child;
            self.decay_node(cur);
        }

        self.nodes[cur].append(1.0, &rel, &rel_sq, None, d);
        if self.nodes[cur].size > FANOUT {
            self.overflow(cur, &path);
        }
        self.time += 1;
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
        let Some(root_idx) = self.root else {
            return Ok(0.0);
        };
        let d = self.num_features;
        let rel: Vec<f64> = x.iter().zip(&self.origin).map(|(&a, &b)| a - b).collect();
        let mut node_idx = root_idx;
        let mut entry = self.nodes[node_idx].closest(&rel, d);
        let steps = self.depth.unwrap_or(self.height);
        for _ in 1..steps {
            if self.nodes[node_idx].is_leaf {
                break;
            }
            node_idx = self.nodes[node_idx].children[entry];
            entry = self.nodes[node_idx].closest(&rel, d);
        }
        let node = &self.nodes[node_idx];
        let n = node.n[entry].max(f64::MIN_POSITIVE);
        if !self.use_density {
            let mut sq = 0.0f64;
            for f in 0..d {
                let diff = rel[f] - node.ls[entry * d + f] / n;
                sq += diff * diff;
            }
            return Ok(sq.sqrt());
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut total = 0.0f64;
        for f in 0..d {
            let mean = node.ls[entry * d + f] / n;
            let mean_sq = node.ss[entry * d + f] / n;
            let raw_var = mean_sq - mean * mean;
            let var = if raw_var > VARIANCE_RTOL * mean_sq {
                raw_var
            } else {
                MIN_VARIANCE
            };
            let diff = rel[f] - mean;
            total += diff * diff / var + (two_pi * var).ln();
        }
        Ok(0.5 * total)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "AnyOutEngine", module = "pysad_kernels")]
pub struct PyAnyOutEngine {
    pub inner: AnyOutEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyAnyOutEngine {
    #[new]
    #[pyo3(signature = (depth=None, outlier_score="mean", max_height=8, decay=0.001, snapshot_interval=1000))]
    fn new(
        depth: Option<usize>,
        outlier_score: &str,
        max_height: usize,
        decay: f64,
        snapshot_interval: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: AnyOutEngine::new(depth, outlier_score, max_height, decay, snapshot_interval)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "AnyOut")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "AnyOut")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "AnyOut")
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

    #[getter]
    fn height(&self) -> usize {
        self.inner.height
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: AnyOutEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = AnyOutEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anyout_mean_and_density() {
        for mode in ["mean", "density"] {
            let mut eng = AnyOutEngine::new(None, mode, 3, 0.1, 5).unwrap();
            assert_eq!(eng.score_partial(&[1.0, 2.0]).unwrap(), 0.0);
            for i in 0..40 {
                let s = eng.fit_score_partial(&[(i % 7) as f64 * 0.3, (i % 5) as f64 * 0.4]).unwrap();
                assert!(s.is_finite());
            }
            let cloned = AnyOutEngine::from_bytes(&eng.to_bytes()).unwrap();
            assert!((eng.score_partial(&[10.0, 10.0]).unwrap() - cloned.score_partial(&[10.0, 10.0]).unwrap()).abs() < 1e-12);
        }
    }
}
