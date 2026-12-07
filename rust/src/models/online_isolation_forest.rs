use std::collections::VecDeque;

use rayon::prelude::*;

use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::core::treeshap::{treeshap_single_tree, TreeArraysView};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[inline]
fn path_length(num_samples: f64, max_leaf_samples: usize, inv_log: f64) -> f64 {
    if num_samples <= max_leaf_samples as f64 {
        0.0
    } else {
        (num_samples / (max_leaf_samples as f64)).ln() * inv_log
    }
}

#[derive(Debug, Clone)]
struct OifNode {
    data_size: usize,
    depth: usize,
    threshold: usize,
    min_values: Vec<f64>,
    max_values: Vec<f64>,
    dim: usize,
    split_val: f64,
    split_values: Vec<f64>, // empty for leaf; len = branching_factor - 1 for multiway (or 1 for binary)
    children: Option<Vec<usize>>, // indices into tree.nodes
}

#[derive(Debug, Clone)]
struct OifTree {
    max_leaf_samples: usize,
    adaptive: bool,
    subsample: f64,
    branching_factor: usize,
    inv_log: f64,
    data_size: usize,
    depth_limit: f64,
    settled_limit: usize,
    nodes: Vec<OifNode>,
    root: Option<usize>,
}

impl OifTree {
    fn new(
        max_leaf_samples: usize,
        adaptive: bool,
        subsample: f64,
        branching_factor: usize,
    ) -> Self {
        Self {
            max_leaf_samples,
            adaptive,
            subsample,
            branching_factor,
            inv_log: 1.0 / ((2 * branching_factor) as f64).ln(),
            data_size: 0,
            depth_limit: 0.0,
            settled_limit: 0,
            nodes: Vec::new(),
            root: None,
        }
    }

    #[inline]
    fn threshold(&self, depth: usize) -> usize {
        if self.adaptive {
            self.max_leaf_samples << depth.min(60)
        } else {
            self.max_leaf_samples
        }
    }

    #[inline]
    fn child_index(&self, node_idx: usize, x: &[f64]) -> usize {
        let node = &self.nodes[node_idx];
        if self.branching_factor == 2 {
            usize::from(x[node.dim] >= node.split_val)
        } else {
            // `side="right"` matching np.searchsorted(splits, x[dim], side="right")
            let v = x[node.dim];
            node.split_values.partition_point(|&s| s <= v)
        }
    }

    fn build(&mut self, samples: &[f64], n: usize, d: usize, depth: usize, rng: &mut Mt19937) -> usize {
        let mut mins = vec![f64::INFINITY; d];
        let mut maxs = vec![f64::NEG_INFINITY; d];
        for i in 0..n {
            for j in 0..d {
                let v = samples[i * d + j];
                if v < mins[j] {
                    mins[j] = v;
                }
                if v > maxs[j] {
                    maxs[j] = v;
                }
            }
        }
        let threshold = self.threshold(depth);
        let node_id = self.nodes.len();
        self.nodes.push(OifNode {
            data_size: n,
            depth,
            threshold,
            min_values: mins.clone(),
            max_values: maxs.clone(),
            dim: 0,
            split_val: 0.0,
            split_values: Vec::new(),
            children: None,
        });

        if n < threshold || (depth as f64) >= self.depth_limit {
            return node_id;
        }

        let dim = rng.randint_usize(0, d);
        self.nodes[node_id].dim = dim;

        if self.branching_factor == 2 {
            let val = rng.uniform(mins[dim], maxs[dim]);
            self.nodes[node_id].split_val = val;
            let mut left_s = Vec::new();
            let mut right_s = Vec::new();
            for i in 0..n {
                let row = &samples[i * d..(i + 1) * d];
                if row[dim] >= val {
                    right_s.extend_from_slice(row);
                } else {
                    left_s.extend_from_slice(row);
                }
            }
            let lc = self.build(&left_s, left_s.len() / d, d, depth + 1, rng);
            let rc = self.build(&right_s, right_s.len() / d, d, depth + 1, rng);
            self.nodes[node_id].children = Some(vec![lc, rc]);
        } else {
            let bf = self.branching_factor;
            let mut splits = Vec::with_capacity(bf - 1);
            for _ in 0..(bf - 1) {
                splits.push(rng.uniform(mins[dim], maxs[dim]));
            }
            splits.sort_by(|a, b| a.total_cmp(b));
            self.nodes[node_id].split_val = splits[0];
            self.nodes[node_id].split_values = splits.clone();
            let mut buckets = vec![Vec::new(); bf];
            for i in 0..n {
                let row = &samples[i * d..(i + 1) * d];
                let bi = splits.partition_point(|&s| s <= row[dim]);
                buckets[bi].extend_from_slice(row);
            }
            let mut ch = Vec::with_capacity(bf);
            for b in buckets {
                let bn = b.len() / d;
                ch.push(self.build(&b, bn, d, depth + 1, rng));
            }
            self.nodes[node_id].children = Some(ch);
        }
        node_id
    }

    fn learn_one(&mut self, x: &[f64], rng: &mut Mt19937) -> bool {
        if rng.next_f64() >= self.subsample {
            return false;
        }
        self.data_size += 1;
        self.depth_limit = path_length(self.data_size as f64, self.max_leaf_samples, self.inv_log);
        let d = x.len();
        if self.root.is_none() {
            let r = self.build(x, 1, d, 0, rng);
            self.root = Some(r);
            self.settled_limit = self.depth_limit.ceil() as usize;
            return true;
        }
        let ceil_limit = self.depth_limit.ceil() as usize;
        if ceil_limit > self.settled_limit {
            let root = self.root.unwrap();
            let new_root = self.learn_all(root, Some(x), rng);
            self.root = Some(new_root);
            self.settled_limit = ceil_limit;
            return true;
        }

        // Iterative descent `_learn_path`
        let mut curr = self.root.unwrap();
        let mut parent: Option<usize> = None;
        let mut child_idx = 0usize;
        while self.nodes[curr].children.is_some() {
            self.nodes[curr].data_size += 1;
            parent = Some(curr);
            child_idx = self.child_index(curr, x);
            curr = self.nodes[curr].children.as_ref().unwrap()[child_idx];
        }
        self.nodes[curr].data_size += 1;
        for j in 0..d {
            if x[j] < self.nodes[curr].min_values[j] {
                self.nodes[curr].min_values[j] = x[j];
            }
            if x[j] > self.nodes[curr].max_values[j] {
                self.nodes[curr].max_values[j] = x[j];
            }
        }
        if self.nodes[curr].data_size >= self.nodes[curr].threshold
            && (self.nodes[curr].depth as f64) < self.depth_limit
        {
            let cnt = self.nodes[curr].data_size;
            let mins = self.nodes[curr].min_values.clone();
            let maxs = self.nodes[curr].max_values.clone();
            let depth = self.nodes[curr].depth;
            let mut samples = Vec::with_capacity(cnt * d);
            for _ in 0..cnt {
                for j in 0..d {
                    samples.push(rng.uniform(mins[j], maxs[j]));
                }
            }
            let rebuilt = self.build(&samples, cnt, d, depth, rng);
            match parent {
                None => self.root = Some(rebuilt),
                Some(p) => {
                    self.nodes[p].children.as_mut().unwrap()[child_idx] = rebuilt;
                }
            }
        }
        true
    }

    fn learn_all(&mut self, node_idx: usize, x_opt: Option<&[f64]>, rng: &mut Mt19937) -> usize {
        if let Some(x) = x_opt {
            self.nodes[node_idx].data_size += 1;
            if self.nodes[node_idx].children.is_none() {
                for j in 0..x.len() {
                    if x[j] < self.nodes[node_idx].min_values[j] {
                        self.nodes[node_idx].min_values[j] = x[j];
                    }
                    if x[j] > self.nodes[node_idx].max_values[j] {
                        self.nodes[node_idx].max_values[j] = x[j];
                    }
                }
            }
        }
        if self.nodes[node_idx].children.is_none() {
            if self.nodes[node_idx].data_size >= self.nodes[node_idx].threshold
                && (self.nodes[node_idx].depth as f64) < self.depth_limit
            {
                let cnt = self.nodes[node_idx].data_size;
                let mins = self.nodes[node_idx].min_values.clone();
                let maxs = self.nodes[node_idx].max_values.clone();
                let depth = self.nodes[node_idx].depth;
                let d = mins.len();
                let mut samples = Vec::with_capacity(cnt * d);
                for _ in 0..cnt {
                    for j in 0..d {
                        samples.push(rng.uniform(mins[j], maxs[j]));
                    }
                }
                return self.build(&samples, cnt, d, depth, rng);
            }
            return node_idx;
        }

        let target_idx = x_opt.map(|x| self.child_index(node_idx, x) as isize).unwrap_or(-1);
        let ch = self.nodes[node_idx].children.as_ref().unwrap().clone();
        let mut new_ch = Vec::with_capacity(ch.len());
        for (i, &c) in ch.iter().enumerate() {
            let pass_x = if i as isize == target_idx { x_opt } else { None };
            new_ch.push(self.learn_all(c, pass_x, rng));
        }
        self.nodes[node_idx].children = Some(new_ch);
        node_idx
    }

    fn refresh_bounds_recursive(&mut self, node_idx: usize) {
        let Some(ch) = self.nodes[node_idx].children.clone() else {
            return;
        };
        for &c in &ch {
            self.refresh_bounds_recursive(c);
        }
        let d = self.nodes[node_idx].min_values.len();
        let mut mins = vec![f64::INFINITY; d];
        let mut maxs = vec![f64::NEG_INFINITY; d];
        for &c in &ch {
            for j in 0..d {
                if self.nodes[c].min_values[j] < mins[j] {
                    mins[j] = self.nodes[c].min_values[j];
                }
                if self.nodes[c].max_values[j] > maxs[j] {
                    maxs[j] = self.nodes[c].max_values[j];
                }
            }
        }
        self.nodes[node_idx].min_values = mins;
        self.nodes[node_idx].max_values = maxs;
        self.nodes[node_idx].children = None;
    }

    fn unlearn_one(&mut self, x: &[f64], rng: &mut Mt19937, selected: bool) {
        let _ = rng.next_f64();
        if !selected {
            return;
        }
        self.data_size = self.data_size.saturating_sub(1);
        self.depth_limit = path_length(self.data_size as f64, self.max_leaf_samples, self.inv_log);
        self.settled_limit = self.settled_limit.min(self.depth_limit.ceil() as usize);
        let Some(mut curr) = self.root else {
            return;
        };
        loop {
            self.nodes[curr].data_size = self.nodes[curr].data_size.saturating_sub(1);
            if self.nodes[curr].children.is_none() {
                return;
            }
            if self.nodes[curr].data_size < self.nodes[curr].threshold {
                self.refresh_bounds_recursive(curr);
                return;
            }
            let ci = self.child_index(curr, x);
            curr = self.nodes[curr].children.as_ref().unwrap()[ci];
        }
    }

    #[inline]
    fn predict_one(&self, x: &[f64]) -> f64 {
        let Some(mut curr) = self.root else {
            return 0.0;
        };
        while let Some(ref ch) = self.nodes[curr].children {
            curr = ch[self.child_index(curr, x)];
        }
        let node = &self.nodes[curr];
        (node.depth as f64) + path_length(node.data_size as f64, self.max_leaf_samples, self.inv_log)
    }

    fn explain_one(&self, x: &[f64], num_features: usize, phi_out: &mut [f64]) {
        let Some(root) = self.root else {
            return;
        };
        let mut features = Vec::new();
        let mut thresholds = Vec::new();
        let mut left_children = Vec::new();
        let mut right_children = Vec::new();
        let mut values = Vec::new();
        let mut left_fractions = Vec::new();

        let mut stack = vec![root];
        let mut order = Vec::new();
        let mut slot_of = vec![-1i32; self.nodes.len()];
        while let Some(nid) = stack.pop() {
            if slot_of[nid] >= 0 {
                continue;
            }
            slot_of[nid] = order.len() as i32;
            order.push(nid);
            if let Some(ref ch) = self.nodes[nid].children {
                if ch.len() >= 2 {
                    stack.push(ch[1]);
                    stack.push(ch[0]);
                }
            }
        }

        let nc = order.len();
        features.resize(nc, -1i32);
        thresholds.resize(nc, 0.0f64);
        left_children.resize(nc, -1i32);
        right_children.resize(nc, -1i32);
        values.resize(nc, 0.0f64);
        left_fractions.resize(nc, 0.5f64);

        let mut max_depth = 0usize;
        for (slot, &nid) in order.iter().enumerate() {
            let node = &self.nodes[nid];
            if node.depth > max_depth {
                max_depth = node.depth;
            }
            if let Some(ref ch) = node.children {
                if ch.len() >= 2 {
                    let lc = ch[0];
                    let rc = ch[1];
                    features[slot] = node.dim as i32;
                    thresholds[slot] = node.split_val;
                    left_children[slot] = slot_of[lc];
                    right_children[slot] = slot_of[rc];
                    let total = self.nodes[lc].data_size + self.nodes[rc].data_size;
                    if total > 0 {
                        left_fractions[slot] =
                            (self.nodes[lc].data_size as f64) / (total as f64);
                    }
                    continue;
                }
            }
            values[slot] = (node.depth as f64)
                + path_length(node.data_size as f64, self.max_leaf_samples, self.inv_log);
        }

        let view = TreeArraysView {
            features: &features,
            thresholds: &thresholds,
            left_children: &left_children,
            right_children: &right_children,
            values: &values,
            left_fractions: &left_fractions,
        };
        treeshap_single_tree(x, &view, num_features, max_depth + 2, phi_out);
    }
}

#[derive(Debug, Clone, Default)]
pub struct OnlineIsolationForestEngine {
    pub num_trees: usize,
    pub max_leaf_samples: usize,
    pub window_size: usize,
    pub adaptive: bool,
    pub subsample: f64,
    pub branching_factor: usize,
    pub num_features: usize,
    inv_log: f64,
    pub normalization: f64,
    trees: Vec<OifTree>,
    window: VecDeque<(Vec<f64>, Option<Vec<u8>>)>,
    rng: Mt19937,
}

impl OnlineIsolationForestEngine {
    pub fn new(
        num_trees: usize,
        max_leaf_samples: usize,
        window_size: usize,
        growth_criterion: &str,
        subsample: f64,
        branching_factor: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        if num_trees == 0 || max_leaf_samples == 0 || window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "num_trees, max_leaf_samples, and window_size must be >= 1".into(),
            ));
        }
        let adaptive = match growth_criterion {
            "adaptive" => true,
            "fixed" => false,
            other => {
                return Err(KernelError::InvalidArgument(format!(
                    "Unknown growth_criterion '{other}'"
                )))
            }
        };
        if !(subsample > 0.0 && subsample <= 1.0) {
            return Err(KernelError::InvalidArgument(
                "subsample must be in (0, 1]".into(),
            ));
        }
        if branching_factor < 2 {
            return Err(KernelError::InvalidArgument(
                "branching_factor must be >= 2".into(),
            ));
        }
        let inv_log = 1.0 / ((2 * branching_factor) as f64).ln();
        let trees = (0..num_trees)
            .map(|_| OifTree::new(max_leaf_samples, adaptive, subsample, branching_factor))
            .collect();
        Ok(Self {
            num_trees,
            max_leaf_samples,
            window_size,
            adaptive,
            subsample,
            branching_factor,
            num_features: 0,
            inv_log,
            normalization: 0.0,
            trees,
            window: VecDeque::with_capacity(window_size + 1),
            rng: Mt19937::from_seed(seed),
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_trees);
        w.write_usize(self.max_leaf_samples);
        w.write_usize(self.window_size);
        w.write_bool(self.adaptive);
        w.write_f64(self.subsample);
        w.write_usize(self.branching_factor);
        w.write_usize(self.num_features);
        w.write_f64(self.normalization);
        w.write_usize(self.window.len());
        for (pt, sel_opt) in &self.window {
            w.write_vec_f64(pt);
            match sel_opt {
                Some(sel) => {
                    w.write_bool(true);
                    w.write_vec_u8(sel);
                }
                None => w.write_bool(false),
            }
        }
        for t in &self.trees {
            w.write_usize(t.data_size);
            w.write_f64(t.depth_limit);
            w.write_usize(t.settled_limit);
            w.write_option_usize(t.root);
            w.write_usize(t.nodes.len());
            for n in &t.nodes {
                w.write_usize(n.data_size);
                w.write_usize(n.depth);
                w.write_usize(n.threshold);
                w.write_vec_f64(&n.min_values);
                w.write_vec_f64(&n.max_values);
                w.write_usize(n.dim);
                w.write_f64(n.split_val);
                w.write_vec_f64(&n.split_values);
                match &n.children {
                    Some(ch) => {
                        w.write_bool(true);
                        w.write_vec_usize(ch);
                    }
                    None => w.write_bool(false),
                }
            }
        }
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::OnlineIsolationForest)
    }

    pub fn explain_partial(&self, x: &[f64]) -> KernelResult<Vec<f64>> {
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::InvalidArgument(
                "OnlineIsolationForest does not accept NaN values.".into(),
            ));
        }
        if self.window.is_empty() || self.branching_factor != 2 {
            return Ok(vec![0.0; x.len()]);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let mut phi_sum = vec![0.0f64; self.num_features];
        let mut phi_tree = vec![0.0f64; self.num_features];
        for t in &self.trees {
            phi_tree.fill(0.0);
            t.explain_one(x, self.num_features, &mut phi_tree);
            for j in 0..self.num_features {
                phi_sum[j] += phi_tree[j];
            }
        }
        let inv = 1.0 / (self.num_trees as f64);
        for v in &mut phi_sum {
            *v *= inv;
        }
        Ok(phi_sum)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::OnlineIsolationForest)?;
        let num_trees = r.read_usize()?;
        let max_leaf_samples = r.read_usize()?;
        let window_size = r.read_usize()?;
        let adaptive = r.read_bool()?;
        let subsample = r.read_f64()?;
        let branching_factor = r.read_usize()?;
        let num_features = r.read_usize()?;
        let normalization = r.read_f64()?;
        let win_len = r.read_usize()?;
        if win_len > 5_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many window items".into()));
        }
        let mut window = VecDeque::with_capacity(win_len);
        for _ in 0..win_len {
            let pt = r.read_vec_f64(100_000)?;
            let sel = if r.read_bool()? {
                Some(r.read_bytes(100_000)?)
            } else {
                None
            };
            window.push_back((pt, sel));
        }
        let inv_log = 1.0 / ((2 * branching_factor) as f64).ln();
        let mut trees = Vec::with_capacity(num_trees);
        for _ in 0..num_trees {
            let data_size = r.read_usize()?;
            let depth_limit = r.read_f64()?;
            let settled_limit = r.read_usize()?;
            let root = r.read_option_usize()?;
            let n_nodes = r.read_usize()?;
            if n_nodes > 5_000_000 {
                return Err(KernelError::CorruptSnapshot("Too many nodes".into()));
            }
            let mut nodes = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                let nds = r.read_usize()?;
                let depth = r.read_usize()?;
                let threshold = r.read_usize()?;
                let min_values = r.read_vec_f64(100_000)?;
                let max_values = r.read_vec_f64(100_000)?;
                let dim = r.read_usize()?;
                let split_val = r.read_f64()?;
                let split_values = r.read_vec_f64(100_000)?;
                let children = if r.read_bool()? {
                    Some(r.read_vec_usize(10_000)?)
                } else {
                    None
                };
                nodes.push(OifNode {
                    data_size: nds,
                    depth,
                    threshold,
                    min_values,
                    max_values,
                    dim,
                    split_val,
                    split_values,
                    children,
                });
            }
            trees.push(OifTree {
                max_leaf_samples,
                adaptive,
                subsample,
                branching_factor,
                inv_log,
                data_size,
                depth_limit,
                settled_limit,
                nodes,
                root,
            });
        }
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            num_trees,
            max_leaf_samples,
            window_size,
            adaptive,
            subsample,
            branching_factor,
            num_features,
            inv_log,
            normalization,
            trees,
            window,
            rng,
        })
    }
}

impl StreamingDetector for OnlineIsolationForestEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if self.num_features == 0 {
            self.num_features = x.len();
        } else if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }

        let use_sel = self.subsample < 1.0;
        let mut selected = if use_sel {
            Some(Vec::with_capacity(self.num_trees))
        } else {
            None
        };
        for t in &mut self.trees {
            let learned = t.learn_one(x, &mut self.rng);
            if let Some(ref mut sel) = selected {
                sel.push(u8::from(learned));
            }
        }
        self.window.push_back((x.to_vec(), selected));
        if self.window.len() > self.window_size {
            if let Some((old_x, old_sel)) = self.window.pop_front() {
                for (i, t) in self.trees.iter_mut().enumerate() {
                    let was_sel = old_sel.as_ref().map(|v| v[i] != 0).unwrap_or(true);
                    t.unlearn_one(&old_x, &mut self.rng, was_sel);
                }
            }
        }
        self.normalization = path_length(
            (self.window.len() as f64) * self.subsample,
            self.max_leaf_samples,
            self.inv_log,
        );
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.window.is_empty() {
            return Ok(0.0);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let depth_sum: f64 = self.trees.iter().map(|t| t.predict_one(x)).sum();
        let avg_depth = depth_sum / (self.num_trees as f64);
        let denom = self.normalization + f64::EPSILON;
        Ok(2.0f64.powf(-avg_depth / denom))
    }

    fn score_batch(&self, x: &[f64], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if self.window.is_empty() {
            out[..n].fill(0.0);
            return Ok(());
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        if self.num_trees >= 32 && n >= 64 {
            let per_tree: Vec<Vec<f64>> = self
                .trees
                .par_iter()
                .map(|t| {
                    let mut depths = Vec::with_capacity(n);
                    for i in 0..n {
                        depths.push(t.predict_one(&x[i * d..(i + 1) * d]));
                    }
                    depths
                })
                .collect();
            out.fill(0.0);
            for depths in &per_tree {
                for (i, &dep) in depths.iter().enumerate() {
                    out[i] += dep;
                }
            }
            let inv_nt = 1.0 / (self.num_trees as f64);
            let denom = self.normalization + f64::EPSILON;
            for dst in out.iter_mut().take(n) {
                let avg_depth = *dst * inv_nt;
                *dst = 2.0f64.powf(-avg_depth / denom);
            }
            return Ok(());
        }
        for i in 0..n {
            out[i] = self.score_partial(&x[i * d..(i + 1) * d])?;
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "OnlineIsolationForestEngine", module = "pysad_kernels")]
pub struct PyOnlineIsolationForestEngine {
    pub inner: OnlineIsolationForestEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyOnlineIsolationForestEngine {
    #[new]
    #[pyo3(signature = (num_trees=100, max_leaf_samples=32, window_size=2048, growth_criterion="adaptive", subsample=1.0, branching_factor=2, seed=0))]
    fn new(
        num_trees: usize,
        max_leaf_samples: usize,
        window_size: usize,
        growth_criterion: &str,
        subsample: f64,
        branching_factor: usize,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: OnlineIsolationForestEngine::new(
                num_trees,
                max_leaf_samples,
                window_size,
                growth_criterion,
                subsample,
                branching_factor,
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

    fn explain_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let phi = if let Some(sl) = arr.as_slice() {
            self.inner.explain_partial(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.explain_partial(&v)?
        };
        Ok(phi.into_pyarray(py))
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
            inner: OnlineIsolationForestEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = OnlineIsolationForestEngine::from_bytes(state)?;
        Ok(())
    }
}
