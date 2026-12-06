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

#[derive(Debug, Clone)]
struct RrcNode {
    dim: i32, // -1 for leaf
    cut: f64,
    left: i32,
    right: i32,
    parent: i32,
    count: i32,
    bbox_low: Vec<f64>,
    bbox_high: Vec<f64>,
}

#[derive(Debug, Clone)]
struct RrcTree {
    nodes: Vec<RrcNode>,
    free_nodes: Vec<i32>,
    root: i32,
    /// FIFO/Gumbel active reservoir slots: stores `(prio_key, node_idx, dup_point_index)`
    reservoir_slots: Vec<(f64, i32)>,
    n_points: usize,
}

impl RrcTree {
    fn new() -> Self {
        Self {
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            root: -1,
            reservoir_slots: Vec::new(),
            n_points: 0,
        }
    }

    fn alloc_node(&mut self, node: RrcNode) -> i32 {
        if let Some(idx) = self.free_nodes.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as i32;
            self.nodes.push(node);
            idx
        }
    }

    fn free_node(&mut self, idx: i32) {
        self.free_nodes.push(idx);
    }

    #[inline]
    fn sibling_of(&self, node: i32) -> i32 {
        let p = self.nodes[node as usize].parent;
        if p < 0 {
            return -1;
        }
        let pn = &self.nodes[p as usize];
        if pn.left == node {
            pn.right
        } else {
            pn.left
        }
    }

    #[inline]
    fn point_in_bbox(pt: &[f64], lo: &[f64], hi: &[f64]) -> bool {
        for i in 0..pt.len() {
            if pt[i] < lo[i] || pt[i] > hi[i] {
                return false;
            }
        }
        true
    }

    fn find_duplicate(&self, pt: &[f64]) -> Option<i32> {
        let mut curr = self.root;
        if curr < 0 {
            return None;
        }
        loop {
            let n = &self.nodes[curr as usize];
            if !Self::point_in_bbox(pt, &n.bbox_low, &n.bbox_high) {
                return None;
            }
            if n.dim < 0 {
                return Some(curr);
            }
            curr = if pt[n.dim as usize] <= n.cut {
                n.left
            } else {
                n.right
            };
        }
    }

    fn cut_slot_with_u(&self, pt: &[f64], node: i32, u: f64) -> (i32, i32, f64, bool) {
        let d = pt.len();
        let n = &self.nodes[node as usize];
        let mut cum_spans = vec![0.0f64; d];
        let mut total_span = 0.0f64;
        for j in 0..d {
            let lo = n.bbox_low[j].min(pt[j]);
            let hi = n.bbox_high[j].max(pt[j]);
            total_span += hi - lo;
            cum_spans[j] = total_span;
        }
        if total_span <= 0.0 {
            return (node, -1, 0.0, false);
        }
        let r = u * total_span;
        let mut chosen_dim = d - 1;
        for (j, &cs) in cum_spans.iter().enumerate() {
            if cs >= r {
                chosen_dim = j;
                break;
            }
        }
        let lo_d = n.bbox_low[chosen_dim].min(pt[chosen_dim]);
        let cut_val = lo_d + cum_spans[chosen_dim] - r;
        if cut_val <= n.bbox_low[chosen_dim] {
            (node, chosen_dim as i32, cut_val, true)
        } else if cut_val >= n.bbox_high[chosen_dim] {
            (node, chosen_dim as i32, cut_val, false)
        } else {
            (node, -1, 0.0, false)
        }
    }

    fn insert_empty_root(&mut self, pt: &[f64]) -> i32 {
        let leaf = self.alloc_node(RrcNode {
            dim: -1,
            cut: 0.0,
            left: -1,
            right: -1,
            parent: -1,
            count: 1,
            bbox_low: pt.to_vec(),
            bbox_high: pt.to_vec(),
        });
        self.root = leaf;
        leaf
    }

    fn increment_dup_chain(&mut self, dup_leaf: i32) {
        let mut curr = dup_leaf;
        while curr >= 0 {
            self.nodes[curr as usize].count += 1;
            curr = self.nodes[curr as usize].parent;
        }
    }

    fn attach_branch(
        &mut self,
        node: i32,
        cdim: i32,
        cval: f64,
        pt_goes_left: bool,
        pt: &[f64],
    ) -> i32 {
        let parent = self.nodes[node as usize].parent;
        let leaf = self.alloc_node(RrcNode {
            dim: -1,
            cut: 0.0,
            left: -1,
            right: -1,
            parent: -1,
            count: 1,
            bbox_low: pt.to_vec(),
            bbox_high: pt.to_vec(),
        });
        let (left_c, right_c) = if pt_goes_left {
            (leaf, node)
        } else {
            (node, leaf)
        };
        let d = pt.len();
        let mut b_lo = vec![0.0; d];
        let mut b_hi = vec![0.0; d];
        for j in 0..d {
            b_lo[j] = self.nodes[node as usize].bbox_low[j].min(pt[j]);
            b_hi[j] = self.nodes[node as usize].bbox_high[j].max(pt[j]);
        }
        let branch = self.alloc_node(RrcNode {
            dim: cdim,
            cut: cval,
            left: left_c,
            right: right_c,
            parent,
            count: self.nodes[node as usize].count + 1,
            bbox_low: b_lo,
            bbox_high: b_hi,
        });
        self.nodes[leaf as usize].parent = branch;
        self.nodes[node as usize].parent = branch;
        if parent < 0 {
            self.root = branch;
        } else {
            if self.nodes[parent as usize].left == node {
                self.nodes[parent as usize].left = branch;
            } else {
                self.nodes[parent as usize].right = branch;
            }
            self.update_bbox_up(parent, pt);
        }
        leaf
    }

    fn update_bbox_up(&mut self, start: i32, pt: &[f64]) {
        let mut curr = start;
        while curr >= 0 {
            let n = &mut self.nodes[curr as usize];
            n.count += 1;
            for j in 0..pt.len() {
                if pt[j] < n.bbox_low[j] {
                    n.bbox_low[j] = pt[j];
                }
                if pt[j] > n.bbox_high[j] {
                    n.bbox_high[j] = pt[j];
                }
            }
            curr = n.parent;
        }
    }

    fn forget_leaf(&mut self, leaf: i32) {
        if leaf < 0 {
            return;
        }
        let leaf_count = self.nodes[leaf as usize].count;
        if leaf_count > 1 {
            let mut curr = leaf;
            while curr >= 0 {
                self.nodes[curr as usize].count -= 1;
                curr = self.nodes[curr as usize].parent;
            }
            return;
        }

        if leaf == self.root {
            self.root = -1;
            self.free_node(leaf);
            return;
        }

        let parent = self.nodes[leaf as usize].parent;
        let sibling = self.sibling_of(leaf);
        let grandparent = self.nodes[parent as usize].parent;

        self.nodes[sibling as usize].parent = grandparent;
        if grandparent < 0 {
            self.root = sibling;
        } else if self.nodes[grandparent as usize].left == parent {
            self.nodes[grandparent as usize].left = sibling;
        } else {
            self.nodes[grandparent as usize].right = sibling;
        }

        self.free_node(leaf);
        self.free_node(parent);

        let mut curr = grandparent;
        while curr >= 0 {
            let l = self.nodes[curr as usize].left;
            let r = self.nodes[curr as usize].right;
            let d = self.nodes[curr as usize].bbox_low.len();
            self.nodes[curr as usize].count =
                self.nodes[l as usize].count + self.nodes[r as usize].count;
            for j in 0..d {
                let lo = self.nodes[l as usize].bbox_low[j].min(self.nodes[r as usize].bbox_low[j]);
                let hi =
                    self.nodes[l as usize].bbox_high[j].max(self.nodes[r as usize].bbox_high[j]);
                self.nodes[curr as usize].bbox_low[j] = lo;
                self.nodes[curr as usize].bbox_high[j] = hi;
            }
            curr = self.nodes[curr as usize].parent;
        }
    }

    fn codisp_from_stop(&self, stop: i32, init_count: i32) -> f64 {
        let mut best = init_count as f64;
        let mut curr = stop;
        loop {
            let p = self.nodes[curr as usize].parent;
            if p < 0 {
                break;
            }
            let sib = self.sibling_of(curr);
            if sib >= 0 {
                let ratio = (self.nodes[sib as usize].count as f64)
                    / ((self.nodes[curr as usize].count as f64) + 1.0);
                if ratio > best {
                    best = ratio;
                }
            }
            curr = p;
        }
        best
    }

    fn explain_point(&self, pt: &[f64], num_features: usize, phi_out: &mut [f64]) -> bool {
        if self.root < 0 {
            return false;
        }
        let mut order = Vec::new();
        let mut slot_of = vec![-1i32; self.nodes.len()];
        let mut depth_of = vec![0usize; self.nodes.len()];
        let mut stack = vec![(self.root, 0usize)];
        let mut max_depth = 0usize;

        while let Some((nid, dep)) = stack.pop() {
            if nid < 0 || slot_of[nid as usize] >= 0 {
                continue;
            }
            slot_of[nid as usize] = order.len() as i32;
            depth_of[nid as usize] = dep;
            if dep > max_depth {
                max_depth = dep;
            }
            order.push(nid);
            let n = &self.nodes[nid as usize];
            if n.dim >= 0 {
                if n.right >= 0 {
                    stack.push((n.right, dep + 1));
                }
                if n.left >= 0 {
                    stack.push((n.left, dep + 1));
                }
            }
        }

        let nc = order.len();
        let mut features = vec![-1i32; nc];
        let mut thresholds = vec![0.0f64; nc];
        let mut left = vec![-1i32; nc];
        let mut right = vec![-1i32; nc];
        let mut values = vec![0.0f64; nc];
        let mut left_fractions = vec![0.5f64; nc];

        for (slot, &nid) in order.iter().enumerate() {
            let n = &self.nodes[nid as usize];
            if n.dim >= 0 && n.left >= 0 && n.right >= 0 {
                features[slot] = n.dim;
                thresholds[slot] = n.cut;
                left[slot] = slot_of[n.left as usize];
                right[slot] = slot_of[n.right as usize];
                let lc = self.nodes[n.left as usize].count as f64;
                let rc = self.nodes[n.right as usize].count as f64;
                if lc + rc > 0.0 {
                    left_fractions[slot] = lc / (lc + rc);
                }
            } else {
                values[slot] = self.codisp_from_stop(nid, 0);
            }
        }

        let view = TreeArraysView {
            features: &features,
            thresholds: &thresholds,
            left_children: &left,
            right_children: &right,
            values: &values,
            left_fractions: &left_fractions,
        };
        treeshap_single_tree(pt, &view, num_features, max_depth + 2, phi_out);
        true
    }
}

#[derive(Debug, Clone, Default)]
pub struct RrcfEngine {
    pub num_trees: usize,
    pub shingle_size: usize,
    pub tree_size: usize,
    pub time_decay: f64,
    pub num_features: usize,
    trees: Vec<RrcTree>,
    recent: VecDeque<Vec<f64>>,
    step_count: usize,
    rng: Mt19937,
}

impl RrcfEngine {
    pub fn new(
        num_trees: usize,
        shingle_size: usize,
        tree_size: usize,
        time_decay: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        if num_trees == 0 || shingle_size == 0 || tree_size == 0 {
            return Err(KernelError::InvalidArgument(
                "num_trees, shingle_size, and tree_size must be >= 1".into(),
            ));
        }
        let trees = (0..num_trees).map(|_| RrcTree::new()).collect();
        Ok(Self {
            num_trees,
            shingle_size,
            tree_size,
            time_decay,
            num_features: 0,
            trees,
            recent: VecDeque::with_capacity(shingle_size),
            step_count: 0,
            rng: Mt19937::from_seed(seed),
        })
    }

    fn build_shingle_for_score(&self, x: &[f64]) -> Option<Vec<f64>> {
        if self.shingle_size == 1 {
            return Some(x.to_vec());
        }
        if self.recent.len() < self.shingle_size - 1 {
            return None;
        }
        let d = x.len();
        let mut shingle = Vec::with_capacity(self.shingle_size * d);
        for prev in &self.recent {
            shingle.extend_from_slice(prev);
        }
        shingle.extend_from_slice(x);
        Some(shingle)
    }

    fn push_shingle_fit(&mut self, x: &[f64]) -> Option<Vec<f64>> {
        if self.shingle_size == 1 {
            return Some(x.to_vec());
        }
        let d = x.len();
        if self.recent.len() == self.shingle_size - 1 {
            let mut s = Vec::with_capacity(self.shingle_size * d);
            for prev in &self.recent {
                s.extend_from_slice(prev);
            }
            s.extend_from_slice(x);
            self.recent.pop_front();
            self.recent.push_back(x.to_vec());
            Some(s)
        } else {
            self.recent.push_back(x.to_vec());
            None
        }
    }

    fn fit_shingle(&mut self, pt: &[f64]) {
        let idx = self.step_count;
        self.step_count += 1;
        let td = self.time_decay;
        let idx_f = idx as f64;
        let mut insert_slots: Vec<(usize, usize)> = Vec::with_capacity(self.num_trees);
        for t in 0..self.num_trees {
            let prio = td * idx_f + self.rng.gumbel();
            let tree = &mut self.trees[t];
            if tree.reservoir_slots.len() < self.tree_size {
                tree.reservoir_slots.push((prio, -1));
                let slot = tree.reservoir_slots.len() - 1;
                insert_slots.push((t, slot));
                tree.n_points += 1;
            } else {
                let mut min_pos = 0usize;
                let mut min_key = tree.reservoir_slots[0].0;
                for (i, &(k, _)) in tree.reservoir_slots.iter().enumerate().skip(1) {
                    if k < min_key {
                        min_key = k;
                        min_pos = i;
                    }
                }
                if prio > min_key {
                    let old_leaf = tree.reservoir_slots[min_pos].1;
                    tree.forget_leaf(old_leaf);
                    tree.reservoir_slots[min_pos] = (prio, -1);
                    insert_slots.push((t, min_pos));
                }
            }
        }

        if insert_slots.is_empty() {
            return;
        }

        let mut active: Vec<(usize, usize, i32)> = Vec::with_capacity(insert_slots.len());
        for (t, slot) in insert_slots {
            let tree = &mut self.trees[t];
            if tree.root < 0 {
                let leaf = tree.insert_empty_root(pt);
                tree.reservoir_slots[slot].1 = leaf;
            } else if let Some(dup_leaf) = tree.find_duplicate(pt) {
                tree.increment_dup_chain(dup_leaf);
                tree.reservoir_slots[slot].1 = dup_leaf;
            } else {
                active.push((t, slot, tree.root));
            }
        }

        let mut done_cuts: Vec<(usize, usize, i32, i32, f64, bool)> =
            Vec::with_capacity(active.len());
        let mut next_active: Vec<(usize, usize, i32)> = Vec::new();
        while !active.is_empty() {
            let u_list: Vec<f64> = (0..active.len()).map(|_| self.rng.next_f64()).collect();
            next_active.clear();
            for ((t, slot, curr), u) in active.drain(..).zip(u_list) {
                let tree = &mut self.trees[t];
                let (node, cdim, cval, goes_left) = tree.cut_slot_with_u(pt, curr, u);
                if cdim >= 0 {
                    done_cuts.push((t, slot, node, cdim, cval, goes_left));
                } else {
                    let dim = tree.nodes[node as usize].dim;
                    if dim < 0 {
                        tree.increment_dup_chain(node);
                        tree.reservoir_slots[slot].1 = node;
                    } else {
                        let next_node = if pt[dim as usize] <= tree.nodes[node as usize].cut {
                            tree.nodes[node as usize].left
                        } else {
                            tree.nodes[node as usize].right
                        };
                        next_active.push((t, slot, next_node));
                    }
                }
            }
            std::mem::swap(&mut active, &mut next_active);
        }

        for (t, slot, node, cdim, cval, goes_left) in done_cuts {
            let tree = &mut self.trees[t];
            let leaf = tree.attach_branch(node, cdim, cval, goes_left, pt);
            tree.reservoir_slots[slot].1 = leaf;
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_trees);
        w.write_usize(self.shingle_size);
        w.write_usize(self.tree_size);
        w.write_f64(self.time_decay);
        w.write_usize(self.num_features);
        w.write_usize(self.step_count);
        w.write_usize(self.recent.len());
        for v in &self.recent {
            w.write_vec_f64(v);
        }
        for tree in &self.trees {
            w.write_i32(tree.root);
            w.write_usize(tree.n_points);
            w.write_usize(tree.nodes.len());
            for n in &tree.nodes {
                w.write_i32(n.dim);
                w.write_f64(n.cut);
                w.write_i32(n.left);
                w.write_i32(n.right);
                w.write_i32(n.parent);
                w.write_i32(n.count);
                w.write_vec_f64(&n.bbox_low);
                w.write_vec_f64(&n.bbox_high);
            }
            w.write_vec_i32(&tree.free_nodes);
            w.write_usize(tree.reservoir_slots.len());
            for &(k, l) in &tree.reservoir_slots {
                w.write_f64(k);
                w.write_i32(l);
            }
        }
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Rrcf)
    }

    pub fn score_explain_partial(&self, x: &[f64]) -> KernelResult<(f64, Vec<f64>)> {
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::InvalidArgument(
                "RobustRandomCutForest does not accept NaN values.".into(),
            ));
        }
        let score = self.score_partial(x)?;
        let Some(point) = self.build_shingle_for_score(x) else {
            return Ok((score, vec![0.0; x.len()]));
        };
        let nf = point.len();
        if self.num_features == 0 {
            return Ok((score, vec![0.0; nf]));
        }
        if nf != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features, nf
            )));
        }
        let mut phi_sum = vec![0.0f64; nf];
        let mut phi_tree = vec![0.0f64; nf];
        let mut active = 0usize;
        for t in &self.trees {
            phi_tree.fill(0.0);
            if t.explain_point(&point, nf, &mut phi_tree) {
                for j in 0..nf {
                    phi_sum[j] += phi_tree[j];
                }
                active += 1;
            }
        }
        if active > 0 {
            let inv = 1.0 / (active as f64);
            for v in &mut phi_sum {
                *v *= inv;
            }
        }
        Ok((score, phi_sum))
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Rrcf)?;
        let num_trees = r.read_usize()?;
        let shingle_size = r.read_usize()?;
        let tree_size = r.read_usize()?;
        let time_decay = r.read_f64()?;
        let num_features = r.read_usize()?;
        let step_count = r.read_usize()?;
        let recent_len = r.read_usize()?;
        if recent_len > 100_000 {
            return Err(KernelError::CorruptSnapshot("Invalid recent_len".into()));
        }
        let mut recent = VecDeque::with_capacity(recent_len);
        for _ in 0..recent_len {
            recent.push_back(r.read_vec_f64(100_000)?);
        }
        if num_trees == 0 || num_trees > 10_000 {
            return Err(KernelError::CorruptSnapshot("Invalid num_trees".into()));
        }
        let mut trees = Vec::with_capacity(num_trees);
        for _ in 0..num_trees {
            let root = r.read_i32()?;
            let n_points = r.read_usize()?;
            let n_nodes = r.read_usize()?;
            if n_nodes > 5_000_000 {
                return Err(KernelError::CorruptSnapshot("Invalid n_nodes".into()));
            }
            let mut nodes = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                nodes.push(RrcNode {
                    dim: r.read_i32()?,
                    cut: r.read_f64()?,
                    left: r.read_i32()?,
                    right: r.read_i32()?,
                    parent: r.read_i32()?,
                    count: r.read_i32()?,
                    bbox_low: r.read_vec_f64(100_000)?,
                    bbox_high: r.read_vec_f64(100_000)?,
                });
            }
            let free_nodes = r.read_vec_i32(5_000_000)?;
            let res_len = r.read_usize()?;
            if res_len > 1_000_000 {
                return Err(KernelError::CorruptSnapshot("Invalid reservoir len".into()));
            }
            let mut reservoir_slots = Vec::with_capacity(res_len);
            for _ in 0..res_len {
                reservoir_slots.push((r.read_f64()?, r.read_i32()?));
            }
            trees.push(RrcTree {
                nodes,
                free_nodes,
                root,
                reservoir_slots,
                n_points,
            });
        }
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            num_trees,
            shingle_size,
            tree_size,
            time_decay,
            num_features,
            trees,
            recent,
            step_count,
            rng,
        })
    }
}

impl StreamingDetector for RrcfEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(KernelError::NonFiniteInput);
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
        if let Some(sh) = self.push_shingle_fit(x) {
            self.fit_shingle(&sh);
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(KernelError::NonFiniteInput);
        }
        if self.num_features > 0 && x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let Some(sh) = self.build_shingle_for_score(x) else {
            return Ok(0.0);
        };
        let mut sum = 0.0f64;
        let mut active: Vec<(usize, i32)> = Vec::with_capacity(self.num_trees);
        for (t, tree) in self.trees.iter().enumerate() {
            if tree.root < 0 {
                continue;
            }
            if let Some(dup_leaf) = tree.find_duplicate(&sh) {
                sum += tree.codisp_from_stop(dup_leaf, 0);
            } else {
                active.push((t, tree.root));
            }
        }
        let mut rng_clone = self.rng.clone();
        let mut next_active: Vec<(usize, i32)> = Vec::new();
        while !active.is_empty() {
            let u_list: Vec<f64> = (0..active.len()).map(|_| rng_clone.next_f64()).collect();
            next_active.clear();
            for ((t, curr), u) in active.drain(..).zip(u_list) {
                let tree = &self.trees[t];
                let (node, cdim, _, _) = tree.cut_slot_with_u(&sh, curr, u);
                let n = &tree.nodes[node as usize];
                if cdim >= 0 || n.dim < 0 {
                    sum += tree.codisp_from_stop(node, n.count);
                } else {
                    let next_node = if sh[n.dim as usize] <= n.cut {
                        n.left
                    } else {
                        n.right
                    };
                    next_active.push((t, next_node));
                }
            }
            std::mem::swap(&mut active, &mut next_active);
        }
        Ok(sum / (self.num_trees as f64))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        let score = self.score_partial(x)?;
        self.fit_partial(x)?;
        Ok(score)
    }

    fn score_batch(&self, x: &[f64], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if self.num_trees >= 32 && n >= 64 {
            out.par_iter_mut()
                .enumerate()
                .try_for_each(|(i, dst)| -> KernelResult<()> {
                    *dst = self.score_partial(&x[i * d..(i + 1) * d])?;
                    Ok(())
                })?;
            return Ok(());
        }
        for i in 0..n {
            out[i] = self.score_partial(&x[i * d..(i + 1) * d])?;
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "RrcfEngine", module = "pysad_kernels")]
pub struct PyRrcfEngine {
    pub inner: RrcfEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRrcfEngine {
    #[new]
    #[pyo3(signature = (num_trees=4, shingle_size=4, tree_size=256, time_decay=0.0, seed=0))]
    fn new(
        num_trees: usize,
        shingle_size: usize,
        tree_size: usize,
        time_decay: f64,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: RrcfEngine::new(num_trees, shingle_size, tree_size, time_decay, seed)?,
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

    fn score_explain_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let arr = x.as_array();
        let (s, phi) = if let Some(sl) = arr.as_slice() {
            self.inner.score_explain_partial(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.score_explain_partial(&v)?
        };
        Ok((s, phi.into_pyarray(py)))
    }

    #[getter]
    fn index(&self) -> usize {
        self.inner.step_count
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
            inner: RrcfEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = RrcfEngine::from_bytes(state)?;
        Ok(())
    }
}
