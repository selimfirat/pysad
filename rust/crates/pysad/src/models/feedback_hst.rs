use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::half_space_trees::{
    build_hst_tree_with_rng, compute_heap_to_dfs, HalfSpaceTreesEngine,
};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

fn quantile_f64(values: &[f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn quantile_f32(values: &[f32], q: f64) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    ((sorted[lo] as f64) + frac * ((sorted[hi] as f64) - (sorted[lo] as f64))) as f32
}

#[derive(Debug)]
pub struct FeedbackHstEngine {
    pub hst: HalfSpaceTreesEngine,
    pub feature_mins: Vec<f64>,
    pub feature_maxes: Vec<f64>,
    pub random_work_space: bool,
    pub check_kl_divergence: bool,
    pub kl_alpha: f64,
    pub replace_frac: f64,
    pub feedback_budget: usize,
    pub tau: f64,
    pub learning_rate: f64,
    pub max_epochs: usize,
    pub rmsprop_decay: f64,
    pub rmsprop_eps: f64,
    pub prior_influence: f64,
    pub score_transition_window: usize,
    rng: Mt19937,
    pub feedback_used: usize,
    labeled_x: Vec<f64>,
    labeled_y: Vec<u8>,
    unlabeled_buffer: VecDeque<Vec<f64>>,
    unlabeled_scores: VecDeque<f64>,
    region_weights: Option<Vec<f64>>,
    uniform_weights: Option<Vec<f64>>,
    region_scores: Option<Vec<f64>>,
    ref_node_dists: Option<Vec<f32>>,
    kl_q_alpha: Option<Vec<f32>>,
    feedback_started: bool,
    instances_since_feedback: AtomicUsize,
    stream_buffer: Vec<f64>,
    stream_len: usize,
    drift_ref_initialized: bool,
    heap_to_dfs: Vec<usize>,
}

impl Clone for FeedbackHstEngine {
    fn clone(&self) -> Self {
        Self {
            hst: self.hst.clone(),
            feature_mins: self.feature_mins.clone(),
            feature_maxes: self.feature_maxes.clone(),
            random_work_space: self.random_work_space,
            check_kl_divergence: self.check_kl_divergence,
            kl_alpha: self.kl_alpha,
            replace_frac: self.replace_frac,
            feedback_budget: self.feedback_budget,
            tau: self.tau,
            learning_rate: self.learning_rate,
            max_epochs: self.max_epochs,
            rmsprop_decay: self.rmsprop_decay,
            rmsprop_eps: self.rmsprop_eps,
            prior_influence: self.prior_influence,
            score_transition_window: self.score_transition_window,
            rng: self.rng.clone(),
            feedback_used: self.feedback_used,
            labeled_x: self.labeled_x.clone(),
            labeled_y: self.labeled_y.clone(),
            unlabeled_buffer: self.unlabeled_buffer.clone(),
            unlabeled_scores: self.unlabeled_scores.clone(),
            region_weights: self.region_weights.clone(),
            uniform_weights: self.uniform_weights.clone(),
            region_scores: self.region_scores.clone(),
            ref_node_dists: self.ref_node_dists.clone(),
            kl_q_alpha: self.kl_q_alpha.clone(),
            feedback_started: self.feedback_started,
            instances_since_feedback: AtomicUsize::new(
                self.instances_since_feedback.load(Ordering::Relaxed),
            ),
            stream_buffer: self.stream_buffer.clone(),
            stream_len: self.stream_len,
            drift_ref_initialized: self.drift_ref_initialized,
            heap_to_dfs: self.heap_to_dfs.clone(),
        }
    }
}

impl FeedbackHstEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        feature_mins: &[f64],
        feature_maxes: &[f64],
        window_size: usize,
        num_trees: usize,
        max_depth: usize,
        feedback_budget: usize,
        tau: f64,
        random_work_space: bool,
        check_kl_divergence: bool,
        kl_alpha: f64,
        replace_frac: f64,
        learning_rate: f64,
        max_epochs: usize,
        rmsprop_decay: f64,
        rmsprop_eps: f64,
        prior_influence: f64,
        score_transition_window: usize,
        seed: u32,
        precomputed_splits: Option<(Vec<u16>, Vec<f64>)>,
    ) -> KernelResult<Self> {
        Self::new_with_rng(
            feature_mins,
            feature_maxes,
            window_size,
            num_trees,
            max_depth,
            feedback_budget,
            tau,
            random_work_space,
            check_kl_divergence,
            kl_alpha,
            replace_frac,
            learning_rate,
            max_epochs,
            rmsprop_decay,
            rmsprop_eps,
            prior_influence,
            score_transition_window,
            Mt19937::from_seed(seed),
            precomputed_splits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_rng(
        feature_mins: &[f64],
        feature_maxes: &[f64],
        window_size: usize,
        num_trees: usize,
        max_depth: usize,
        feedback_budget: usize,
        tau: f64,
        random_work_space: bool,
        check_kl_divergence: bool,
        kl_alpha: f64,
        replace_frac: f64,
        learning_rate: f64,
        max_epochs: usize,
        rmsprop_decay: f64,
        rmsprop_eps: f64,
        prior_influence: f64,
        score_transition_window: usize,
        mut rng: Mt19937,
        precomputed_splits: Option<(Vec<u16>, Vec<f64>)>,
    ) -> KernelResult<Self> {
        if feedback_budget == 0 || max_epochs == 0 {
            return Err(KernelError::InvalidArgument(
                "feedback_budget and max_epochs must be >= 1.".into(),
            ));
        }
        if !tau.is_finite() || tau <= 0.0 || tau >= 1.0 {
            return Err(KernelError::InvalidArgument("tau must be in (0, 1).".into()));
        }
        if !kl_alpha.is_finite() || kl_alpha <= 0.0 || kl_alpha >= 1.0 {
            return Err(KernelError::InvalidArgument(
                "kl_alpha must be in (0, 1).".into(),
            ));
        }
        if !replace_frac.is_finite() || !(0.0..=1.0).contains(&replace_frac) {
            return Err(KernelError::InvalidArgument(
                "replace_frac must be in [0, 1].".into(),
            ));
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "learning_rate must be > 0.".into(),
            ));
        }
        if !rmsprop_decay.is_finite() || !(0.0..1.0).contains(&rmsprop_decay) {
            return Err(KernelError::InvalidArgument(
                "rmsprop_decay must be in [0, 1).".into(),
            ));
        }
        if !rmsprop_eps.is_finite() || rmsprop_eps <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "rmsprop_eps must be > 0.".into(),
            ));
        }
        if !prior_influence.is_finite() || prior_influence < 0.0 {
            return Err(KernelError::InvalidArgument(
                "prior_influence must be >= 0.".into(),
            ));
        }
        if feature_mins.is_empty() || feature_maxes.len() != feature_mins.len() {
            return Err(KernelError::ShapeMismatch(
                "feature_mins and feature_maxes must have equal non-zero length.".into(),
            ));
        }
        if max_depth == 0 || max_depth > 20 {
            return Err(KernelError::InvalidArgument(
                "max_depth must be in 1..=20.".into(),
            ));
        }
        let heap_to_dfs = compute_heap_to_dfs(max_depth);
        let splits = match precomputed_splits {
            Some(pair) => pair,
            None => {
                let num_splits = (1usize << max_depth) - 1;
                let mut atts = vec![0u16; num_trees * num_splits];
                let mut vals = vec![0.0f64; num_trees * num_splits];
                for t in 0..num_trees {
                    let base = t * num_splits;
                    build_hst_tree_with_rng(
                        &mut rng,
                        feature_mins,
                        feature_maxes,
                        max_depth,
                        random_work_space,
                        &heap_to_dfs,
                        &mut atts[base..base + num_splits],
                        &mut vals[base..base + num_splits],
                    );
                }
                (atts, vals)
            }
        };
        let hst = HalfSpaceTreesEngine::new(
            feature_mins,
            feature_maxes,
            num_trees,
            max_depth,
            window_size,
            0,
            Some(splits),
        )?;
        let d = feature_mins.len();
        Ok(Self {
            hst,
            feature_mins: feature_mins.to_vec(),
            feature_maxes: feature_maxes.to_vec(),
            random_work_space,
            check_kl_divergence,
            kl_alpha,
            replace_frac,
            feedback_budget,
            tau,
            learning_rate,
            max_epochs,
            rmsprop_decay,
            rmsprop_eps,
            prior_influence,
            score_transition_window,
            rng,
            feedback_used: 0,
            labeled_x: Vec::new(),
            labeled_y: Vec::new(),
            unlabeled_buffer: VecDeque::new(),
            unlabeled_scores: VecDeque::new(),
            region_weights: None,
            uniform_weights: None,
            region_scores: None,
            ref_node_dists: None,
            kl_q_alpha: None,
            feedback_started: false,
            instances_since_feedback: AtomicUsize::new(0),
            stream_buffer: Vec::with_capacity(window_size * d),
            stream_len: 0,
            drift_ref_initialized: false,
            heap_to_dfs,
        })
    }

    #[inline]
    fn check_x(&self, x: &[f64]) -> KernelResult<()> {
        let d = self.hst.num_dimensions;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::NanInput(
                "FeedbackHST does not accept NaN values.".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn num_leaves(&self) -> usize {
        1usize << self.hst.max_depth
    }

    fn compute_region_scores(&self, data: &[f64], n: usize) -> Vec<f64> {
        let d = self.hst.num_dimensions;
        let num_trees = self.hst.num_trees;
        let num_leaves = self.num_leaves();
        let m = num_trees * num_leaves;
        let mut counts = vec![0usize; m];
        for row in data.chunks_exact(d).take(n) {
            for t in 0..num_trees {
                let leaf = self.hst.leaf_index_for_tree(t, row);
                counts[t * num_leaves + leaf] += 1;
            }
        }
        let scale = -(num_leaves as f64) / (n.max(1) as f64);
        counts.into_iter().map(|c| (c as f64) * scale).collect()
    }

    fn compute_node_distributions(&self, data: &[f64], n: usize) -> Vec<f32> {
        let d = self.hst.num_dimensions;
        let num_trees = self.hst.num_trees;
        let num_leaves = self.num_leaves();
        let m = num_trees * num_leaves;
        let mut dists = vec![1e-16f32; m];
        for row in data.chunks_exact(d).take(n) {
            for t in 0..num_trees {
                let leaf = self.hst.leaf_index_for_tree(t, row);
                dists[t * num_leaves + leaf] += 1.0f32;
            }
        }
        for t in 0..num_trees {
            let sl = &mut dists[t * num_leaves..(t + 1) * num_leaves];
            let sum: f32 = sl.iter().sum();
            let inv = 1.0f32 / sum;
            for v in sl {
                *v *= inv;
            }
        }
        dists
    }

    fn compute_kl_per_tree(&self, p: &[f32], q: &[f32]) -> Vec<f32> {
        let num_trees = self.hst.num_trees;
        let num_leaves = self.num_leaves();
        let mut out = vec![0.0f32; num_trees];
        for (t, kl_slot) in out.iter_mut().enumerate() {
            let start = t * num_leaves;
            let mut sum = 0.0f32;
            for (&pv, &qv) in p[start..start + num_leaves]
                .iter()
                .zip(q[start..start + num_leaves].iter())
            {
                sum += pv * (pv.ln() - qv.ln());
            }
            *kl_slot = sum;
        }
        out
    }

    fn initialize_drift_reference(&mut self, data: &[f64], n: usize) {
        let n_splits = 30usize;
        let d = self.hst.num_dimensions;
        let num_trees = self.hst.num_trees;
        let ref_dists = self.compute_node_distributions(data, n);
        let mut kl_samples = vec![0.0f32; n_splits * num_trees];

        if n >= 2 {
            let h = n / 2;
            let mut x1 = Vec::with_capacity(h * d);
            let mut x2 = Vec::with_capacity((n - h) * d);
            for s in 0..n_splits {
                let indices = self.rng.choice_without_replacement(n, n);
                x1.clear();
                x2.clear();
                for &idx in &indices[..h] {
                    x1.extend_from_slice(&data[idx * d..(idx + 1) * d]);
                }
                for &idx in &indices[h..] {
                    x2.extend_from_slice(&data[idx * d..(idx + 1) * d]);
                }
                let p1 = self.compute_node_distributions(&x1, h);
                let p2 = self.compute_node_distributions(&x2, n - h);
                let kl = self.compute_kl_per_tree(&p1, &p2);
                kl_samples[s * num_trees..(s + 1) * num_trees].copy_from_slice(&kl);
            }
        } else {
            let kl = self.compute_kl_per_tree(&ref_dists, &ref_dists);
            for s in 0..n_splits {
                kl_samples[s * num_trees..(s + 1) * num_trees].copy_from_slice(&kl);
            }
        }

        let mut q_alpha = vec![0.0f32; num_trees];
        let mut col_vals = vec![0.0f32; n_splits];
        for (t, q_slot) in q_alpha.iter_mut().enumerate() {
            for (s, cv) in col_vals.iter_mut().enumerate() {
                *cv = kl_samples[s * num_trees + t];
            }
            *q_slot = quantile_f32(&col_vals, 1.0 - self.kl_alpha);
        }
        self.ref_node_dists = Some(ref_dists);
        self.kl_q_alpha = Some(q_alpha);
    }

    fn replace_trees(&mut self, replace_mask: &[bool], data: &[f64], n: usize) {
        let num_trees = self.hst.num_trees;
        let num_splits = self.hst.num_splits_per_tree;
        let num_leaves = self.num_leaves();
        let unif_val = 1.0 / (num_leaves as f64).sqrt();
        for (t, &rep) in replace_mask.iter().enumerate().take(num_trees) {
            if !rep {
                continue;
            }
            let base = t * num_splits;
            build_hst_tree_with_rng(
                &mut self.rng,
                &self.feature_mins,
                &self.feature_maxes,
                self.hst.max_depth,
                self.random_work_space,
                &self.heap_to_dfs,
                &mut self.hst.split_atts[base..base + num_splits],
                &mut self.hst.split_values[base..base + num_splits],
            );
            self.hst.reset_tree_masses(t);
            if let Some(rw) = &mut self.region_weights {
                rw[t * num_leaves..(t + 1) * num_leaves].fill(unif_val);
            }
        }
        self.region_scores = Some(self.compute_region_scores(data, n));
        if let Some(rw) = &mut self.region_weights {
            let norm = rw.iter().map(|&v| v * v).sum::<f64>().sqrt();
            if norm > 0.0 {
                let inv = 1.0 / norm;
                for v in rw.iter_mut() {
                    *v *= inv;
                }
            }
            let m = num_trees * num_leaves;
            self.uniform_weights = Some(vec![1.0 / (m as f64).sqrt(); m]);
        }
        self.hst.is_first_window = true;
        self.hst.step = 0;
    }

    fn check_drift_and_replace(&mut self) {
        let n = self.stream_len;
        let buf = std::mem::take(&mut self.stream_buffer);
        self.stream_len = 0;

        if !self.drift_ref_initialized {
            self.initialize_drift_reference(&buf, n);
            self.drift_ref_initialized = true;
            self.stream_buffer = buf;
            self.stream_buffer.clear();
            return;
        }

        let new_dists = self.compute_node_distributions(&buf, n);
        let Some(ref_dists) = &self.ref_node_dists else {
            self.stream_buffer = buf;
            self.stream_buffer.clear();
            return;
        };
        let kl_trees = self.compute_kl_per_tree(ref_dists, &new_dists);
        let num_trees = self.hst.num_trees;
        let mut replace_mask = vec![false; num_trees];
        let do_replace = if self.check_kl_divergence {
            if let Some(q_alpha) = &self.kl_q_alpha {
                let mut n_replace = 0usize;
                for ((&kl, &qa), mask) in kl_trees
                    .iter()
                    .zip(q_alpha.iter())
                    .zip(replace_mask.iter_mut())
                {
                    if kl > qa {
                        *mask = true;
                        n_replace += 1;
                    }
                }
                let n_threshold = (2.0 * self.kl_alpha * (num_trees as f64)) as usize;
                n_replace >= n_threshold
            } else {
                false
            }
        } else {
            let n_replace = (self.replace_frac * (num_trees as f64)) as usize;
            replace_mask[..n_replace.min(num_trees)].fill(true);
            n_replace > 0
        };

        if do_replace {
            self.replace_trees(&replace_mask, &buf, n);
            self.initialize_drift_reference(&buf, n);
        }
        self.stream_buffer = buf;
        self.stream_buffer.clear();
    }

    pub fn should_query(&self) -> bool {
        self.feedback_used < self.feedback_budget
    }

    pub fn request_feedback(&mut self, x: &[f64]) -> KernelResult<bool> {
        self.check_x(x)?;
        if !self.should_query() {
            return Ok(false);
        }
        let score = self.score_partial(x)?;
        self.unlabeled_buffer.push_back(x.to_vec());
        self.unlabeled_scores.push_back(score);
        let cap = self.hst.window_size * 2;
        if self.unlabeled_buffer.len() > cap {
            self.unlabeled_buffer.pop_front();
            self.unlabeled_scores.pop_front();
        }
        if self.unlabeled_scores.len() > 10 {
            let slice: Vec<f64> = self.unlabeled_scores.iter().copied().collect();
            let threshold = quantile_f64(&slice, 1.0 - self.tau);
            return Ok(score >= threshold);
        }
        Ok(false)
    }

    pub fn provide_feedback(&mut self, x: &[f64], label: i64) -> KernelResult<()> {
        self.check_x(x)?;
        if !self.should_query() {
            return Ok(());
        }
        if label != 0 && label != 1 {
            return Err(KernelError::InvalidArgument(format!(
                "label must be 0 or 1, got {label}"
            )));
        }
        if !self.feedback_started {
            self.feedback_started = true;
            self.instances_since_feedback.store(0, Ordering::Relaxed);
        }
        self.labeled_x.extend_from_slice(x);
        self.labeled_y.push(label as u8);
        self.feedback_used += 1;

        if !self.labeled_y.is_empty() && !self.unlabeled_buffer.is_empty() {
            self.update_weights_from_feedback();
        }
        Ok(())
    }

    fn update_weights_from_feedback(&mut self) {
        let num_trees = self.hst.num_trees;
        let num_leaves = self.num_leaves();
        let m = num_trees * num_leaves;
        if self.region_weights.is_none() {
            let w0 = 1.0 / (m as f64).sqrt();
            self.region_weights = Some(vec![w0; m]);
            self.uniform_weights = Some(vec![w0; m]);
        }

        let d = self.hst.num_dimensions;
        let n_labeled = self.labeled_y.len();
        let n_unlabeled = self.unlabeled_buffer.len();
        let n_total = n_labeled + n_unlabeled;

        let mut x_all = Vec::with_capacity(n_total * d);
        x_all.extend_from_slice(&self.labeled_x);
        for u_row in &self.unlabeled_buffer {
            x_all.extend_from_slice(u_row);
        }

        if self.region_scores.is_none() {
            self.region_scores = Some(self.compute_region_scores(&x_all, n_total));
        }
        let rs = self.region_scores.as_ref().unwrap();

        let mut leaf_cols = vec![0usize; n_total * num_trees];
        let mut leaf_vals = vec![0.0f64; n_total * num_trees];
        for (i, row) in x_all.chunks_exact(d).take(n_total).enumerate() {
            for t in 0..num_trees {
                let col = t * num_leaves + self.hst.leaf_index_for_tree(t, row);
                leaf_cols[i * num_trees + t] = col;
                leaf_vals[i * num_trees + t] = rs[col];
            }
        }

        let ha: Vec<usize> = self
            .labeled_y
            .iter()
            .enumerate()
            .filter_map(|(i, &y)| (y == 1).then_some(i))
            .collect();
        let hn: Vec<usize> = self
            .labeled_y
            .iter()
            .enumerate()
            .filter_map(|(i, &y)| (y == 0).then_some(i))
            .collect();

        let bt_topk = ((self.tau * (n_total as f64)) as usize).max(1);
        let tau_rank = bt_topk.min(n_total - 1);
        let labeled_denom = ((ha.len() + hn.len()) as f64).max(1.0);
        let prior_weight = self.prior_influence / labeled_denom;
        let q_frac = 1.0 - (bt_topk as f64) / (n_total as f64);

        let mut w = self.region_weights.as_ref().unwrap().clone();
        let uniform_w = self.uniform_weights.as_ref().unwrap();
        let mut cache = vec![0.0f64; m];
        let mut grad = vec![0.0f64; m];
        let mut scores = vec![0.0f64; n_total];
        let mut order: Vec<usize> = (0..n_total).collect();
        let decay = self.rmsprop_decay;
        let one_minus_decay = 1.0 - decay;
        let eps = self.rmsprop_eps;
        let lr = self.learning_rate;

        for _ in 0..self.max_epochs {
            for (i, sc) in scores.iter_mut().enumerate() {
                let mut dot = 0.0f64;
                let off = i * num_trees;
                for t in 0..num_trees {
                    dot += leaf_vals[off + t] * w[leaf_cols[off + t]];
                }
                *sc = dot;
            }
            let q_val = quantile_f64(&scores, q_frac);
            for (idx, o) in order.iter_mut().enumerate() {
                *o = idx;
            }
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| b.cmp(&a)));
            let tau_idx = order[tau_rank];

            for (g_slot, (&wc, &uc)) in grad.iter_mut().zip(w.iter().zip(uniform_w.iter())) {
                *g_slot = prior_weight * (wc - uc);
            }

            // Violated anomaly margins (q_val - scores[i] > 0, sign = -1)
            let mut n_anom_act = 0usize;
            for &i in &ha {
                if q_val - scores[i] > 0.0 {
                    n_anom_act += 1;
                }
            }
            if n_anom_act > 0 {
                let scale = -1.0 / (n_anom_act as f64);
                for &i in &ha {
                    if q_val - scores[i] > 0.0 {
                        let off = i * num_trees;
                        for t in 0..num_trees {
                            grad[leaf_cols[off + t]] += scale * leaf_vals[off + t];
                        }
                    }
                }
            }

            // Violated nominal margins (scores[i] - q_val > 0, sign = +1)
            let mut n_nom_act = 0usize;
            for &i in &hn {
                if scores[i] - q_val > 0.0 {
                    n_nom_act += 1;
                }
            }
            if n_nom_act > 0 {
                let scale = 1.0 / (n_nom_act as f64);
                for &i in &hn {
                    if scores[i] - q_val > 0.0 {
                        let off = i * num_trees;
                        for t in 0..num_trees {
                            grad[leaf_cols[off + t]] += scale * leaf_vals[off + t];
                        }
                    }
                }
            }

            let margin = scores[tau_idx] - q_val;
            if margin.abs() > 1e-8 {
                let s = if margin > 0.0 { 1.0 } else { -1.0 };
                let off = tau_idx * num_trees;
                for t in 0..num_trees {
                    grad[leaf_cols[off + t]] += s * leaf_vals[off + t];
                }
            }

            let mut w_norm_sq = 0.0f64;
            for ((wc, c_slot), &g) in w.iter_mut().zip(cache.iter_mut()).zip(grad.iter()) {
                *c_slot = decay * *c_slot + one_minus_decay * g * g;
                *wc -= lr * g / (c_slot.sqrt() + eps);
                w_norm_sq += *wc * *wc;
            }
            let w_norm = w_norm_sq.sqrt();
            if w_norm > 0.0 {
                let inv = 1.0 / w_norm;
                for wc in &mut w {
                    *wc *= inv;
                }
            }
        }
        self.region_weights = Some(w);
    }

    pub fn reset_feedback(&mut self) {
        self.feedback_used = 0;
        self.labeled_x.clear();
        self.labeled_y.clear();
        self.unlabeled_buffer.clear();
        self.unlabeled_scores.clear();
        self.region_weights = None;
        self.uniform_weights = None;
        self.region_scores = None;
        self.ref_node_dists = None;
        self.kl_q_alpha = None;
        self.stream_buffer.clear();
        self.stream_len = 0;
        self.drift_ref_initialized = false;
        self.feedback_started = false;
        self.instances_since_feedback.store(0, Ordering::Relaxed);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        let hst_bytes = self.hst.to_bytes();
        w.write_bytes(&hst_bytes);
        w.write_vec_f64(&self.feature_mins);
        w.write_vec_f64(&self.feature_maxes);
        w.write_bool(self.random_work_space);
        w.write_bool(self.check_kl_divergence);
        w.write_f64(self.kl_alpha);
        w.write_f64(self.replace_frac);
        w.write_usize(self.feedback_budget);
        w.write_f64(self.tau);
        w.write_f64(self.learning_rate);
        w.write_usize(self.max_epochs);
        w.write_f64(self.rmsprop_decay);
        w.write_f64(self.rmsprop_eps);
        w.write_f64(self.prior_influence);
        w.write_usize(self.score_transition_window);
        self.rng.write_snapshot(&mut w);
        w.write_usize(self.feedback_used);
        w.write_vec_f64(&self.labeled_x);
        w.write_bytes(&self.labeled_y);
        w.write_usize(self.unlabeled_buffer.len());
        for row in &self.unlabeled_buffer {
            w.write_vec_f64(row);
        }
        let uscores: Vec<f64> = self.unlabeled_scores.iter().copied().collect();
        w.write_vec_f64(&uscores);
        w.write_bool(self.region_weights.is_some());
        if let Some(v) = &self.region_weights {
            w.write_vec_f64(v);
        }
        w.write_bool(self.uniform_weights.is_some());
        if let Some(v) = &self.uniform_weights {
            w.write_vec_f64(v);
        }
        w.write_bool(self.region_scores.is_some());
        if let Some(v) = &self.region_scores {
            w.write_vec_f64(v);
        }
        w.write_bool(self.ref_node_dists.is_some());
        if let Some(v) = &self.ref_node_dists {
            let f64s: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            w.write_vec_f64(&f64s);
        }
        w.write_bool(self.kl_q_alpha.is_some());
        if let Some(v) = &self.kl_q_alpha {
            let f64s: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            w.write_vec_f64(&f64s);
        }
        w.write_bool(self.feedback_started);
        w.write_usize(self.instances_since_feedback.load(Ordering::Relaxed));
        w.write_vec_f64(&self.stream_buffer);
        w.write_usize(self.stream_len);
        w.write_bool(self.drift_ref_initialized);
        w.finish(ModelTag::FeedbackHst)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::FeedbackHst)?;
        let hst_bytes = r.read_bytes(200_000_000)?;
        let hst = HalfSpaceTreesEngine::from_bytes(&hst_bytes)?;
        let feature_mins = r.read_vec_f64(1_000_000)?;
        let feature_maxes = r.read_vec_f64(1_000_000)?;
        let random_work_space = r.read_bool()?;
        let check_kl_divergence = r.read_bool()?;
        let kl_alpha = r.read_f64()?;
        let replace_frac = r.read_f64()?;
        let feedback_budget = r.read_usize()?;
        let tau = r.read_f64()?;
        let learning_rate = r.read_f64()?;
        let max_epochs = r.read_usize()?;
        let rmsprop_decay = r.read_f64()?;
        let rmsprop_eps = r.read_f64()?;
        let prior_influence = r.read_f64()?;
        let score_transition_window = r.read_usize()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        let feedback_used = r.read_usize()?;
        let labeled_x = r.read_vec_f64(50_000_000)?;
        let labeled_y = r.read_bytes(10_000_000)?;
        let n_unlab = r.read_usize()?;
        if n_unlab > 10_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many unlabeled rows".into()));
        }
        let mut unlabeled_buffer = VecDeque::with_capacity(n_unlab);
        for _ in 0..n_unlab {
            unlabeled_buffer.push_back(r.read_vec_f64(1_000_000)?);
        }
        let uscores = r.read_vec_f64(10_000_000)?;
        let unlabeled_scores: VecDeque<f64> = uscores.into_iter().collect();
        let region_weights = if r.read_bool()? {
            Some(r.read_vec_f64(50_000_000)?)
        } else {
            None
        };
        let uniform_weights = if r.read_bool()? {
            Some(r.read_vec_f64(50_000_000)?)
        } else {
            None
        };
        let region_scores = if r.read_bool()? {
            Some(r.read_vec_f64(50_000_000)?)
        } else {
            None
        };
        let ref_node_dists = if r.read_bool()? {
            Some(
                r.read_vec_f64(50_000_000)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            )
        } else {
            None
        };
        let kl_q_alpha = if r.read_bool()? {
            Some(
                r.read_vec_f64(1_000_000)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            )
        } else {
            None
        };
        let feedback_started = r.read_bool()?;
        let instances_since_feedback = AtomicUsize::new(r.read_usize()?);
        let stream_buffer = r.read_vec_f64(50_000_000)?;
        let stream_len = r.read_usize()?;
        let drift_ref_initialized = r.read_bool()?;
        r.finish()?;
        let heap_to_dfs = compute_heap_to_dfs(hst.max_depth);
        Ok(Self {
            hst,
            feature_mins,
            feature_maxes,
            random_work_space,
            check_kl_divergence,
            kl_alpha,
            replace_frac,
            feedback_budget,
            tau,
            learning_rate,
            max_epochs,
            rmsprop_decay,
            rmsprop_eps,
            prior_influence,
            score_transition_window,
            rng,
            feedback_used,
            labeled_x,
            labeled_y,
            unlabeled_buffer,
            unlabeled_scores,
            region_weights,
            uniform_weights,
            region_scores,
            ref_node_dists,
            kl_q_alpha,
            feedback_started,
            instances_since_feedback,
            stream_buffer,
            stream_len,
            drift_ref_initialized,
            heap_to_dfs,
        })
    }
}

impl StreamingDetector for FeedbackHstEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.check_x(x)?;
        self.hst.fit_partial(x)?;
        self.stream_buffer.extend_from_slice(x);
        self.stream_len += 1;
        if self.stream_len >= self.hst.window_size {
            self.check_drift_and_replace();
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        self.check_x(x)?;
        let base_score = self.hst.score_partial(x)?;
        if !self.feedback_started {
            return Ok(base_score);
        }
        let (Some(rw), Some(rs)) = (&self.region_weights, &self.region_scores) else {
            return Ok(base_score);
        };
        let num_trees = self.hst.num_trees;
        let num_leaves = self.num_leaves();
        let mut ensemble_score = 0.0f64;
        for t in 0..num_trees {
            let col = t * num_leaves + self.hst.leaf_index_for_tree(t, x);
            ensemble_score += rs[col] * rw[col];
        }
        if self.score_transition_window > 0 {
            let cur = self.instances_since_feedback.load(Ordering::Relaxed);
            if cur < self.score_transition_window {
                self.instances_since_feedback.store(cur + 1, Ordering::Relaxed);
                let alpha = (cur as f64) / (self.score_transition_window as f64);
                return Ok((1.0 - alpha) * base_score + alpha * ensemble_score);
            }
        }
        Ok(ensemble_score)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "FeedbackHstEngine")]
pub struct PyFeedbackHstEngine {
    pub(crate) inner: Option<FeedbackHstEngine>,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyFeedbackHstEngine {
    #[new]
    #[pyo3(signature = (
        feature_mins,
        feature_maxes,
        window_size=250,
        num_trees=25,
        max_depth=15,
        feedback_budget=30,
        tau=0.05,
        random_work_space=true,
        check_kl_divergence=true,
        kl_alpha=0.05,
        replace_frac=0.2,
        learning_rate=0.001,
        max_epochs=1000,
        rmsprop_decay=0.9,
        rmsprop_eps=1e-8,
        prior_influence=1.0,
        score_transition_window=50,
        seed=0,
        split_atts=None,
        split_values=None,
        mt_keys=None,
        mt_pos=624,
        mt_has_gauss=0,
        mt_gauss=0.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        feature_mins: PyReadonlyArray1<'_, f64>,
        feature_maxes: PyReadonlyArray1<'_, f64>,
        window_size: usize,
        num_trees: usize,
        max_depth: usize,
        feedback_budget: usize,
        tau: f64,
        random_work_space: bool,
        check_kl_divergence: bool,
        kl_alpha: f64,
        replace_frac: f64,
        learning_rate: f64,
        max_epochs: usize,
        rmsprop_decay: f64,
        rmsprop_eps: f64,
        prior_influence: f64,
        score_transition_window: usize,
        seed: u32,
        split_atts: Option<PyReadonlyArray2<'_, u16>>,
        split_values: Option<PyReadonlyArray2<'_, f64>>,
        mt_keys: Option<Vec<u32>>,
        mt_pos: usize,
        mt_has_gauss: i32,
        mt_gauss: f64,
    ) -> PyResult<Self> {
        let splits = match (split_atts, split_values) {
            (Some(sa), Some(sv)) => Some((
                sa.as_array().iter().copied().collect(),
                sv.as_array().iter().copied().collect(),
            )),
            (None, None) => None,
            _ => {
                return Err(KernelError::InvalidArgument(
                    "split_atts and split_values must both be set or both None".into(),
                )
                .into())
            }
        };
        let rng = match mt_keys {
            Some(keys) => Mt19937::from_state_slice(&keys, mt_pos, mt_has_gauss, mt_gauss)?,
            None => Mt19937::from_seed(seed),
        };
        Ok(Self {
            inner: Some(FeedbackHstEngine::new_with_rng(
                feature_mins.as_slice()?,
                feature_maxes.as_slice()?,
                window_size,
                num_trees,
                max_depth,
                feedback_budget,
                tau,
                random_work_space,
                check_kl_divergence,
                kl_alpha,
                replace_frac,
                learning_rate,
                max_epochs,
                rmsprop_decay,
                rmsprop_eps,
                prior_influence,
                score_transition_window,
                rng,
                splits,
            )?),
        })
    }

    #[getter]
    fn feedback_used(&self) -> PyResult<usize> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.feedback_used)
    }

    #[getter]
    fn hst_step(&self) -> PyResult<usize> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.hst.step)
    }

    #[getter]
    fn hst_is_first_window(&self) -> PyResult<bool> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.hst.is_first_window)
    }

    fn hst_split_atts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u16>>> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(PyArray1::from_slice(py, &eng.hst.split_atts))
    }

    fn hst_split_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(PyArray1::from_slice(py, &eng.hst.split_values))
    }

    fn hst_l_mass<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(PyArray1::from_vec(py, eng.hst.l_mass.to_vec_i32()))
    }

    fn hst_r_mass<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(PyArray1::from_vec(py, eng.hst.r_mass.to_vec_i32()))
    }

    fn should_query(&self) -> PyResult<bool> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.should_query())
    }

    fn request_feedback(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<bool> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.request_feedback(x.as_slice()?)?)
    }

    fn provide_feedback(&mut self, x: PyReadonlyArray1<'_, f64>, label: i64) -> PyResult<()> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.provide_feedback(x.as_slice()?, label)?)
    }

    fn reset_feedback(&mut self) -> PyResult<()> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        eng.reset_feedback();
        Ok(())
    }

    fn fit_hst_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        crate::models::py_fit_batch_2d(&mut eng.hst, py, x)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.fit_partial(x.as_slice()?)?)
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.score_partial(x.as_slice()?)?)
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(eng.fit_score_partial(x.as_slice()?)?)
    }

    fn fit_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        crate::models::py_fit_batch_2d(eng, py, x)
    }

    fn score_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        crate::models::py_score_batch_2d(eng, py, x)
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        crate::models::py_fit_score_batch_2d(eng, py, x)
    }

    fn score_batch_f32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        crate::models::py_score_batch_2d_f32(eng, py, x)
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let eng = self
            .inner
            .as_mut()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        crate::models::py_fit_score_batch_2d_f32(eng, py, x)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let eng = self
            .inner
            .as_ref()
            .ok_or_else(|| KernelError::StateError("FeedbackHstEngine moved".into()))?;
        Ok(PyBytes::new(py, &eng.to_bytes()))
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: Some(FeedbackHstEngine::from_bytes(data)?),
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = Some(FeedbackHstEngine::from_bytes(state)?);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_hst_drift_feedback_reset_and_snapshot() {
        let mut eng = FeedbackHstEngine::new(
            &[0.0, 0.0],
            &[1.0, 1.0],
            8,
            4,
            3,
            3,
            0.2,
            true,
            true,
            0.25,
            0.5,
            0.001,
            15,
            0.9,
            1e-8,
            1.0,
            2,
            42,
            None,
        )
        .unwrap();
        let mut rng = Mt19937::from_seed(7);
        for _ in 0..16 {
            let x = [rng.uniform(0.1, 0.3), rng.uniform(0.1, 0.3)];
            let s = eng.fit_score_partial(&x).unwrap();
            assert!(s.is_finite());
            let _ = eng.request_feedback(&x).unwrap();
        }
        eng.provide_feedback(&[0.2, 0.2], 0).unwrap();
        eng.provide_feedback(&[0.95, 0.95], 1).unwrap();
        assert_eq!(eng.feedback_used, 2);
        let s1 = eng.score_partial(&[0.95, 0.95]).unwrap();
        let s2 = eng.score_partial(&[0.95, 0.95]).unwrap();
        assert!(s1.is_finite() && s2.is_finite());

        let snap = eng.to_bytes();
        let restored = FeedbackHstEngine::from_bytes(&snap).unwrap();
        assert!((eng.score_partial(&[0.95, 0.95]).unwrap() - restored.score_partial(&[0.95, 0.95]).unwrap()).abs() < 1e-12);

        eng.reset_feedback();
        assert_eq!(eng.feedback_used, 0);
        assert!(eng.should_query());
    }
}
