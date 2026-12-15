//! Exact Lundberg et al. (2020) Algorithm 2 TreeSHAP evaluator matching PySAD's `treeshap.py`.

pub struct TreeArraysView<'a> {
    pub features: &'a [i32],
    pub thresholds: &'a [f64],
    pub left_children: &'a [i32],
    pub right_children: &'a [i32],
    pub values: &'a [f64],
    pub left_fractions: &'a [f64],
}

pub struct PathState {
    feature_index: Vec<i32>,
    zero_fraction: Vec<f64>,
    one_fraction: Vec<f64>,
    weight: Vec<f64>,
}

impl PathState {
    pub fn with_capacity(max_path_len: usize) -> Self {
        let len = max_path_len.max(4);
        Self {
            feature_index: vec![-1; len],
            zero_fraction: vec![0.0; len],
            one_fraction: vec![0.0; len],
            weight: vec![0.0; len],
        }
    }

    #[inline]
    fn ensure_len(&mut self, needed: usize) {
        if needed > self.feature_index.len() {
            let new_len = needed.next_power_of_two();
            self.feature_index.resize(new_len, -1);
            self.zero_fraction.resize(new_len, 0.0);
            self.one_fraction.resize(new_len, 0.0);
            self.weight.resize(new_len, 0.0);
        }
    }

    pub fn extend(
        &mut self,
        unique_depth: usize,
        zero_fraction: f64,
        one_fraction: f64,
        feature_index: i32,
    ) {
        self.ensure_len(unique_depth + 2);
        self.feature_index[unique_depth] = feature_index;
        self.zero_fraction[unique_depth] = zero_fraction;
        self.one_fraction[unique_depth] = one_fraction;
        self.weight[unique_depth] = if unique_depth == 0 { 1.0 } else { 0.0 };

        for i_rev in 0..unique_depth {
            let i = unique_depth - 1 - i_rev;
            let w_i = self.weight[i];
            self.weight[i + 1] +=
                one_fraction * w_i * ((i + 1) as f64) / ((unique_depth + 1) as f64);
            self.weight[i] =
                zero_fraction * w_i * ((unique_depth - i) as f64) / ((unique_depth + 1) as f64);
        }
    }

    pub fn unwind(&mut self, unique_depth: usize, path_index: usize) {
        let one_fraction = self.one_fraction[path_index];
        let zero_fraction = self.zero_fraction[path_index];
        if one_fraction > 0.0 {
            let mut next_one = self.weight[unique_depth];
            for i_rev in 0..unique_depth {
                let i = unique_depth - 1 - i_rev;
                let orig_w = self.weight[i];
                let unwound_w =
                    next_one * ((unique_depth + 1) as f64) / (one_fraction * ((i + 1) as f64));
                self.weight[i] = unwound_w;
                next_one = orig_w
                    - unwound_w * zero_fraction * ((unique_depth - i) as f64)
                        / ((unique_depth + 1) as f64);
            }
        } else {
            for i_rev in 0..unique_depth {
                let i = unique_depth - 1 - i_rev;
                self.weight[i] = self.weight[i] * ((unique_depth + 1) as f64)
                    / (zero_fraction * ((unique_depth - i) as f64));
            }
        }
        for i in path_index..unique_depth {
            self.feature_index[i] = self.feature_index[i + 1];
            self.zero_fraction[i] = self.zero_fraction[i + 1];
            self.one_fraction[i] = self.one_fraction[i + 1];
        }
    }

    pub fn unwound_sum(&self, unique_depth: usize, path_index: usize) -> f64 {
        let one_fraction = self.one_fraction[path_index];
        let zero_fraction = self.zero_fraction[path_index];
        let mut total = 0.0;
        if one_fraction > 0.0 {
            let mut next_one = self.weight[unique_depth];
            for i_rev in 0..unique_depth {
                let i = unique_depth - 1 - i_rev;
                let unwound_w =
                    next_one * ((unique_depth + 1) as f64) / (one_fraction * ((i + 1) as f64));
                total += unwound_w;
                next_one = self.weight[i]
                    - unwound_w * zero_fraction * ((unique_depth - i) as f64)
                        / ((unique_depth + 1) as f64);
            }
            return total;
        }
        for i_rev in 0..unique_depth {
            let i = unique_depth - 1 - i_rev;
            total += self.weight[i] * ((unique_depth + 1) as f64)
                / (zero_fraction * ((unique_depth - i) as f64));
        }
        total
    }

    #[inline]
    fn find_feature(&self, split_index: i32, unique_depth: usize) -> Option<usize> {
        (1..=unique_depth).find(|&k| self.feature_index[k] == split_index)
    }
}

fn accumulate_leaf(state: &PathState, phi: &mut [f64], unique_depth: usize, leaf_value: f64) {
    for i in 1..=unique_depth {
        let w = state.unwound_sum(unique_depth, i);
        let feat = state.feature_index[i] as usize;
        phi[feat] += w * (state.one_fraction[i] - state.zero_fraction[i]) * leaf_value;
    }
}

fn recurse_tree(
    x: &[f64],
    tree: &TreeArraysView<'_>,
    state: &mut PathState,
    phi: &mut [f64],
    node: usize,
    unique_depth: usize,
) {
    let split_index = tree.features[node];
    if split_index < 0 {
        accumulate_leaf(state, phi, unique_depth, tree.values[node]);
        return;
    }

    let left_frac = tree.left_fractions[node];
    let go_left = x[split_index as usize] < tree.thresholds[node];
    let hot_child = if go_left {
        tree.left_children[node]
    } else {
        tree.right_children[node]
    };
    let cold_child = if go_left {
        tree.right_children[node]
    } else {
        tree.left_children[node]
    };
    let mut hot_zero = if go_left { left_frac } else { 1.0 - left_frac };
    let mut cold_zero = if go_left { 1.0 - left_frac } else { left_frac };
    let mut hot_one = 1.0;
    let mut incoming_depth = unique_depth;

    if let Some(idx) = state.find_feature(split_index, unique_depth) {
        hot_zero *= state.zero_fraction[idx];
        hot_one *= state.one_fraction[idx];
        cold_zero *= state.zero_fraction[idx];
        state.unwind(unique_depth, idx);
        incoming_depth -= 1;
    }

    let visit_hot = hot_zero > 0.0 || hot_one > 0.0;
    let visit_cold = cold_zero > 0.0;
    let next_depth = incoming_depth + 1;

    if visit_hot && visit_cold && hot_child >= 0 && cold_child >= 0 {
        state.ensure_len(next_depth);
        let saved_f = state.feature_index[..next_depth].to_vec();
        let saved_z = state.zero_fraction[..next_depth].to_vec();
        let saved_o = state.one_fraction[..next_depth].to_vec();
        let saved_w = state.weight[..next_depth].to_vec();

        state.extend(next_depth, hot_zero, hot_one, split_index);
        recurse_tree(x, tree, state, phi, hot_child as usize, next_depth);

        state.feature_index[..next_depth].copy_from_slice(&saved_f);
        state.zero_fraction[..next_depth].copy_from_slice(&saved_z);
        state.one_fraction[..next_depth].copy_from_slice(&saved_o);
        state.weight[..next_depth].copy_from_slice(&saved_w);

        state.extend(next_depth, cold_zero, 0.0, split_index);
        recurse_tree(x, tree, state, phi, cold_child as usize, next_depth);
    } else if visit_hot && hot_child >= 0 {
        state.extend(next_depth, hot_zero, hot_one, split_index);
        recurse_tree(x, tree, state, phi, hot_child as usize, next_depth);
    } else if visit_cold && cold_child >= 0 {
        state.extend(next_depth, cold_zero, 0.0, split_index);
        recurse_tree(x, tree, state, phi, cold_child as usize, next_depth);
    }
}

pub fn treeshap_single_tree(
    x: &[f64],
    tree: &TreeArraysView<'_>,
    num_features: usize,
    max_path_len: usize,
    phi_out: &mut [f64],
) {
    if tree.features.is_empty() {
        return;
    }
    let mut state = PathState::with_capacity(max_path_len.max(num_features + 2));
    state.extend(0, 1.0, 1.0, -1);
    recurse_tree(x, tree, &mut state, phi_out, 0, 0);
}
