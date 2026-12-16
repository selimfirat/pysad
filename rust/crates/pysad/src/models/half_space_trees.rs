use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

trait MassElem: Copy {
    const ZERO: Self;
    fn is_zero(self) -> bool;
    fn inc(self) -> Self;
    fn as_f64(self) -> f64;
    fn from_i32(v: i32) -> Self;
}

impl MassElem for u8 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn inc(self) -> Self {
        self.wrapping_add(1)
    }
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v.clamp(0, u8::MAX as i32) as u8
    }
}

impl MassElem for u16 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn inc(self) -> Self {
        self.wrapping_add(1)
    }
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v.clamp(0, u16::MAX as i32) as u16
    }
}

impl MassElem for i32 {
    const ZERO: Self = 0;
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn inc(self) -> Self {
        self.wrapping_add(1)
    }
    #[inline(always)]
    fn as_f64(self) -> f64 {
        self as f64
    }
    #[inline(always)]
    fn from_i32(v: i32) -> Self {
        v
    }
}

#[derive(Debug, Clone)]
pub enum MassBuf {
    U8(Vec<u8>),
    U16(Vec<u16>),
    I32(Vec<i32>),
}

impl Default for MassBuf {
    fn default() -> Self {
        MassBuf::U8(Vec::new())
    }
}

#[inline]
fn clear_dirty_slice<T: MassElem>(slice: &mut [T], dirty: &mut Vec<u32>) {
    if dirty.len() < slice.len() / 8 {
        for &idx in dirty.iter() {
            slice[idx as usize] = T::ZERO;
        }
    } else {
        slice.fill(T::ZERO);
    }
    dirty.clear();
}

impl MassBuf {
    pub fn zeros_for_window(len: usize, window_size: usize) -> Self {
        if window_size <= u8::MAX as usize {
            MassBuf::U8(vec![0u8; len])
        } else if window_size <= u16::MAX as usize {
            MassBuf::U16(vec![0u16; len])
        } else {
            MassBuf::I32(vec![0i32; len])
        }
    }

    pub fn len(&self) -> usize {
        match self {
            MassBuf::U8(v) => v.len(),
            MassBuf::U16(v) => v.len(),
            MassBuf::I32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn to_vec_i32(&self) -> Vec<i32> {
        match self {
            MassBuf::U8(v) => v.iter().map(|&x| x as i32).collect(),
            MassBuf::U16(v) => v.iter().map(|&x| x as i32).collect(),
            MassBuf::I32(v) => v.clone(),
        }
    }

    fn copy_from_i32_and_collect_dirty(&mut self, src: &[i32], dirty: &mut Vec<u32>) {
        dirty.clear();
        match self {
            MassBuf::U8(dst) => {
                for (idx, (d, &s)) in dst.iter_mut().zip(src.iter()).enumerate() {
                    let val = u8::from_i32(s);
                    *d = val;
                    if val != 0 {
                        dirty.push(idx as u32);
                    }
                }
            }
            MassBuf::U16(dst) => {
                for (idx, (d, &s)) in dst.iter_mut().zip(src.iter()).enumerate() {
                    let val = u16::from_i32(s);
                    *d = val;
                    if val != 0 {
                        dirty.push(idx as u32);
                    }
                }
            }
            MassBuf::I32(dst) => {
                for (idx, (d, &s)) in dst.iter_mut().zip(src.iter()).enumerate() {
                    *d = s;
                    if s != 0 {
                        dirty.push(idx as u32);
                    }
                }
            }
        }
    }

    fn clear_dirty(&mut self, dirty: &mut Vec<u32>) {
        match self {
            MassBuf::U8(v) => clear_dirty_slice(v, dirty),
            MassBuf::U16(v) => clear_dirty_slice(v, dirty),
            MassBuf::I32(v) => clear_dirty_slice(v, dirty),
        }
    }

    pub(crate) fn clear_range(&mut self, start: usize, len: usize) {
        match self {
            MassBuf::U8(v) => v[start..start + len].fill(0),
            MassBuf::U16(v) => v[start..start + len].fill(0),
            MassBuf::I32(v) => v[start..start + len].fill(0),
        }
    }
}

pub(crate) fn compute_heap_to_dfs(max_depth: usize) -> Vec<usize> {
    let num_splits = (1usize << max_depth) - 1;
    let mut heap_to_dfs = vec![0usize; num_splits];
    let mut level = vec![0usize];
    let mut offset = 0usize;
    for k in 0..max_depth {
        for &v in &level {
            heap_to_dfs[offset] = v;
            offset += 1;
        }
        if k + 1 < max_depth {
            let mut next = Vec::with_capacity(level.len() * 2);
            let shift = 1usize << (max_depth - k - 1);
            for &v in &level {
                next.push(v + 1);
                next.push(v + shift);
            }
            level = next;
        }
    }
    heap_to_dfs
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_hst_tree_with_rng(
    rng: &mut Mt19937,
    feature_mins: &[f64],
    feature_maxes: &[f64],
    max_depth: usize,
    random_work_space: bool,
    heap_to_dfs: &[usize],
    split_atts_out: &mut [u16],
    split_values_out: &mut [f64],
) {
    let d = feature_mins.len();
    let num_splits = (1usize << max_depth) - 1;
    let mut work_min = vec![0.0f64; d];
    let mut work_max = vec![0.0f64; d];
    if random_work_space {
        for j in 0..d {
            let s = rng.uniform(feature_mins[j], feature_maxes[j]);
            let hw = 2.0 * (s - feature_mins[j]).max(feature_maxes[j] - s);
            work_min[j] = s - hw;
            work_max[j] = s + hw;
        }
    } else {
        work_min.copy_from_slice(feature_mins);
        work_max.copy_from_slice(feature_maxes);
    }
    let mut dfs_atts = vec![0usize; num_splits];
    for item in &mut dfs_atts {
        *item = rng.randint_usize(0, d);
    }
    for (idx, dst) in split_atts_out.iter_mut().take(num_splits).enumerate() {
        *dst = dfs_atts[heap_to_dfs[idx]] as u16;
    }
    for k in 0..max_depth {
        let start = (1usize << k) - 1;
        let end = (1usize << (k + 1)) - 1;
        for node in start..end {
            let q = split_atts_out[node] as usize;
            let mut lo = work_min[q];
            let mut hi = work_max[q];
            for anc_depth in 0..k {
                let anc = ((node + 1) >> (k - anc_depth)) - 1;
                let goes_right = (((node + 1) >> (k - anc_depth - 1)) & 1) == 1;
                if split_atts_out[anc] as usize == q {
                    let val = split_values_out[anc];
                    if goes_right {
                        lo = val;
                    } else {
                        hi = val;
                    }
                }
            }
            split_values_out[node] = 0.5 * (lo + hi);
        }
    }
}

struct HstView<'a> {
    num_trees: usize,
    depth: usize,
    window_size: usize,
    s_stride: usize,
    m_stride: usize,
    split_atts: &'a [u16],
    split_values: &'a [f64],
    depth_weights: &'a [f64],
}

#[inline]
fn fit_partial_typed<T: MassElem>(v: &HstView<'_>, lm: &mut [T], dirty_l: &mut Vec<u32>, x: &[f64]) {
    for tree in 0..v.num_trees {
        let s_base = tree * v.s_stride;
        let m_base = tree * v.m_stride;
        let mut u = 1usize;
        if lm[m_base].is_zero() {
            dirty_l.push(m_base as u32);
        }
        lm[m_base] = lm[m_base].inc();
        for _ in 0..v.depth {
            let split_idx = s_base + u - 1;
            let att = v.split_atts[split_idx] as usize;
            let th = v.split_values[split_idx];
            u = (u << 1) | usize::from(x[att] > th);
            let cell = m_base + (u - 1);
            if lm[cell].is_zero() {
                dirty_l.push(cell as u32);
            }
            lm[cell] = lm[cell].inc();
        }
    }
}

#[inline]
fn score_only_typed<T: MassElem>(
    v: &HstView<'_>,
    ref_mass: &[T],
    step: usize,
    is_first_window: bool,
    x: &[f64],
) -> f64 {
    let mut s = 0.0f64;
    for tree in 0..v.num_trees {
        let s_base = tree * v.s_stride;
        let m_base = tree * v.m_stride;
        let mut u = 1usize;
        s += ref_mass[m_base].as_f64() * v.depth_weights[0];
        for k in 0..v.depth {
            let split_idx = s_base + u - 1;
            let att = v.split_atts[split_idx] as usize;
            let th = v.split_values[split_idx];
            u = (u << 1) | usize::from(x[att] > th);
            s += ref_mass[m_base + (u - 1)].as_f64() * v.depth_weights[k + 1];
        }
    }
    if is_first_window && step > 0 {
        s *= (v.window_size as f64) / (step as f64);
    }
    0.0 - s
}

#[inline]
fn fit_score_partial_typed<T: MassElem>(
    v: &HstView<'_>,
    lm: &mut [T],
    rm: &[T],
    dirty_l: &mut Vec<u32>,
    step: usize,
    is_first_window: bool,
    x: &[f64],
) -> f64 {
    let mut s = 0.0f64;
    if is_first_window {
        for tree in 0..v.num_trees {
            let s_base = tree * v.s_stride;
            let m_base = tree * v.m_stride;
            let mut u = 1usize;
            let root = lm[m_base];
            s += root.as_f64() * v.depth_weights[0];
            if root.is_zero() {
                dirty_l.push(m_base as u32);
            }
            lm[m_base] = root.inc();
            for k in 0..v.depth {
                let split_idx = s_base + u - 1;
                let att = v.split_atts[split_idx] as usize;
                let th = v.split_values[split_idx];
                u = (u << 1) | usize::from(x[att] > th);
                let cell = m_base + (u - 1);
                let cur = lm[cell];
                s += cur.as_f64() * v.depth_weights[k + 1];
                if cur.is_zero() {
                    dirty_l.push(cell as u32);
                }
                lm[cell] = cur.inc();
            }
        }
        if step > 0 {
            s *= (v.window_size as f64) / (step as f64);
        }
    } else {
        for tree in 0..v.num_trees {
            let s_base = tree * v.s_stride;
            let m_base = tree * v.m_stride;
            let mut u = 1usize;
            s += rm[m_base].as_f64() * v.depth_weights[0];
            if lm[m_base].is_zero() {
                dirty_l.push(m_base as u32);
            }
            lm[m_base] = lm[m_base].inc();
            for k in 0..v.depth {
                let split_idx = s_base + u - 1;
                let att = v.split_atts[split_idx] as usize;
                let th = v.split_values[split_idx];
                u = (u << 1) | usize::from(x[att] > th);
                let cell = m_base + (u - 1);
                s += rm[cell].as_f64() * v.depth_weights[k + 1];
                if lm[cell].is_zero() {
                    dirty_l.push(cell as u32);
                }
                lm[cell] = lm[cell].inc();
            }
        }
    }
    0.0 - s
}

#[allow(clippy::too_many_arguments)]
fn score_batch_typed<T: MassElem>(
    v: &HstView<'_>,
    ref_mass: &[T],
    step: usize,
    is_first_window: bool,
    x: &[f64],
    n: usize,
    d: usize,
    out: &mut [f64],
) {
    let dw0 = v.depth_weights[0];
    let dw = &v.depth_weights[1..=v.depth];
    out.fill(0.0);
    for tree in 0..v.num_trees {
        let s_base = tree * v.s_stride;
        let m_base = tree * v.m_stride;
        let rm = &ref_mass[m_base..m_base + v.m_stride];
        let sa = &v.split_atts[s_base..s_base + v.s_stride];
        let sv = &v.split_values[s_base..s_base + v.s_stride];
        let root_score = rm[0].as_f64() * dw0;
        for (i, dst) in out.iter_mut().enumerate().take(n) {
            let row = &x[i * d..(i + 1) * d];
            let mut u = 1usize;
            let mut ts = root_score;
            for &w in dw.iter().take(v.depth) {
                let s_idx = u - 1;
                let att = sa[s_idx] as usize;
                u = (u << 1) | usize::from(row[att] > sv[s_idx]);
                ts += rm[u - 1].as_f64() * w;
            }
            *dst += ts;
        }
    }
    let scale = if is_first_window && step > 0 {
        (v.window_size as f64) / (step as f64)
    } else {
        1.0
    };
    for dst in out.iter_mut().take(n) {
        *dst = -(*dst * scale);
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_score_batch_typed<'a, 'b, T: MassElem>(
    v: &HstView<'_>,
    mut lm_cur: &'a mut [T],
    mut rm_cur: &'a mut [T],
    mut dl_cur: &'b mut Vec<u32>,
    mut dr_cur: &'b mut Vec<u32>,
    step: &mut usize,
    is_first_window: &mut bool,
    x: &[f64],
    n: usize,
    d: usize,
    out: &mut [f64],
) -> bool {
    let dw0 = v.depth_weights[0];
    let dw = &v.depth_weights[1..=v.depth];
    let win = v.window_size;
    let mut swapped_parity = false;

    let mut pos = 0usize;
    while pos < n {
        let until_flip = win - (*step % win);
        let seg_len = until_flip.min(n - pos);
        let seg_end = pos + seg_len;
        let seg_out = &mut out[pos..seg_end];
        seg_out.fill(0.0);

        if *is_first_window {
            for tree in 0..v.num_trees {
                let s_base = tree * v.s_stride;
                let m_base = tree * v.m_stride;
                let lm = &mut lm_cur[m_base..m_base + v.m_stride];
                let sa = &v.split_atts[s_base..s_base + v.s_stride];
                let sv = &v.split_values[s_base..s_base + v.s_stride];
                for (local_i, dst) in seg_out.iter_mut().enumerate() {
                    let i = pos + local_i;
                    let row = &x[i * d..(i + 1) * d];
                    let mut u = 1usize;
                    let root = lm[0];
                    let mut ts = root.as_f64() * dw0;
                    if root.is_zero() {
                        dl_cur.push(m_base as u32);
                    }
                    lm[0] = root.inc();
                    for &w in dw.iter().take(v.depth) {
                        let s_idx = u - 1;
                        let att = sa[s_idx] as usize;
                        u = (u << 1) | usize::from(row[att] > sv[s_idx]);
                        let cell = u - 1;
                        let cur = lm[cell];
                        ts += cur.as_f64() * w;
                        if cur.is_zero() {
                            dl_cur.push((m_base + cell) as u32);
                        }
                        lm[cell] = cur.inc();
                    }
                    *dst += ts;
                }
            }
            for (local_i, dst) in seg_out.iter_mut().enumerate() {
                let step_at = *step + local_i;
                let mut s = *dst;
                if step_at > 0 {
                    s *= (win as f64) / (step_at as f64);
                }
                *dst = -s;
            }
        } else {
            for tree in 0..v.num_trees {
                let s_base = tree * v.s_stride;
                let m_base = tree * v.m_stride;
                let lm = &mut lm_cur[m_base..m_base + v.m_stride];
                let rm = &rm_cur[m_base..m_base + v.m_stride];
                let sa = &v.split_atts[s_base..s_base + v.s_stride];
                let sv = &v.split_values[s_base..s_base + v.s_stride];
                let root_score = rm[0].as_f64() * dw0;
                for (local_i, dst) in seg_out.iter_mut().enumerate() {
                    let i = pos + local_i;
                    let row = &x[i * d..(i + 1) * d];
                    let mut u = 1usize;
                    let mut ts = root_score;
                    if lm[0].is_zero() {
                        dl_cur.push(m_base as u32);
                    }
                    lm[0] = lm[0].inc();
                    for &w in dw.iter().take(v.depth) {
                        let s_idx = u - 1;
                        let att = sa[s_idx] as usize;
                        u = (u << 1) | usize::from(row[att] > sv[s_idx]);
                        let cell = u - 1;
                        ts += rm[cell].as_f64() * w;
                        if lm[cell].is_zero() {
                            dl_cur.push((m_base + cell) as u32);
                        }
                        lm[cell] = lm[cell].inc();
                    }
                    *dst += ts;
                }
            }
            for dst in seg_out.iter_mut() {
                *dst = -*dst;
            }
        }

        *step += seg_len;
        if *step % win == 0 {
            std::mem::swap(&mut rm_cur, &mut lm_cur);
            std::mem::swap(&mut dr_cur, &mut dl_cur);
            clear_dirty_slice(lm_cur, dl_cur);
            *is_first_window = false;
            swapped_parity = !swapped_parity;
        }
        pos = seg_end;
    }

    swapped_parity
}

#[derive(Debug, Clone, Default)]
pub struct HalfSpaceTreesEngine {
    pub num_dimensions: usize,
    pub num_trees: usize,
    pub max_depth: usize,
    pub window_size: usize,
    pub num_splits_per_tree: usize,
    pub num_nodes_per_tree: usize,
    /// Flat `(num_trees, num_splits_per_tree)` split attributes.
    pub split_atts: Vec<u16>,
    /// Flat `(num_trees, num_splits_per_tree)` split thresholds.
    pub split_values: Vec<f64>,
    /// Flat `(num_trees, num_nodes_per_tree)` current-window masses (`u8`/`u16`/`i32`).
    pub l_mass: MassBuf,
    /// Flat `(num_trees, num_nodes_per_tree)` reference-window masses (`u8`/`u16`/`i32`).
    pub r_mass: MassBuf,
    dirty_l: Vec<u32>,
    dirty_r: Vec<u32>,
    pub depth_weights: Vec<f64>,
    pub step: usize,
    pub is_first_window: bool,
}

impl HalfSpaceTreesEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        feature_mins: &[f64],
        feature_maxes: &[f64],
        num_trees: usize,
        max_depth: usize,
        window_size: usize,
        seed: u32,
        precomputed_splits: Option<(Vec<u16>, Vec<f64>)>,
    ) -> KernelResult<Self> {
        let num_dimensions = feature_mins.len();
        if num_dimensions == 0 || feature_maxes.len() != num_dimensions {
            return Err(KernelError::ShapeMismatch(
                "feature_mins and feature_maxes must have equal non-zero length".into(),
            ));
        }
        if num_dimensions > u16::MAX as usize + 1 {
            return Err(KernelError::InvalidArgument(
                "num_dimensions exceeds u16 limit (65536)".into(),
            ));
        }
        if num_trees == 0 {
            return Err(KernelError::InvalidArgument(
                "num_trees must be >= 1".into(),
            ));
        }
        if max_depth == 0 || max_depth > 20 {
            return Err(KernelError::InvalidArgument(
                "max_depth must be in 1..=20".into(),
            ));
        }
        if window_size == 0 || window_size > i32::MAX as usize {
            return Err(KernelError::InvalidArgument(
                "window_size must be in 1..=i32::MAX".into(),
            ));
        }

        let num_splits_per_tree = (1usize << max_depth) - 1;
        let num_nodes_per_tree = (1usize << (max_depth + 1)) - 1;
        let total_nodes = num_trees.checked_mul(num_nodes_per_tree).ok_or_else(|| {
            KernelError::InvalidArgument("total tree node count overflowed usize".into())
        })?;
        if total_nodes > u32::MAX as usize {
            return Err(KernelError::InvalidArgument(
                "total tree node count exceeds u32 index limit".into(),
            ));
        }

        let (split_atts, split_values) = match precomputed_splits {
            Some((atts, vals)) => {
                if atts.len() != num_trees * num_splits_per_tree
                    || vals.len() != num_trees * num_splits_per_tree
                {
                    return Err(KernelError::ShapeMismatch(
                        "Precomputed split arrays have invalid shape".into(),
                    ));
                }
                (atts, vals)
            }
            None => Self::build_trees(
                feature_mins,
                feature_maxes,
                num_trees,
                max_depth,
                seed,
            ),
        };

        let depth_weights: Vec<f64> = (0..=max_depth).map(|d| (1u64 << d) as f64).collect();
        Ok(Self {
            num_dimensions,
            num_trees,
            max_depth,
            window_size,
            num_splits_per_tree,
            num_nodes_per_tree,
            split_atts,
            split_values,
            l_mass: MassBuf::zeros_for_window(total_nodes, window_size),
            r_mass: MassBuf::zeros_for_window(total_nodes, window_size),
            dirty_l: Vec::new(),
            dirty_r: Vec::new(),
            depth_weights,
            step: 0,
            is_first_window: true,
        })
    }

    fn build_trees(
        feature_mins: &[f64],
        feature_maxes: &[f64],
        num_trees: usize,
        max_depth: usize,
        seed: u32,
    ) -> (Vec<u16>, Vec<f64>) {
        let mut rng = Mt19937::from_seed(seed);
        let num_splits = (1usize << max_depth) - 1;
        let mut split_atts = vec![0u16; num_trees * num_splits];
        let mut split_values = vec![0.0f64; num_trees * num_splits];
        let heap_to_dfs = compute_heap_to_dfs(max_depth);

        for tree in 0..num_trees {
            let base = tree * num_splits;
            build_hst_tree_with_rng(
                &mut rng,
                feature_mins,
                feature_maxes,
                max_depth,
                true,
                &heap_to_dfs,
                &mut split_atts[base..base + num_splits],
                &mut split_values[base..base + num_splits],
            );
        }

        (split_atts, split_values)
    }

    #[inline]
    pub(crate) fn leaf_index_for_tree(&self, tree: usize, x: &[f64]) -> usize {
        let base = tree * self.num_splits_per_tree;
        let mut u = 1usize;
        for _ in 0..self.max_depth {
            let s_idx = base + u - 1;
            let att = self.split_atts[s_idx] as usize;
            let goes_right = x[att] > self.split_values[s_idx];
            u = (u << 1) | usize::from(goes_right);
        }
        u - (1usize << self.max_depth)
    }

    pub(crate) fn reset_tree_masses(&mut self, tree: usize) {
        let start = tree * self.num_nodes_per_tree;
        self.l_mass.clear_range(start, self.num_nodes_per_tree);
        self.r_mass.clear_range(start, self.num_nodes_per_tree);
    }

    #[inline]
    fn check_dim(&self, x: &[f64]) -> KernelResult<()> {
        if x.len() < self.num_dimensions {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected at least {} features, got {}",
                self.num_dimensions,
                x.len()
            )));
        }
        Ok(())
    }

    #[inline]
    fn view(&self) -> HstView<'_> {
        HstView {
            num_trees: self.num_trees,
            depth: self.max_depth,
            window_size: self.window_size,
            s_stride: self.num_splits_per_tree,
            m_stride: self.num_nodes_per_tree,
            split_atts: &self.split_atts,
            split_values: &self.split_values,
            depth_weights: &self.depth_weights,
        }
    }

    #[inline]
    fn flip_window(&mut self) {
        std::mem::swap(&mut self.r_mass, &mut self.l_mass);
        std::mem::swap(&mut self.dirty_r, &mut self.dirty_l);
        self.l_mass.clear_dirty(&mut self.dirty_l);
        self.is_first_window = false;
    }

    #[inline]
    fn score_only_inline(&self, x: &[f64]) -> f64 {
        let v = self.view();
        let ref_mass = if self.is_first_window {
            &self.l_mass
        } else {
            &self.r_mass
        };
        match ref_mass {
            MassBuf::U8(m) => score_only_typed(&v, m, self.step, self.is_first_window, x),
            MassBuf::U16(m) => score_only_typed(&v, m, self.step, self.is_first_window, x),
            MassBuf::I32(m) => score_only_typed(&v, m, self.step, self.is_first_window, x),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_dimensions);
        w.write_usize(self.num_trees);
        w.write_usize(self.max_depth);
        w.write_usize(self.window_size);
        w.write_usize(self.step);
        w.write_bool(self.is_first_window);
        let atts_u32: Vec<u32> = self.split_atts.iter().map(|&v| v as u32).collect();
        w.write_vec_u32(&atts_u32);
        w.write_vec_f64(&self.split_values);
        w.write_vec_i32(&self.l_mass.to_vec_i32());
        w.write_vec_i32(&self.r_mass.to_vec_i32());
        w.finish(ModelTag::HalfSpaceTrees)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::HalfSpaceTrees)?;
        let num_dimensions = r.read_usize()?;
        let num_trees = r.read_usize()?;
        let max_depth = r.read_usize()?;
        let window_size = r.read_usize()?;
        let step = r.read_usize()?;
        let is_first_window = r.read_bool()?;
        let atts_u32 = r.read_vec_u32(50_000_000)?;
        let split_values = r.read_vec_f64(50_000_000)?;
        let l_mass_i32 = r.read_vec_i32(100_000_000)?;
        let r_mass_i32 = r.read_vec_i32(100_000_000)?;
        r.finish()?;

        if max_depth == 0 || max_depth > 20 {
            return Err(KernelError::CorruptSnapshot("Invalid max_depth".into()));
        }
        let num_splits_per_tree = (1usize << max_depth) - 1;
        let num_nodes_per_tree = (1usize << (max_depth + 1)) - 1;
        let total_nodes = num_trees
            .checked_mul(num_nodes_per_tree)
            .ok_or_else(|| KernelError::CorruptSnapshot("Node count overflow".into()))?;
        if total_nodes > u32::MAX as usize
            || atts_u32.len() != num_trees * num_splits_per_tree
            || split_values.len() != num_trees * num_splits_per_tree
            || l_mass_i32.len() != total_nodes
            || r_mass_i32.len() != total_nodes
        {
            return Err(KernelError::CorruptSnapshot("Array length mismatch".into()));
        }
        let split_atts = atts_u32.into_iter().map(|v| v as u16).collect();
        let depth_weights = (0..=max_depth).map(|d| (1u64 << d) as f64).collect();
        let mut l_mass = MassBuf::zeros_for_window(total_nodes, window_size);
        let mut r_mass = MassBuf::zeros_for_window(total_nodes, window_size);
        let mut dirty_l = Vec::new();
        let mut dirty_r = Vec::new();
        l_mass.copy_from_i32_and_collect_dirty(&l_mass_i32, &mut dirty_l);
        r_mass.copy_from_i32_and_collect_dirty(&r_mass_i32, &mut dirty_r);
        Ok(Self {
            num_dimensions,
            num_trees,
            max_depth,
            window_size,
            num_splits_per_tree,
            num_nodes_per_tree,
            split_atts,
            split_values,
            l_mass,
            r_mass,
            dirty_l,
            dirty_r,
            depth_weights,
            step,
            is_first_window,
        })
    }
}

impl StreamingDetector for HalfSpaceTreesEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.check_dim(x)?;
        let v = HstView {
            num_trees: self.num_trees,
            depth: self.max_depth,
            window_size: self.window_size,
            s_stride: self.num_splits_per_tree,
            m_stride: self.num_nodes_per_tree,
            split_atts: &self.split_atts,
            split_values: &self.split_values,
            depth_weights: &self.depth_weights,
        };
        match &mut self.l_mass {
            MassBuf::U8(lm) => fit_partial_typed(&v, lm, &mut self.dirty_l, x),
            MassBuf::U16(lm) => fit_partial_typed(&v, lm, &mut self.dirty_l, x),
            MassBuf::I32(lm) => fit_partial_typed(&v, lm, &mut self.dirty_l, x),
        }
        self.step += 1;
        if self.step % self.window_size == 0 {
            self.flip_window();
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        self.check_dim(x)?;
        Ok(self.score_only_inline(x))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        self.check_dim(x)?;
        let v = HstView {
            num_trees: self.num_trees,
            depth: self.max_depth,
            window_size: self.window_size,
            s_stride: self.num_splits_per_tree,
            m_stride: self.num_nodes_per_tree,
            split_atts: &self.split_atts,
            split_values: &self.split_values,
            depth_weights: &self.depth_weights,
        };
        let s = match (&mut self.l_mass, &self.r_mass) {
            (MassBuf::U8(lm), MassBuf::U8(rm)) => fit_score_partial_typed(
                &v,
                lm,
                rm,
                &mut self.dirty_l,
                self.step,
                self.is_first_window,
                x,
            ),
            (MassBuf::U16(lm), MassBuf::U16(rm)) => fit_score_partial_typed(
                &v,
                lm,
                rm,
                &mut self.dirty_l,
                self.step,
                self.is_first_window,
                x,
            ),
            (MassBuf::I32(lm), MassBuf::I32(rm)) => fit_score_partial_typed(
                &v,
                lm,
                rm,
                &mut self.dirty_l,
                self.step,
                self.is_first_window,
                x,
            ),
            _ => unreachable!("HalfSpaceTreesEngine mass buffer variant mismatch"),
        };

        self.step += 1;
        if self.step % self.window_size == 0 {
            self.flip_window();
        }
        Ok(s)
    }

    fn score_batch(&self, x: &[f64], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if d < self.num_dimensions {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected at least {} features, got {d}",
                self.num_dimensions
            )));
        }
        let v = self.view();
        let ref_mass = if self.is_first_window {
            &self.l_mass
        } else {
            &self.r_mass
        };
        match ref_mass {
            MassBuf::U8(m) => {
                score_batch_typed(&v, m, self.step, self.is_first_window, x, n, d, out)
            }
            MassBuf::U16(m) => {
                score_batch_typed(&v, m, self.step, self.is_first_window, x, n, d, out)
            }
            MassBuf::I32(m) => {
                score_batch_typed(&v, m, self.step, self.is_first_window, x, n, d, out)
            }
        }
        Ok(())
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if d < self.num_dimensions {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected at least {} features, got {d}",
                self.num_dimensions
            )));
        }
        let v = HstView {
            num_trees: self.num_trees,
            depth: self.max_depth,
            window_size: self.window_size,
            s_stride: self.num_splits_per_tree,
            m_stride: self.num_nodes_per_tree,
            split_atts: &self.split_atts,
            split_values: &self.split_values,
            depth_weights: &self.depth_weights,
        };
        let swapped = match (&mut self.l_mass, &mut self.r_mass) {
            (MassBuf::U8(lm), MassBuf::U8(rm)) => fit_score_batch_typed(
                &v,
                lm,
                rm,
                &mut self.dirty_l,
                &mut self.dirty_r,
                &mut self.step,
                &mut self.is_first_window,
                x,
                n,
                d,
                out,
            ),
            (MassBuf::U16(lm), MassBuf::U16(rm)) => fit_score_batch_typed(
                &v,
                lm,
                rm,
                &mut self.dirty_l,
                &mut self.dirty_r,
                &mut self.step,
                &mut self.is_first_window,
                x,
                n,
                d,
                out,
            ),
            (MassBuf::I32(lm), MassBuf::I32(rm)) => fit_score_batch_typed(
                &v,
                lm,
                rm,
                &mut self.dirty_l,
                &mut self.dirty_r,
                &mut self.step,
                &mut self.is_first_window,
                x,
                n,
                d,
                out,
            ),
            _ => unreachable!("HalfSpaceTreesEngine mass buffer variant mismatch"),
        };
        if swapped {
            std::mem::swap(&mut self.l_mass, &mut self.r_mass);
            std::mem::swap(&mut self.dirty_l, &mut self.dirty_r);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "HalfSpaceTreesEngine", module = "pysad_kernels")]
pub struct PyHalfSpaceTreesEngine {
    pub inner: HalfSpaceTreesEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyHalfSpaceTreesEngine {
    #[new]
    #[pyo3(signature = (feature_mins=None, feature_maxes=None, num_trees=25, max_depth=15, window_size=250, seed=0, split_atts=None, split_values=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        feature_mins: Option<PyReadonlyArray1<'_, f64>>,
        feature_maxes: Option<PyReadonlyArray1<'_, f64>>,
        num_trees: usize,
        max_depth: usize,
        window_size: usize,
        seed: u32,
        split_atts: Option<PyReadonlyArray2<'_, u16>>,
        split_values: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let (Some(fmin), Some(fmax)) = (feature_mins, feature_maxes) else {
            return Ok(Self {
                inner: HalfSpaceTreesEngine::default(),
            });
        };
        let mins: Vec<f64> = fmin.as_array().iter().copied().collect();
        let maxes: Vec<f64> = fmax.as_array().iter().copied().collect();
        let precomputed = match (split_atts, split_values) {
            (Some(a), Some(v)) => {
                let atts: Vec<u16> = a.as_array().iter().copied().collect();
                let vals: Vec<f64> = v.as_array().iter().copied().collect();
                Some((atts, vals))
            }
            (None, None) => None,
            _ => {
                return Err(KernelError::InvalidArgument(
                    "Both split_atts and split_values must be supplied together".into(),
                )
                .into())
            }
        };
        Ok(Self {
            inner: HalfSpaceTreesEngine::new(
                &mins,
                &maxes,
                num_trees,
                max_depth,
                window_size,
                seed,
                precomputed,
            )?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "HalfSpaceTrees")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "HalfSpaceTrees")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "HalfSpaceTrees")
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f64(&mut self.inner, py, x)
    }

    fn score_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f64(&self.inner, py, x)
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    fn score_batch_f32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f32(&self.inner, py, x)
    }

    #[getter]
    fn step(&self) -> usize {
        self.inner.step
    }

    #[getter]
    fn is_first_window(&self) -> bool {
        self.inner.is_first_window
    }

    fn sync_masses(
        &mut self,
        l_mass: PyReadonlyArray1<'_, i32>,
        r_mass: PyReadonlyArray1<'_, i32>,
        step: usize,
        is_first_window: bool,
    ) -> PyResult<()> {
        let lm: Vec<i32> = l_mass.as_array().iter().copied().collect();
        let rm: Vec<i32> = r_mass.as_array().iter().copied().collect();
        if lm.len() != self.inner.l_mass.len() || rm.len() != self.inner.r_mass.len() {
            return Err(KernelError::ShapeMismatch("mass length mismatch".into()).into());
        }
        self.inner
            .l_mass
            .copy_from_i32_and_collect_dirty(&lm, &mut self.inner.dirty_l);
        self.inner
            .r_mass
            .copy_from_i32_and_collect_dirty(&rm, &mut self.inner.dirty_r);
        self.inner.step = step;
        self.inner.is_first_window = is_first_window;
        Ok(())
    }

    fn l_mass<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        PyArray1::from_vec(py, self.inner.l_mass.to_vec_i32())
    }

    fn r_mass<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        PyArray1::from_vec(py, self.inner.r_mass.to_vec_i32())
    }

    #[getter]
    fn mass_itemsize(&self) -> usize {
        match self.inner.l_mass {
            MassBuf::U8(_) => 1,
            MassBuf::U16(_) => 2,
            MassBuf::I32(_) => 4,
        }
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: HalfSpaceTreesEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = HalfSpaceTreesEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_mass_buf_variants_and_dirty_reset() {
        let mins = [-2.0, -2.0];
        let maxes = [2.0, 2.0];

        let mut eng8 = HalfSpaceTreesEngine::new(&mins, &maxes, 5, 10, 250, 7, None).unwrap();
        assert!(matches!(eng8.l_mass, MassBuf::U8(_)));
        let pts: Vec<f64> = (0..620)
            .flat_map(|i| [(i % 7) as f64 * 0.25 - 0.8, (i % 5) as f64 * 0.3 - 0.6])
            .collect();
        let mut out_batch = vec![0.0f64; 620];
        eng8.fit_score_batch(&pts, 620, 2, &mut out_batch).unwrap();

        let mut eng_part = HalfSpaceTreesEngine::new(&mins, &maxes, 5, 10, 250, 7, None).unwrap();
        let mut out_part = Vec::with_capacity(620);
        for chunk in pts.chunks_exact(2) {
            out_part.push(eng_part.fit_score_partial(chunk).unwrap());
        }
        assert_eq!(out_batch, out_part);
        assert_eq!(eng8.l_mass.to_vec_i32(), eng_part.l_mass.to_vec_i32());
        assert_eq!(eng8.r_mass.to_vec_i32(), eng_part.r_mass.to_vec_i32());

        let bytes = eng8.to_bytes();
        let mut restored = HalfSpaceTreesEngine::from_bytes(&bytes).unwrap();
        assert_eq!(
            restored.score_partial(&[0.5, -0.5]).unwrap(),
            eng8.score_partial(&[0.5, -0.5]).unwrap()
        );
        restored.fit_partial(&[0.5, -0.5]).unwrap();
        eng8.fit_partial(&[0.5, -0.5]).unwrap();
        assert_eq!(restored.l_mass.to_vec_i32(), eng8.l_mass.to_vec_i32());

        let mut eng16 = HalfSpaceTreesEngine::new(&mins, &maxes, 4, 6, 300, 11, None).unwrap();
        assert!(matches!(eng16.l_mass, MassBuf::U16(_)));
        let mut out16 = vec![0.0f64; 620];
        eng16.fit_score_batch(&pts, 620, 2, &mut out16).unwrap();
        assert!(!eng16.is_first_window);
        assert_eq!(eng16.step, 620);
    }
}
