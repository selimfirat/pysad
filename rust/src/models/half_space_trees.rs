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
    /// Flat `(num_trees, num_nodes_per_tree)` current-window masses.
    pub l_mass: Vec<i32>,
    /// Flat `(num_trees, num_nodes_per_tree)` reference-window masses.
    pub r_mass: Vec<i32>,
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
            l_mass: vec![0i32; num_trees * num_nodes_per_tree],
            r_mass: vec![0i32; num_trees * num_nodes_per_tree],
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
        let d = feature_mins.len();
        let num_splits = (1usize << max_depth) - 1;
        let mut split_atts = vec![0u16; num_trees * num_splits];
        let mut split_values = vec![0.0f64; num_trees * num_splits];

        let mut work_min = vec![0.0f64; d];
        let mut work_max = vec![0.0f64; d];
        let mut dfs_atts = vec![0usize; num_splits];
        // Precompute heap-to-DFS permutation matching HalfSpaceTrees._build_tree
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

        for tree in 0..num_trees {
            for j in 0..d {
                let s = rng.uniform(feature_mins[j], feature_maxes[j]);
                let hw = 2.0 * (s - feature_mins[j]).max(feature_maxes[j] - s);
                work_min[j] = s - hw;
                work_max[j] = s + hw;
            }
            for item in &mut dfs_atts {
                *item = rng.randint_usize(0, d);
            }
            let base = tree * num_splits;
            for idx in 0..num_splits {
                split_atts[base + idx] = dfs_atts[heap_to_dfs[idx]] as u16;
            }
            for k in 0..max_depth {
                let start = (1usize << k) - 1;
                let end = (1usize << (k + 1)) - 1;
                for node in start..end {
                    let q = split_atts[base + node] as usize;
                    let mut lo = work_min[q];
                    let mut hi = work_max[q];
                    for anc_depth in 0..k {
                        let anc = ((node + 1) >> (k - anc_depth)) - 1;
                        let goes_right = (((node + 1) >> (k - anc_depth - 1)) & 1) == 1;
                        if split_atts[base + anc] as usize == q {
                            let val = split_values[base + anc];
                            if goes_right {
                                lo = val;
                            } else {
                                hi = val;
                            }
                        }
                    }
                    split_values[base + node] = 0.5 * (lo + hi);
                }
            }
        }

        (split_atts, split_values)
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
    fn score_only_inline(&self, x: &[f64]) -> f64 {
        let ref_mass = if self.is_first_window {
            &self.l_mass
        } else {
            &self.r_mass
        };
        let depth = self.max_depth;
        let s_stride = self.num_splits_per_tree;
        let m_stride = self.num_nodes_per_tree;
        let mut s = 0.0f64;
        for tree in 0..self.num_trees {
            let s_base = tree * s_stride;
            let m_base = tree * m_stride;
            let mut u = 1usize; // heap index (1-based)
            s += (ref_mass[m_base] as f64) * self.depth_weights[0];
            for k in 0..depth {
                let split_idx = s_base + u - 1;
                let att = self.split_atts[split_idx] as usize;
                let th = self.split_values[split_idx];
                u = (u << 1) | usize::from(x[att] > th);
                s += (ref_mass[m_base + (u - 1)] as f64) * self.depth_weights[k + 1];
            }
        }
        if self.is_first_window && self.step > 0 {
            s *= (self.window_size as f64) / (self.step as f64);
        }
        0.0 - s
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
        w.write_vec_i32(&self.l_mass);
        w.write_vec_i32(&self.r_mass);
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
        let l_mass = r.read_vec_i32(100_000_000)?;
        let r_mass = r.read_vec_i32(100_000_000)?;
        r.finish()?;

        if max_depth == 0 || max_depth > 20 {
            return Err(KernelError::CorruptSnapshot("Invalid max_depth".into()));
        }
        let num_splits_per_tree = (1usize << max_depth) - 1;
        let num_nodes_per_tree = (1usize << (max_depth + 1)) - 1;
        if atts_u32.len() != num_trees * num_splits_per_tree
            || split_values.len() != num_trees * num_splits_per_tree
            || l_mass.len() != num_trees * num_nodes_per_tree
            || r_mass.len() != num_trees * num_nodes_per_tree
        {
            return Err(KernelError::CorruptSnapshot("Array length mismatch".into()));
        }
        let split_atts = atts_u32.into_iter().map(|v| v as u16).collect();
        let depth_weights = (0..=max_depth).map(|d| (1u64 << d) as f64).collect();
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
            depth_weights,
            step,
            is_first_window,
        })
    }
}

impl StreamingDetector for HalfSpaceTreesEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.check_dim(x)?;
        let depth = self.max_depth;
        let s_stride = self.num_splits_per_tree;
        let m_stride = self.num_nodes_per_tree;
        for tree in 0..self.num_trees {
            let s_base = tree * s_stride;
            let m_base = tree * m_stride;
            let mut u = 1usize;
            self.l_mass[m_base] += 1;
            for _ in 0..depth {
                let split_idx = s_base + u - 1;
                let att = self.split_atts[split_idx] as usize;
                let th = self.split_values[split_idx];
                u = (u << 1) | usize::from(x[att] > th);
                self.l_mass[m_base + (u - 1)] += 1;
            }
        }
        self.step += 1;
        if self.step % self.window_size == 0 {
            std::mem::swap(&mut self.r_mass, &mut self.l_mass);
            self.l_mass.fill(0);
            self.is_first_window = false;
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        self.check_dim(x)?;
        Ok(self.score_only_inline(x))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        self.check_dim(x)?;
        let depth = self.max_depth;
        let s_stride = self.num_splits_per_tree;
        let m_stride = self.num_nodes_per_tree;
        let mut s = 0.0f64;

        if self.is_first_window {
            for tree in 0..self.num_trees {
                let s_base = tree * s_stride;
                let m_base = tree * m_stride;
                let mut u = 1usize;
                s += (self.l_mass[m_base] as f64) * self.depth_weights[0];
                self.l_mass[m_base] += 1;
                for k in 0..depth {
                    let split_idx = s_base + u - 1;
                    let att = self.split_atts[split_idx] as usize;
                    let th = self.split_values[split_idx];
                    u = (u << 1) | usize::from(x[att] > th);
                    let cell = m_base + (u - 1);
                    s += (self.l_mass[cell] as f64) * self.depth_weights[k + 1];
                    self.l_mass[cell] += 1;
                }
            }
            if self.step > 0 {
                s *= (self.window_size as f64) / (self.step as f64);
            }
        } else {
            for tree in 0..self.num_trees {
                let s_base = tree * s_stride;
                let m_base = tree * m_stride;
                let mut u = 1usize;
                s += (self.r_mass[m_base] as f64) * self.depth_weights[0];
                self.l_mass[m_base] += 1;
                for k in 0..depth {
                    let split_idx = s_base + u - 1;
                    let att = self.split_atts[split_idx] as usize;
                    let th = self.split_values[split_idx];
                    u = (u << 1) | usize::from(x[att] > th);
                    let cell = m_base + (u - 1);
                    s += (self.r_mass[cell] as f64) * self.depth_weights[k + 1];
                    self.l_mass[cell] += 1;
                }
            }
        }

        self.step += 1;
        if self.step % self.window_size == 0 {
            std::mem::swap(&mut self.r_mass, &mut self.l_mass);
            self.l_mass.fill(0);
            self.is_first_window = false;
        }
        Ok(0.0 - s)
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
        let ref_mass = if self.is_first_window {
            &self.l_mass
        } else {
            &self.r_mass
        };
        let depth = self.max_depth;
        let s_stride = self.num_splits_per_tree;
        let m_stride = self.num_nodes_per_tree;
        let dw0 = self.depth_weights[0];
        let dw = &self.depth_weights[1..=depth];
        out.fill(0.0);
        for tree in 0..self.num_trees {
            let s_base = tree * s_stride;
            let m_base = tree * m_stride;
            let rm = &ref_mass[m_base..m_base + m_stride];
            let sa = &self.split_atts[s_base..s_base + s_stride];
            let sv = &self.split_values[s_base..s_base + s_stride];
            let root_score = (rm[0] as f64) * dw0;
            for (i, dst) in out.iter_mut().enumerate().take(n) {
                let row = &x[i * d..(i + 1) * d];
                let mut u = 1usize;
                let mut ts = root_score;
                for &w in dw.iter().take(depth) {
                    let s_idx = u - 1;
                    let att = sa[s_idx] as usize;
                    u = (u << 1) | usize::from(row[att] > sv[s_idx]);
                    ts += (rm[u - 1] as f64) * w;
                }
                *dst += ts;
            }
        }
        let scale = if self.is_first_window && self.step > 0 {
            (self.window_size as f64) / (self.step as f64)
        } else {
            1.0
        };
        for dst in out.iter_mut().take(n) {
            *dst = -(*dst * scale);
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
        let depth = self.max_depth;
        let s_stride = self.num_splits_per_tree;
        let m_stride = self.num_nodes_per_tree;
        let dw0 = self.depth_weights[0];
        let dw = &self.depth_weights[1..=depth];
        let win = self.window_size;

        let mut pos = 0usize;
        while pos < n {
            let until_flip = win - (self.step % win);
            let seg_len = until_flip.min(n - pos);
            let seg_end = pos + seg_len;
            let seg_out = &mut out[pos..seg_end];
            seg_out.fill(0.0);

            if self.is_first_window {
                for tree in 0..self.num_trees {
                    let s_base = tree * s_stride;
                    let m_base = tree * m_stride;
                    let lm = &mut self.l_mass[m_base..m_base + m_stride];
                    let sa = &self.split_atts[s_base..s_base + s_stride];
                    let sv = &self.split_values[s_base..s_base + s_stride];
                    for (local_i, dst) in seg_out.iter_mut().enumerate() {
                        let i = pos + local_i;
                        let row = &x[i * d..(i + 1) * d];
                        let mut u = 1usize;
                        let mut ts = (lm[0] as f64) * dw0;
                        lm[0] += 1;
                        for &w in dw.iter().take(depth) {
                            let s_idx = u - 1;
                            let att = sa[s_idx] as usize;
                            u = (u << 1) | usize::from(row[att] > sv[s_idx]);
                            let cell = u - 1;
                            ts += (lm[cell] as f64) * w;
                            lm[cell] += 1;
                        }
                        *dst += ts;
                    }
                }
                for (local_i, dst) in seg_out.iter_mut().enumerate() {
                    let step_at = self.step + local_i;
                    let mut s = *dst;
                    if step_at > 0 {
                        s *= (win as f64) / (step_at as f64);
                    }
                    *dst = -s;
                }
            } else {
                for tree in 0..self.num_trees {
                    let s_base = tree * s_stride;
                    let m_base = tree * m_stride;
                    let lm = &mut self.l_mass[m_base..m_base + m_stride];
                    let rm = &self.r_mass[m_base..m_base + m_stride];
                    let sa = &self.split_atts[s_base..s_base + s_stride];
                    let sv = &self.split_values[s_base..s_base + s_stride];
                    let root_score = (rm[0] as f64) * dw0;
                    for (local_i, dst) in seg_out.iter_mut().enumerate() {
                        let i = pos + local_i;
                        let row = &x[i * d..(i + 1) * d];
                        let mut u = 1usize;
                        let mut ts = root_score;
                        lm[0] += 1;
                        for &w in dw.iter().take(depth) {
                            let s_idx = u - 1;
                            let att = sa[s_idx] as usize;
                            u = (u << 1) | usize::from(row[att] > sv[s_idx]);
                            let cell = u - 1;
                            ts += (rm[cell] as f64) * w;
                            lm[cell] += 1;
                        }
                        *dst += ts;
                    }
                }
                for dst in seg_out.iter_mut() {
                    *dst = -*dst;
                }
            }

            self.step += seg_len;
            if self.step % win == 0 {
                std::mem::swap(&mut self.r_mass, &mut self.l_mass);
                self.l_mass.fill(0);
                self.is_first_window = false;
            }
            pos = seg_end;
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

    fn score_batch<'py>(
        &self,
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
        py.detach(|| self.inner.score_batch(slice, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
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
        self.inner.l_mass.copy_from_slice(&lm);
        self.inner.r_mass.copy_from_slice(&rm);
        self.inner.step = step;
        self.inner.is_first_window = is_first_window;
        Ok(())
    }

    fn l_mass<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        PyArray1::from_slice(py, &self.inner.l_mass)
    }

    fn r_mass<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        PyArray1::from_slice(py, &self.inner.r_mass)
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
