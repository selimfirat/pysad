use crate::core::error::{KernelError, KernelResult};
use crate::core::hash::IdentityU128Map;
use crate::core::linalg::{dot_f64, matmul_nt};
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
fn murmurhash3_x86_32(seed: u32, key: &[u8]) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let len = key.len();
    let nblocks = len / 4;
    let mut h1 = seed;

    for i in 0..nblocks {
        let base = i * 4;
        let mut k1 = u32::from_le_bytes([key[base], key[base + 1], key[base + 2], key[base + 3]]);
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
    }

    let tail = &key[nblocks * 4..];
    if !tail.is_empty() {
        let mut k1 = 0u32;
        if tail.len() >= 3 {
            k1 ^= (tail[2] as u32) << 16;
        }
        if tail.len() >= 2 {
            k1 ^= (tail[1] as u32) << 8;
        }
        k1 ^= tail[0] as u32;
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h1 ^= k1;
    }

    h1 ^= len as u32;
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85eb_ca6b);
    h1 ^= h1 >> 13;
    h1 = h1.wrapping_mul(0xc2b2_ae35);
    h1 ^= h1 >> 16;
    h1
}

fn build_streamhash_matrix(num_components: usize, ndim: usize, density: f64) -> Vec<f64> {
    let constant = (1.0 / density).sqrt() / (num_components as f64).sqrt();
    let mut r = vec![0.0f64; num_components * ndim];
    for j in 0..ndim {
        let s = j.to_string();
        let bytes = s.as_bytes();
        for c in 0..num_components {
            let h = murmurhash3_x86_32(c as u32, bytes);
            let hv = (h as f64) / 4_294_967_295.0;
            if hv <= density * 0.5 {
                r[c * ndim + j] = -constant;
            } else if hv <= density {
                r[c * ndim + j] = constant;
            }
        }
    }
    r
}

#[inline]
fn hash_chain_bins(chain_depth_id: usize, bins: &[i32]) -> u128 {
    let mut h1: u64 =
        0xcbf2_9ce4_8422_2325 ^ (chain_depth_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut h2: u64 =
        0x517c_c1b7_2722_0a95 ^ (chain_depth_id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    for (i, &b) in bins.iter().enumerate() {
        let mut v = (b as u64).wrapping_add((i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h1 ^= v;
        h1 = h1.rotate_left(19).wrapping_mul(0x0100_0000_01b3);
        h2 = h2.wrapping_add(v.rotate_left(31));
        h2 = (h2 ^ (h2 >> 29)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

#[derive(Debug, Clone, Default)]
pub struct XStreamEngine {
    pub num_components: usize,
    pub n_chains: usize,
    pub depth: usize,
    pub window_size: usize,
    pub density: f64,
    // Projection matrix cache `(num_components, ndim)`
    cached_ndim: usize,
    proj_r: Vec<f64>,
    // Chain definitions:
    fs: Vec<usize>,       // (n_chains, depth)
    rand_arr: Vec<f64>,   // (n_chains, num_components)
    slots: Vec<usize>,    // (n_chains, depth) slot index within chain
    first_split: Vec<u8>, // (n_chains, depth)
    deltamax: Vec<f64>,   // (num_components)
    shift_by_depth: Vec<f64>,
    deltamax_by_depth: Vec<f64>,
    shift_over_deltamax: Vec<f64>,
    // Alternating counts
    same_window_first: bool,
    counts_ref: IdentityU128Map<u32>,
    counts_cur: IdentityU128Map<u32>,
    pub step: usize,
    first_window: Option<Vec<f64>>, // flat (n, num_components) during first window
    proj_scratch: Vec<f64>,
    prebins_scratch: Vec<f64>,
    cur_bins_scratch: Vec<i32>,
}

impl XStreamEngine {
    pub fn new(
        num_components: usize,
        n_chains: usize,
        depth: usize,
        window_size: usize,
        seed: u32,
        precomputed: Option<(Vec<usize>, Vec<f64>)>,
    ) -> KernelResult<Self> {
        if num_components == 0 || n_chains == 0 || depth == 0 || window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "num_components, n_chains, depth, and window_size must be >= 1".into(),
            ));
        }
        let (fs, rand_arr) = match precomputed {
            Some((f_v, r_v)) => {
                if f_v.len() != n_chains * depth || r_v.len() != n_chains * num_components {
                    return Err(KernelError::ShapeMismatch(
                        "Invalid precomputed xStream chain arrays".into(),
                    ));
                }
                (f_v, r_v)
            }
            None => {
                let mut rng = Mt19937::from_seed(seed);
                let mut f_v = Vec::with_capacity(n_chains * depth);
                let mut r_v = Vec::with_capacity(n_chains * num_components);
                for _ in 0..n_chains {
                    for _ in 0..depth {
                        f_v.push(rng.randint_usize(0, num_components));
                    }
                    for _ in 0..num_components {
                        r_v.push(rng.next_f64());
                    }
                }
                (f_v, r_v)
            }
        };

        let mut slots = vec![0usize; n_chains * depth];
        let mut first_split = vec![0u8; n_chains * depth];
        for c in 0..n_chains {
            for d in 0..depth {
                let feat = fs[c * depth + d];
                let mut first_d = d;
                for prev in 0..d {
                    if fs[c * depth + prev] == feat {
                        first_d = prev;
                        break;
                    }
                }
                slots[c * depth + d] = first_d;
                first_split[c * depth + d] = u8::from(first_d == d);
            }
        }

        let mut eng = Self {
            num_components,
            n_chains,
            depth,
            window_size,
            density: 1.0 / 3.0,
            cached_ndim: 0,
            proj_r: Vec::new(),
            fs,
            rand_arr,
            slots,
            first_split,
            deltamax: vec![0.5f64; num_components],
            shift_by_depth: vec![0.0; n_chains * depth],
            deltamax_by_depth: vec![0.5; n_chains * depth],
            shift_over_deltamax: vec![0.0; n_chains * depth],
            same_window_first: true,
            counts_ref: IdentityU128Map::with_capacity_and_hasher(
                window_size * n_chains / 2,
                Default::default(),
            ),
            counts_cur: IdentityU128Map::default(),
            step: 0,
            first_window: Some(Vec::with_capacity(window_size * num_components)),
            proj_scratch: vec![0.0f64; num_components],
            prebins_scratch: vec![0.0f64; depth],
            cur_bins_scratch: vec![0i32; depth],
        };
        eng.apply_deltamax(&vec![0.5f64; num_components]);
        Ok(eng)
    }

    fn apply_deltamax(&mut self, deltamax: &[f64]) {
        self.deltamax.copy_from_slice(deltamax);
        let k = self.num_components;
        let d = self.depth;
        for c in 0..self.n_chains {
            for dep in 0..d {
                let feat = self.fs[c * d + dep];
                let dm = deltamax[feat];
                let sh = self.rand_arr[c * k + feat] * dm;
                self.shift_by_depth[c * d + dep] = sh;
                self.deltamax_by_depth[c * d + dep] = dm;
                self.shift_over_deltamax[c * d + dep] = sh / dm;
            }
        }
    }

    fn project_row(&mut self, x: &[f64], out: &mut [f64]) {
        let ndim = x.len();
        if self.cached_ndim != ndim {
            self.proj_r = build_streamhash_matrix(self.num_components, ndim, self.density);
            self.cached_ndim = ndim;
        }
        for c in 0..self.num_components {
            out[c] = dot_f64(&self.proj_r[c * ndim..(c + 1) * ndim], x);
        }
    }

    fn score_projected(&self, proj: &[f64]) -> f64 {
        let map = &self.counts_ref;
        let d = self.depth;
        let mut prebins = vec![0.0f64; d];
        let mut cur_bins = vec![0i32; d];
        let mut total_score = 0.0f64;
        for c in 0..self.n_chains {
            prebins.fill(0.0);
            cur_bins.fill(0);
            let mut best = f64::INFINITY;
            for dep in 0..d {
                let idx = c * d + dep;
                let slot = self.slots[idx];
                let updated = if self.first_split[idx] != 0 {
                    (proj[self.fs[idx]] + self.shift_by_depth[idx]) / self.deltamax_by_depth[idx]
                } else {
                    2.0 * prebins[slot] - self.shift_over_deltamax[idx]
                };
                prebins[slot] = updated;
                cur_bins[slot] = updated.floor() as i32;
                let key = hash_chain_bins(idx, &cur_bins);
                let cnt = *map.get(&key).unwrap_or(&0) as f64;
                let val = (1.0 + cnt).log2() + ((dep + 1) as f64);
                if val < best {
                    best = val;
                }
            }
            total_score += -best;
        }
        total_score / (self.n_chains as f64)
    }

    fn insert_projected(&mut self, proj: &[f64], into_cur_only: bool) {
        let d = self.depth;
        let mut prebins = std::mem::take(&mut self.prebins_scratch);
        let mut cur_bins = std::mem::take(&mut self.cur_bins_scratch);
        prebins.resize(d, 0.0);
        cur_bins.resize(d, 0);
        let map = if self.same_window_first && !into_cur_only {
            &mut self.counts_ref
        } else {
            &mut self.counts_cur
        };
        for c in 0..self.n_chains {
            prebins.fill(0.0);
            cur_bins.fill(0);
            for dep in 0..d {
                let idx = c * d + dep;
                let slot = self.slots[idx];
                let updated = if self.first_split[idx] != 0 {
                    (proj[self.fs[idx]] + self.shift_by_depth[idx]) / self.deltamax_by_depth[idx]
                } else {
                    2.0 * prebins[slot] - self.shift_over_deltamax[idx]
                };
                prebins[slot] = updated;
                cur_bins[slot] = updated.floor() as i32;
                let key = hash_chain_bins(idx, &cur_bins);
                *map.entry(key).or_insert(0) += 1;
            }
        }
        self.prebins_scratch = prebins;
        self.cur_bins_scratch = cur_bins;
    }

    fn fit_projected(&mut self, proj: &[f64]) {
        self.step += 1;
        if let Some(ref mut fw) = self.first_window {
            fw.extend_from_slice(proj);
        }
        self.insert_projected(proj, !self.same_window_first);

        if self.step % self.window_size == 0 {
            if let Some(fw) = self.first_window.take() {
                let k = self.num_components;
                let n = fw.len() / k;
                let mut mn = vec![f64::INFINITY; k];
                let mut mx = vec![f64::NEG_INFINITY; k];
                for i in 0..n {
                    for j in 0..k {
                        let v = fw[i * k + j];
                        if v < mn[j] {
                            mn[j] = v;
                        }
                        if v > mx[j] {
                            mx[j] = v;
                        }
                    }
                }
                let mut dm = vec![0.0f64; k];
                for j in 0..k {
                    let diff = (mx[j] - mn[j]) * 0.5;
                    dm[j] = if diff == 0.0 { 1.0 } else { diff };
                }
                self.apply_deltamax(&dm);
                self.counts_cur.clear();
                for i in 0..n {
                    self.insert_projected(&fw[i * k..(i + 1) * k], true);
                }
            }
            if self.same_window_first {
                self.counts_ref = std::mem::take(&mut self.counts_cur);
                self.same_window_first = false;
            } else {
                std::mem::swap(&mut self.counts_ref, &mut self.counts_cur);
                self.counts_cur.clear();
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_components);
        w.write_usize(self.n_chains);
        w.write_usize(self.depth);
        w.write_usize(self.window_size);
        w.write_usize(self.step);
        w.write_bool(self.same_window_first);
        w.write_vec_usize(&self.fs);
        w.write_vec_f64(&self.rand_arr);
        w.write_vec_f64(&self.deltamax);
        match &self.first_window {
            Some(fw) => {
                w.write_bool(true);
                w.write_vec_f64(fw);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.counts_ref.len());
        for (&k, &v) in &self.counts_ref {
            w.write_u64((k >> 64) as u64);
            w.write_u64(k as u64);
            w.write_u32(v);
        }
        w.write_usize(self.counts_cur.len());
        for (&k, &v) in &self.counts_cur {
            w.write_u64((k >> 64) as u64);
            w.write_u64(k as u64);
            w.write_u32(v);
        }
        w.finish(ModelTag::XStream)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::XStream)?;
        let num_components = r.read_usize()?;
        let n_chains = r.read_usize()?;
        let depth = r.read_usize()?;
        let window_size = r.read_usize()?;
        let step = r.read_usize()?;
        let same_window_first = r.read_bool()?;
        let fs = r.read_vec_usize(10_000_000)?;
        let rand_arr = r.read_vec_f64(10_000_000)?;
        let deltamax = r.read_vec_f64(1_000_000)?;
        let first_window = if r.read_bool()? {
            Some(r.read_vec_f64(50_000_000)?)
        } else {
            None
        };
        let n_ref = r.read_usize()?;
        if n_ref > 50_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many counts_ref".into()));
        }
        let mut counts_ref: IdentityU128Map<u32> =
            IdentityU128Map::with_capacity_and_hasher(n_ref.min(100_000), Default::default());
        for _ in 0..n_ref {
            let hi = r.read_u64()? as u128;
            let lo = r.read_u64()? as u128;
            let v = r.read_u32()?;
            counts_ref.insert((hi << 64) | lo, v);
        }
        let n_cur = r.read_usize()?;
        if n_cur > 50_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many counts_cur".into()));
        }
        let mut counts_cur: IdentityU128Map<u32> =
            IdentityU128Map::with_capacity_and_hasher(n_cur.min(100_000), Default::default());
        for _ in 0..n_cur {
            let hi = r.read_u64()? as u128;
            let lo = r.read_u64()? as u128;
            let v = r.read_u32()?;
            counts_cur.insert((hi << 64) | lo, v);
        }
        r.finish()?;
        let mut eng = Self::new(
            num_components,
            n_chains,
            depth,
            window_size,
            0,
            Some((fs, rand_arr)),
        )?;
        eng.step = step;
        eng.same_window_first = same_window_first;
        eng.first_window = first_window;
        eng.apply_deltamax(&deltamax);
        eng.counts_ref = counts_ref;
        eng.counts_cur = counts_cur;
        Ok(eng)
    }

    pub fn score_explain_partial(&self, x: &[f64]) -> KernelResult<(f64, Vec<f64>)> {
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::InvalidArgument(
                "xStream does not accept NaN values.".into(),
            ));
        }
        let score = self.score_partial(x)?;
        if self.step == 0 {
            return Ok((score, vec![0.0; self.num_components]));
        }
        let ndim = x.len();
        let temp_r;
        let r_mat: &[f64] = if self.cached_ndim == ndim {
            &self.proj_r
        } else {
            temp_r = build_streamhash_matrix(self.num_components, ndim, self.density);
            &temp_r
        };
        let mut proj = vec![0.0f64; self.num_components];
        for c in 0..self.num_components {
            proj[c] = dot_f64(&r_mat[c * ndim..(c + 1) * ndim], x);
        }

        let d = self.depth;
        let num_nodes = 2 * d + 1;
        let mut features = vec![-1i32; num_nodes];
        let mut thresholds = vec![0.0f64; num_nodes];
        let mut left = vec![-1i32; num_nodes];
        let mut right = vec![-1i32; num_nodes];
        let mut values = vec![0.0f64; num_nodes];
        let left_fractions = vec![0.5f64; num_nodes];
        let mut prebins = vec![0.0f64; d];
        let mut cur_bins = vec![0i32; d];
        let mut score_contribs = vec![0.0f64; d];

        let mut phi_sum = vec![0.0f64; self.num_components];
        let mut phi_chain = vec![0.0f64; self.num_components];

        for c in 0..self.n_chains {
            prebins.fill(0.0);
            cur_bins.fill(0);
            for (dep, contrib) in score_contribs.iter_mut().enumerate().take(d) {
                let idx = c * d + dep;
                let slot = self.slots[idx];
                let updated = if self.first_split[idx] != 0 {
                    (proj[self.fs[idx]] + self.shift_by_depth[idx]) / self.deltamax_by_depth[idx]
                } else {
                    2.0 * prebins[slot] - self.shift_over_deltamax[idx]
                };
                prebins[slot] = updated;
                cur_bins[slot] = updated.floor() as i32;
                let key = hash_chain_bins(idx, &cur_bins);
                let cnt = *self.counts_ref.get(&key).unwrap_or(&0) as f64;
                *contrib = -((1.0 + cnt).log2() + ((dep + 1) as f64));
            }

            features.fill(-1);
            thresholds.fill(0.0);
            left.fill(-1);
            right.fill(-1);
            values.fill(0.0);

            for dep in 0..d {
                let idx = c * d + dep;
                let feat = self.fs[idx];
                let sh = self.shift_by_depth[idx];
                let dm = self.deltamax_by_depth[idx];
                let bin_val = ((proj[feat] + sh) / dm).floor();
                features[dep] = feat as i32;
                thresholds[dep] = (bin_val + 0.5) * dm - sh;
                left[dep] = if dep + 1 < d {
                    (dep + 1) as i32
                } else {
                    d as i32
                };
                right[dep] = (d + 1 + dep) as i32;
            }
            values[d] = score_contribs[d - 1];
            values[d + 1..d + 1 + d].copy_from_slice(&score_contribs[..d]);

            let view = TreeArraysView {
                features: &features,
                thresholds: &thresholds,
                left_children: &left,
                right_children: &right,
                values: &values,
                left_fractions: &left_fractions,
            };
            phi_chain.fill(0.0);
            treeshap_single_tree(&proj, &view, self.num_components, d + 2, &mut phi_chain);
            for j in 0..self.num_components {
                phi_sum[j] += phi_chain[j];
            }
        }
        let inv = 1.0 / (self.n_chains as f64);
        for v in &mut phi_sum {
            *v *= inv;
        }
        Ok((score, phi_sum))
    }
}

impl StreamingDetector for XStreamEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let mut proj = std::mem::take(&mut self.proj_scratch);
        proj.resize(self.num_components, 0.0);
        self.project_row(x, &mut proj);
        self.fit_projected(&proj);
        self.proj_scratch = proj;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let ndim = x.len();
        let temp_r;
        let r_mat: &[f64] = if self.cached_ndim == ndim {
            &self.proj_r
        } else {
            temp_r = build_streamhash_matrix(self.num_components, ndim, self.density);
            &temp_r
        };
        let mut proj = vec![0.0f64; self.num_components];
        for c in 0..self.num_components {
            proj[c] = dot_f64(&r_mat[c * ndim..(c + 1) * ndim], x);
        }
        Ok(self.score_projected(&proj))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let mut proj = std::mem::take(&mut self.proj_scratch);
        proj.resize(self.num_components, 0.0);
        self.project_row(x, &mut proj);
        let score = self.score_projected(&proj);
        self.fit_projected(&proj);
        self.proj_scratch = proj;
        Ok(score)
    }

    fn score_batch(&self, x: &[f64], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if d == 0 {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let temp_r;
        let r_mat: &[f64] = if self.cached_ndim == d {
            &self.proj_r
        } else {
            temp_r = build_streamhash_matrix(self.num_components, d, self.density);
            &temp_r
        };
        let k = self.num_components;
        const CHUNK: usize = 128;
        let mut proj_chunk = vec![0.0f64; CHUNK * k];
        let mut pos = 0usize;
        while pos < n {
            let chunk = (n - pos).min(CHUNK);
            if d >= 4 && chunk >= 4 {
                matmul_nt(
                    &x[pos * d..(pos + chunk) * d],
                    r_mat,
                    &mut proj_chunk[..chunk * k],
                    chunk,
                    d,
                    k,
                );
            } else {
                for r in 0..chunk {
                    let row = &x[(pos + r) * d..(pos + r + 1) * d];
                    for c in 0..k {
                        proj_chunk[r * k + c] = dot_f64(&r_mat[c * d..(c + 1) * d], row);
                    }
                }
            }
            for r in 0..chunk {
                out[pos + r] = self.score_projected(&proj_chunk[r * k..(r + 1) * k]);
            }
            pos += chunk;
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
        if self.cached_ndim != d {
            self.proj_r = build_streamhash_matrix(self.num_components, d, self.density);
            self.cached_ndim = d;
        }
        let k = self.num_components;
        const CHUNK: usize = 128;
        let mut proj_chunk = vec![0.0f64; CHUNK * k];
        let mut pos = 0usize;
        while pos < n {
            let chunk = (n - pos).min(CHUNK);
            if d >= 4 && chunk >= 4 {
                matmul_nt(
                    &x[pos * d..(pos + chunk) * d],
                    &self.proj_r,
                    &mut proj_chunk[..chunk * k],
                    chunk,
                    d,
                    k,
                );
            } else {
                for r in 0..chunk {
                    let row = &x[(pos + r) * d..(pos + r + 1) * d];
                    for c in 0..k {
                        proj_chunk[r * k + c] = dot_f64(&self.proj_r[c * d..(c + 1) * d], row);
                    }
                }
            }
            for r in 0..chunk {
                let pr = &proj_chunk[r * k..(r + 1) * k];
                out[pos + r] = self.score_projected(pr);
                self.fit_projected(pr);
            }
            pos += chunk;
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "XStreamEngine", module = "pysad_kernels")]
pub struct PyXStreamEngine {
    pub inner: XStreamEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyXStreamEngine {
    #[new]
    #[pyo3(signature = (num_components=100, n_chains=100, depth=15, window_size=256, seed=0, fs=None, rand_arr=None))]
    fn new(
        num_components: usize,
        n_chains: usize,
        depth: usize,
        window_size: usize,
        seed: u32,
        fs: Option<PyReadonlyArray2<'_, usize>>,
        rand_arr: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let pre = match (fs, rand_arr) {
            (Some(f), Some(r)) => Some((
                f.as_array().iter().copied().collect(),
                r.as_array().iter().copied().collect(),
            )),
            (None, None) => None,
            _ => {
                return Err(
                    KernelError::InvalidArgument("Provide both fs and rand_arr together".into())
                        .into(),
                )
            }
        };
        Ok(Self {
            inner: XStreamEngine::new(
                num_components,
                n_chains,
                depth,
                window_size,
                seed,
                pre,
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
    fn step(&self) -> usize {
        self.inner.step
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: XStreamEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = XStreamEngine::from_bytes(state)?;
        Ok(())
    }
}
