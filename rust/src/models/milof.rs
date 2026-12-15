use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::incremental_lof::LOF_EPS;
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const MERGE_ITERATIONS: usize = 10;

#[derive(Debug, Clone, Default)]
pub struct MilofEngine {
    pub num_neighbors: usize,
    pub window_size: usize,
    pub num_summaries: usize,
    pub num_instances: usize,
    pub num_features: usize,
    next: usize,
    x_buf: Vec<f64>,          // (window_size, d)
    neighbors: Vec<usize>,    // (window_size, k) combined indices: < c => center, >= c => raw[idx - c]
    neighbor_dists: Vec<f64>, // (window_size, k)
    k_dists: Vec<f64>,        // (window_size)
    reach_dists: Vec<f64>,    // (window_size)
    centers: Vec<f64>,        // (num_centers, d)
    center_weights: Vec<f64>,
    center_k_dists: Vec<f64>,
    center_reach_dists: Vec<f64>,
    has_centers: bool,
    merge_step: usize,
    rng: Mt19937,
}

impl MilofEngine {
    pub fn new(
        num_neighbors: usize,
        window_size: usize,
        num_summaries: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        if window_size % 2 != 0 || window_size < 2 * num_neighbors + 2 {
            return Err(KernelError::InvalidArgument(
                "window_size must be even and >= 2 * num_neighbors + 2".into(),
            ));
        }
        let half = window_size / 2;
        if num_summaries < 1 || num_summaries > half {
            return Err(KernelError::InvalidArgument(
                "num_summaries must be in 1..=window_size/2".into(),
            ));
        }
        Ok(Self {
            num_neighbors,
            window_size,
            num_summaries,
            num_instances: 0,
            num_features: 0,
            next: 0,
            x_buf: Vec::new(),
            neighbors: vec![0usize; window_size * num_neighbors],
            neighbor_dists: vec![0.0f64; window_size * num_neighbors],
            k_dists: vec![0.0f64; window_size],
            reach_dists: vec![0.0f64; window_size],
            centers: Vec::new(),
            center_weights: Vec::new(),
            center_k_dists: Vec::new(),
            center_reach_dists: Vec::new(),
            has_centers: false,
            merge_step: 0,
            rng: Mt19937::from_seed(seed),
        })
    }

    #[inline]
    fn num_centers(&self) -> usize {
        if self.has_centers {
            self.num_summaries
        } else {
            0
        }
    }

    #[inline]
    fn k_dist_of(&self, combined_idx: usize) -> f64 {
        let c = self.num_centers();
        if combined_idx < c {
            self.center_k_dists[combined_idx]
        } else {
            self.k_dists[combined_idx - c]
        }
    }

    #[inline]
    fn reach_dist_of(&self, combined_idx: usize) -> f64 {
        let c = self.num_centers();
        if combined_idx < c {
            self.center_reach_dists[combined_idx]
        } else {
            self.reach_dists[combined_idx - c]
        }
    }

    fn update_neighbors(&mut self, indices: &[usize]) {
        let n = self.num_instances;
        let c = self.num_centers();
        let k = self.num_neighbors;
        let d = self.num_features;
        let total = c + n;
        let mut pairs = vec![(0.0f64, 0usize); total];
        for &slot in indices {
            let xs = &self.x_buf[slot * d..(slot + 1) * d];
            for (j, dst) in pairs.iter_mut().enumerate().take(c) {
                let cj = &self.centers[j * d..(j + 1) * d];
                *dst = (sq_dist_f64(xs, cj).sqrt(), j);
            }
            for raw_j in 0..n {
                let comb = c + raw_j;
                pairs[comb] = if raw_j == slot {
                    (f64::INFINITY, comb)
                } else {
                    (
                        sq_dist_f64(xs, &self.x_buf[raw_j * d..(raw_j + 1) * d]).sqrt(),
                        comb,
                    )
                };
            }
            pairs.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            let mut max_d = 0.0f64;
            for t in 0..k {
                let (dv, comb) = pairs[t];
                self.neighbors[slot * k + t] = comb;
                self.neighbor_dists[slot * k + t] = dv;
                if dv > max_d {
                    max_d = dv;
                }
            }
            self.k_dists[slot] = max_d;
        }
    }

    fn update_reach_dists(&mut self, indices: &[usize]) {
        let k = self.num_neighbors;
        for &slot in indices {
            let mut sum = 0.0f64;
            for t in 0..k {
                let comb = self.neighbors[slot * k + t];
                let kd = self.k_dist_of(comb);
                let nd = self.neighbor_dists[slot * k + t];
                sum += if kd > nd { kd } else { nd };
            }
            self.reach_dists[slot] = sum / (k as f64);
        }
    }

    fn reverse_neighbors(&self, updated: &[usize]) -> Vec<usize> {
        let c = self.num_centers();
        let k = self.num_neighbors;
        let mut set = updated.to_vec();
        for &u in updated {
            let target = c + u;
            for t in 0..k {
                let comb = self.neighbors[u * k + t];
                if comb >= c {
                    let q = comb - c;
                    let q_nbs = &self.neighbors[q * k..(q + 1) * k];
                    if q_nbs.contains(&target) {
                        set.push(q);
                    }
                }
            }
        }
        set.sort_unstable();
        set.dedup();
        set
    }

    fn insert_slot(&mut self, p: usize) {
        let n = self.num_instances;
        let c = self.num_centers();
        let k = self.num_neighbors;
        let d = self.num_features;
        let xp = self.x_buf[p * d..(p + 1) * d].to_vec();
        let total = c + n;
        let mut pairs = Vec::with_capacity(total);
        for j in 0..c {
            let cj = &self.centers[j * d..(j + 1) * d];
            pairs.push((sq_dist_f64(&xp, cj).sqrt(), j));
        }
        let mut updated = Vec::new();
        for raw_j in 0..n {
            let comb = c + raw_j;
            if raw_j == p {
                pairs.push((f64::INFINITY, comb));
                continue;
            }
            let dist = sq_dist_f64(&xp, &self.x_buf[raw_j * d..(raw_j + 1) * d]).sqrt();
            pairs.push((dist, comb));
            if dist < self.k_dists[raw_j] {
                let nbs_d = &mut self.neighbor_dists[raw_j * k..(raw_j + 1) * k];
                let mut far_t = 0usize;
                let mut far_d = nbs_d[0];
                for (t, &dv) in nbs_d.iter().enumerate().skip(1) {
                    if dv > far_d {
                        far_d = dv;
                        far_t = t;
                    }
                }
                self.neighbors[raw_j * k + far_t] = c + p;
                nbs_d[far_t] = dist;
                let mut new_max = 0.0f64;
                for &v in nbs_d.iter() {
                    if v > new_max {
                        new_max = v;
                    }
                }
                self.k_dists[raw_j] = new_max;
                updated.push(raw_j);
            }
        }
        pairs.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        let mut p_max = 0.0f64;
        for t in 0..k {
            let (dv, comb) = pairs[t];
            self.neighbors[p * k + t] = comb;
            self.neighbor_dists[p * k + t] = dv;
            if dv > p_max {
                p_max = dv;
            }
        }
        self.k_dists[p] = p_max;
        let mut to_update = self.reverse_neighbors(&updated);
        to_update.push(p);
        to_update.sort_unstable();
        to_update.dedup();
        self.update_reach_dists(&to_update);
    }

    pub fn fit_insert_only(&mut self, x: &[f64]) -> KernelResult<bool> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_instances == 0 && self.num_features == 0 {
            self.num_features = d;
            self.x_buf = vec![0.0f64; self.window_size * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let p = self.next;
        self.x_buf[p * d..(p + 1) * d].copy_from_slice(x);
        self.next = (p + 1) % self.window_size;
        self.num_instances += 1;
        let n = self.num_instances;
        let k = self.num_neighbors;
        let c = self.num_centers();
        if n + c == k + 1 {
            let all: Vec<usize> = (0..n).collect();
            self.update_neighbors(&all);
            self.update_reach_dists(&all);
        } else if n + c > k + 1 {
            self.insert_slot(p);
        }
        Ok(n == self.window_size)
    }

    pub fn old_half_means(&self) -> (f64, f64) {
        let half = self.window_size / 2;
        let mut k_sum = 0.0f64;
        let mut r_sum = 0.0f64;
        for i in 0..half {
            k_sum += self.k_dists[i];
            r_sum += self.reach_dists[i];
        }
        (k_sum / (half as f64), r_sum / (half as f64))
    }

    pub fn apply_summary(
        &mut self,
        centers: &[f64],
        weights: &[f64],
        k_dists: &[f64],
        reach_dists: &[f64],
    ) -> KernelResult<()> {
        let num = self.num_summaries;
        let d = self.num_features;
        if centers.len() != num * d
            || weights.len() != num
            || k_dists.len() != num
            || reach_dists.len() != num
        {
            return Err(KernelError::ShapeMismatch(
                "Invalid MiLOF summary dimensions".into(),
            ));
        }
        let (merged, nw, nk, nr) = if self.merge_step > 0 && self.has_centers {
            let mut points = Vec::with_capacity(2 * num * d);
            points.extend_from_slice(centers);
            points.extend_from_slice(&self.centers);
            let mut w_all = Vec::with_capacity(2 * num);
            w_all.extend_from_slice(weights);
            w_all.extend_from_slice(&self.center_weights);
            let mut k_all = Vec::with_capacity(2 * num);
            k_all.extend_from_slice(k_dists);
            k_all.extend_from_slice(&self.center_k_dists);
            let mut r_all = Vec::with_capacity(2 * num);
            r_all.extend_from_slice(reach_dists);
            r_all.extend_from_slice(&self.center_reach_dists);

            let mut merged = centers.to_vec();
            let total_pts = 2 * num;
            let mut assign = vec![0usize; total_pts];
            for _ in 0..MERGE_ITERATIONS {
                for i in 0..total_pts {
                    let pt = &points[i * d..(i + 1) * d];
                    let mut best = 0usize;
                    let mut best_d = f64::INFINITY;
                    for j in 0..num {
                        let dv = sq_dist_f64(pt, &merged[j * d..(j + 1) * d]).sqrt();
                        if dv < best_d {
                            best_d = dv;
                            best = j;
                        }
                    }
                    assign[i] = best;
                }
                for j in 0..num {
                    let mut wsum = 0.0f64;
                    let mut acc = vec![0.0f64; d];
                    for i in 0..total_pts {
                        if assign[i] == j && w_all[i] > 0.0 {
                            let wi = w_all[i];
                            wsum += wi;
                            for f in 0..d {
                                acc[f] += points[i * d + f] * wi;
                            }
                        }
                    }
                    if wsum > 0.0 {
                        for f in 0..d {
                            merged[j * d + f] = acc[f] / wsum;
                        }
                    }
                }
            }
            for i in 0..total_pts {
                let pt = &points[i * d..(i + 1) * d];
                let mut best = 0usize;
                let mut best_d = f64::INFINITY;
                for j in 0..num {
                    let dv = sq_dist_f64(pt, &merged[j * d..(j + 1) * d]).sqrt();
                    if dv < best_d {
                        best_d = dv;
                        best = j;
                    }
                }
                assign[i] = best;
            }
            let mut new_w = vec![0.0f64; num];
            let mut new_k = vec![0.0f64; num];
            let mut new_r = vec![0.0f64; num];
            for j in 0..num {
                let mut wsum = 0.0f64;
                let mut ksum = 0.0f64;
                let mut inv_rsum = 0.0f64;
                let mut any = false;
                for i in 0..total_pts {
                    if assign[i] == j && w_all[i] > 0.0 {
                        any = true;
                        let wi = w_all[i];
                        wsum += wi;
                        ksum += wi * k_all[i];
                        inv_rsum += wi / r_all[i];
                    }
                }
                if any {
                    new_w[j] = wsum;
                    new_k[j] = ksum / wsum;
                    new_r[j] = if inv_rsum == 0.0 {
                        f64::INFINITY
                    } else {
                        wsum / inv_rsum
                    };
                } else {
                    new_w[j] = weights[j];
                    new_k[j] = k_dists[j];
                    new_r[j] = reach_dists[j];
                }
            }
            (merged, new_w, new_k, new_r)
        } else {
            (
                centers.to_vec(),
                weights.to_vec(),
                k_dists.to_vec(),
                reach_dists.to_vec(),
            )
        };

        let half = self.window_size / 2;
        let new_len = half * d;
        self.x_buf.copy_within(new_len..self.window_size * d, 0);
        self.num_instances = half;
        self.next = half;
        self.centers = merged;
        self.center_weights = nw;
        self.center_k_dists = nk;
        self.center_reach_dists = nr;
        self.has_centers = true;
        self.merge_step += 1;

        let all: Vec<usize> = (0..half).collect();
        self.update_neighbors(&all);
        self.update_reach_dists(&all);
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_neighbors);
        w.write_usize(self.window_size);
        w.write_usize(self.num_summaries);
        w.write_usize(self.num_instances);
        w.write_usize(self.num_features);
        w.write_usize(self.next);
        w.write_vec_f64(&self.x_buf);
        w.write_vec_usize(&self.neighbors);
        w.write_vec_f64(&self.neighbor_dists);
        w.write_vec_f64(&self.k_dists);
        w.write_vec_f64(&self.reach_dists);
        w.write_vec_f64(&self.centers);
        w.write_vec_f64(&self.center_weights);
        w.write_vec_f64(&self.center_k_dists);
        w.write_vec_f64(&self.center_reach_dists);
        w.write_bool(self.has_centers);
        w.write_usize(self.merge_step);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Milof)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Milof)?;
        let num_neighbors = r.read_usize()?;
        let window_size = r.read_usize()?;
        let num_summaries = r.read_usize()?;
        let num_instances = r.read_usize()?;
        let num_features = r.read_usize()?;
        let next = r.read_usize()?;
        let x_buf = r.read_vec_f64(100_000_000)?;
        let neighbors = r.read_vec_usize(100_000_000)?;
        let neighbor_dists = r.read_vec_f64(100_000_000)?;
        let k_dists = r.read_vec_f64(10_000_000)?;
        let reach_dists = r.read_vec_f64(10_000_000)?;
        let centers = r.read_vec_f64(10_000_000)?;
        let center_weights = r.read_vec_f64(1_000_000)?;
        let center_k_dists = r.read_vec_f64(1_000_000)?;
        let center_reach_dists = r.read_vec_f64(1_000_000)?;
        let has_centers = r.read_bool()?;
        let merge_step = r.read_usize()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            num_neighbors,
            window_size,
            num_summaries,
            num_instances,
            num_features,
            next,
            x_buf,
            neighbors,
            neighbor_dists,
            k_dists,
            reach_dists,
            centers,
            center_weights,
            center_k_dists,
            center_reach_dists,
            has_centers,
            merge_step,
            rng,
        })
    }
}

impl StreamingDetector for MilofEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        let full = self.fit_insert_only(x)?;
        if full {
            // Native Mt19937-seeded multi-restart k-means++ summary (10 restarts, 30 max Lloyd iters)
            let half = self.window_size / 2;
            let d = self.num_features;
            let ns = self.num_summaries;
            let pts = &self.x_buf[..half * d];

            let mut best_inertia = f64::INFINITY;
            let mut best_centers = vec![0.0f64; ns * d];
            let mut best_labels = vec![0usize; half];

            let mut centers = vec![0.0f64; ns * d];
            let mut min_sq = vec![0.0f64; half];
            let mut labels = vec![0usize; half];
            let mut counts = vec![0usize; ns];
            let mut sums = vec![0.0f64; ns * d];

            for _restart in 0..10 {
                // k-means++ initialization
                let c0 = self.rng.randint_usize(0, half);
                centers[..d].copy_from_slice(&pts[c0 * d..(c0 + 1) * d]);
                for i in 0..half {
                    min_sq[i] = sq_dist_f64(&pts[i * d..(i + 1) * d], &centers[..d]);
                }
                for c in 1..ns {
                    let total: f64 = min_sq.iter().sum();
                    let chosen = if total <= 0.0 || !total.is_finite() {
                        self.rng.randint_usize(0, half)
                    } else {
                        let target = self.rng.uniform(0.0, total);
                        let mut acc = 0.0f64;
                        let mut picked = half - 1;
                        for (i, &w) in min_sq.iter().enumerate() {
                            acc += w;
                            if acc >= target {
                                picked = i;
                                break;
                            }
                        }
                        picked
                    };
                    let new_c = &mut centers[c * d..(c + 1) * d];
                    new_c.copy_from_slice(&pts[chosen * d..(chosen + 1) * d]);
                    for i in 0..half {
                        let dv = sq_dist_f64(&pts[i * d..(i + 1) * d], new_c);
                        if dv < min_sq[i] {
                            min_sq[i] = dv;
                        }
                    }
                }

                // Lloyd refinement with early convergence break
                let mut cur_inertia = f64::INFINITY;
                for _iter in 0..30 {
                    let mut changed = false;
                    let mut inertia = 0.0f64;
                    counts.fill(0);
                    sums.fill(0.0);
                    for i in 0..half {
                        let pt = &pts[i * d..(i + 1) * d];
                        let mut best = 0usize;
                        let mut best_d = sq_dist_f64(pt, &centers[..d]);
                        for j in 1..ns {
                            let dv = sq_dist_f64(pt, &centers[j * d..(j + 1) * d]);
                            if dv < best_d {
                                best_d = dv;
                                best = j;
                            }
                        }
                        if labels[i] != best {
                            labels[i] = best;
                            changed = true;
                        }
                        inertia += best_d;
                        counts[best] += 1;
                        let sum_slice = &mut sums[best * d..(best + 1) * d];
                        for (dst, &val) in sum_slice.iter_mut().zip(pt.iter()) {
                            *dst += val;
                        }
                    }
                    cur_inertia = inertia;
                    for j in 0..ns {
                        let cnt = counts[j];
                        if cnt > 0 {
                            let inv = 1.0 / (cnt as f64);
                            let dst = &mut centers[j * d..(j + 1) * d];
                            let src = &sums[j * d..(j + 1) * d];
                            for (c_val, &s_val) in dst.iter_mut().zip(src.iter()) {
                                *c_val = s_val * inv;
                            }
                        }
                    }
                    if !changed && _iter > 0 {
                        break;
                    }
                }
                if cur_inertia < best_inertia {
                    best_inertia = cur_inertia;
                    best_centers.copy_from_slice(&centers);
                    best_labels.copy_from_slice(&labels);
                }
            }

            let (fb_k, fb_r) = self.old_half_means();
            let mut weights = vec![0.0f64; ns];
            let mut kd = vec![0.0f64; ns];
            let mut rd = vec![0.0f64; ns];
            for j in 0..ns {
                let mut cnt = 0usize;
                let mut ks = 0.0f64;
                let mut ir = 0.0f64;
                for i in 0..half {
                    if best_labels[i] == j {
                        cnt += 1;
                        ks += self.k_dists[i];
                        ir += 1.0 / self.reach_dists[i];
                    }
                }
                weights[j] = cnt as f64;
                if cnt > 0 {
                    kd[j] = ks / (cnt as f64);
                    rd[j] = if ir == 0.0 { f64::INFINITY } else { (cnt as f64) / ir };
                } else {
                    kd[j] = fb_k;
                    rd[j] = fb_r;
                }
            }
            self.apply_summary(&best_centers, &weights, &kd, &rd)?;
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let n = self.num_instances;
        let c = self.num_centers();
        let k = self.num_neighbors;
        if n + c <= k {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let mut pairs: Vec<(f64, usize)> = Vec::with_capacity(c + n);
        for j in 0..c {
            pairs.push((sq_dist_f64(x, &self.centers[j * d..(j + 1) * d]).sqrt(), j));
        }
        for i in 0..n {
            pairs.push((sq_dist_f64(x, &self.x_buf[i * d..(i + 1) * d]).sqrt(), c + i));
        }
        pairs.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));

        let mut reach_sum = 0.0f64;
        let mut max_nb_reach = 0.0f64;
        for &(dist, comb) in &pairs[..k] {
            let kd = self.k_dist_of(comb);
            reach_sum += if kd > dist { kd } else { dist };
            let r = self.reach_dist_of(comb);
            if r > max_nb_reach {
                max_nb_reach = r;
            }
        }
        let reach = reach_sum / (k as f64);
        let largest = reach.max(max_nb_reach);
        let floor = if largest > 0.0 { LOF_EPS * largest } else { 1.0 };
        let mut inv_mean = 0.0f64;
        for &(_, comb) in &pairs[..k] {
            inv_mean += 1.0 / (self.reach_dist_of(comb) + floor);
        }
        inv_mean /= k as f64;
        Ok((reach + floor) * inv_mean)
    }
}

#[cfg(feature = "python")]
type OldHalfBatch<'py> = (
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

#[cfg(feature = "python")]
type MilofChunk<'py> = (Bound<'py, PyArray1<f64>>, usize, bool);

#[cfg(feature = "python")]
#[pyclass(name = "MilofEngine", module = "pysad_kernels")]
pub struct PyMilofEngine {
    pub inner: MilofEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMilofEngine {
    #[new]
    #[pyo3(signature = (num_neighbors=10, window_size=1000, num_summaries=10, seed=0))]
    fn new(
        num_neighbors: usize,
        window_size: usize,
        num_summaries: usize,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: MilofEngine::new(num_neighbors, window_size, num_summaries, seed)?,
        })
    }

    fn fit_insert_only(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<bool> {
        let arr = x.as_array();
        let full = if let Some(sl) = arr.as_slice() {
            crate::models::ensure_no_nan(sl, "MiLOF")?;
            self.inner.fit_insert_only(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            crate::models::ensure_no_nan(&v, "MiLOF")?;
            self.inner.fit_insert_only(&v)?
        };
        Ok(full)
    }

    fn extract_old_half<'py>(&self, py: Python<'py>) -> PyResult<OldHalfBatch<'py>> {
        let half = self.inner.window_size / 2;
        let d = self.inner.num_features;
        let old = PyArray1::from_slice(py, &self.inner.x_buf[..half * d]).reshape([half, d])?;
        let kd = PyArray1::from_slice(py, &self.inner.k_dists[..half]);
        let rd = PyArray1::from_slice(py, &self.inner.reach_dists[..half]);
        Ok((old, kd, rd))
    }

    fn apply_summary(
        &mut self,
        centers: PyReadonlyArray2<'_, f64>,
        weights: PyReadonlyArray1<'_, f64>,
        k_dists: PyReadonlyArray1<'_, f64>,
        reach_dists: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        let c: Vec<f64> = centers.as_array().iter().copied().collect();
        let w: Vec<f64> = weights.as_array().iter().copied().collect();
        let kd: Vec<f64> = k_dists.as_array().iter().copied().collect();
        let rd: Vec<f64> = reach_dists.as_array().iter().copied().collect();
        self.inner.apply_summary(&c, &w, &kd, &rd).map_err(Into::into)
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "MiLOF")
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "MiLOF")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "MiLOF")
    }

    fn fit_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let slice = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        py.detach(|| self.inner.fit_batch(slice, n, d))?;
        Ok(())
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

    fn fit_score_until_full<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
        start: usize,
    ) -> PyResult<MilofChunk<'py>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        if start > n {
            return Err(KernelError::InvalidArgument("start out of range".into()).into());
        }
        let owned;
        let slice = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let (out, next_idx, hit_full) = py.detach(|| -> KernelResult<(Vec<f64>, usize, bool)> {
            let mut out = Vec::with_capacity(n - start);
            let mut i = start;
            let mut full = false;
            while i < n {
                let row = &slice[i * d..(i + 1) * d];
                out.push(self.inner.score_partial(row)?);
                full = self.inner.fit_insert_only(row)?;
                i += 1;
                if full {
                    break;
                }
            }
            Ok((out, i, full))
        })?;
        Ok((out.into_pyarray(py), next_idx, hit_full))
    }

    #[getter]
    fn num_instances(&self) -> usize {
        self.inner.num_instances
    }

    #[getter]
    fn merge_step(&self) -> usize {
        self.inner.merge_step
    }

    #[getter]
    fn centers<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        if !self.inner.has_centers {
            return Ok(None);
        }
        let d = self.inner.num_features;
        let arr = PyArray1::from_slice(py, &self.inner.centers)
            .reshape([self.inner.num_summaries, d])?;
        Ok(Some(arr))
    }

    #[getter]
    fn center_weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        if !self.inner.has_centers {
            return None;
        }
        Some(PyArray1::from_slice(py, &self.inner.center_weights))
    }

    #[getter]
    fn center_k_dists<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        if !self.inner.has_centers {
            return None;
        }
        Some(PyArray1::from_slice(py, &self.inner.center_k_dists))
    }

    #[getter]
    fn center_reach_dists<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        if !self.inner.has_centers {
            return None;
        }
        Some(PyArray1::from_slice(py, &self.inner.center_reach_dists))
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: MilofEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = MilofEngine::from_bytes(state)?;
        Ok(())
    }
}
