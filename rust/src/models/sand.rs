use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;

use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::matmul_nt;
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const KSHAPE_MAX_ITER: usize = 100;

#[inline]
fn znorm_slice(src: &[f64], dst: &mut [f64]) {
    let m = src.len();
    let m_f = m as f64;
    let mean = src.iter().sum::<f64>() / m_f;
    let var = src.iter().map(|&v| {
        let d = v - mean;
        d * d
    }).sum::<f64>() / m_f;
    let std = var.sqrt();
    if std <= 1e-10 * mean.abs() {
        dst.fill(0.0);
    } else {
        let inv = 1.0 / std;
        for i in 0..m {
            dst[i] = (src[i] - mean) * inv;
        }
    }
}

/// Jacobi eigensolver returning the eigenvector corresponding to the largest eigenvalue
/// of an `m x m` real symmetric matrix `mat`.
fn symmetric_largest_eigenvector(mat: &[f64], m: usize) -> Vec<f64> {
    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; m * m];
    for i in 0..m {
        v[i * m + i] = 1.0;
    }

    let max_sweeps = 60;
    for _ in 0..max_sweeps {
        let mut off_norm = 0.0;
        for p in 0..m {
            for q in (p + 1)..m {
                off_norm += a[p * m + q] * a[p * m + q];
            }
        }
        if off_norm <= 1e-24 {
            break;
        }
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p * m + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let tau = (a[q * m + q] - a[p * m + p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * m + p] -= t * apq;
                a[q * m + q] += t * apq;
                a[p * m + q] = 0.0;
                a[q * m + p] = 0.0;

                for r in 0..m {
                    if r != p && r != q {
                        let arp = a[r * m + p];
                        let arq = a[r * m + q];
                        a[r * m + p] = c * arp - s * arq;
                        a[p * m + r] = a[r * m + p];
                        a[r * m + q] = s * arp + c * arq;
                        a[q * m + r] = a[r * m + q];
                    }
                    let vrp = v[r * m + p];
                    let vrq = v[r * m + q];
                    v[r * m + p] = c * vrp - s * vrq;
                    v[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut best_k = 0usize;
    let mut best_eval = f64::NEG_INFINITY;
    for k in 0..m {
        if a[k * m + k] > best_eval {
            best_eval = a[k * m + k];
            best_k = k;
        }
    }
    (0..m).map(|r| v[r * m + best_k]).collect()
}

#[allow(clippy::too_many_arguments)]
fn sbd_batch(
    x_rows: &[f64],
    n: usize,
    m: usize,
    x_norms: &[f64],
    spectra: &[Complex<f64>],
    c: &[f64],
    fft_size: usize,
    planner: &mut RealFftPlanner<f64>,
) -> (Vec<f64>, Vec<isize>) {
    let c_norm: f64 = c.iter().map(|v| v * v).sum::<f64>().sqrt();
    if c_norm == 0.0 || n == 0 {
        return (vec![1.0; n], vec![0; n]);
    }
    let _ = x_rows;
    let r2c = planner.plan_fft_forward(fft_size);
    let c2r = planner.plan_fft_inverse(fft_size);
    let freq_len = fft_size / 2 + 1;

    let mut c_pad = vec![0.0f64; fft_size];
    c_pad[..m].copy_from_slice(c);
    let mut c_spec = vec![Complex::new(0.0, 0.0); freq_len];
    let mut scratch_fwd = r2c.make_scratch_vec();
    r2c.process_with_scratch(&mut c_pad, &mut c_spec, &mut scratch_fwd)
        .unwrap();

    let mut scratch_inv = c2r.make_scratch_vec();
    let mut prod = vec![Complex::new(0.0, 0.0); freq_len];
    let mut cc_buf = vec![0.0f64; fft_size];
    let inv_fft_n = 1.0 / (fft_size as f64);

    let mut dists = vec![0.0f64; n];
    let mut shifts = vec![0isize; n];
    for i in 0..n {
        let s_row = &spectra[i * freq_len..(i + 1) * freq_len];
        for k in 0..freq_len {
            prod[k] = c_spec[k] * s_row[k];
        }
        prod[0].im = 0.0;
        if fft_size % 2 == 0 {
            prod[freq_len - 1].im = 0.0;
        }
        c2r.process_with_scratch(&mut prod, &mut cc_buf, &mut scratch_inv)
            .unwrap();
        let den = c_norm * x_norms[i];
        if den <= 0.0 {
            dists[i] = 1.0;
            shifts[i] = 0;
            continue;
        }
        // Check shifts -(m-1) .. m-1 mapped from `[fft_size - (m-1) .. fft_size]` and `[0 .. m]`
        let mut best_pos = 0usize;
        let mut best_ncc = f64::NEG_INFINITY;
        for s_pos in 0..(2 * m - 1) {
            let raw_idx = if s_pos < m - 1 {
                fft_size - (m - 1) + s_pos
            } else {
                s_pos - (m - 1)
            };
            let ncc = (cc_buf[raw_idx] * inv_fft_n) / den;
            if ncc > best_ncc {
                best_ncc = ncc;
                best_pos = s_pos;
            }
        }
        dists[i] = 1.0 - best_ncc;
        shifts[i] = (best_pos as isize) - ((m as isize) - 1);
    }
    (dists, shifts)
}

fn build_spectra(
    x_rows: &[f64],
    n: usize,
    m: usize,
    fft_size: usize,
    planner: &mut RealFftPlanner<f64>,
) -> (Vec<f64>, Vec<Complex<f64>>) {
    let r2c = planner.plan_fft_forward(fft_size);
    let freq_len = fft_size / 2 + 1;
    let mut norms = vec![0.0f64; n];
    let mut spectra = vec![Complex::new(0.0, 0.0); n * freq_len];
    let mut pad = vec![0.0f64; fft_size];
    let mut scratch = r2c.make_scratch_vec();
    for i in 0..n {
        let row = &x_rows[i * m..(i + 1) * m];
        norms[i] = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        pad.fill(0.0);
        pad[..m].copy_from_slice(row);
        let out_slice = &mut spectra[i * freq_len..(i + 1) * freq_len];
        r2c.process_with_scratch(&mut pad, out_slice, &mut scratch)
            .unwrap();
        for c in out_slice.iter_mut() {
            c.im = -c.im; // conjugate
        }
    }
    (norms, spectra)
}

fn align_rows(x_rows: &[f64], indices: &[usize], m: usize, shifts: &[isize]) -> Vec<f64> {
    let n = indices.len();
    let mut out = vec![0.0f64; n * m];
    for (pos, &idx) in indices.iter().enumerate() {
        let sh = shifts[pos];
        let src = &x_rows[idx * m..(idx + 1) * m];
        let dst = &mut out[pos * m..(pos + 1) * m];
        for (j, slot) in dst.iter_mut().enumerate() {
            let s_idx = (j as isize) - sh;
            if s_idx >= 0 && (s_idx as usize) < m {
                *slot = src[s_idx as usize];
            }
        }
    }
    out
}

fn shape_centroid(s_mat: &[f64], aligned: &[f64], m: usize) -> Vec<f64> {
    let m_f = m as f64;
    let mut col_means = vec![0.0f64; m];
    let mut row_means = vec![0.0f64; m];
    let mut total_sum = 0.0f64;
    for r in 0..m {
        for c in 0..m {
            let v = s_mat[r * m + c];
            row_means[r] += v;
            col_means[c] += v;
            total_sum += v;
        }
    }
    for rm in &mut row_means {
        *rm /= m_f;
    }
    for cm in &mut col_means {
        *cm /= m_f;
    }
    let grand = total_sum / (m_f * m_f);
    let mut centered = vec![0.0f64; m * m];
    for r in 0..m {
        for c in 0..m {
            centered[r * m + c] = s_mat[r * m + c] - col_means[c] - row_means[r] + grand;
        }
    }
    let mut mu = symmetric_largest_eigenvector(&centered, m);
    let n_al = aligned.len() / m;
    let mut sum_plus = 0.0f64;
    let mut sum_minus = 0.0f64;
    for i in 0..n_al {
        let row = &aligned[i * m..(i + 1) * m];
        let mut dp = 0.0;
        let mut dm = 0.0;
        for j in 0..m {
            let p = row[j] + mu[j];
            let mn = row[j] - mu[j];
            dp += p * p;
            dm += mn * mn;
        }
        sum_plus += dp.sqrt();
        sum_minus += dm.sqrt();
    }
    if sum_plus < sum_minus {
        for v in &mut mu {
            *v = -*v;
        }
    }
    let mut out = vec![0.0f64; m];
    znorm_slice(&mu, &mut out);
    out
}

#[derive(Debug, Clone, Default)]
pub struct SandEngine {
    pub subsequence_length: usize,
    pub centroid_length: usize,
    pub num_clusters: usize,
    pub batch_size: usize,
    pub alpha: f64,
    pub min_weight: Option<f64>,
    buffer: Vec<f64>,
    count: usize,
    time: usize,
    centroids: Vec<f64>,  // (num_centroids, centroid_length)
    matrices: Vec<f64>,   // (num_centroids, centroid_length * centroid_length)
    distances: Vec<f64>,
    sizes: Vec<f64>,
    last: Vec<f64>,
    weights: Vec<f64>,
    /// Pre-computed z-normalized subsequence windows per centroid: (num_centroids, w_cnt, subseq_len)
    windows: Vec<f64>,
    window_sq: Vec<f64>,
    w_per_centroid: usize,
    pub mean: f64,
    pub std: f64,
    rng: Mt19937,
}

impl SandEngine {
    pub fn new(
        subsequence_length: usize,
        centroid_length: Option<usize>,
        num_clusters: usize,
        batch_size: usize,
        alpha: f64,
        min_weight: Option<f64>,
        seed: u32,
    ) -> KernelResult<Self> {
        if subsequence_length < 2 {
            return Err(KernelError::InvalidArgument(
                "subsequence_length must be >= 2".into(),
            ));
        }
        let clen = centroid_length.unwrap_or(4 * subsequence_length);
        if clen <= subsequence_length {
            return Err(KernelError::InvalidArgument(
                "centroid_length must be > subsequence_length".into(),
            ));
        }
        if num_clusters == 0 {
            return Err(KernelError::InvalidArgument("num_clusters >= 1".into()));
        }
        if batch_size < clen + num_clusters - 1 {
            return Err(KernelError::InvalidArgument("batch_size too small".into()));
        }
        if !(0.0..=1.0).contains(&alpha) {
            return Err(KernelError::InvalidArgument("alpha must be in [0, 1]".into()));
        }
        if let Some(mw) = min_weight {
            if !(0.0..1.0).contains(&mw) {
                return Err(KernelError::InvalidArgument(
                    "min_weight must be in [0, 1)".into(),
                ));
            }
        }
        let w_per_centroid = clen - subsequence_length + 1;
        Ok(Self {
            subsequence_length,
            centroid_length: clen,
            num_clusters,
            batch_size,
            alpha,
            min_weight,
            buffer: vec![0.0f64; subsequence_length - 1 + batch_size],
            count: 0,
            time: 0,
            centroids: Vec::new(),
            matrices: Vec::new(),
            distances: Vec::new(),
            sizes: Vec::new(),
            last: Vec::new(),
            weights: Vec::new(),
            windows: Vec::new(),
            window_sq: Vec::new(),
            w_per_centroid,
            mean: 0.0,
            std: 0.0,
            rng: Mt19937::from_seed(seed),
        })
    }

    fn distances_for_subseqs(&self, subseqs: &[f64], n: usize) -> Vec<f64> {
        let l = self.subsequence_length;
        let nc = self.weights.len();
        let w_cnt = self.w_per_centroid;
        let mut q = vec![0.0f64; n * l];
        let mut q_sq = vec![0.0f64; n];
        for i in 0..n {
            znorm_slice(&subseqs[i * l..(i + 1) * l], &mut q[i * l..(i + 1) * l]);
            q_sq[i] = q[i * l..(i + 1) * l].iter().map(|v| v * v).sum();
        }
        let mut out = vec![0.0f64; n];
        let mut dots = vec![0.0f64; n * w_cnt];
        for c in 0..nc {
            let weight = self.weights[c];
            let p = &self.windows[c * w_cnt * l..(c + 1) * w_cnt * l];
            let p_sq = &self.window_sq[c * w_cnt..(c + 1) * w_cnt];
            matmul_nt(&q, p, &mut dots, n, l, w_cnt);
            for i in 0..n {
                let qs = q_sq[i];
                let mut best_sq = f64::INFINITY;
                for w in 0..w_cnt {
                    let sq = (qs + p_sq[w] - 2.0 * dots[i * w_cnt + w]).max(0.0);
                    if sq < best_sq {
                        best_sq = sq;
                    }
                }
                out[i] += weight * best_sq.sqrt();
            }
        }
        out
    }

    fn rebuild_windows(&mut self) {
        let nc = self.weights.len();
        let m = self.centroid_length;
        let l = self.subsequence_length;
        let w_cnt = self.w_per_centroid;
        self.windows.resize(nc * w_cnt * l, 0.0);
        self.window_sq.resize(nc * w_cnt, 0.0);
        for c in 0..nc {
            let cent = &self.centroids[c * m..(c + 1) * m];
            for w in 0..w_cnt {
                let dst = &mut self.windows[(c * w_cnt + w) * l..(c * w_cnt + w + 1) * l];
                znorm_slice(&cent[w..w + l], dst);
                self.window_sq[c * w_cnt + w] = dst.iter().map(|v| v * v).sum();
            }
        }
    }

    fn update_batch(&mut self, batch_start_offset: usize) {
        let m = self.centroid_length;
        let n_z = self.batch_size - m + 1;
        let mut z = vec![0.0f64; n_z * m];
        for i in 0..n_z {
            znorm_slice(
                &self.buffer[batch_start_offset + i..batch_start_offset + i + m],
                &mut z[i * m..(i + 1) * m],
            );
        }

        let fft_size = 1usize << (usize::BITS - (2 * m - 1).leading_zeros());
        let mut planner = RealFftPlanner::<f64>::new();
        let (z_norms, z_spectra) = build_spectra(&z, n_z, m, fft_size, &mut planner);
        let freq_len = fft_size / 2 + 1;

        // k-Shape clustering
        let k = self.num_clusters;
        let mut labels: Vec<usize> = (0..n_z).map(|_| self.rng.randint_usize(0, k)).collect();
        let mut ks_centroids = vec![0.0f64; k * m];

        for _ in 0..KSHAPE_MAX_ITER {
            for j in 0..k {
                let indices: Vec<usize> = (0..n_z).filter(|&i| labels[i] == j).collect();
                if indices.is_empty() {
                    continue;
                }
                let mut mem_norms = Vec::with_capacity(indices.len());
                let mut mem_spec = Vec::with_capacity(indices.len() * freq_len);
                let mut mem_rows = Vec::with_capacity(indices.len() * m);
                for &idx in &indices {
                    mem_norms.push(z_norms[idx]);
                    mem_spec.extend_from_slice(&z_spectra[idx * freq_len..(idx + 1) * freq_len]);
                    mem_rows.extend_from_slice(&z[idx * m..(idx + 1) * m]);
                }
                let (_, sh) = sbd_batch(
                    &mem_rows,
                    indices.len(),
                    m,
                    &mem_norms,
                    &mem_spec,
                    &ks_centroids[j * m..(j + 1) * m],
                    fft_size,
                    &mut planner,
                );
                let aligned = align_rows(&z, &indices, m, &sh);
                let n_al = indices.len();
                let mut s_mat = vec![0.0f64; m * m];
                for r in 0..n_al {
                    let row = &aligned[r * m..(r + 1) * m];
                    for p in 0..m {
                        for q in 0..m {
                            s_mat[p * m + q] += row[p] * row[q];
                        }
                    }
                }
                let new_c = shape_centroid(&s_mat, &aligned, m);
                ks_centroids[j * m..(j + 1) * m].copy_from_slice(&new_c);
            }

            let mut dist_mat = vec![vec![0.0f64; n_z]; k];
            for j in 0..k {
                let (d_col, _) = sbd_batch(
                    &z,
                    n_z,
                    m,
                    &z_norms,
                    &z_spectra,
                    &ks_centroids[j * m..(j + 1) * m],
                    fft_size,
                    &mut planner,
                );
                dist_mat[j] = d_col;
            }
            let mut changed = false;
            for i in 0..n_z {
                let mut best_j = 0usize;
                let mut best_d = f64::INFINITY;
                for (j, d_col) in dist_mat.iter().enumerate() {
                    if d_col[i] < best_d {
                        best_d = d_col[i];
                        best_j = j;
                    }
                }
                if labels[i] != best_j {
                    labels[i] = best_j;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Merge with existing Theta
        let start = self.time - self.batch_size;
        let num_old = self.weights.len();
        let mut merges: Vec<(usize, usize, f64, f64)> = Vec::new(); // (target, count, mean_dist, latest)

        for j in 0..k {
            let indices: Vec<usize> = (0..n_z).filter(|&i| labels[i] == j).collect();
            if indices.is_empty() {
                continue;
            }
            let mut mem_norms = Vec::with_capacity(indices.len());
            let mut mem_spec = Vec::with_capacity(indices.len() * freq_len);
            let mut mem_rows = Vec::with_capacity(indices.len() * m);
            for &idx in &indices {
                mem_norms.push(z_norms[idx]);
                mem_spec.extend_from_slice(&z_spectra[idx * freq_len..(idx + 1) * freq_len]);
                mem_rows.extend_from_slice(&z[idx * m..(idx + 1) * m]);
            }
            let cent = &ks_centroids[j * m..(j + 1) * m];
            let (d_mem, sh_mem) = sbd_batch(
                &mem_rows,
                indices.len(),
                m,
                &mem_norms,
                &mem_spec,
                cent,
                fft_size,
                &mut planner,
            );
            let mean_d = d_mem.iter().sum::<f64>() / (indices.len() as f64);
            let latest = (start + *indices.last().unwrap()) as f64;

            // Match against first `num_old` centroids
            let match_idx = if num_old > 0 {
                let (c_norms, c_spec) = build_spectra(
                    &self.centroids[..num_old * m],
                    num_old,
                    m,
                    fft_size,
                    &mut planner,
                );
                let (dists, _) = sbd_batch(
                    &self.centroids[..num_old * m],
                    num_old,
                    m,
                    &c_norms,
                    &c_spec,
                    cent,
                    fft_size,
                    &mut planner,
                );
                let mut best: Option<(usize, f64)> = None;
                for ci in 0..num_old {
                    if dists[ci] < self.distances[ci]
                        && best.map_or(true, |(_, bd)| dists[ci] < bd)
                    {
                        best = Some((ci, dists[ci]));
                    }
                }
                best.map(|(ci, _)| ci)
            } else {
                None
            };

            if let Some(m_idx) = match_idx {
                let target_c = &self.centroids[m_idx * m..(m_idx + 1) * m];
                let (_, sh_al) = sbd_batch(
                    &mem_rows,
                    indices.len(),
                    m,
                    &mem_norms,
                    &mem_spec,
                    target_c,
                    fft_size,
                    &mut planner,
                );
                let aligned = align_rows(&z, &indices, m, &sh_al);
                let mat_slice = &mut self.matrices[m_idx * m * m..(m_idx + 1) * m * m];
                for r in 0..indices.len() {
                    let row = &aligned[r * m..(r + 1) * m];
                    for p in 0..m {
                        for q in 0..m {
                            mat_slice[p * m + q] += row[p] * row[q];
                        }
                    }
                }
                let updated_c = shape_centroid(mat_slice, &aligned, m);
                self.centroids[m_idx * m..(m_idx + 1) * m].copy_from_slice(&updated_c);
                merges.push((m_idx, indices.len(), mean_d, latest));
            } else {
                let aligned = align_rows(&z, &indices, m, &sh_mem);
                let mut new_mat = vec![0.0f64; m * m];
                for r in 0..indices.len() {
                    let row = &aligned[r * m..(r + 1) * m];
                    for p in 0..m {
                        for q in 0..m {
                            new_mat[p * m + q] += row[p] * row[q];
                        }
                    }
                }
                self.centroids.extend_from_slice(cent);
                self.matrices.extend_from_slice(&new_mat);
                self.distances.push(mean_d);
                self.sizes.push(indices.len() as f64);
                self.last.push(latest);
            }
        }

        for &(m_idx, cnt, d, lt) in &merges {
            let old_s = self.sizes[m_idx];
            let new_s = old_s + (cnt as f64);
            self.distances[m_idx] = (old_s * self.distances[m_idx] + (cnt as f64) * d) / new_s;
            self.sizes[m_idx] = new_s;
            if lt > self.last[m_idx] {
                self.last[m_idx] = lt;
            }
        }

        let nc = self.distances.len();
        let (all_norms, all_spec) = build_spectra(&self.centroids, nc, m, fft_size, &mut planner);
        let mut current = vec![0.0f64; nc];
        let mut cur_sum = 0.0f64;
        for c in 0..nc {
            let (ds, _) = sbd_batch(
                &self.centroids,
                nc,
                m,
                &all_norms,
                &all_spec,
                &self.centroids[c * m..(c + 1) * m],
                fft_size,
                &mut planner,
            );
            let centrality = ds.iter().sum::<f64>().max(f64::EPSILON);
            current[c] = (self.sizes[c] * self.sizes[c]) / centrality;
            cur_sum += current[c];
        }
        for v in &mut current {
            *v /= cur_sum;
        }
        let mut weights = current.clone();
        for c in 0..num_old {
            let decay = ((self.time as f64) - self.last[c] - (self.batch_size as f64)).max(1.0);
            weights[c] = (1.0 - self.alpha) * self.weights[c] + self.alpha * current[c] / decay;
        }
        let wsum: f64 = weights.iter().sum();
        for v in &mut weights {
            *v /= wsum;
        }

        if let Some(mw) = self.min_weight {
            let best_idx = weights
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
            let mut keep_c = Vec::new();
            let mut keep_m = Vec::new();
            let mut keep_d = Vec::new();
            let mut keep_s = Vec::new();
            let mut keep_l = Vec::new();
            let mut keep_w = Vec::new();
            for c in 0..nc {
                if weights[c] >= mw || c == best_idx {
                    keep_c.extend_from_slice(&self.centroids[c * m..(c + 1) * m]);
                    keep_m.extend_from_slice(&self.matrices[c * m * m..(c + 1) * m * m]);
                    keep_d.push(self.distances[c]);
                    keep_s.push(self.sizes[c]);
                    keep_l.push(self.last[c]);
                    keep_w.push(weights[c]);
                }
            }
            let kwsum: f64 = keep_w.iter().sum();
            for v in &mut keep_w {
                *v /= kwsum;
            }
            self.centroids = keep_c;
            self.matrices = keep_m;
            self.distances = keep_d;
            self.sizes = keep_s;
            self.last = keep_l;
            self.weights = keep_w;
        } else {
            self.weights = weights;
        }

        self.rebuild_windows();

        let l = self.subsequence_length;
        let n_sub = self.batch_size - l + 1;
        let mut batch_subs = Vec::with_capacity(n_sub * l);
        for i in 0..n_sub {
            batch_subs.extend_from_slice(&self.buffer[batch_start_offset + i..batch_start_offset + i + l]);
        }
        let ds = self.distances_for_subseqs(&batch_subs, n_sub);
        let d_mean = ds.iter().sum::<f64>() / (n_sub as f64);
        let d_std = (ds.iter().map(|&v| {
            let diff = v - d_mean;
            diff * diff
        }).sum::<f64>() / (n_sub as f64))
            .sqrt();
        if num_old == 0 {
            self.mean = d_mean;
            self.std = d_std;
        } else {
            self.mean = self.alpha * d_mean + (1.0 - self.alpha) * self.mean;
            self.std = self.alpha * d_std + (1.0 - self.alpha) * self.std;
        }
    }

    pub fn fit_scalar(&mut self, value: f64) {
        let l_prev = self.subsequence_length - 1;
        self.buffer[l_prev + self.count] = value;
        self.count += 1;
        self.time += 1;
        if self.count == self.batch_size {
            self.update_batch(l_prev);
            let total = self.buffer.len();
            self.buffer.copy_within(total - l_prev..total, 0);
            self.count = 0;
        }
    }

    pub fn score_scalar(&self, value: f64) -> f64 {
        if self.weights.is_empty() {
            return 0.0;
        }
        let l_prev = self.subsequence_length - 1;
        let mut sub = Vec::with_capacity(self.subsequence_length);
        sub.extend_from_slice(&self.buffer[self.count..self.count + l_prev]);
        sub.push(value);
        let d = self.distances_for_subseqs(&sub, 1)[0];
        if self.std > 0.0 {
            (d - self.mean) / self.std
        } else {
            d - self.mean
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.subsequence_length);
        w.write_usize(self.centroid_length);
        w.write_usize(self.num_clusters);
        w.write_usize(self.batch_size);
        w.write_f64(self.alpha);
        match self.min_weight {
            Some(mw) => {
                w.write_bool(true);
                w.write_f64(mw);
            }
            None => w.write_bool(false),
        }
        w.write_vec_f64(&self.buffer);
        w.write_usize(self.count);
        w.write_usize(self.time);
        w.write_vec_f64(&self.centroids);
        w.write_vec_f64(&self.matrices);
        w.write_vec_f64(&self.distances);
        w.write_vec_f64(&self.sizes);
        w.write_vec_f64(&self.last);
        w.write_vec_f64(&self.weights);
        w.write_f64(self.mean);
        w.write_f64(self.std);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Sand)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Sand)?;
        let subsequence_length = r.read_usize()?;
        let centroid_length = r.read_usize()?;
        let num_clusters = r.read_usize()?;
        let batch_size = r.read_usize()?;
        let alpha = r.read_f64()?;
        let min_weight = if r.read_bool()? { Some(r.read_f64()?) } else { None };
        let buffer = r.read_vec_f64(10_000_000)?;
        let count = r.read_usize()?;
        let time = r.read_usize()?;
        let centroids = r.read_vec_f64(50_000_000)?;
        let matrices = r.read_vec_f64(50_000_000)?;
        let distances = r.read_vec_f64(10_000_000)?;
        let sizes = r.read_vec_f64(10_000_000)?;
        let last = r.read_vec_f64(10_000_000)?;
        let weights = r.read_vec_f64(10_000_000)?;
        let mean = r.read_f64()?;
        let std = r.read_f64()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        let mut eng = Self::new(
            subsequence_length,
            Some(centroid_length),
            num_clusters,
            batch_size,
            alpha,
            min_weight,
            0,
        )?;
        eng.buffer = buffer;
        eng.count = count;
        eng.time = time;
        eng.centroids = centroids;
        eng.matrices = matrices;
        eng.distances = distances;
        eng.sizes = sizes;
        eng.last = last;
        eng.weights = weights;
        eng.mean = mean;
        eng.std = std;
        eng.rng = rng;
        eng.rebuild_windows();
        Ok(eng)
    }
}

impl StreamingDetector for SandEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SAND expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SAND expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.score_scalar(x[0]))
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if d != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SAND expects 1 feature, got {d}"
            )));
        }
        for i in 0..n {
            let v = x[i];
            out[i] = self.score_scalar(v);
            self.fit_scalar(v);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SandEngine", module = "pysad_kernels")]
pub struct PySandEngine {
    pub inner: SandEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySandEngine {
    #[new]
    #[pyo3(signature = (subsequence_length=4, centroid_length=None, num_clusters=6, batch_size=5000, alpha=0.5, min_weight=None, seed=0))]
    fn new(
        subsequence_length: usize,
        centroid_length: Option<usize>,
        num_clusters: usize,
        batch_size: usize,
        alpha: f64,
        min_weight: Option<f64>,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SandEngine::new(
                subsequence_length,
                centroid_length,
                num_clusters,
                batch_size,
                alpha,
                min_weight,
                seed,
            )?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("SAND expects 1 feature".into()).into());
        }
        self.inner.fit_scalar(arr[0]);
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("SAND expects 1 feature".into()).into());
        }
        Ok(self.inner.score_scalar(arr[0]))
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("SAND expects 1 feature".into()).into());
        }
        self.inner.fit_score_partial(&[arr[0]]).map_err(Into::into)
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
        self.inner.rng = crate::core::rng::Mt19937::from_state_slice(&keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    #[getter]
    fn num_centroids(&self) -> usize {
        self.inner.weights.len()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: SandEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SandEngine::from_bytes(state)?;
        Ok(())
    }
}
