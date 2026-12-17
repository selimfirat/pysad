//! Fast SIMD/unrolled dense vector, matrix, pairwise-distance, and banded LDL kernels.

#[inline]
pub fn has_non_finite(xs: &[f64]) -> bool {
    xs.iter().any(|v| !v.is_finite())
}

#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") && a.len() >= 8 {
            // SAFETY: lengths checked equal; NEON loads aligned/unaligned via vld1q_f64 safely.
            unsafe {
                return dot_f64_neon(a, b);
            }
        }
    }
    dot_f64_scalar(a, b)
}

#[inline]
fn dot_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        total += a[i] * b[i];
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f64_neon(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = vdupq_n_f64(0.0);
    let mut acc1 = vdupq_n_f64(0.0);
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 4 <= n {
        let va0 = vld1q_f64(pa.add(i));
        let vb0 = vld1q_f64(pb.add(i));
        let va1 = vld1q_f64(pa.add(i + 2));
        let vb1 = vld1q_f64(pb.add(i + 2));
        acc0 = vfmaq_f64(acc0, va0, vb0);
        acc1 = vfmaq_f64(acc1, va1, vb1);
        i += 4;
    }
    let sum2 = vaddq_f64(acc0, acc1);
    let mut total = vgetq_lane_f64(sum2, 0) + vgetq_lane_f64(sum2, 1);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[inline]
pub fn sq_dist_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") && a.len() >= 4 {
            unsafe {
                return sq_dist_f64_neon(a, b);
            }
        }
    }
    let n = a.len();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        let d0 = a[base] - b[base];
        let d1 = a[base + 1] - b[base + 1];
        let d2 = a[base + 2] - b[base + 2];
        let d3 = a[base + 3] - b[base + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        let d = a[i] - b[i];
        total += d * d;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sq_dist_f64_neon(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = vdupq_n_f64(0.0);
    let mut acc1 = vdupq_n_f64(0.0);
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 4 <= n {
        let d0 = vsubq_f64(vld1q_f64(pa.add(i)), vld1q_f64(pb.add(i)));
        let d1 = vsubq_f64(vld1q_f64(pa.add(i + 2)), vld1q_f64(pb.add(i + 2)));
        acc0 = vfmaq_f64(acc0, d0, d0);
        acc1 = vfmaq_f64(acc1, d1, d1);
        i += 4;
    }
    let sum2 = vaddq_f64(acc0, acc1);
    let mut total = vgetq_lane_f64(sum2, 0) + vgetq_lane_f64(sum2, 1);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }
    total
}

#[cfg(all(feature = "accelerate", target_os = "macos"))]
extern "C" {
    fn cblas_dgemm(
        order: i32,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
}

/// Computes C (m x n) = A (m x k) * B^T (k x n), all row-major.
pub fn matmul_nt(a: &[f64], b: &[f64], out: &mut [f64], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(out.len(), m * n);
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    if m == 1 {
        let a_row = &a[..k];
        for j in 0..n {
            out[j] = dot_f64(a_row, &b[j * k..(j + 1) * k]);
        }
        return;
    }
    #[cfg(all(feature = "accelerate", target_os = "macos"))]
    {
        if m.saturating_mul(k).saturating_mul(n) >= 4096
            && m <= i32::MAX as usize
            && n <= i32::MAX as usize
            && k <= i32::MAX as usize
        {
            unsafe {
                cblas_dgemm(
                    101, // CblasRowMajor
                    111, // CblasNoTrans
                    112, // CblasTrans
                    m as i32,
                    n as i32,
                    k as i32,
                    1.0,
                    a.as_ptr(),
                    k as i32,
                    b.as_ptr(),
                    k as i32,
                    0.0,
                    out.as_mut_ptr(),
                    n as i32,
                );
            }
            return;
        }
    }
    unsafe {
        matrixmultiply::dgemm(
            m,
            k,
            n,
            1.0,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            1,
            k as isize,
            0.0,
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

/// Counts rows in flat row-major `pts` (len `count * dim`) whose Euclidean distance
/// to `x` (len `dim`) is `<= radius` (avoiding `sqrt` except at floating-point boundary ties).
#[inline]
pub fn count_within_radius(pts: &[f64], count: usize, dim: usize, x: &[f64], radius: f64) -> usize {
    let radius_sq = radius * radius;
    let boundary_slack = radius_sq * (4.0 * f64::EPSILON) + f64::MIN_POSITIVE;
    let mut inside = 0usize;
    if dim == 1 {
        let x0 = x[0];
        for &p0 in &pts[..count] {
            let d = p0 - x0;
            if d.abs() <= radius {
                inside += 1;
            }
        }
        return inside;
    }
    for i in 0..count {
        let row = &pts[i * dim..(i + 1) * dim];
        let sq = sq_dist_f64(row, x);
        if sq <= radius_sq || (sq - radius_sq <= boundary_slack && sq.sqrt() <= radius) {
            inside += 1;
        }
    }
    inside
}

/// Solves symmetric banded linear system A x = b in-place for n=10 using Doolittle LDL^T
/// (matching OneShotSTL / JointSTL `solve_ldl`).
pub fn solve_ldl_10(a: &[[f64; 10]; 10], b: &[f64; 10]) -> [f64; 10] {
    let mut l = [[0.0f64; 10]; 10];
    let mut d = [0.0f64; 10];
    for i in 0..10 {
        l[i][i] = 1.0;
        let k_start = i.saturating_sub(4);
        for j in k_start..i {
            let mut v = a[i][j];
            for k in j.saturating_sub(4)..j {
                v -= l[i][k] * l[j][k] * d[k];
            }
            l[i][j] = v / d[j];
        }
        let mut diag = a[i][i];
        for k in k_start..i {
            let v = l[i][k];
            diag -= v * v * d[k];
        }
        d[i] = diag;
    }

    let mut y = [0.0f64; 10];
    for i in 0..10 {
        let mut val = b[i];
        let j_start = i.saturating_sub(4);
        for j in j_start..i {
            val -= l[i][j] * y[j];
        }
        y[i] = val;
    }

    let mut x = [0.0f64; 10];
    for i_rev in 0..10 {
        let i = 9 - i_rev;
        let mut val = y[i] / d[i];
        let j_end = (i + 5).min(10);
        for j in (i + 1)..j_end {
            val -= l[j][i] * x[j];
        }
        x[i] = val;
    }
    x
}

/// Dense Gaussian elimination with partial pivoting for small matrices (`d x d` covariance inverse).
pub fn invert_matrix(mat: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut aug = vec![0.0f64; d * 2 * d];
    for i in 0..d {
        for j in 0..d {
            aug[i * 2 * d + j] = mat[i * d + j];
        }
        aug[i * 2 * d + d + i] = 1.0;
    }

    for col in 0..d {
        let mut pivot_row = col;
        let mut best_abs = aug[col * 2 * d + col].abs();
        for r in (col + 1)..d {
            let v = aug[r * 2 * d + col].abs();
            if v > best_abs {
                best_abs = v;
                pivot_row = r;
            }
        }
        if best_abs <= 1e-15 || !best_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            for c in 0..(2 * d) {
                aug.swap(col * 2 * d + c, pivot_row * 2 * d + c);
            }
        }
        let inv_piv = 1.0 / aug[col * 2 * d + col];
        for c in col..(2 * d) {
            aug[col * 2 * d + c] *= inv_piv;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let factor = aug[r * 2 * d + col];
            if factor != 0.0 {
                for c in col..(2 * d) {
                    let v = aug[col * 2 * d + c];
                    aug[r * 2 * d + c] -= factor * v;
                }
            }
        }
    }

    let mut inv = vec![0.0f64; d * d];
    for i in 0..d {
        inv[i * d..(i + 1) * d].copy_from_slice(&aug[i * 2 * d + d..i * 2 * d + 2 * d]);
    }
    Some(inv)
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") && a.len() >= 8 {
            unsafe {
                return dot_f32_neon(a, b);
            }
        }
    }
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        total += a[i] * b[i];
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 8 <= n {
        let va0 = vld1q_f32(pa.add(i));
        let vb0 = vld1q_f32(pb.add(i));
        let va1 = vld1q_f32(pa.add(i + 4));
        let vb1 = vld1q_f32(pb.add(i + 4));
        acc0 = vfmaq_f32(acc0, va0, vb0);
        acc1 = vfmaq_f32(acc1, va1, vb1);
        i += 8;
    }
    let sum4 = vaddq_f32(acc0, acc1);
    let mut total = vaddvq_f32(sum4);
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

#[inline]
pub fn sq_dist_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") && a.len() >= 4 {
            unsafe {
                return sq_dist_f32_neon(a, b);
            }
        }
    }
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let base = i * 4;
        let d0 = a[base] - b[base];
        let d1 = a[base + 1] - b[base + 1];
        let d2 = a[base + 2] - b[base + 2];
        let d3 = a[base + 3] - b[base + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        let d = a[i] - b[i];
        total += d * d;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sq_dist_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    while i + 8 <= n {
        let d0 = vsubq_f32(vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        let d1 = vsubq_f32(vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
        i += 8;
    }
    let sum4 = vaddq_f32(acc0, acc1);
    let mut total = vaddvq_f32(sum4);
    while i < n {
        let d = *pa.add(i) - *pb.add(i);
        total += d * d;
        i += 1;
    }
    total
}

/// Minimum-norm least-squares solution to a symmetric linear system `A x = b` (`A` is `n x n` row-major),
/// matching `numpy.linalg.lstsq(A, b, rcond=None)[0]` via symmetric Jacobi eigendecomposition.
pub fn solve_symmetric_lstsq(mat: &[f64], rhs: &[f64], n: usize) -> Vec<f64> {
    debug_assert_eq!(mat.len(), n * n);
    debug_assert_eq!(rhs.len(), n);
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![if mat[0] == 0.0 { 0.0 } else { rhs[0] / mat[0] }];
    }

    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..64 {
        let mut max_off = 0.0f64;
        for p in 0..(n - 1) {
            for q in (p + 1)..n {
                let apq = a[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        let mut diag_scale = 0.0f64;
        for i in 0..n {
            diag_scale = diag_scale.max(a[i * n + i].abs());
        }
        if max_off <= 1e-15 * diag_scale.max(1e-300) {
            break;
        }

        for p in 0..(n - 1) {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-16 * diag_scale.max(1e-300) {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let new_rp = c * arp - s * arq;
                    let new_rq = s * arp + c * arq;
                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp;
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq;
                }

                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut max_ev = 0.0f64;
    for i in 0..n {
        max_ev = max_ev.max(a[i * n + i].abs());
    }
    let cutoff = (n as f64) * f64::EPSILON * max_ev;
    let mut out = vec![0.0f64; n];
    if max_ev == 0.0 {
        return out;
    }

    for k in 0..n {
        let lam = a[k * n + k];
        if lam.abs() <= cutoff {
            continue;
        }
        let mut q_dot_b = 0.0f64;
        for (r, &b_r) in rhs.iter().enumerate() {
            q_dot_b += v[r * n + k] * b_r;
        }
        let scale = q_dot_b / lam;
        for (r, slot) in out.iter_mut().enumerate() {
            *slot += scale * v[r * n + k];
        }
    }
    out
}

/// Dense Gaussian elimination with partial pivoting for small `n x n` linear systems `A x = b`.
pub fn solve_linear_system(mat: &[f64], rhs: &[f64], n: usize) -> Option<Vec<f64>> {
    debug_assert_eq!(mat.len(), n * n);
    debug_assert_eq!(rhs.len(), n);
    if n == 0 {
        return Some(Vec::new());
    }
    let mut aug = vec![0.0f64; n * (n + 1)];
    for i in 0..n {
        aug[i * (n + 1)..i * (n + 1) + n].copy_from_slice(&mat[i * n..(i + 1) * n]);
        aug[i * (n + 1) + n] = rhs[i];
    }

    let stride = n + 1;
    for col in 0..n {
        let mut pivot_row = col;
        let mut best_abs = aug[col * stride + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * stride + col].abs();
            if v > best_abs {
                best_abs = v;
                pivot_row = r;
            }
        }
        if best_abs <= 1e-15 || !best_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            for c in col..stride {
                aug.swap(col * stride + c, pivot_row * stride + c);
            }
        }
        let inv_piv = 1.0 / aug[col * stride + col];
        for c in col..stride {
            aug[col * stride + c] *= inv_piv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * stride + col];
            if factor != 0.0 {
                for c in col..stride {
                    let v = aug[col * stride + c];
                    aug[r * stride + c] -= factor * v;
                }
            }
        }
    }

    Some((0..n).map(|i| aug[i * stride + n]).collect())
}

fn thin_svd_tall(a_row_major: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    debug_assert!(m >= n && n > 0);
    let mut w = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            w[c * m + r] = a_row_major[r * n + c];
        }
    }
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    for _sweep in 0..64 {
        let mut converged = true;
        for p in 0..(n.saturating_sub(1)) {
            for q in (p + 1)..n {
                let wp = &w[p * m..(p + 1) * m];
                let wq = &w[q * m..(q + 1) * m];
                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = 0.0f64;
                for (&a_i, &b_i) in wp.iter().zip(wq.iter()) {
                    alpha += a_i * a_i;
                    beta += b_i * b_i;
                    gamma += a_i * b_i;
                }
                let tol = 1e-15 * (alpha * beta).sqrt();
                if gamma.abs() <= tol {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for i in 0..m {
                    let wpi = w[p * m + i];
                    let wqi = w[q * m + i];
                    w[p * m + i] = c * wpi - s * wqi;
                    w[q * m + i] = s * wpi + c * wqi;
                }
                for i in 0..n {
                    let vpi = v[p * n + i];
                    let vqi = v[q * n + i];
                    v[p * n + i] = c * vpi - s * vqi;
                    v[q * n + i] = s * vpi + c * vqi;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut norms: Vec<(usize, f64)> = (0..n)
        .map(|col| {
            let col_slice = &w[col * m..(col + 1) * m];
            let sq = col_slice.iter().map(|&x| x * x).sum::<f64>();
            (col, sq.sqrt())
        })
        .collect();
    norms.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut u_out = vec![0.0f64; m * n];
    let mut s_out = vec![0.0f64; n];
    let mut v_out = vec![0.0f64; n * n];
    for (dst_col, &(src_col, sig)) in norms.iter().enumerate() {
        s_out[dst_col] = sig;
        if sig > 0.0 {
            let inv = 1.0 / sig;
            for r in 0..m {
                u_out[dst_col * m + r] = w[src_col * m + r] * inv;
            }
        }
        v_out[dst_col * n..(dst_col + 1) * n]
            .copy_from_slice(&v[src_col * n..(src_col + 1) * n]);
    }
    (u_out, s_out, v_out)
}

/// Computes the thin SVD `(U_col_major, S, V_col_major)` of row-major `A` (`m x n`),
/// with `r = min(m, n)` singular values sorted descending (`A = U diag(S) V^T`).
pub fn thin_svd(a_row_major: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    debug_assert_eq!(a_row_major.len(), m * n);
    if m == 0 || n == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if m >= n {
        return thin_svd_tall(a_row_major, m, n);
    }
    let mut a_t = vec![0.0f64; n * m];
    for r in 0..m {
        for c in 0..n {
            a_t[c * m + r] = a_row_major[r * n + c];
        }
    }
    let (u_t, s, v_t) = thin_svd_tall(&a_t, n, m);
    (v_t, s, u_t)
}

/// Minimum-norm least-squares solution to `A x = b` (`A` is `m x n` row-major),
/// matching `numpy.linalg.lstsq(A, b, rcond=None)[0]`.
pub fn solve_lstsq(a_row_major: &[f64], rhs: &[f64], m: usize, n: usize) -> Vec<f64> {
    debug_assert_eq!(a_row_major.len(), m * n);
    debug_assert_eq!(rhs.len(), m);
    if m == 0 || n == 0 {
        return vec![0.0; n];
    }
    let (u_col, s, v_col) = thin_svd(a_row_major, m, n);
    let s_max = s.first().copied().unwrap_or(0.0);
    if s_max == 0.0 {
        return vec![0.0; n];
    }
    let cutoff = (m.max(n) as f64) * f64::EPSILON * s_max;
    let mut out = vec![0.0f64; n];
    for (k, &sig) in s.iter().enumerate() {
        if sig <= cutoff {
            continue;
        }
        let u_k = &u_col[k * m..(k + 1) * m];
        let v_k = &v_col[k * n..(k + 1) * n];
        let mut u_dot_b = 0.0f64;
        for (&u_i, &b_i) in u_k.iter().zip(rhs.iter()) {
            u_dot_b += u_i * b_i;
        }
        let scale = u_dot_b / sig;
        for (dst, &v_i) in out.iter_mut().zip(v_k.iter()) {
            *dst += scale * v_i;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{solve_linear_system, solve_lstsq, solve_symmetric_lstsq, thin_svd};

    #[test]
    fn symmetric_lstsq_full_rank_singular_and_zero() {
        // Full-rank 2x2: [[2, 1], [1, 2]] x = [3, 3] -> [1, 1]
        let x1 = solve_symmetric_lstsq(&[2.0, 1.0, 1.0, 2.0], &[3.0, 3.0], 2);
        assert!((x1[0] - 1.0).abs() < 1e-12);
        assert!((x1[1] - 1.0).abs() < 1e-12);

        // Rank-1 singular 2x2: [[1, 1], [1, 1]] x = [2, 2] -> min-norm [1, 1]
        let x2 = solve_symmetric_lstsq(&[1.0, 1.0, 1.0, 1.0], &[2.0, 2.0], 2);
        assert!((x2[0] - 1.0).abs() < 1e-12);
        assert!((x2[1] - 1.0).abs() < 1e-12);

        // All-zero matrix -> [0, 0, 0]
        let x3 = solve_symmetric_lstsq(&[0.0; 9], &[1.0, 2.0, 3.0], 3);
        assert_eq!(x3, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn linear_system_svd_and_lstsq_roundtrip() {
        let sol = solve_linear_system(&[3.0, 1.0, 1.0, 2.0], &[9.0, 8.0], 2).unwrap();
        assert!((sol[0] - 2.0).abs() < 1e-12);
        assert!((sol[1] - 3.0).abs() < 1e-12);

        // Tall overdetermined line fit: y = 1 + 2x on x = [0, 1, 2]
        let a = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
        let b = [1.0, 3.0, 5.0];
        let beta = solve_lstsq(&a, &b, 3, 2);
        assert!((beta[0] - 1.0).abs() < 1e-12);
        assert!((beta[1] - 2.0).abs() < 1e-12);

        // Wide rank-deficient matrix (2x3) reconstruction check
        let wide = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let (u, s, v) = thin_svd(&wide, 2, 3);
        for r in 0..2 {
            for c in 0..3 {
                let mut recon = 0.0;
                for k in 0..2 {
                    recon += u[k * 2 + r] * s[k] * v[k * 3 + c];
                }
                assert!((recon - wide[r * 3 + c]).abs() < 1e-12);
            }
        }

        // Zero matrix lstsq
        assert_eq!(solve_lstsq(&[0.0; 6], &[1.0, 2.0], 2, 3), vec![0.0, 0.0, 0.0]);
    }
}
