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
