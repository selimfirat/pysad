use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

/// Complementary error function `erfc(x)` matching IEEE 754 `erfc` via Cody's rational approximation (~15 digits).
#[inline]
#[allow(clippy::excessive_precision)]
fn erfc_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    let res = if ax <= 0.46875 {
        const A: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-01,
        ];
        const B: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let ysq = ax * ax;
        let xnum = (((A[4] * ysq + A[0]) * ysq + A[1]) * ysq + A[2]) * ysq + A[3];
        let xden = (((ysq + B[0]) * ysq + B[1]) * ysq + B[2]) * ysq + B[3];
        let erf_val = x * (xnum / xden);
        return 1.0 - erf_val;
    } else if ax <= 4.0 {
        const C: [f64; 9] = [
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        ];
        const D: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = C[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + C[i]) * ax;
            xden = (xden + D[i]) * ax;
        }
        xnum += C[7];
        xden += D[7];
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * (xnum / xden)
    } else if ax <= 26.543 {
        const P: [f64; 6] = [
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        ];
        const Q: [f64; 5] = [
            2.56852019228982235e00,
            1.87295284992346047e00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        ];
        let ysq = 1.0 / (ax * ax);
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        xnum += P[4];
        xden += Q[4];
        let r = ysq * xnum / xden;
        let val = (0.5 * std::f64::consts::FRAC_2_SQRT_PI - r) / ax;
        let ysq_fl = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq_fl) * (ax + ysq_fl);
        (-ysq_fl * ysq_fl).exp() * (-del).exp() * val
    } else {
        0.0
    };
    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

#[inline]
fn ndtr(z: f64) -> f64 {
    0.5 * erfc_f64(-z * std::f64::consts::FRAC_1_SQRT_2)
}

#[inline]
fn kde_cdf(t: f64, los_history: &[f64], bandwidth: f64) -> f64 {
    let inv_h = 1.0 / bandwidth;
    let mut sum = 0.0f64;
    for &v in los_history {
        sum += ndtr((t - v) * inv_h);
    }
    sum / (los_history.len() as f64)
}

/// Brent's root finder matching `scipy.optimize.brentq(..., xtol=1e-5)`.
fn brentq<F: Fn(f64) -> f64>(f: F, xa: f64, xb: f64, xtol: f64, max_iter: usize) -> f64 {
    let mut a = xa;
    let mut b = xb;
    let mut c = a;
    let mut fa = f(a);
    let mut fb = f(b);
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    let macheps = f64::EPSILON;

    for _ in 0..max_iter {
        if fb == 0.0 {
            return b;
        }
        if (fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 2.0 * macheps * b.abs() + 0.5 * xtol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol || fb == 0.0 {
            return b;
        }
        if e.abs() >= tol && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if a == c {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q1 = fa / fc;
                let r1 = fb / fc;
                (
                    s * (2.0 * xm * q1 * (q1 - r1) - (b - a) * (r1 - 1.0)),
                    (q1 - 1.0) * (r1 - 1.0) * (s - 1.0),
                )
            };
            let (p_adj, q_adj) = if p > 0.0 { (p, -q) } else { (-p, q) };
            if 2.0 * p_adj < (3.0 * xm * q_adj - (tol * q_adj).abs()).min((e * q_adj).abs())
            {
                e = d;
                d = p_adj / q_adj;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol {
            b += d;
        } else {
            b += if xm >= 0.0 { tol } else { -tol };
        }
        fb = f(b);
    }
    b
}

/// Jacobi symmetric pseudoinverse solve `(A)^+ * delta` for fallback when Cholesky fails.
fn symmetric_pinv_quad(a: &[f64], delta: &[f64], d: usize) -> f64 {
    let mut mat = a.to_vec();
    let mut v = vec![0.0f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }
    let sweeps = 32;
    for _ in 0..sweeps {
        let mut max_off = 0.0f64;
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = mat[p * d + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= 1e-16 {
                    continue;
                }
                let tau = (mat[q * d + q] - mat[p * d + p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = mat[p * d + p];
                let aqq = mat[q * d + q];
                mat[p * d + p] = app - t * apq;
                mat[q * d + q] = aqq + t * apq;
                mat[p * d + q] = 0.0;
                mat[q * d + p] = 0.0;
                for r in 0..d {
                    if r != p && r != q {
                        let arp = mat[r * d + p];
                        let arq = mat[r * d + q];
                        mat[r * d + p] = c * arp - s * arq;
                        mat[p * d + r] = mat[r * d + p];
                        mat[r * d + q] = s * arp + c * arq;
                        mat[q * d + r] = mat[r * d + q];
                    }
                    let vrp = v[r * d + p];
                    let vrq = v[r * d + q];
                    v[r * d + p] = c * vrp - s * vrq;
                    v[r * d + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-15 {
            break;
        }
    }
    let mut max_eig = 0.0f64;
    for i in 0..d {
        let av = mat[i * d + i].abs();
        if av > max_eig {
            max_eig = av;
        }
    }
    let rcond = 1e-15 * (d as f64) * max_eig;
    let mut res = 0.0f64;
    for col in 0..d {
        let lam = mat[col * d + col];
        if lam > rcond {
            let mut proj = 0.0f64;
            for r in 0..d {
                proj += v[r * d + col] * delta[r];
            }
            res += (proj * proj) / lam;
        }
    }
    res
}

#[derive(Debug, Clone, Default)]
pub struct AbsadEngine {
    pub window_size: usize,
    pub num_neighbors: usize,
    pub num_references: usize,
    pub theta: f64,
    pub confidence: f64,
    pub num_features: usize,
    window: VecDeque<f64>,     // flattened length = len * num_features
    window_los: VecDeque<f64>, // length <= window_size
    pub control_limit: Option<f64>,
}

impl AbsadEngine {
    pub fn new(
        window_size: usize,
        num_neighbors: usize,
        num_references: usize,
        theta: f64,
        confidence: f64,
    ) -> KernelResult<Self> {
        if window_size == 0 || num_neighbors == 0 || num_neighbors > window_size {
            return Err(KernelError::InvalidArgument(
                "Invalid ABSAD window_size/num_neighbors".into(),
            ));
        }
        if num_references == 0 || num_references > num_neighbors {
            return Err(KernelError::InvalidArgument(
                "Invalid ABSAD num_references".into(),
            ));
        }
        if theta < 0.0 || confidence <= 0.0 || confidence >= 1.0 || theta.is_nan() || confidence.is_nan() {
            return Err(KernelError::InvalidArgument(
                "Invalid ABSAD theta/confidence".into(),
            ));
        }
        Ok(Self {
            window_size,
            num_neighbors,
            num_references,
            theta,
            confidence,
            num_features: 0,
            window: VecDeque::with_capacity(window_size * 4),
            window_los: VecDeque::with_capacity(window_size),
            control_limit: None,
        })
    }

    fn window_len(&self) -> usize {
        self.window.len().checked_div(self.num_features).unwrap_or(0)
    }

    fn window_as_slice(&self, out: &mut Vec<f64>) {
        out.clear();
        let (a, b) = self.window.as_slices();
        out.extend_from_slice(a);
        out.extend_from_slice(b);
    }

    fn calculate_control_limit(los_history: &[f64], confidence: f64) -> f64 {
        let n = los_history.len();
        if n == 0 {
            return 0.0;
        }
        if n < 2 {
            return los_history[0];
        }
        let mut sum = 0.0f64;
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        for &v in los_history {
            sum += v;
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
        let mean = sum / (n as f64);
        let mut sq = 0.0f64;
        for &v in los_history {
            let d = v - mean;
            sq += d * d;
        }
        let std_los = (sq / (n as f64)).sqrt();
        if std_los < 1e-12 {
            return mx;
        }
        let factor = (n as f64).powf(-0.2);
        let h = factor * std_los;
        if h >= 1e-12 {
            let low = mn - 5.0 * h;
            let mut high = mx + 10.0 * h;
            let cdf_low = kde_cdf(low, los_history, h);
            let mut cdf_high = kde_cdf(high, los_history, h);
            while cdf_high < confidence && high < 1e6 {
                high += 10.0 * h;
                cdf_high = kde_cdf(high, los_history, h);
            }
            if cdf_low <= confidence && confidence <= cdf_high {
                let root = brentq(|t| kde_cdf(t, los_history, h) - confidence, low, high, 1e-5, 100);
                return root.max(0.0);
            }
        }
        let mut sorted = los_history.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pos = confidence * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    fn update_with_score(&mut self, x: &[f64], score: f64) {
        let d = self.num_features;
        let wlen = self.window_los.len();
        if wlen < self.window_size {
            self.window.extend(x);
            self.window_los.push_back(score);
            if self.window_los.len() == self.window_size {
                let start = self.num_references.max(2);
                let mut los_slice = Vec::with_capacity(self.window_size);
                for &v in self.window_los.iter().skip(start) {
                    los_slice.push(v);
                }
                let use_slice = if los_slice.len() >= 2 {
                    los_slice
                } else {
                    self.window_los.iter().copied().collect()
                };
                self.control_limit = Some(Self::calculate_control_limit(&use_slice, self.confidence));
            }
            return;
        }
        if self.control_limit.is_some_and(|lim| score <= lim) {
            for _ in 0..d {
                self.window.pop_front();
            }
            self.window_los.pop_front();
            self.window.extend(x);
            self.window_los.push_back(score);
            let all_los: Vec<f64> = self.window_los.iter().copied().collect();
            self.control_limit = Some(Self::calculate_control_limit(&all_los, self.confidence));
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_usize(self.num_neighbors);
        w.write_usize(self.num_references);
        w.write_f64(self.theta);
        w.write_f64(self.confidence);
        w.write_usize(self.num_features);
        let mut win_vec = Vec::with_capacity(self.window.len());
        self.window_as_slice(&mut win_vec);
        w.write_vec_f64(&win_vec);
        let los_vec: Vec<f64> = self.window_los.iter().copied().collect();
        w.write_vec_f64(&los_vec);
        match self.control_limit {
            Some(cl) => {
                w.write_bool(true);
                w.write_f64(cl);
            }
            None => w.write_bool(false),
        }
        w.finish(ModelTag::Absad)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Absad)?;
        let window_size = r.read_usize()?;
        let num_neighbors = r.read_usize()?;
        let num_references = r.read_usize()?;
        let theta = r.read_f64()?;
        let confidence = r.read_f64()?;
        let num_features = r.read_usize()?;
        let win_vec = r.read_vec_f64(100_000_000)?;
        let los_vec = r.read_vec_f64(10_000_000)?;
        let control_limit = if r.read_bool()? {
            Some(r.read_f64()?)
        } else {
            None
        };
        r.finish()?;
        let mut eng = Self::new(window_size, num_neighbors, num_references, theta, confidence)?;
        eng.num_features = num_features;
        eng.window = VecDeque::from(win_vec);
        eng.window_los = VecDeque::from(los_vec);
        eng.control_limit = control_limit;
        Ok(eng)
    }
}

impl StreamingDetector for AbsadEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let score = if self.window_len() >= self.num_references.max(2) {
            self.score_partial(x)?
        } else {
            0.0
        };
        self.update_with_score(x, score);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let n = self.window_len();
        if n < self.num_references.max(2) {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }

        let mut w_buf = Vec::with_capacity(n * d);
        self.window_as_slice(&mut w_buf);

        // Stage A: normalize window and query point
        let mut mu = vec![0.0f64; d];
        for i in 0..n {
            for j in 0..d {
                mu[j] += w_buf[i * d + j];
            }
        }
        for m in &mut mu {
            *m /= n as f64;
        }
        let mut var = vec![0.0f64; d];
        for i in 0..n {
            for j in 0..d {
                let diff = w_buf[i * d + j] - mu[j];
                var[j] += diff * diff;
            }
        }
        let mut zero_std = vec![false; d];
        let mut inv_scale = vec![0.0f64; d];
        for j in 0..d {
            let sigma = (var[j] / (n as f64)).sqrt();
            if sigma < 1e-12 {
                zero_std[j] = true;
                inv_scale[j] = 1.0;
            } else {
                inv_scale[j] = 1.0 / sigma;
            }
        }
        for i in 0..n {
            for j in 0..d {
                if zero_std[j] {
                    w_buf[i * d + j] = 0.0;
                } else {
                    w_buf[i * d + j] = (w_buf[i * d + j] - mu[j]) * inv_scale[j];
                }
            }
        }
        let mut x_norm = vec![0.0f64; d];
        for j in 0..d {
            let diff = x[j] - mu[j];
            if zero_std[j] && diff.abs() <= 1e-12 {
                x_norm[j] = 0.0;
            } else {
                x_norm[j] = diff * inv_scale[j];
            }
        }

        // Stage B: SNN reference set
        let k_eff = self.num_neighbors.min(n);
        let s_eff = self.num_references.min(k_eff);
        let mut dists_to_x: Vec<(f64, usize)> = (0..n)
            .map(|i| (sq_dist_f64(&w_buf[i * d..(i + 1) * d], &x_norm).sqrt(), i))
            .collect();
        dists_to_x.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let cand_indices: Vec<usize> = dists_to_x[..k_eff].iter().map(|v| v.1).collect();

        let selected: Vec<usize> = if s_eff == k_eff {
            cand_indices
        } else {
            let mut is_cand = vec![false; n];
            for &ci in &cand_indices {
                is_cand[ci] = true;
            }
            let mut ranked = Vec::with_capacity(k_eff);
            let mut pair_row: Vec<(f64, usize)> = vec![(0.0, 0); n];
            for &ci in &cand_indices {
                let c_pt = &w_buf[ci * d..(ci + 1) * d];
                for j in 0..n {
                    pair_row[j] = (sq_dist_f64(c_pt, &w_buf[j * d..(j + 1) * d]).sqrt(), j);
                }
                pair_row.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mut snn = 0isize;
                for &(_, nb) in &pair_row[..k_eff] {
                    if is_cand[nb] {
                        snn += 1;
                    }
                }
                let dist_ci = sq_dist_f64(c_pt, &x_norm).sqrt();
                ranked.push((-snn, dist_ci, ci));
            }
            ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
            ranked[..s_eff].iter().map(|v| v.2).collect()
        };

        // Stage C: Angle-based feature relevance
        let mut c_s = vec![0.0f64; d];
        for &si in &selected {
            let pt = &w_buf[si * d..(si + 1) * d];
            for j in 0..d {
                c_s[j] += pt[j];
            }
        }
        for v in &mut c_s {
            *v /= s_eff as f64;
        }
        let mut v_vec = vec![0.0f64; d];
        let mut v_sq = 0.0f64;
        for j in 0..d {
            let dv = x_norm[j] - c_s[j];
            v_vec[j] = dv;
            v_sq += dv * dv;
        }
        let v_norm = v_sq.sqrt();
        let mut subspace = Vec::new();
        if v_norm < 1e-12 {
            subspace.extend(0..d);
        } else {
            let mut mean_rel = 0.0f64;
            let inv_vn = 1.0 / v_norm;
            for &vv in v_vec.iter().take(d) {
                mean_rel += (vv * inv_vn).abs();
            }
            mean_rel /= d as f64;
            let th = (1.0 + self.theta) * mean_rel;
            for (j, &vv) in v_vec.iter().enumerate() {
                if (vv * inv_vn).abs() > th {
                    subspace.push(j);
                }
            }
            if subspace.is_empty() {
                subspace.extend(0..d);
            }
        }

        // Stage D: Local Outlier Score via regularized Cholesky / pinv
        let d_sub = subspace.len();
        let mut delta = vec![0.0f64; d_sub];
        for (a, &f) in subspace.iter().enumerate() {
            delta[a] = x_norm[f] - c_s[f];
        }
        let mut cov_reg = vec![0.0f64; d_sub * d_sub];
        if s_eff > 1 {
            for &si in &selected {
                let row = &w_buf[si * d..(si + 1) * d];
                for a in 0..d_sub {
                    let da = row[subspace[a]] - c_s[subspace[a]];
                    for b in a..d_sub {
                        cov_reg[a * d_sub + b] += da * (row[subspace[b]] - c_s[subspace[b]]);
                    }
                }
            }
            let inv_denom = 1.0 / ((s_eff - 1) as f64);
            for a in 0..d_sub {
                for b in a..d_sub {
                    cov_reg[a * d_sub + b] *= inv_denom;
                    cov_reg[b * d_sub + a] = cov_reg[a * d_sub + b];
                }
            }
        } else {
            for a in 0..d_sub {
                cov_reg[a * d_sub + a] = 1.0;
            }
        }
        let mut tr = 0.0f64;
        for a in 0..d_sub {
            tr += cov_reg[a * d_sub + a];
        }
        let eps = 1e-6 * (1.0f64).max(tr / (d_sub as f64));
        for a in 0..d_sub {
            cov_reg[a * d_sub + a] += eps;
        }

        // Cholesky LL^T
        let mut l_mat = vec![0.0f64; d_sub * d_sub];
        let mut chol_ok = true;
        for i in 0..d_sub {
            for j in 0..=i {
                let mut sum = cov_reg[i * d_sub + j];
                for k in 0..j {
                    sum -= l_mat[i * d_sub + k] * l_mat[j * d_sub + k];
                }
                if i == j {
                    if sum <= 1e-15 || !sum.is_finite() {
                        chol_ok = false;
                        break;
                    }
                    l_mat[i * d_sub + j] = sum.sqrt();
                } else {
                    l_mat[i * d_sub + j] = sum / l_mat[j * d_sub + j];
                }
            }
            if !chol_ok {
                break;
            }
        }
        let d_m_sq = if chol_ok {
            let mut y = vec![0.0f64; d_sub];
            let mut sq = 0.0f64;
            for i in 0..d_sub {
                let mut val = delta[i];
                for j in 0..i {
                    val -= l_mat[i * d_sub + j] * y[j];
                }
                y[i] = val / l_mat[i * d_sub + i];
                sq += y[i] * y[i];
            }
            sq
        } else {
            symmetric_pinv_quad(&cov_reg, &delta, d_sub)
        };
        Ok((d_m_sq / (d_sub as f64)).max(0.0))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::InvalidArgument(
                "ABSAD does not accept NaN values.".into(),
            ));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let score = self.score_partial(x)?;
        self.update_with_score(x, score);
        Ok(score)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "AbsadEngine", module = "pysad_kernels")]
pub struct PyAbsadEngine {
    pub inner: AbsadEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyAbsadEngine {
    #[new]
    #[pyo3(signature = (window_size=750, num_neighbors=100, num_references=100, theta=0.4, confidence=0.99))]
    fn new(
        window_size: usize,
        num_neighbors: usize,
        num_references: usize,
        theta: f64,
        confidence: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: AbsadEngine::new(window_size, num_neighbors, num_references, theta, confidence)?,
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
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n];
        py.detach(|| self.inner.fit_score_batch(sl, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
    }

    #[getter]
    fn control_limit(&self) -> Option<f64> {
        self.inner.control_limit
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: AbsadEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = AbsadEngine::from_bytes(state)?;
        Ok(())
    }
}
