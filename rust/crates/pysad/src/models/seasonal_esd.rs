use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EsdDirection {
    Pos = 0,
    Neg = 1,
    Both = 2,
}

impl EsdDirection {
    pub fn from_str_arg(s: &str) -> KernelResult<Self> {
        match s {
            "pos" => Ok(Self::Pos),
            "neg" => Ok(Self::Neg),
            "both" => Ok(Self::Both),
            _ => Err(KernelError::InvalidArgument(
                "direction must be 'pos', 'neg' or 'both'.".into(),
            )),
        }
    }

    pub fn from_u8(v: u8) -> KernelResult<Self> {
        match v {
            0 => Ok(Self::Pos),
            1 => Ok(Self::Neg),
            2 => Ok(Self::Both),
            _ => Err(KernelError::CorruptSnapshot(format!(
                "Invalid EsdDirection tag {v}"
            ))),
        }
    }
}

/// Lanczos approximation for ln(Gamma(x)), x > 0.
#[inline]
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let g = 7.0;
    if z < 0.5 {
        let sin_pi = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - sin_pi.ln() - ln_gamma(1.0 - z);
    }
    let z_m1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_m1 + i as f64);
    }
    let t = z_m1 + g + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_m1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized incomplete beta continued fraction using modified Lentz's method.
#[inline]
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..200 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    h
}

/// Regularized incomplete beta I_x(a, b) for x in [0, 1].
#[inline]
fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Acklam's minimax rational approximation to standard normal inverse CDF.
#[inline]
#[allow(clippy::excessive_precision)]
fn norm_ppf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Student-t quantile for upper-tail probability `q = alpha / (num_tails * (n - i + 1))`
/// in (0, 0.5) and degrees of freedom `df >= 1`, matching `scipy.stats.t.ppf(1 - q, df)`.
pub(crate) fn student_t_ppf_upper_tail(q: f64, df: usize) -> f64 {
    if df == 1 {
        return 1.0 / (std::f64::consts::PI * q).tan();
    }
    if df == 2 {
        return (1.0 - 2.0 * q) / (2.0 * q * (1.0 - q)).sqrt();
    }
    let df_f = df as f64;
    let z = norm_ppf(1.0 - q);
    let z2 = z * z;
    let z3 = z2 * z;
    let z5 = z3 * z2;
    let z7 = z5 * z2;
    let z9 = z7 * z2;
    let g1 = (z3 + z) / 4.0;
    let g2 = (5.0 * z5 + 16.0 * z3 + 3.0 * z) / 96.0;
    let g3 = (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / 384.0;
    let g4 = (79.0 * z9 + 776.0 * z7 + 1482.0 * z5 - 1920.0 * z3 - 945.0 * z) / 92160.0;
    let mut t = (z + g1 / df_f + g2 / (df_f * df_f) + g3 / (df_f * df_f * df_f)
        + g4 / (df_f * df_f * df_f * df_f))
        .max(1e-6);

    let a = 0.5 * df_f;
    let ln_norm_c = ln_gamma(a + 0.5) - ln_gamma(a) - 0.5 * (df_f * std::f64::consts::PI).ln();
    let ln_q = q.ln();

    for _ in 0..16 {
        let x = df_f / (df_f + t * t);
        let u_tail = 0.5 * betainc(a, 0.5, x);
        let pdf = (ln_norm_c - 0.5 * (df_f + 1.0) * (1.0 + (t * t) / df_f).ln()).exp();
        if pdf <= 0.0 || !pdf.is_finite() {
            break;
        }
        let step = if u_tail <= 0.0 {
            -0.25 * t
        } else if u_tail < 0.05 {
            (u_tail.ln() - ln_q) * (u_tail / pdf)
        } else {
            (u_tail - q) / pdf
        };
        let next = (t + step).max(1e-12);
        let converged = (next - t).abs() <= 1e-14 * next.max(1.0);
        t = next;
        if converged {
            break;
        }
    }
    t
}

#[derive(Debug, Clone, Default)]
struct CycleGeom {
    num_cycles: usize,
    k: Vec<usize>,         // (period,)
    base4: Vec<f64>,       // (period * 4 * num_cycles)
    base_norm: Vec<f64>,   // (period * 4 * num_cycles), NaN if row weight sum <= 0
}

#[derive(Debug, Clone, Default)]
struct SmoothGeom {
    n: usize,
    length: usize,
    width: usize,
    fit: Vec<usize>,
    nleft: Vec<usize>,
    base: Vec<f64>, // (fit.len() * width)
    w1: Vec<f64>,   // (fit.len() * width), NaN when total <= 0
}

#[inline]
fn tricube_scalar(r: f64, h: f64) -> f64 {
    if r <= 0.001 * h {
        1.0
    } else if r > 0.999 * h {
        0.0
    } else {
        let ratio = r / h;
        let t = 1.0 - ratio * ratio * ratio;
        t * t * t
    }
}

fn build_cycle_geom(n: usize, period: usize) -> CycleGeom {
    let seasonal_length = 10 * n + 1;
    let num_cycles = n.div_ceil(period);
    let mut k = vec![0usize; period];
    for (j, slot) in k.iter_mut().enumerate() {
        *slot = (n - 1 - j) / period + 1;
    }
    let total = period * 4 * num_cycles;
    let mut base4 = vec![0.0f64; total];
    let mut base_norm = vec![0.0f64; total];

    for (j, &kj_u) in k.iter().enumerate() {
        let kj = kj_u as f64;
        let xs = [0.0f64, 1.0, kj, kj + 1.0];
        let half_rem = ((seasonal_length - kj_u) / 2) as f64;
        for (f, &xsf) in xs.iter().enumerate() {
            let h = (xsf - 1.0).max(kj - xsf) + half_rem;
            let row_off = (j * 4 + f) * num_cycles;
            let mut sum_w = 0.0f64;
            for c in 0..kj_u {
                let j_pos = (c + 1) as f64;
                let w = tricube_scalar((j_pos - xsf).abs(), h);
                base4[row_off + c] = w;
                sum_w += w;
            }
            if sum_w <= 0.0 {
                for c in 0..num_cycles {
                    base_norm[row_off + c] = f64::NAN;
                }
            } else {
                let inv = 1.0 / sum_w;
                for c in 0..num_cycles {
                    base_norm[row_off + c] = base4[row_off + c] * inv;
                }
            }
        }
    }

    CycleGeom {
        num_cycles,
        k,
        base4,
        base_norm,
    }
}

fn build_smooth_geom(n: usize, length: usize, jump: usize) -> SmoothGeom {
    let width = length.min(n);
    let step = jump.min(n - 1).max(1);
    let mut fit: Vec<usize> = (0..n).step_by(step).collect();
    if *fit.last().unwrap() != n - 1 {
        fit.push(n - 1);
    }
    let m_fit = fit.len();
    let mut nleft = Vec::with_capacity(m_fit);
    let mut base = vec![0.0f64; m_fit * width];
    let mut w1 = vec![0.0f64; m_fit * width];
    let half_extra = (length.saturating_sub(n) / 2) as f64;
    let rng = (n - 1) as f64;
    let half_len = length.div_ceil(2) as isize;

    for (fi, &f_pos) in fit.iter().enumerate() {
        let left_raw = (f_pos as isize) + 1 - half_len;
        let nl = left_raw.clamp(0, (n - width) as isize) as usize;
        nleft.push(nl);
        let xs = (f_pos as f64) + 1.0;
        let h = (xs - (nl as f64 + 1.0)).max((nl + width) as f64 - xs) + half_extra;

        let off = fi * width;
        let mut total = 0.0f64;
        for m in 0..width {
            let j_pos = (nl + m + 1) as f64;
            let w = tricube_scalar((j_pos - xs).abs(), h);
            base[off + m] = w;
            total += w;
        }
        if total <= 0.0 {
            for m in 0..width {
                w1[off + m] = f64::NAN;
            }
            continue;
        }
        let inv_tot = 1.0 / total;
        let mut center = 0.0f64;
        for m in 0..width {
            let w0m = base[off + m] * inv_tot;
            w1[off + m] = w0m;
            center += w0m * ((nl + m + 1) as f64);
        }
        let mut c = 0.0f64;
        for m in 0..width {
            let d = (nl + m + 1) as f64 - center;
            c += w1[off + m] * d * d;
        }
        if h > 0.0 && c.sqrt() > 0.001 * rng {
            let slope = (xs - center) / c;
            for m in 0..width {
                let d = (nl + m + 1) as f64 - center;
                w1[off + m] *= slope * d + 1.0;
            }
        }
    }

    SmoothGeom {
        n,
        length,
        width,
        fit,
        nleft,
        base,
        w1,
    }
}

fn apply_smooth(
    y: &[f64],
    geom: &SmoothGeom,
    rw: Option<&[f64]>,
    ys_buf: &mut Vec<f64>,
    out: &mut [f64],
) {
    let n = geom.n;
    let width = geom.width;
    let m_fit = geom.fit.len();
    ys_buf.clear();
    ys_buf.resize(m_fit, 0.0);

    let rng = (n - 1) as f64;
    let half_extra = (geom.length.saturating_sub(n) / 2) as f64;

    if let Some(rw_slice) = rw {
        for fi in 0..m_fit {
            let f_pos = geom.fit[fi];
            let nl = geom.nleft[fi];
            let off = fi * width;
            let xs = (f_pos as f64) + 1.0;
            let h = (xs - (nl as f64 + 1.0)).max((nl + width) as f64 - xs) + half_extra;

            let mut total = 0.0f64;
            for m in 0..width {
                total += geom.base[off + m] * rw_slice[nl + m];
            }
            if total <= 0.0 {
                ys_buf[fi] = y[f_pos];
                continue;
            }
            let inv_tot = 1.0 / total;
            let mut center = 0.0f64;
            for m in 0..width {
                let wm = geom.base[off + m] * rw_slice[nl + m] * inv_tot;
                center += wm * ((nl + m + 1) as f64);
            }
            let mut c = 0.0f64;
            for m in 0..width {
                let wm = geom.base[off + m] * rw_slice[nl + m] * inv_tot;
                let d = (nl + m + 1) as f64 - center;
                c += wm * d * d;
            }
            let linear = h > 0.0 && c.sqrt() > 0.001 * rng;
            let slope = if linear { (xs - center) / c } else { 0.0 };
            let mut acc = 0.0f64;
            for m in 0..width {
                let wm = geom.base[off + m] * rw_slice[nl + m] * inv_tot;
                let w_eff = if linear {
                    let d = (nl + m + 1) as f64 - center;
                    wm * (slope * d + 1.0)
                } else {
                    wm
                };
                acc += w_eff * y[nl + m];
            }
            ys_buf[fi] = if acc.is_nan() { y[f_pos] } else { acc };
        }
    } else {
        for fi in 0..m_fit {
            let nl = geom.nleft[fi];
            let off = fi * width;
            let mut acc = 0.0f64;
            for m in 0..width {
                acc += geom.w1[off + m] * y[nl + m];
            }
            ys_buf[fi] = if acc.is_nan() {
                y[geom.fit[fi]]
            } else {
                acc
            };
        }
    }

    if m_fit == n {
        out.copy_from_slice(ys_buf);
        return;
    }

    let mut seg = 0usize;
    for (pos, dst) in out.iter_mut().enumerate() {
        while seg + 1 < m_fit && geom.fit[seg + 1] < pos {
            seg += 1;
        }
        let x0 = geom.fit[seg];
        if pos == x0 || seg + 1 >= m_fit {
            *dst = ys_buf[seg];
        } else {
            let x1 = geom.fit[seg + 1];
            let frac = ((pos - x0) as f64) / ((x1 - x0) as f64);
            *dst = ys_buf[seg] + frac * (ys_buf[seg + 1] - ys_buf[seg]);
        }
    }
}

#[inline]
fn median_of_slice(xs: &[f64], scratch: &mut Vec<f64>) -> f64 {
    let n = xs.len();
    scratch.clear();
    scratch.extend_from_slice(xs);
    let mid = n >> 1;
    let (_, &mut upper_v, _) = scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if (n & 1) == 1 {
        upper_v
    } else {
        let lower_v = scratch[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lower_v + upper_v)
    }
}

#[inline]
fn median_and_mad_sorted(sub: &[f64]) -> (f64, f64) {
    #[inline]
    fn kth_abs_dev(sub: &[f64], center: f64, h: usize, k: usize) -> f64 {
        let left_len = h;
        let right_len = sub.len() - h;
        let mut low = k.saturating_sub(right_len);
        let mut high = k.min(left_len);
        while low < high {
            let i = (low + high) >> 1;
            let j = k - i;
            if sub[h + j - 1] - center > center - sub[h - 1 - i] {
                low = i + 1;
            } else {
                high = i;
            }
        }
        let i = low;
        let j = k - i;
        if i == left_len {
            return sub[h + j] - center;
        }
        if j == right_len {
            return center - sub[h - 1 - i];
        }
        let a_val = center - sub[h - 1 - i];
        let b_val = sub[h + j] - center;
        if a_val <= b_val { a_val } else { b_val }
    }

    let m = sub.len();
    let h = m >> 1;
    let center = if (m & 1) == 1 {
        sub[h]
    } else {
        0.5 * (sub[h - 1] + sub[h])
    };
    let mad = if (m & 1) == 1 {
        kth_abs_dev(sub, center, h, h)
    } else {
        0.5 * (kth_abs_dev(sub, center, h, h - 1) + kth_abs_dev(sub, center, h, h))
    };
    (center, 1.4826 * mad)
}

#[derive(Debug, Clone)]
pub struct SeasonalEsdEngine {
    pub period: usize,
    pub window_size: usize,
    pub max_anomalies: f64,
    pub alpha: f64,
    pub direction: EsdDirection,
    pub robust: bool,
    pub use_median: bool,
    buffer: VecDeque<f64>,
    critical_values: Vec<f64>,
    cycle_geom: CycleGeom,
    low_pass_geom: SmoothGeom,
    trend_geom: SmoothGeom,
}

impl Default for SeasonalEsdEngine {
    fn default() -> Self {
        Self::new(12, 49, 0.1, 0.05, EsdDirection::Pos, true, false).unwrap()
    }
}

impl SeasonalEsdEngine {
    pub fn new(
        period: usize,
        window_size: usize,
        max_anomalies: f64,
        alpha: f64,
        direction: EsdDirection,
        robust: bool,
        use_median: bool,
    ) -> KernelResult<Self> {
        if period < 2 {
            return Err(KernelError::InvalidArgument(
                "period must be at least 2.".into(),
            ));
        }
        if window_size <= 2 * period {
            return Err(KernelError::InvalidArgument(
                "window_size must be greater than 2 * period.".into(),
            ));
        }
        if !max_anomalies.is_finite() || max_anomalies <= 0.0 || max_anomalies > 0.49 {
            return Err(KernelError::InvalidArgument(
                "max_anomalies must be greater than 0 and at most 0.49.".into(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(KernelError::InvalidArgument(
                "alpha must be finite and between 0 and 1.".into(),
            ));
        }

        let n = window_size;
        let max_k = (((max_anomalies * n as f64).floor()) as usize).max(1);
        let num_tails = if direction == EsdDirection::Both {
            2.0
        } else {
            1.0
        };
        let mut critical_values = Vec::with_capacity(max_k);
        for i in 1..=max_k {
            let df = n - i - 1;
            let q = alpha / (num_tails * ((n - i + 1) as f64));
            let t_val = student_t_ppf_upper_tail(q, df);
            let crit = ((n - i) as f64) * t_val
                / (((n - i - 1) as f64 + t_val * t_val) * ((n - i + 1) as f64)).sqrt();
            critical_values.push(crit);
        }

        let seasonal_length = 10 * n + 1;
        let trend_len_raw =
            ((1.5 * (period as f64)) / (1.0 - 1.5 / (seasonal_length as f64))).ceil() as usize;
        let trend_length = trend_len_raw + usize::from(trend_len_raw % 2 == 0);
        let low_pass_length = period + usize::from(period % 2 == 0);

        let cycle_geom = build_cycle_geom(n, period);
        let low_pass_geom = build_smooth_geom(n, low_pass_length, low_pass_length.div_ceil(10));
        let trend_geom = build_smooth_geom(n, trend_length, trend_length.div_ceil(10));

        Ok(Self {
            period,
            window_size,
            max_anomalies,
            alpha,
            direction,
            robust,
            use_median,
            buffer: VecDeque::with_capacity(window_size),
            critical_values,
            cycle_geom,
            low_pass_geom,
            trend_geom,
        })
    }

    pub fn window_values(&self) -> Vec<f64> {
        self.buffer.iter().copied().collect()
    }

    pub fn set_window_values(&mut self, values: &[f64]) {
        self.buffer.clear();
        let skip = values.len().saturating_sub(self.window_size);
        for &v in &values[skip..] {
            self.buffer.push_back(v);
        }
    }

    fn compute_residuals(&self, values: &[f64]) -> Vec<f64> {
        let n = self.window_size;
        let period = self.period;
        let num_cycles = self.cycle_geom.num_cycles;
        let (num_inner, num_outer) = if self.robust { (1, 15) } else { (2, 0) };

        let mut trend = vec![0.0f64; n];
        let mut season = vec![0.0f64; n];
        let mut extended = vec![0.0f64; n + 2 * period];
        let mut ma1 = vec![0.0f64; n + period + 1];
        let mut ma2 = vec![0.0f64; n + 2];
        let mut ma3 = vec![0.0f64; n];
        let mut low_pass = vec![0.0f64; n];
        let mut detrended_for_smooth = vec![0.0f64; n];
        let mut rw = vec![0.0f64; n];
        let mut rw_active = false;
        let mut ys_buf = Vec::with_capacity(n);
        let mut residual = vec![0.0f64; n];
        let mut residual_scratch = vec![0.0f64; n];
        let mut fits = [0.0f64; 4];

        for outer in 0..=num_outer {
            for _ in 0..num_inner {
                for j in 0..period {
                    let kj = self.cycle_geom.k[j];
                    if !rw_active {
                        for (f, fit_slot) in fits.iter_mut().enumerate() {
                            let row_off = (j * 4 + f) * num_cycles;
                            let mut acc = 0.0f64;
                            for c in 0..kj {
                                let idx = j + c * period;
                                acc += self.cycle_geom.base_norm[row_off + c]
                                    * (values[idx] - trend[idx]);
                            }
                            *fit_slot = acc;
                        }
                    } else {
                        for (f, fit_slot) in fits.iter_mut().enumerate() {
                            let row_off = (j * 4 + f) * num_cycles;
                            let mut numer = 0.0f64;
                            let mut total = 0.0f64;
                            for c in 0..kj {
                                let idx = j + c * period;
                                let w = self.cycle_geom.base4[row_off + c] * rw[idx];
                                numer += w * (values[idx] - trend[idx]);
                                total += w;
                            }
                            *fit_slot = if total <= 0.0 {
                                f64::NAN
                            } else {
                                numer / total
                            };
                        }
                    }
                    let y0 = values[j] - trend[j];
                    let y_last = values[j + (kj - 1) * period] - trend[j + (kj - 1) * period];
                    let first = if fits[1].is_nan() { y0 } else { fits[1] };
                    let last = if fits[2].is_nan() { y_last } else { fits[2] };
                    let c0 = if fits[0].is_nan() { first } else { fits[0] };
                    let c_end = if fits[3].is_nan() { last } else { fits[3] };
                    let delta = (last - first) / ((kj - 1) as f64);

                    // Populate extended at positions j, j+period, ..., j+(kj+1)*period.
                    extended[j] = c0;
                    for c in 0..kj {
                        let v = if c + 1 == kj {
                            last
                        } else {
                            first + delta * (c as f64)
                        };
                        extended[j + (c + 1) * period] = v;
                    }
                    extended[j + (kj + 1) * period] = c_end;
                }

                // Exact Python moving averages with origin shift (x - x0)
                let x0 = extended[0];
                let mut inv = 1.0 / (period as f64);
                let mut sum_ext = 0.0f64;
                for &v in &extended[..period] {
                    sum_ext += v - x0;
                }
                ma1[0] = x0 + sum_ext * inv;
                for i in 0..(n + period) {
                    sum_ext += (extended[i + period] - x0) - (extended[i] - x0);
                    ma1[i + 1] = x0 + sum_ext * inv;
                }

                let m0 = ma1[0];
                let mut sum_ma1 = 0.0f64;
                for &v in &ma1[..period] {
                    sum_ma1 += v - m0;
                }
                ma2[0] = m0 + sum_ma1 * inv;
                for i in 0..(n + 1) {
                    sum_ma1 += (ma1[i + period] - m0) - (ma1[i] - m0);
                    ma2[i + 1] = m0 + sum_ma1 * inv;
                }

                let n0 = ma2[0];
                inv = 1.0 / 3.0;
                let mut sum_ma2 = (ma2[0] - n0) + (ma2[1] - n0) + (ma2[2] - n0);
                ma3[0] = n0 + sum_ma2 * inv;
                for i in 0..(n - 1) {
                    sum_ma2 += (ma2[i + 3] - n0) - (ma2[i] - n0);
                    ma3[i + 1] = n0 + sum_ma2 * inv;
                }

                apply_smooth(&ma3, &self.low_pass_geom, None, &mut ys_buf, &mut low_pass);
                for i in 0..n {
                    season[i] = extended[period + i] - low_pass[i];
                    detrended_for_smooth[i] = values[i] - season[i];
                }
                apply_smooth(
                    &detrended_for_smooth,
                    &self.trend_geom,
                    if rw_active { Some(&rw) } else { None },
                    &mut ys_buf,
                    &mut trend,
                );
            }

            if outer == num_outer {
                break;
            }
            for i in 0..n {
                residual[i] = (values[i] - (trend[i] + season[i])).abs();
            }
            residual_scratch.copy_from_slice(&residual);
            let idx_lo = n - n / 2 - 1;
            let mid_hi_pos = n / 2;
            let cmad = if idx_lo == mid_hi_pos {
                let (_, &mut mv, _) =
                    residual_scratch.select_nth_unstable_by(mid_hi_pos, |a, b| a.total_cmp(b));
                6.0 * mv
            } else {
                let (_, &mut lo_v, right) =
                    residual_scratch.select_nth_unstable_by(idx_lo, |a, b| a.total_cmp(b));
                let hi_v = right.iter().copied().fold(f64::INFINITY, f64::min);
                3.0 * (lo_v + hi_v)
            };
            for i in 0..n {
                let r = residual[i];
                rw[i] = if r <= 0.001 * cmad {
                    1.0
                } else if r <= 0.999 * cmad {
                    let ratio = r / cmad;
                    let t = 1.0 - ratio * ratio;
                    t * t
                } else {
                    0.0
                };
            }
            rw_active = true;
        }

        let mut per_mean = vec![0.0f64; period];
        for (i, &sv) in season.iter().enumerate() {
            per_mean[i % period] += sv;
        }
        for j in 0..period {
            per_mean[j] /= self.cycle_geom.k[j] as f64;
        }
        let med = median_of_slice(values, &mut residual_scratch);
        let mut out = vec![0.0f64; n];
        for i in 0..n {
            out[i] = values[i] - per_mean[i % period] - med;
        }
        out
    }

    fn esd_target(&self, residuals: &[f64], min_scale: f64, target_idx: usize) -> f64 {
        let n = residuals.len();
        let mut orig_idx: Vec<usize> = (0..n).collect();
        orig_idx.sort_by(|&a, &b| residuals[a].total_cmp(&residuals[b]));
        let s: Vec<f64> = orig_idx.iter().map(|&idx| residuals[idx]).collect();

        // Prefix sums for mean/std (only used when !self.use_median).
        let mid = n >> 1;
        let pref_ref = s[mid];
        let mut right_s1 = Vec::new();
        let mut right_s2 = Vec::new();
        let mut left_s1 = Vec::new();
        let mut left_s2 = Vec::new();
        if !self.use_median {
            let right_len = n - mid;
            right_s1 = vec![0.0f64; right_len + 1];
            right_s2 = vec![0.0f64; right_len + 1];
            let mut s1 = 0.0f64;
            let mut s2 = 0.0f64;
            for j in 0..right_len {
                let d = s[mid + j] - pref_ref;
                s1 += d;
                s2 += d * d;
                right_s1[j + 1] = s1;
                right_s2[j + 1] = s2;
            }
            left_s1 = vec![0.0f64; mid + 1];
            left_s2 = vec![0.0f64; mid + 1];
            let mut l1 = 0.0f64;
            let mut l2 = 0.0f64;
            for j in (0..mid).rev() {
                let d = s[j] - pref_ref;
                l1 += d;
                l2 += d * d;
                left_s1[j] = l1;
                left_s2[j] = l2;
            }
        }

        let mut lo = 0usize;
        let mut hi = n - 1;
        let mut target_stat: Option<f64> = None;

        for &crit in &self.critical_values {
            if hi <= lo {
                return 0.0;
            }
            let (center, scale) = if self.use_median {
                median_and_mad_sorted(&s[lo..=hi])
            } else {
                let m = (hi - lo + 1) as f64;
                if lo <= mid && mid <= hi + 1 {
                    let sum1 = left_s1[lo] + right_s1[hi + 1 - mid];
                    let sum2 = left_s2[lo] + right_s2[hi + 1 - mid];
                    let mean_shifted = sum1 / m;
                    let c = pref_ref + mean_shifted;
                    let var = (sum2 - sum1 * mean_shifted) / (m - 1.0);
                    (c, if var > 0.0 { var.sqrt() } else { 0.0 })
                } else {
                    let sl = &s[lo..=hi];
                    let c = sl.iter().sum::<f64>() / m;
                    let var = sl.iter().map(|&v| (v - c) * (v - c)).sum::<f64>() / (m - 1.0);
                    (c, var.sqrt())
                }
            };
            if scale <= min_scale {
                return 0.0;
            }

            let (pick_low, statistic) = match self.direction {
                EsdDirection::Pos => (false, (s[hi] - center) / scale),
                EsdDirection::Neg => (true, (center - s[lo]) / scale),
                EsdDirection::Both => {
                    let stat_lo = (s[lo] - center).abs() / scale;
                    let stat_hi = (s[hi] - center).abs() / scale;
                    if stat_lo != stat_hi {
                        if stat_lo > stat_hi {
                            (true, stat_lo)
                        } else {
                            (false, stat_hi)
                        }
                    } else {
                        let min_lo = orig_idx[lo];
                        let min_hi = if s[hi - 1] == s[hi] {
                            let p_tie = lo + s[lo..=hi].partition_point(|&v| v < s[hi]);
                            orig_idx[p_tie]
                        } else {
                            orig_idx[hi]
                        };
                        (min_lo < min_hi, stat_lo)
                    }
                }
            };

            let peeled_idx = if pick_low {
                let idx = orig_idx[lo];
                lo += 1;
                idx
            } else if hi > lo && s[hi - 1] == s[hi] {
                let p = lo + s[lo..=hi].partition_point(|&v| v < s[hi]);
                let idx = orig_idx[p];
                orig_idx.copy_within((p + 1)..=hi, p);
                hi -= 1;
                idx
            } else {
                let idx = orig_idx[hi];
                hi -= 1;
                idx
            };

            if peeled_idx == target_idx {
                target_stat = Some(statistic);
            }
            if let Some(ts) = target_stat {
                if statistic > crit {
                    return ts;
                }
            }
        }
        0.0
    }

    fn score_window(&self, values: &[f64]) -> f64 {
        let residuals = self.compute_residuals(values);
        let max_abs = values.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let min_scale = (self.window_size as f64) * f64::EPSILON * max_abs;
        self.esd_target(&residuals, min_scale, self.window_size - 1)
    }

    #[inline]
    pub fn fit_scalar(&mut self, value: f64) {
        if self.buffer.len() == self.window_size {
            self.buffer.pop_front();
        }
        self.buffer.push_back(value);
    }

    #[inline]
    pub fn score_scalar(&self, value: f64) -> f64 {
        if self.buffer.len() + 1 < self.window_size {
            return 0.0;
        }
        let mut candidate = Vec::with_capacity(self.window_size);
        let skip = usize::from(self.buffer.len() == self.window_size);
        for &v in self.buffer.iter().skip(skip) {
            candidate.push(v);
        }
        candidate.push(value);
        self.score_window(&candidate)
    }

    #[inline]
    pub fn score_current_scalar(&self) -> f64 {
        if self.buffer.len() < self.window_size {
            return 0.0;
        }
        let values: Vec<f64> = self.buffer.iter().copied().collect();
        self.score_window(&values)
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, value: f64) -> f64 {
        self.fit_scalar(value);
        self.score_current_scalar()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.period);
        w.write_usize(self.window_size);
        w.write_f64(self.max_anomalies);
        w.write_f64(self.alpha);
        w.write_u8(self.direction as u8);
        w.write_bool(self.robust);
        w.write_bool(self.use_median);
        let buf_vec: Vec<f64> = self.buffer.iter().copied().collect();
        w.write_vec_f64(&buf_vec);
        w.finish(ModelTag::SeasonalEsd)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::SeasonalEsd)?;
        let period = r.read_usize()?;
        let window_size = r.read_usize()?;
        let max_anomalies = r.read_f64()?;
        let alpha = r.read_f64()?;
        let direction = EsdDirection::from_u8(r.read_u8()?)?;
        let robust = r.read_bool()?;
        let use_median = r.read_bool()?;
        let buf_vec = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        let mut eng = Self::new(
            period,
            window_size,
            max_anomalies,
            alpha,
            direction,
            robust,
            use_median,
        )?;
        eng.set_window_values(&buf_vec);
        Ok(eng)
    }
}

impl StreamingDetector for SeasonalEsdEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.score_scalar(x[0]))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.fit_score_scalar(x[0]))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SeasonalEsdEngine", module = "pysad_kernels")]
pub struct PySeasonalEsdEngine {
    pub inner: SeasonalEsdEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySeasonalEsdEngine {
    #[new]
    #[pyo3(signature = (period=12, window_size=100, max_anomalies=0.1, alpha=0.05, direction="pos", robust=true, use_median=false))]
    fn new(
        period: usize,
        window_size: usize,
        max_anomalies: f64,
        alpha: f64,
        direction: &str,
        robust: bool,
        use_median: bool,
    ) -> PyResult<Self> {
        let dir = EsdDirection::from_str_arg(direction)?;
        Ok(Self {
            inner: SeasonalEsdEngine::new(
                period,
                window_size,
                max_anomalies,
                alpha,
                dir,
                robust,
                use_median,
            )?,
        })
    }

    fn fit_scalar(&mut self, value: f64) -> PyResult<()> {
        if value.is_nan() {
            return Err(KernelError::NanInput("SeasonalESD").into());
        }
        self.inner.fit_scalar(value);
        Ok(())
    }

    fn score_scalar(&self, value: f64) -> PyResult<f64> {
        if value.is_nan() {
            return Err(KernelError::NanInput("SeasonalESD").into());
        }
        Ok(self.inner.score_scalar(value))
    }

    fn fit_score_scalar(&mut self, value: f64) -> PyResult<f64> {
        if value.is_nan() {
            return Err(KernelError::NanInput("SeasonalESD").into());
        }
        Ok(self.inner.fit_score_scalar(value))
    }

    fn score_current_scalar(&self) -> f64 {
        self.inner.score_current_scalar()
    }

    fn set_window_values(&mut self, values: Vec<f64>) {
        self.inner.set_window_values(&values);
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "SeasonalESD")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "SeasonalESD")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "SeasonalESD")
    }

    fn fit_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_batch_f64(py, x, |sl, n, d| self.inner.fit_batch(sl, n, d))
    }

    fn score_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f64(&self.inner, py, x)
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f64(&mut self.inner, py, x)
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: SeasonalEsdEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SeasonalEsdEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::excessive_precision)]
    fn student_t_ppf_matches_scipy_table() {
        let cases: &[(usize, f64, f64)] = &[
            (1, 0.95, 6.3137515148009324),
            (1, 0.999, 318.30883898554191),
            (2, 0.975, 4.3026527296961419),
            (3, 0.95, 2.353363434801826),
            (3, 0.9999, 22.203742273205009),
            (10, 0.975, 2.2281388519649385),
            (50, 0.999, 3.2614090557982349),
            (97, 0.9999, 3.8661630408490364),
        ];
        for &(df, p, expected) in cases {
            let got = student_t_ppf_upper_tail(1.0 - p, df);
            assert!(
                (got - expected).abs() <= 1e-10 * expected.abs(),
                "df={df}, p={p}: got={got}, expected={expected}"
            );
        }
    }

    #[test]
    fn seasonal_esd_and_hybrid_detect_spike_and_snapshot() {
        for use_median in [false, true] {
            let mut eng =
                SeasonalEsdEngine::new(6, 25, 0.1, 0.05, EsdDirection::Pos, true, use_median)
                    .unwrap();
            assert_eq!(eng.score_scalar(10.0), 0.0);
            for t in 0..24 {
                let v = (2.0 * std::f64::consts::PI * (t as f64) / 6.0).sin();
                assert_eq!(eng.fit_score_scalar(v), 0.0);
            }
            let s_norm = eng.score_scalar(0.0);
            let s_anom = eng.score_scalar(10.0);
            assert_eq!(s_norm, 0.0);
            assert!(s_anom > 0.0);

            let snap = eng.to_bytes();
            let restored = SeasonalEsdEngine::from_bytes(&snap).unwrap();
            assert_eq!(eng.score_scalar(10.0), restored.score_scalar(10.0));
        }
    }
}
