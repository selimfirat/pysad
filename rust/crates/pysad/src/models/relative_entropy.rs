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
    if z < 0.5 {
        let sin_pi = (std::f64::consts::PI * z).sin();
        return std::f64::consts::PI.ln() - sin_pi.ln() - ln_gamma(1.0 - z);
    }
    let z_m1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z_m1 + i as f64);
    }
    let t = z_m1 + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z_m1 + 0.5) * t.ln() - t + x.ln()
}

/// Regularized upper incomplete gamma function `Q(a, x) = Gamma(a, x) / Gamma(a)`.
fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let log_pref = -x + a * x.ln() - ln_gamma(a);
    if x < a + 1.0 {
        // Power series for P(a, x)
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..400 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        let p = (log_pref.exp() * sum).clamp(0.0, 1.0);
        return (1.0 - p).clamp(0.0, 1.0);
    }
    // Modified Lentz continued fraction for Q(a, x)
    let tiny = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b.max(tiny);
    let mut h = d;
    for i in 1..400 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    (log_pref.exp() * h).clamp(0.0, 1.0)
}

/// Normal inverse CDF (Acklam's approximation) for Wilson-Hilferty initial guess.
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

/// Inverse survival function `chi2.isf(alpha, df)` for `0 < alpha < 1` and `df >= 1`.
fn chi2_isf(alpha: f64, df: usize) -> f64 {
    let df_f = df as f64;
    let a = 0.5 * df_f;
    let lg_a = ln_gamma(a);
    let z = norm_ppf(1.0 - alpha);
    let h = 2.0 / (9.0 * df_f);
    let mut x = (df_f * (1.0 - h + z * h.sqrt()).powi(3)).max(1e-12);

    let mut lo = 0.0f64;
    let mut hi = x.max(1.0);
    while gamma_q(a, 0.5 * hi) > alpha {
        lo = hi;
        hi *= 2.0;
    }
    if gamma_q(a, 0.5 * x) < alpha {
        hi = x;
    } else {
        lo = x;
    }

    x = 0.5 * (lo + hi);
    for _ in 0..80 {
        let q = gamma_q(a, 0.5 * x);
        let err = q - alpha;
        if err > 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        if err.abs() <= 1e-15 || (hi - lo) <= 1e-13 * (1.0 + x) {
            break;
        }
        let log_pdf = (a - 1.0) * (0.5 * x).ln() - 0.5 * x - 2.0_f64.ln() - lg_a;
        let deriv = -log_pdf.exp();
        let next = if deriv.abs() > 1e-300 {
            x - err / deriv
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
        }
    }
    x
}

#[derive(Debug, Clone)]
pub struct RelativeEntropyEngine {
    pub min_val: f64,
    pub max_val: f64,
    pub num_bins: usize,
    pub window_size: usize,
    pub step: usize,
    pub c_th: usize,
    pub alpha: f64,
    pub threshold: f64,
    pub step_size: f64,
    pub num_fitted: usize,
    util: VecDeque<f64>,
    hypotheses: Vec<Vec<f64>>,
    counts: Vec<usize>,
}

impl Default for RelativeEntropyEngine {
    fn default() -> Self {
        Self::new(0.0, 1.0, 5, 52, 1, 1, 0.01).expect("default RelativeEntropy config is valid")
    }
}

impl RelativeEntropyEngine {
    pub fn new(
        min_val: f64,
        max_val: f64,
        num_bins: usize,
        window_size: usize,
        step: usize,
        c_th: usize,
        alpha: f64,
    ) -> KernelResult<Self> {
        if !min_val.is_finite() || !max_val.is_finite() {
            return Err(KernelError::InvalidArgument(
                "min_val and max_val must be finite.".into(),
            ));
        }
        if min_val > max_val {
            return Err(KernelError::InvalidArgument(format!(
                "min_val must not exceed max_val, got min_val={min_val} and max_val={max_val}."
            )));
        }
        if num_bins < 2 {
            return Err(KernelError::InvalidArgument(
                "num_bins must be at least 2.".into(),
            ));
        }
        if window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 1.".into(),
            ));
        }
        if step < 1 {
            return Err(KernelError::InvalidArgument(
                "step must be at least 1.".into(),
            ));
        }
        if c_th < 1 {
            return Err(KernelError::InvalidArgument(
                "c_th must be at least 1.".into(),
            ));
        }
        if !alpha.is_finite() || !(0.0 < alpha && alpha < 1.0) {
            return Err(KernelError::InvalidArgument(format!(
                "alpha must be strictly between 0 and 1, got {alpha}."
            )));
        }
        let threshold = chi2_isf(alpha, num_bins - 1);
        let step_size = (max_val - min_val) / num_bins as f64;
        Ok(Self {
            min_val,
            max_val,
            num_bins,
            window_size,
            step,
            c_th,
            alpha,
            threshold,
            step_size,
            num_fitted: 0,
            util: VecDeque::with_capacity(window_size),
            hypotheses: Vec::new(),
            counts: Vec::new(),
        })
    }

    #[inline]
    fn closes_window(&self, position: usize) -> bool {
        position >= self.window_size && (position - self.window_size) % self.step == 0
    }

    fn histogram(&self, window: &[f64]) -> Vec<f64> {
        let mut bins = vec![0.0f64; self.num_bins];
        let inv_w = 1.0 / window.len() as f64;
        for &raw in window {
            let val = raw.clamp(self.min_val, self.max_val);
            let level = ((val - self.min_val) / self.step_size)
                .ceil()
                .clamp(1.0, self.num_bins as f64) as usize;
            bins[level - 1] += inv_w;
        }
        bins
    }

    fn agreement_hypothesis(&self, p_hat: &[f64]) -> Option<usize> {
        if self.hypotheses.is_empty() {
            return None;
        }
        let p_sum: f64 = p_hat.iter().sum();
        let w_f = 2.0 * self.window_size as f64;
        let mut best_idx = 0usize;
        let mut best_val = f64::INFINITY;
        for (idx, hyp) in self.hypotheses.iter().enumerate() {
            let q_sum: f64 = hyp.iter().sum();
            let mut kl = 0.0f64;
            for (&pi_raw, &qi_raw) in p_hat.iter().zip(hyp.iter()) {
                let p = pi_raw / p_sum;
                let q = qi_raw / q_sum;
                if p > 0.0 {
                    if q > 0.0 {
                        kl += p * (p / q).ln();
                    } else {
                        kl = f64::INFINITY;
                        break;
                    }
                }
            }
            let stat = w_f * kl;
            if stat < best_val || (idx == 0 && stat.is_nan()) {
                best_val = stat;
                best_idx = idx;
            }
        }
        if best_val < self.threshold {
            Some(best_idx)
        } else {
            None
        }
    }

    fn score_window(&self, index: Option<usize>) -> f64 {
        match index {
            None => 1.0,
            Some(idx) => {
                if self.counts[idx] + 1 <= self.c_th {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    fn fit_window(&mut self, p_hat: Vec<f64>, index: Option<usize>) {
        if let Some(idx) = index {
            self.counts[idx] += 1;
        } else {
            self.hypotheses.push(p_hat);
            self.counts.push(1);
        }
    }

    fn push_util(&mut self, x: f64) {
        if self.util.len() == self.window_size {
            self.util.pop_front();
        }
        self.util.push_back(x);
    }

    pub fn fit_scalar(&mut self, x: f64) -> KernelResult<()> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "RelativeEntropy does not accept NaN inputs",
            ));
        }
        self.push_util(x);
        self.num_fitted += 1;
        if self.step_size != 0.0 && self.closes_window(self.num_fitted) {
            let win: Vec<f64> = self.util.iter().copied().collect();
            let p_hat = self.histogram(&win);
            let idx = self.agreement_hypothesis(&p_hat);
            self.fit_window(p_hat, idx);
        }
        Ok(())
    }

    pub fn score_scalar(&self, x: f64) -> KernelResult<f64> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "RelativeEntropy does not accept NaN inputs",
            ));
        }
        if self.step_size == 0.0
            || !self.closes_window(self.num_fitted + 1)
            || self.hypotheses.is_empty()
        {
            return Ok(0.0);
        }
        let take = (self.window_size - 1).min(self.util.len());
        let skip = self.util.len() - take;
        let mut win = Vec::with_capacity(take + 1);
        win.extend(self.util.iter().skip(skip).copied());
        win.push(x);
        let p_hat = self.histogram(&win);
        let idx = self.agreement_hypothesis(&p_hat);
        Ok(self.score_window(idx))
    }

    pub fn fit_score_scalar(&mut self, x: f64) -> KernelResult<f64> {
        if x.is_nan() {
            return Err(KernelError::NanInput(
                "RelativeEntropy does not accept NaN inputs",
            ));
        }
        self.push_util(x);
        self.num_fitted += 1;
        if self.step_size == 0.0 || !self.closes_window(self.num_fitted) {
            return Ok(0.0);
        }
        let win: Vec<f64> = self.util.iter().copied().collect();
        let p_hat = self.histogram(&win);
        let idx = self.agreement_hypothesis(&p_hat);
        let score = if self.hypotheses.is_empty() {
            0.0
        } else {
            self.score_window(idx)
        };
        self.fit_window(p_hat, idx);
        Ok(score)
    }

    pub fn m(&self) -> usize {
        self.hypotheses.len()
    }

    pub fn counts_vec(&self) -> Vec<usize> {
        self.counts.clone()
    }

    pub fn util_vec(&self) -> Vec<f64> {
        self.util.iter().copied().collect()
    }

    pub fn hypotheses_flat(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.hypotheses.len() * self.num_bins);
        for hyp in &self.hypotheses {
            out.extend_from_slice(hyp);
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.min_val);
        w.write_f64(self.max_val);
        w.write_usize(self.num_bins);
        w.write_usize(self.window_size);
        w.write_usize(self.step);
        w.write_usize(self.c_th);
        w.write_f64(self.alpha);
        w.write_usize(self.num_fitted);
        let util_v = self.util_vec();
        w.write_vec_f64(&util_v);
        w.write_usize(self.hypotheses.len());
        w.write_vec_usize(&self.counts);
        w.write_vec_f64(&self.hypotheses_flat());
        w.finish(ModelTag::RelativeEntropy)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::RelativeEntropy)?;
        let min_val = r.read_f64()?;
        let max_val = r.read_f64()?;
        let num_bins = r.read_usize()?;
        let window_size = r.read_usize()?;
        let step = r.read_usize()?;
        let c_th = r.read_usize()?;
        let alpha = r.read_f64()?;
        let num_fitted = r.read_usize()?;
        let util_v = r.read_vec_f64(1_000_000)?;
        let m = r.read_usize()?;
        let counts = r.read_vec_usize(1_000_000)?;
        let hyp_flat = r.read_vec_f64(10_000_000)?;
        r.finish()?;

        let mut eng = Self::new(min_val, max_val, num_bins, window_size, step, c_th, alpha)?;
        let expected_hyp = m
            .checked_mul(eng.num_bins)
            .ok_or_else(|| KernelError::CorruptSnapshot("RelativeEntropy hyp overflow".into()))?;
        if util_v.len() > eng.window_size || counts.len() != m || hyp_flat.len() != expected_hyp {
            return Err(KernelError::CorruptSnapshot(
                "Invalid RelativeEntropy snapshot state".into(),
            ));
        }
        eng.num_fitted = num_fitted;
        eng.util.extend(util_v);
        eng.counts = counts;
        eng.hypotheses = hyp_flat
            .chunks_exact(eng.num_bins)
            .map(|c| c.to_vec())
            .collect();
        Ok(eng)
    }
}

impl StreamingDetector for RelativeEntropyEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "RelativeEntropy expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "RelativeEntropy expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "RelativeEntropy expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "RelativeEntropyEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyRelativeEntropyEngine {
    pub(crate) inner: RelativeEntropyEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRelativeEntropyEngine {
    #[new]
    #[pyo3(signature = (min_val=0.0, max_val=1.0, num_bins=5, window_size=52, step=1, c_th=1, alpha=0.01))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        min_val: f64,
        max_val: f64,
        num_bins: usize,
        window_size: usize,
        step: usize,
        c_th: usize,
        alpha: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: RelativeEntropyEngine::new(
                min_val,
                max_val,
                num_bins,
                window_size,
                step,
                c_th,
                alpha,
            )?,
        })
    }

    #[getter]
    fn m(&self) -> usize {
        self.inner.m()
    }

    #[getter]
    fn num_fitted(&self) -> usize {
        self.inner.num_fitted
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    fn counts(&self) -> Vec<usize> {
        self.inner.counts_vec()
    }

    fn util(&self) -> Vec<f64> {
        self.inner.util_vec()
    }

    fn hypotheses<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.hypotheses_flat())
    }

    fn fit_scalar(&mut self, value: f64) -> PyResult<()> {
        Ok(self.inner.fit_scalar(value)?)
    }

    fn score_scalar(&self, value: f64) -> PyResult<f64> {
        Ok(self.inner.score_scalar(value)?)
    }

    fn fit_score_scalar(&mut self, value: f64) -> PyResult<f64> {
        Ok(self.inner.fit_score_scalar(value)?)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "RelativeEntropy")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "RelativeEntropy")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "RelativeEntropy")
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

    fn score_batch_f32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f32(&self.inner, py, x)
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: RelativeEntropyEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = RelativeEntropyEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_isf_and_relative_entropy_roundtrip() {
        assert!((chi2_isf(0.01, 4) - 13.276_704_135_987_622).abs() < 1e-10);
        assert!((chi2_isf(0.05, 1) - 3.841_458_820_694_124).abs() < 1e-10);

        let mut eng = RelativeEntropyEngine::new(0.0, 1.0, 5, 5, 1, 1, 0.01).unwrap();
        for _ in 0..5 {
            assert_eq!(eng.fit_score_scalar(0.2).unwrap(), 0.0);
        }
        assert_eq!(eng.score_scalar(0.2).unwrap(), 0.0);
        assert_eq!(eng.score_scalar(0.9).unwrap(), 1.0);

        let snap = eng.to_bytes();
        let restored = RelativeEntropyEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(0.9).unwrap(), restored.score_scalar(0.9).unwrap());
    }
}
