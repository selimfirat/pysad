use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const EPS_IRLS: f64 = 1e-5;

#[inline]
fn tricube_weight(r: f64, h: f64) -> f64 {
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

fn moving_average(x: &[f64], length: usize) -> Vec<f64> {
    let n = x.len();
    if n < length || length == 0 {
        return Vec::new();
    }
    let out_len = n - length + 1;
    let x0 = x[0];
    let mut cs = Vec::with_capacity(n + 1);
    cs.push(0.0f64);
    let mut acc = 0.0f64;
    for &v in x {
        acc += v - x0;
        cs.push(acc);
    }
    let mut out = Vec::with_capacity(out_len);
    let inv = 1.0 / (length as f64);
    for i in 0..out_len {
        out.push(x0 + (cs[i + length] - cs[i]) * inv);
    }
    out
}

fn loess_smooth_series(
    y: &[f64],
    length: usize,
    degree: usize,
    jump: usize,
    rw: Option<&[f64]>,
) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return y.to_vec();
    }
    let width = length.min(n);
    let step = jump.min(n - 1).max(1);
    let mut fit: Vec<usize> = (0..n).step_by(step).collect();
    if *fit.last().unwrap() != n - 1 {
        fit.push(n - 1);
    }
    let half_extra = length.saturating_sub(n) / 2;
    let rng_val = (n - 1) as f64;
    let mut ys = Vec::with_capacity(fit.len());
    let mut w = vec![0.0f64; width];

    for &f_idx in &fit {
        let left_raw = (f_idx as isize) + 1 - (length.div_ceil(2) as isize);
        let nleft = left_raw.clamp(0, (n - width) as isize) as usize;
        let xs = (f_idx as f64) + 1.0;
        let h = (xs - ((nleft + 1) as f64)).max((nleft + width) as f64 - xs) + (half_extra as f64);

        let mut total = 0.0f64;
        for (m, w_m) in w.iter_mut().enumerate().take(width) {
            let idx = nleft + m;
            let j_pos = (idx as f64) + 1.0;
            let mut weight = tricube_weight((j_pos - xs).abs(), h);
            if let Some(rw_slice) = rw {
                weight *= rw_slice[idx];
            }
            *w_m = weight;
            total += weight;
        }
        if total <= 0.0 {
            ys.push(y[f_idx]);
            continue;
        }
        let inv_tot = 1.0 / total;
        for v in &mut w {
            *v *= inv_tot;
        }
        if degree > 0 && h > 0.0 {
            let mut center = 0.0f64;
            for (m, &w_m) in w.iter().enumerate().take(width) {
                let j_pos = ((nleft + m) as f64) + 1.0;
                center += w_m * j_pos;
            }
            let mut c = 0.0f64;
            for (m, &w_m) in w.iter().enumerate().take(width) {
                let d = (((nleft + m) as f64) + 1.0) - center;
                c += w_m * d * d;
            }
            if c.sqrt() > 0.001 * rng_val {
                let slope = (xs - center) / c;
                for (m, w_m) in w.iter_mut().enumerate().take(width) {
                    let d = (((nleft + m) as f64) + 1.0) - center;
                    *w_m *= slope * d + 1.0;
                }
            }
        }
        let mut sum_y = 0.0f64;
        for (m, &w_m) in w.iter().enumerate().take(width) {
            sum_y += w_m * y[nleft + m];
        }
        ys.push(sum_y);
    }

    if fit.len() == n {
        return ys;
    }
    let mut out = vec![0.0f64; n];
    for seg in 0..(fit.len() - 1) {
        let x0 = fit[seg];
        let x1 = fit[seg + 1];
        let y0 = ys[seg];
        let y1 = ys[seg + 1];
        let span = (x1 - x0) as f64;
        for (p, out_p) in out.iter_mut().enumerate().take(x1 + 1).skip(x0) {
            let t = ((p - x0) as f64) / span;
            *out_p = y0 + t * (y1 - y0);
        }
    }
    out
}

/// Exact port of `modified_stl_residual._periodic_stl_seasonal` (R's `stl(s.window="periodic", robust=True)`).
pub fn periodic_stl_seasonal(y: &[f64], period: usize, robust: bool) -> Vec<f64> {
    let n = y.len();
    let seasonal_length = 10 * n + 1;
    let mut trend_length = ((1.5 * (period as f64)) / (1.0 - 1.5 / (seasonal_length as f64))).ceil() as usize;
    if trend_length % 2 == 0 {
        trend_length += 1;
    }
    let low_pass_length = period + usize::from(period % 2 == 0);
    let (num_inner, num_outer) = if robust { (1usize, 15usize) } else { (2usize, 0usize) };

    let num_cycles = n.div_ceil(period);
    let k_per_phase: Vec<usize> = (0..period).map(|p| (n - 1 - p) / period + 1).collect();

    let mut trend = vec![0.0f64; n];
    let mut season = vec![0.0f64; n];
    let mut rw: Option<Vec<f64>> = None;
    let mut extended = vec![0.0f64; n + 2 * period];

    let jump_lp = low_pass_length.div_ceil(10);
    let jump_tr = trend_length.div_ceil(10);

    for outer in 0..=num_outer {
        for _ in 0..num_inner {
            for p in 0..period {
                let k = k_per_phase[p];
                let xs_arr = [0.0f64, 1.0, k as f64, (k as f64) + 1.0];
                let mut fits = [f64::NAN; 4];
                for s_idx in 0..4 {
                    let xs = xs_arr[s_idx];
                    let h = (xs - 1.0).max((k as f64) - xs)
                        + ((seasonal_length.saturating_sub(k)) / 2) as f64;
                    let mut numer = 0.0f64;
                    let mut denom = 0.0f64;
                    for c in 0..k {
                        let raw_idx = p + c * period;
                        let y_val = y[raw_idx] - trend[raw_idx];
                        let j_pos = (c as f64) + 1.0;
                        let mut w = tricube_weight((j_pos - xs).abs(), h);
                        if let Some(ref rw_vec) = rw {
                            w *= rw_vec[raw_idx];
                        }
                        numer += w * y_val;
                        denom += w;
                    }
                    if denom > 0.0 {
                        fits[s_idx] = numer / denom;
                    }
                }
                let y_first = y[p] - trend[p];
                let y_last = y[p + (k - 1) * period] - trend[p + (k - 1) * period];
                let first = if fits[1].is_nan() { y_first } else { fits[1] };
                let last = if fits[2].is_nan() { y_last } else { fits[2] };
                let c0 = if fits[0].is_nan() { first } else { fits[0] };
                let ck1 = if fits[3].is_nan() { last } else { fits[3] };
                let delta = (last - first) / ((k - 1) as f64);

                // Write extended slots: slot c in 0..=k+1 corresponds to index p + c * period
                for c in 0..=(k + 1) {
                    let val = if c == 0 {
                        c0
                    } else if c == k {
                        last
                    } else if c == k + 1 {
                        ck1
                    } else {
                        first + delta * ((c - 1) as f64)
                    };
                    let idx = p + c * period;
                    if idx < n + 2 * period {
                        extended[idx] = val;
                    }
                }
            }
            let _ = num_cycles;
            let lp1 = moving_average(&extended, period);
            let lp2 = moving_average(&lp1, period);
            let lp3 = moving_average(&lp2, 3);
            let low_pass = loess_smooth_series(&lp3, low_pass_length, 1, jump_lp, None);
            for i in 0..n {
                season[i] = extended[period + i] - low_pass[i];
            }
            let mut detrended = vec![0.0f64; n];
            for i in 0..n {
                detrended[i] = y[i] - season[i];
            }
            trend = loess_smooth_series(&detrended, trend_length, 1, jump_tr, rw.as_deref());
        }
        if outer == num_outer {
            break;
        }
        let mut residual: Vec<f64> = (0..n).map(|i| (y[i] - (trend[i] + season[i])).abs()).collect();
        residual.sort_by(|a, b| a.total_cmp(b));
        let cmad = 3.0 * (residual[n / 2] + residual[n - n / 2 - 1]);
        let mut new_rw = vec![0.0f64; n];
        for i in 0..n {
            let r = (y[i] - (trend[i] + season[i])).abs();
            if r <= 0.001 * cmad {
                new_rw[i] = 1.0;
            } else if r <= 0.999 * cmad {
                let ratio = r / cmad;
                let t = 1.0 - ratio * ratio;
                new_rw[i] = t * t;
            }
        }
        rw = Some(new_rw);
    }

    let mut out = vec![0.0f64; n];
    let mut sums = vec![0.0f64; period];
    for (i, &s) in season.iter().enumerate() {
        sums[i % period] += s;
    }
    for (i, out_i) in out.iter_mut().enumerate() {
        let p = i % period;
        *out_i = sums[p] / (k_per_phase[p] as f64);
    }
    out
}

#[derive(Debug, Clone, Default)]
pub struct OneShotStlEngine {
    pub period: usize,
    pub lam: f64,
    pub num_init_periods: usize,
    pub num_iterations: usize,
    pub shift_window: usize,
    pub shift_threshold: f64,
    init_values: Option<Vec<f64>>,
    pub seasonal: Vec<f64>,
    pub num_online: usize,
    // Population VarianceMeter over unshifted residuals
    res_count: usize,
    res_mean: f64,
    res_m2: f64,
    // Online banded Doolittle state: flattened for `num_iterations` iterations
    l_state: Vec<[f64; 32]>, // [iter][8 * 4]
    d_state: Vec<[f64; 4]>,
    z_state: Vec<[f64; 4]>,
    p_state: Vec<[f64; 2]>,
    q_state: Vec<[f64; 2]>,
    rhs: [f64; 4], // (2, 2) flattened
}

impl OneShotStlEngine {
    pub fn new(
        period: usize,
        lam: f64,
        num_init_periods: usize,
        num_iterations: usize,
        shift_window: usize,
        shift_threshold: f64,
    ) -> KernelResult<Self> {
        if period < 2 {
            return Err(KernelError::InvalidArgument("period must be >= 2".into()));
        }
        if num_init_periods < 3 {
            return Err(KernelError::InvalidArgument(
                "num_init_periods must be >= 3".into(),
            ));
        }
        if num_iterations == 0 {
            return Err(KernelError::InvalidArgument(
                "num_iterations must be >= 1".into(),
            ));
        }
        Ok(Self {
            period,
            lam,
            num_init_periods,
            num_iterations,
            shift_window,
            shift_threshold,
            init_values: Some(Vec::with_capacity(num_init_periods * period)),
            seasonal: vec![0.0f64; period],
            num_online: 0,
            res_count: 0,
            res_mean: 0.0,
            res_m2: 0.0,
            l_state: vec![[0.0; 32]; num_iterations],
            d_state: vec![[1.0; 4]; num_iterations],
            z_state: vec![[0.0; 4]; num_iterations],
            p_state: vec![[0.0; 2]; num_iterations],
            q_state: vec![[0.0; 2]; num_iterations],
            rhs: [0.0; 4],
        })
    }

    pub fn set_seasonal(&mut self, seasonal: &[f64]) -> KernelResult<()> {
        if seasonal.len() != self.period {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected seasonal length {}, got {}",
                self.period,
                seasonal.len()
            )));
        }
        self.seasonal.copy_from_slice(seasonal);
        self.init_values = None;
        Ok(())
    }

    #[inline]
    fn online_doolittle(
        a: &[[f64; 6]; 6],
        b: &[f64; 6],
        l_old: &[f64; 32],
        d_old: &[f64; 4],
        z_old: &[f64; 4],
    ) -> ([f64; 3], f64, [f64; 32], [f64; 4], [f64; 4]) {
        let mut l = [[0.0f64; 10]; 10];
        for r in 0..8 {
            for c in 0..4 {
                l[r][c] = l_old[r * 4 + c];
            }
        }
        let mut d = [0.0f64; 10];
        d[..4].copy_from_slice(d_old);
        let mut z = [0.0f64; 10];
        z[..4].copy_from_slice(z_old);
        z[4..10].copy_from_slice(b);

        for k in 4..10 {
            let mut d_k = a[k - 4][k - 4];
            let mut z_k = z[k];
            let mut dl = [0.0f64; 4];
            for (idx, dl_val) in dl.iter_mut().enumerate() {
                let col = k - 4 + idx;
                let lk = l[k][col];
                *dl_val = d[col] * lk;
                d_k -= *dl_val * lk;
                z_k -= lk * z[col];
            }
            d[k] = d_k;
            z[k] = z_k;
            for r in (k + 1)..(k + 5).min(10) {
                let mut sum = 0.0f64;
                for idx in 0..4 {
                    sum += l[r][k - 4 + idx] * dl[idx];
                }
                l[r][k] = (a[r - 4][k - 4] - sum) / d_k;
            }
        }

        let mut x = [0.0f64; 6];
        for i in 0..6 {
            x[i] = z[i + 4] / d[i + 4];
        }
        for j in (0..=4).rev() {
            let hi = (j + 5).min(6);
            let mut sub = 0.0f64;
            for c in (j + 1)..hi {
                sub += l[c + 4][j + 4] * x[c];
            }
            x[j] -= sub;
        }

        let mut l_next = [0.0f64; 32];
        for r in 0..8 {
            for c in 0..4 {
                l_next[r * 4 + c] = l[r + 2][c + 2];
            }
        }
        let d_next = [d[2], d[3], d[4], d[5]];
        let z_next = [z[2], z[3], z[4], z[5]];
        ([x[0], x[2], x[4]], x[5], l_next, d_next, z_next)
    }

    #[allow(clippy::type_complexity)]
    fn decompose(
        &self,
        y: f64,
        v: f64,
    ) -> (
        f64,
        f64,
        (Vec<[f64; 32]>, Vec<[f64; 4]>, Vec<[f64; 4]>, Vec<[f64; 2]>, Vec<[f64; 2]>, [f64; 4]),
    ) {
        let num_online = self.num_online;
        let mut base_a = [[0.0f64; 6]; 6];
        for k in 0..3 {
            if num_online + k >= 2 {
                base_a[2 * k][2 * k] = 1.0;
                base_a[2 * k][2 * k + 1] = 1.0;
                base_a[2 * k + 1][2 * k] = 1.0;
                base_a[2 * k + 1][2 * k + 1] = 2.0;
            } else {
                base_a[2 * k][2 * k] = 1.0;
                base_a[2 * k + 1][2 * k + 1] = 1.0;
            }
        }
        let b = [self.rhs[0], self.rhs[1], self.rhs[2], self.rhs[3], y, y + v];

        let niters = self.num_iterations;
        let mut l_out = vec![[0.0f64; 32]; niters];
        let mut d_out = vec![[0.0f64; 4]; niters];
        let mut z_out = vec![[0.0f64; 4]; niters];
        let mut p_out = vec![[0.0f64; 2]; niters];
        let mut q_out = vec![[0.0f64; 2]; niters];

        const D1: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]];
        const D2: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [-2.0, 1.0, 0.0], [1.0, -2.0, 1.0]];

        let mut p_new = 1.0f64;
        let mut q_new = 1.0f64;
        let mut last_tau2 = 0.0f64;
        let mut last_s = 0.0f64;

        for i in 0..niters {
            let p_c = if num_online >= 1 { p_new } else { 0.0 };
            let q_c = if num_online >= 2 { q_new } else { 0.0 };
            let p_i = [self.p_state[i][0], self.p_state[i][1], p_c];
            let q_i = [self.q_state[i][0], self.q_state[i][1], q_c];

            let mut a_i = base_a;
            // Penalty submatrix over (tau_a, tau_b, tau_c) = D1^T diag(p_i) D1 + D2^T diag(q_i) D2
            for r in 0..3 {
                for c in 0..3 {
                    let mut pen = 0.0f64;
                    for row in 0..3 {
                        pen += D1[row][r] * p_i[row] * D1[row][c]
                            + D2[row][r] * q_i[row] * D2[row][c];
                    }
                    a_i[2 * r][2 * c] += self.lam * pen;
                }
            }

            let (tau, s, l_i, d_i, z_i) = Self::online_doolittle(
                &a_i,
                &b,
                &self.l_state[i],
                &self.d_state[i],
                &self.z_state[i],
            );
            l_out[i] = l_i;
            d_out[i] = d_i;
            z_out[i] = z_i;
            p_out[i] = [p_i[1], p_i[2]];
            q_out[i] = [q_i[1], q_i[2]];

            p_new = 0.5 / ((tau[2] - tau[1]).abs() + EPS_IRLS);
            q_new = 0.5 / ((tau[2] - 2.0 * tau[1] + tau[0]).abs() + EPS_IRLS);
            last_tau2 = tau[2];
            last_s = s;
        }
        (
            last_tau2,
            last_s,
            (l_out, d_out, z_out, p_out, q_out, [b[2], b[3], b[4], b[5]]),
        )
    }

    pub fn step_scalar(&mut self, y: f64, update: bool) -> f64 {
        if let Some(ref mut buf) = self.init_values {
            if update {
                buf.push(y);
                if buf.len() == self.num_init_periods * self.period {
                    let seas = periodic_stl_seasonal(buf, self.period, true);
                    self.seasonal.copy_from_slice(&seas[..self.period]);
                    self.init_values = None;
                }
            }
            return 0.0;
        }

        let phase = self.num_online % self.period;
        let (mut _trend, mut seasonal, mut state) = self.decompose(y, self.seasonal[phase]);
        let unshifted = y - _trend - seasonal;
        let mut residual = unshifted;

        let var = if self.res_count > 0 {
            self.res_m2 / (self.res_count as f64)
        } else {
            0.0
        };
        if self.shift_window > 0
            && self.res_count > 0
            && (unshifted - self.res_mean).abs() > self.shift_threshold * var.max(0.0).sqrt()
        {
            let sw = self.shift_window as isize;
            let period_i = self.period as isize;
            for shift in -sw..=sw {
                if shift == 0 {
                    continue;
                }
                let idx = ((phase as isize + shift).rem_euclid(period_i)) as usize;
                let (tr_s, se_s, st_s) = self.decompose(y, self.seasonal[idx]);
                let res_s = y - tr_s - se_s;
                if res_s.abs() < residual.abs() {
                    _trend = tr_s;
                    seasonal = se_s;
                    state = st_s;
                    residual = res_s;
                }
            }
        }

        if update {
            self.l_state = state.0;
            self.d_state = state.1;
            self.z_state = state.2;
            self.p_state = state.3;
            self.q_state = state.4;
            self.rhs = state.5;
            self.seasonal[phase] = seasonal;
            self.res_count += 1;
            let delta = unshifted - self.res_mean;
            self.res_mean += delta / (self.res_count as f64);
            self.res_m2 += delta * (unshifted - self.res_mean);
            self.num_online += 1;
        }
        residual
    }

    pub fn fit_transform_batch(&mut self, xs: &[f64], out: &mut [f64]) {
        for (i, &y) in xs.iter().enumerate() {
            out[i] = self.step_scalar(y, true);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.period);
        w.write_f64(self.lam);
        w.write_usize(self.num_init_periods);
        w.write_usize(self.num_iterations);
        w.write_usize(self.shift_window);
        w.write_f64(self.shift_threshold);
        match &self.init_values {
            Some(buf) => {
                w.write_bool(true);
                w.write_vec_f64(buf);
            }
            None => w.write_bool(false),
        }
        w.write_vec_f64(&self.seasonal);
        w.write_usize(self.num_online);
        w.write_usize(self.res_count);
        w.write_f64(self.res_mean);
        w.write_f64(self.res_m2);
        w.write_vec_f64(&self.rhs);
        for i in 0..self.num_iterations {
            w.write_vec_f64(&self.l_state[i]);
            w.write_vec_f64(&self.d_state[i]);
            w.write_vec_f64(&self.z_state[i]);
            w.write_vec_f64(&self.p_state[i]);
            w.write_vec_f64(&self.q_state[i]);
        }
        w.finish(ModelTag::OneShotStl)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::OneShotStl)?;
        let period = r.read_usize()?;
        let lam = r.read_f64()?;
        let num_init_periods = r.read_usize()?;
        let num_iterations = r.read_usize()?;
        let shift_window = r.read_usize()?;
        let shift_threshold = r.read_f64()?;
        let init_values = if r.read_bool()? {
            Some(r.read_vec_f64(50_000_000)?)
        } else {
            None
        };
        let seasonal = r.read_vec_f64(10_000_000)?;
        let num_online = r.read_usize()?;
        let res_count = r.read_usize()?;
        let res_mean = r.read_f64()?;
        let res_m2 = r.read_f64()?;
        let rhs_v = r.read_vec_f64(4)?;
        let rhs: [f64; 4] = rhs_v
            .try_into()
            .map_err(|_| KernelError::CorruptSnapshot("Invalid rhs len".into()))?;
        if num_iterations == 0 || num_iterations > 1000 {
            return Err(KernelError::CorruptSnapshot("Invalid num_iterations".into()));
        }
        let mut l_state = Vec::with_capacity(num_iterations);
        let mut d_state = Vec::with_capacity(num_iterations);
        let mut z_state = Vec::with_capacity(num_iterations);
        let mut p_state = Vec::with_capacity(num_iterations);
        let mut q_state = Vec::with_capacity(num_iterations);
        for _ in 0..num_iterations {
            l_state.push(
                r.read_vec_f64(32)?
                    .try_into()
                    .map_err(|_| KernelError::CorruptSnapshot("Invalid L len".into()))?,
            );
            d_state.push(
                r.read_vec_f64(4)?
                    .try_into()
                    .map_err(|_| KernelError::CorruptSnapshot("Invalid D len".into()))?,
            );
            z_state.push(
                r.read_vec_f64(4)?
                    .try_into()
                    .map_err(|_| KernelError::CorruptSnapshot("Invalid z len".into()))?,
            );
            p_state.push(
                r.read_vec_f64(2)?
                    .try_into()
                    .map_err(|_| KernelError::CorruptSnapshot("Invalid p len".into()))?,
            );
            q_state.push(
                r.read_vec_f64(2)?
                    .try_into()
                    .map_err(|_| KernelError::CorruptSnapshot("Invalid q len".into()))?,
            );
        }
        r.finish()?;
        Ok(Self {
            period,
            lam,
            num_init_periods,
            num_iterations,
            shift_window,
            shift_threshold,
            init_values,
            seasonal,
            num_online,
            res_count,
            res_mean,
            res_m2,
            l_state,
            d_state,
            z_state,
            p_state,
            q_state,
            rhs,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "OneShotStlEngine", module = "pysad_kernels")]
pub struct PyOneShotStlEngine {
    pub inner: OneShotStlEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyOneShotStlEngine {
    #[new]
    #[pyo3(signature = (period=12, lam=1.0, num_init_periods=4, num_iterations=8, shift_window=0, shift_threshold=5.0))]
    fn new(
        period: usize,
        lam: f64,
        num_init_periods: usize,
        num_iterations: usize,
        shift_window: usize,
        shift_threshold: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: OneShotStlEngine::new(
                period,
                lam,
                num_init_periods,
                num_iterations,
                shift_window,
                shift_threshold,
            )?,
        })
    }

    fn set_seasonal(&mut self, seasonal: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let v: Vec<f64> = seasonal.as_array().iter().copied().collect();
        self.inner.set_seasonal(&v)?;
        Ok(())
    }

    fn fit_partial(&mut self, x: f64) {
        let _ = self.inner.step_scalar(x, true);
    }

    fn transform_partial(&mut self, x: f64) -> f64 {
        self.inner.step_scalar(x, false)
    }

    fn fit_transform_partial(&mut self, x: f64) -> f64 {
        self.inner.step_scalar(x, true)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        if d != 1 {
            return Err(KernelError::ShapeMismatch("OneShotSTL expects 1 feature".into()).into());
        }
        let owned;
        let slice = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n];
        py.detach(|| self.inner.fit_transform_batch(slice, &mut out));
        Ok(out.into_pyarray(py))
    }

    #[getter]
    fn num_online(&self) -> usize {
        self.inner.num_online
    }

    #[getter]
    fn shift_window(&self) -> usize {
        self.inner.shift_window
    }

    #[setter]
    fn set_shift_window(&mut self, value: usize) {
        self.inner.shift_window = value;
    }

    #[getter]
    fn residual_stats(&self) -> (usize, f64, f64) {
        (self.inner.res_count, self.inner.res_mean, self.inner.res_m2)
    }

    fn seasonal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.inner.seasonal)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: OneShotStlEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = OneShotStlEngine::from_bytes(state)?;
        Ok(())
    }
}
