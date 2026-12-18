#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::dot_f64;
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct InqmadEngine {
    pub input_shape: usize,
    pub dim_x: usize,
    pub gamma: f64,
    pub initial_size: usize,
    pub alpha: f64,
    pub beta: f64,
    pub learning_rate: f64,
    rng: Mt19937,
    weights: Vec<f64>, // (input_shape, dim_x)
    offset: Vec<f64>,  // (dim_x,)
    initial_buf: Option<Vec<f64>>,
    initial_len: usize,
    warmup_min: Option<Vec<f64>>,
    warmup_max: Option<Vec<f64>>,
    feature_min: Option<Vec<f64>>,
    feature_range: Option<Vec<f64>>,
    states_buf: Option<Vec<f64>>, // (cap, dim_x)
    weights_buf: Option<Vec<f64>>,
    num_states: usize,
    cap_states: usize,
    rho: Option<Vec<f64>>, // (dim_x, dim_x), lower triangle is authoritative when rho_dirty is true
    rho_scale: f64,
    rho_dirty: bool,
    pub tau: Option<f64>,
}

impl InqmadEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_shape: usize,
        dim_x: usize,
        sigma: f64,
        initial_size: usize,
        alpha: f64,
        beta: f64,
        learning_rate: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::new_with_rng(
            input_shape,
            dim_x,
            sigma,
            initial_size,
            alpha,
            beta,
            learning_rate,
            Mt19937::from_seed(seed),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_rng(
        input_shape: usize,
        dim_x: usize,
        sigma: f64,
        initial_size: usize,
        alpha: f64,
        beta: f64,
        learning_rate: f64,
        mut rng: Mt19937,
    ) -> KernelResult<Self> {
        if input_shape == 0 || dim_x == 0 || initial_size == 0 {
            return Err(KernelError::InvalidArgument(
                "input_shape, dim_x, and initial_size must be >= 1.".into(),
            ));
        }
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(KernelError::InvalidArgument(format!(
                "sigma must be positive and finite, got {sigma}."
            )));
        }
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(KernelError::InvalidArgument(format!(
                "alpha must be in [0, 1], got {alpha}."
            )));
        }
        if !beta.is_finite() || !(0.0..=1.0).contains(&beta) {
            return Err(KernelError::InvalidArgument(format!(
                "beta must be in [0, 1], got {beta}."
            )));
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(KernelError::InvalidArgument(format!(
                "learning_rate must be positive and finite, got {learning_rate}."
            )));
        }
        let gamma = 1.0 / (2.0 * sigma * sigma);
        let weight_scale = (2.0 * gamma).sqrt();
        let weights: Vec<f64> = (0..(input_shape * dim_x))
            .map(|_| weight_scale * rng.standard_normal())
            .collect();
        let offset: Vec<f64> = (0..dim_x)
            .map(|_| rng.uniform(0.0, 2.0 * std::f64::consts::PI))
            .collect();
        Ok(Self {
            input_shape,
            dim_x,
            gamma,
            initial_size,
            alpha,
            beta,
            learning_rate,
            rng,
            weights,
            offset,
            initial_buf: Some(Vec::with_capacity(initial_size * input_shape)),
            initial_len: 0,
            warmup_min: None,
            warmup_max: None,
            feature_min: None,
            feature_range: None,
            states_buf: None,
            weights_buf: None,
            num_states: 0,
            cap_states: 0,
            rho: None,
            rho_scale: 1.0,
            rho_dirty: false,
            tau: None,
        })
    }

    #[inline]
    fn check_input(&self, x: &[f64]) -> KernelResult<()> {
        if x.len() != self.input_shape {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.input_shape,
                x.len()
            )));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::NanInput("Inqmad"));
        }
        Ok(())
    }

    fn warmup_density(&self, x: &[f64]) -> f64 {
        if self.initial_len == 0 {
            return 0.0;
        }
        let (Some(buf), Some(wmin), Some(wmax)) =
            (&self.initial_buf, &self.warmup_min, &self.warmup_max)
        else {
            return 0.0;
        };
        let d = self.input_shape;
        let inv_range: Vec<f64> = wmax
            .iter()
            .zip(wmin.iter())
            .map(|(&hi, &lo)| {
                let s = hi - lo;
                if s == 0.0 {
                    1.0
                } else {
                    1.0 / s
                }
            })
            .collect();
        let mut sum = 0.0f64;
        let factor = -2.0 * self.gamma;
        for row in buf.chunks_exact(d).take(self.initial_len) {
            let mut sq = 0.0f64;
            for ((&rv, &xv), &ir) in row.iter().zip(x.iter()).zip(inv_range.iter()) {
                let diff = (rv - xv) * ir;
                sq += diff * diff;
            }
            sum += (factor * sq).exp();
        }
        sum / (self.initial_len as f64)
    }

    fn state_into(&self, x: &[f64], scaled: &mut [f64], psi: &mut [f64]) -> KernelResult<()> {
        let (Some(fmin), Some(frng)) = (&self.feature_min, &self.feature_range) else {
            return Err(KernelError::NotFitted(
                "Inqmad feature scaling bounds are not initialized.".into(),
            ));
        };
        let d = self.input_shape;
        let dim_x = self.dim_x;
        for j in 0..d {
            scaled[j] = (x[j] - fmin[j]) / frng[j];
        }
        psi.copy_from_slice(&self.offset);
        for (j, &sj) in scaled.iter().enumerate() {
            let w_row = &self.weights[j * dim_x..(j + 1) * dim_x];
            for (p, &w) in psi.iter_mut().zip(w_row.iter()) {
                *p += sj * w;
            }
        }
        let mut norm_sq = 0.0f64;
        for p in psi.iter_mut() {
            let c = p.cos();
            *p = c;
            norm_sq += c * c;
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        for p in psi.iter_mut() {
            *p *= inv_norm;
        }
        Ok(())
    }

    fn measure(&self, x: &[f64], psi_out: &mut Vec<f64>) -> KernelResult<(bool, f64)> {
        if self.rho.is_none() && self.states_buf.is_none() {
            return Ok((false, self.warmup_density(x)));
        }
        let mut scaled = vec![0.0f64; self.input_shape];
        psi_out.resize(self.dim_x, 0.0);
        self.state_into(x, &mut scaled, psi_out)?;

        if let (Some(sbuf), Some(wbuf)) = (&self.states_buf, &self.weights_buf) {
            let dim_x = self.dim_x;
            let mut sum = 0.0f64;
            for r in 0..self.num_states {
                let st = &sbuf[r * dim_x..(r + 1) * dim_x];
                let d = dot_f64(st, psi_out);
                sum += wbuf[r] * d * d;
            }
            return Ok((true, self.rho_scale * sum));
        }

        let Some(rho) = &self.rho else {
            return Err(KernelError::NotFitted(
                "Inqmad density matrix is not initialized.".into(),
            ));
        };
        let dim_x = self.dim_x;
        let mut quad = 0.0f64;
        for i in 0..dim_x {
            let pi = psi_out[i];
            let row = &rho[i * dim_x..];
            let off_diag = dot_f64(&row[..i], &psi_out[..i]);
            quad += pi * (row[i] * pi + 2.0 * off_diag);
        }
        Ok((true, self.rho_scale * quad))
    }

    #[allow(clippy::too_many_arguments)]
    fn process_adapt_chunk(
        xb_chunk: &[f32],
        yb_chunk: &[f32],
        target_chunk: &[f32],
        w32: &[f32],
        b32: &[f32],
        d: usize,
        dim_x: usize,
        scale_err: f32,
        eps_norm: f32,
        zx_chunk: &mut [f32],
        zy_chunk: &mut [f32],
        px_chunk: &mut [f32],
        py_chunk: &mut [f32],
        dzx_chunk: &mut [f32],
        dzy_chunk: &mut [f32],
        gb_local: &mut [f32],
    ) {
        let rows = target_chunk.len();
        unsafe {
            matrixmultiply::sgemm(
                rows,
                d,
                dim_x,
                1.0,
                xb_chunk.as_ptr(),
                d as isize,
                1,
                w32.as_ptr(),
                dim_x as isize,
                1,
                0.0,
                zx_chunk.as_mut_ptr(),
                dim_x as isize,
                1,
            );
            matrixmultiply::sgemm(
                rows,
                d,
                dim_x,
                1.0,
                yb_chunk.as_ptr(),
                d as isize,
                1,
                w32.as_ptr(),
                dim_x as isize,
                1,
                0.0,
                zy_chunk.as_mut_ptr(),
                dim_x as isize,
                1,
            );
        }

        gb_local.fill(0.0);
        for (row, &tgt) in target_chunk.iter().enumerate() {
            let off = row * dim_x;
            let mut nxs = 0.0f32;
            let mut nys = 0.0f32;
            for c in 0..dim_x {
                let (sx, cx) = (zx_chunk[off + c] + b32[c]).sin_cos();
                let (sy, cy) = (zy_chunk[off + c] + b32[c]).sin_cos();
                px_chunk[off + c] = cx;
                py_chunk[off + c] = cy;
                dzx_chunk[off + c] = sx;
                dzy_chunk[off + c] = sy;
                nxs += cx * cx;
                nys += cy * cy;
            }
            let nx = nxs.sqrt().max(eps_norm);
            let ny = nys.sqrt().max(eps_norm);
            let inv_nx = 1.0 / nx;
            let inv_ny = 1.0 / ny;
            let mut approx = 0.0f32;
            for c in 0..dim_x {
                let pxn = px_chunk[off + c] * inv_nx;
                let pyn = py_chunk[off + c] * inv_ny;
                px_chunk[off + c] = pxn;
                py_chunk[off + c] = pyn;
                approx += pxn * pyn;
            }
            let err = (approx - tgt) * scale_err;
            let neg_err_nx = -err * inv_nx;
            let neg_err_ny = -err * inv_ny;
            for c in 0..dim_x {
                let pxn = px_chunk[off + c];
                let pyn = py_chunk[off + c];
                let dx = dzx_chunk[off + c] * ((pyn - approx * pxn) * neg_err_nx);
                let dy = dzy_chunk[off + c] * ((pxn - approx * pyn) * neg_err_ny);
                dzx_chunk[off + c] = dx;
                dzy_chunk[off + c] = dy;
                gb_local[c] += dx + dy;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn adapt_features(
        adapt_data: &[f32],
        n_adapt: usize,
        d: usize,
        dim_x: usize,
        weights: &mut [f64],
        offset: &mut [f64],
        gamma: f64,
        learning_rate: f64,
        rng: &mut Mt19937,
    ) {
        let num_steps = 50usize;
        let batch_size = 1024usize;
        let gamma32 = gamma as f32;
        let eps_norm = 1e-8f32;
        let scale_err = 2.0f32 / (batch_size as f32);
        let beta1 = 0.9f64;
        let beta2 = 0.999f64;
        let eps = 1e-7f64;

        let mut m_w = vec![0.0f64; d * dim_x];
        let mut v_w = vec![0.0f64; d * dim_x];
        let mut m_b = vec![0.0f64; dim_x];
        let mut v_b = vec![0.0f64; dim_x];

        let mut w32 = vec![0.0f32; d * dim_x];
        let mut b32 = vec![0.0f32; dim_x];
        let mut xb = vec![0.0f32; batch_size * d];
        let mut yb = vec![0.0f32; batch_size * d];
        let mut zx = vec![0.0f32; batch_size * dim_x];
        let mut zy = vec![0.0f32; batch_size * dim_x];
        let mut px = vec![0.0f32; batch_size * dim_x];
        let mut py = vec![0.0f32; batch_size * dim_x];
        let mut dzx = vec![0.0f32; batch_size * dim_x];
        let mut dzy = vec![0.0f32; batch_size * dim_x];
        let mut gw32 = vec![0.0f32; d * dim_x];
        let mut gb32 = vec![0.0f32; dim_x];
        let mut target = vec![0.0f32; batch_size];
        let mut x_idx = vec![0usize; batch_size];
        let mut y_idx = vec![0usize; batch_size];

        #[cfg(feature = "parallel")]
        let chunk_rows = 64usize;
        #[cfg(feature = "parallel")]
        let num_chunks = batch_size / chunk_rows;
        #[cfg(feature = "parallel")]
        let mut gb_locals = vec![0.0f32; num_chunks * dim_x];

        for step in 1..=num_steps {
            for slot in &mut x_idx {
                *slot = rng.randint_usize(0, n_adapt);
            }
            for slot in &mut y_idx {
                *slot = rng.randint_usize(0, n_adapt);
            }
            for row in 0..batch_size {
                let xr = &adapt_data[x_idx[row] * d..(x_idx[row] + 1) * d];
                let yr = &adapt_data[y_idx[row] * d..(y_idx[row] + 1) * d];
                xb[row * d..(row + 1) * d].copy_from_slice(xr);
                yb[row * d..(row + 1) * d].copy_from_slice(yr);
                let mut sq = 0.0f32;
                for j in 0..d {
                    let df = xr[j] - yr[j];
                    sq += df * df;
                }
                target[row] = (-gamma32 * sq).exp();
            }

            for (dst, &src) in w32.iter_mut().zip(weights.iter()) {
                *dst = src as f32;
            }
            for (dst, &src) in b32.iter_mut().zip(offset.iter()) {
                *dst = src as f32;
            }

            #[cfg(feature = "parallel")]
            {
                let row_d = chunk_rows * d;
                let row_m = chunk_rows * dim_x;
                zx.par_chunks_mut(row_m)
                    .zip(zy.par_chunks_mut(row_m))
                    .zip(px.par_chunks_mut(row_m))
                    .zip(py.par_chunks_mut(row_m))
                    .zip(dzx.par_chunks_mut(row_m))
                    .zip(dzy.par_chunks_mut(row_m))
                    .zip(gb_locals.par_chunks_mut(dim_x))
                    .enumerate()
                    .for_each(
                        |(ci, ((((((zxc, zyc), pxc), pyc), dzxc), dzyc), gbl))| {
                            let xb_c = &xb[ci * row_d..(ci + 1) * row_d];
                            let yb_c = &yb[ci * row_d..(ci + 1) * row_d];
                            let tgt_c = &target[ci * chunk_rows..(ci + 1) * chunk_rows];
                            Self::process_adapt_chunk(
                                xb_c, yb_c, tgt_c, &w32, &b32, d, dim_x, scale_err, eps_norm, zxc,
                                zyc, pxc, pyc, dzxc, dzyc, gbl,
                            );
                        },
                    );
                gb32.fill(0.0);
                for gbl in gb_locals.chunks_exact(dim_x) {
                    for (dst, &src) in gb32.iter_mut().zip(gbl.iter()) {
                        *dst += src;
                    }
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                Self::process_adapt_chunk(
                    &xb, &yb, &target, &w32, &b32, d, dim_x, scale_err, eps_norm, &mut zx, &mut zy,
                    &mut px, &mut py, &mut dzx, &mut dzy, &mut gb32,
                );
            }

            unsafe {
                matrixmultiply::sgemm(
                    d,
                    batch_size,
                    dim_x,
                    1.0,
                    xb.as_ptr(),
                    1,
                    d as isize,
                    dzx.as_ptr(),
                    dim_x as isize,
                    1,
                    0.0,
                    gw32.as_mut_ptr(),
                    dim_x as isize,
                    1,
                );
                matrixmultiply::sgemm(
                    d,
                    batch_size,
                    dim_x,
                    1.0,
                    yb.as_ptr(),
                    1,
                    d as isize,
                    dzy.as_ptr(),
                    dim_x as isize,
                    1,
                    1.0,
                    gw32.as_mut_ptr(),
                    dim_x as isize,
                    1,
                );
            }

            let lr = learning_rate + (1e-7 - learning_rate) * ((step - 1) as f64) / (num_steps as f64);
            let bias_c1 = 1.0 - beta1.powi(step as i32);
            let bias_c2 = 1.0 - beta2.powi(step as i32);
            for i in 0..weights.len() {
                let g = gw32[i] as f64;
                m_w[i] += (1.0 - beta1) * (g - m_w[i]);
                v_w[i] += (1.0 - beta2) * (g * g - v_w[i]);
                weights[i] -= lr * (m_w[i] / bias_c1) / ((v_w[i] / bias_c2).sqrt() + eps);
            }
            for i in 0..dim_x {
                let g = gb32[i] as f64;
                m_b[i] += (1.0 - beta1) * (g - m_b[i]);
                v_b[i] += (1.0 - beta2) * (g * g - v_b[i]);
                offset[i] -= lr * (m_b[i] / bias_c1) / ((v_b[i] / bias_c2).sqrt() + eps);
            }
        }
    }

    fn finalize_warmup(&mut self) -> KernelResult<()> {
        let Some(buf) = self.initial_buf.take() else {
            return Err(KernelError::NotFitted("Inqmad warmup buffer missing.".into()));
        };
        let Some(wmin) = self.warmup_min.take() else {
            return Err(KernelError::NotFitted("Inqmad warmup min missing.".into()));
        };
        let Some(wmax) = self.warmup_max.take() else {
            return Err(KernelError::NotFitted("Inqmad warmup max missing.".into()));
        };
        let n = self.initial_len;
        let d = self.input_shape;
        let dim_x = self.dim_x;
        let frange: Vec<f64> = wmax
            .iter()
            .zip(wmin.iter())
            .map(|(&hi, &lo)| {
                let s = hi - lo;
                if s == 0.0 {
                    1.0
                } else {
                    s
                }
            })
            .collect();

        let num_uniform = if n < 1000 { 10_000 - n } else { 2 * n };
        let total_adapt = n + num_uniform;
        let mut adapt_f32 = vec![0.0f32; total_adapt * d];
        for r in 0..n {
            for j in 0..d {
                let v = (buf[r * d + j] - wmin[j]) / frange[j];
                adapt_f32[r * d + j] = v as f32;
            }
        }
        for v in adapt_f32[n * d..].iter_mut() {
            *v = self.rng.uniform(-0.5, 1.5) as f32;
        }
        self.feature_min = Some(wmin);
        self.feature_range = Some(frange);

        Self::adapt_features(
            &adapt_f32,
            total_adapt,
            d,
            dim_x,
            &mut self.weights,
            &mut self.offset,
            self.gamma,
            self.learning_rate,
            &mut self.rng,
        );

        let mut states = vec![0.0f64; n * dim_x];
        let mut scaled_tmp = vec![0.0f64; d];
        for r in 0..n {
            self.state_into(
                &buf[r * d..(r + 1) * d],
                &mut scaled_tmp,
                &mut states[r * dim_x..(r + 1) * dim_x],
            )?;
        }

        // Compute `densities[i] = mean_j (states[i] . states[j])^2`.
        let mut gram = vec![0.0f64; n * n];
        unsafe {
            matrixmultiply::dgemm(
                n,
                dim_x,
                n,
                1.0,
                states.as_ptr(),
                dim_x as isize,
                1,
                states.as_ptr(),
                1,
                dim_x as isize,
                0.0,
                gram.as_mut_ptr(),
                n as isize,
                1,
            );
        }
        let mut densities = vec![0.0f64; n];
        let inv_n = 1.0 / (n as f64);
        for (i, d_slot) in densities.iter_mut().enumerate() {
            let mut row_sum = 0.0f64;
            for &g in &gram[i * n..(i + 1) * n] {
                row_sum += g * g;
            }
            *d_slot = row_sum * inv_n;
        }
        densities.sort_by(|a, b| a.total_cmp(b));
        let pos = self.beta * ((n - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        self.tau = Some(densities[lo] + frac * (densities[hi] - densities[lo]));

        self.initial_len = 0;
        if n <= dim_x {
            let cap = dim_x.min((n * 2).max(512));
            let mut sbuf = vec![0.0f64; cap * dim_x];
            sbuf[..n * dim_x].copy_from_slice(&states);
            let mut wbuf = vec![0.0f64; cap];
            wbuf[..n].fill(inv_n);
            self.states_buf = Some(sbuf);
            self.weights_buf = Some(wbuf);
            self.num_states = n;
            self.cap_states = cap;
            self.rho = None;
            self.rho_scale = 1.0;
            self.rho_dirty = false;
        } else {
            let mut rho = vec![0.0f64; dim_x * dim_x];
            unsafe {
                matrixmultiply::dgemm(
                    dim_x,
                    n,
                    dim_x,
                    inv_n,
                    states.as_ptr(),
                    1,
                    dim_x as isize,
                    states.as_ptr(),
                    dim_x as isize,
                    1,
                    0.0,
                    rho.as_mut_ptr(),
                    dim_x as isize,
                    1,
                );
            }
            self.rho = Some(rho);
            self.rho_scale = 1.0;
            self.rho_dirty = false;
        }
        Ok(())
    }

    pub fn materialize_rho(&mut self) -> Option<&[f64]> {
        if let (Some(sbuf), Some(wbuf)) = (self.states_buf.take(), self.weights_buf.take()) {
            let n = self.num_states;
            let dim_x = self.dim_x;
            let mut weighted = vec![0.0f64; n * dim_x];
            for r in 0..n {
                let w = wbuf[r] * self.rho_scale;
                for c in 0..dim_x {
                    weighted[r * dim_x + c] = sbuf[r * dim_x + c] * w;
                }
            }
            let mut rho = vec![0.0f64; dim_x * dim_x];
            unsafe {
                matrixmultiply::dgemm(
                    dim_x,
                    n,
                    dim_x,
                    1.0,
                    weighted.as_ptr(),
                    1,
                    dim_x as isize,
                    sbuf.as_ptr(),
                    dim_x as isize,
                    1,
                    0.0,
                    rho.as_mut_ptr(),
                    dim_x as isize,
                    1,
                );
            }
            self.rho = Some(rho);
            self.num_states = 0;
            self.cap_states = 0;
            self.rho_scale = 1.0;
            self.rho_dirty = false;
        } else if let Some(rho) = &mut self.rho {
            if self.rho_dirty {
                if (self.rho_scale - 1.0).abs() > 1e-9 {
                    for v in rho.iter_mut() {
                        *v *= self.rho_scale;
                    }
                    self.rho_scale = 1.0;
                }
                let dim_x = self.dim_x;
                for i in 0..dim_x {
                    for j in 0..i {
                        rho[j * dim_x + i] = rho[i * dim_x + j];
                    }
                }
                self.rho_dirty = false;
            }
        }
        self.rho.as_deref()
    }

    pub fn set_rho(&mut self, rho: Option<&[f64]>) -> KernelResult<()> {
        self.states_buf = None;
        self.weights_buf = None;
        self.num_states = 0;
        self.cap_states = 0;
        self.rho_scale = 1.0;
        self.rho_dirty = false;
        match rho {
            None => self.rho = None,
            Some(vals) => {
                if vals.len() != self.dim_x * self.dim_x {
                    return Err(KernelError::ShapeMismatch(format!(
                        "Expected rho length {}, got {}",
                        self.dim_x * self.dim_x,
                        vals.len()
                    )));
                }
                self.rho = Some(vals.to_vec());
            }
        }
        Ok(())
    }

    pub fn initial_slice(&self) -> Option<&[f64]> {
        self.initial_buf
            .as_ref()
            .map(|b| &b[..self.initial_len * self.input_shape])
    }

    pub fn set_initial(&mut self, data: Option<(&[f64], usize)>) -> KernelResult<()> {
        match data {
            None => {
                self.initial_buf = None;
                self.initial_len = 0;
                self.warmup_min = None;
                self.warmup_max = None;
            }
            Some((vals, rows)) => {
                let d = self.input_shape;
                if vals.len() != rows * d {
                    return Err(KernelError::ShapeMismatch(format!(
                        "Expected {} elements for {rows} rows, got {}",
                        rows * d,
                        vals.len()
                    )));
                }
                let cap = self.initial_size.max(rows);
                let mut buf = Vec::with_capacity(cap * d);
                buf.extend_from_slice(vals);
                self.initial_buf = Some(buf);
                self.initial_len = rows;
                if rows > 0 {
                    let mut wmin = vals[..d].to_vec();
                    let mut wmax = vals[..d].to_vec();
                    for row in vals.chunks_exact(d).skip(1) {
                        for j in 0..d {
                            if row[j] < wmin[j] {
                                wmin[j] = row[j];
                            }
                            if row[j] > wmax[j] {
                                wmax[j] = row[j];
                            }
                        }
                    }
                    self.warmup_min = Some(wmin);
                    self.warmup_max = Some(wmax);
                } else {
                    self.warmup_min = None;
                    self.warmup_max = None;
                }
            }
        }
        Ok(())
    }

    fn fit_measured(&mut self, x: &[f64], psi: &[f64], density: f64, has_psi: bool) -> KernelResult<()> {
        if self.rho.is_none() && self.states_buf.is_none() {
            let d = self.input_shape;
            let buf = self
                .initial_buf
                .as_mut()
                .ok_or_else(|| KernelError::NotFitted("Inqmad warmup buffer missing.".into()))?;
            buf.extend_from_slice(x);
            if self.initial_len == 0 {
                self.warmup_min = Some(x.to_vec());
                self.warmup_max = Some(x.to_vec());
            } else if let (Some(wmin), Some(wmax)) = (&mut self.warmup_min, &mut self.warmup_max) {
                for j in 0..d {
                    if x[j] < wmin[j] {
                        wmin[j] = x[j];
                    }
                    if x[j] > wmax[j] {
                        wmax[j] = x[j];
                    }
                }
            }
            self.initial_len += 1;
            if self.initial_len == self.initial_size {
                self.finalize_warmup()?;
            }
            return Ok(());
        }

        let Some(tau) = self.tau else {
            return Ok(());
        };
        if density < tau * (1.0 - 1e-12) || self.alpha <= 0.0 || !has_psi {
            return Ok(());
        }

        let dim_x = self.dim_x;
        if (self.alpha - 1.0).abs() <= 1e-9 {
            let mut rho = vec![0.0f64; dim_x * dim_x];
            for i in 0..dim_x {
                let pi = psi[i];
                for j in 0..=i {
                    rho[i * dim_x + j] = pi * psi[j];
                }
            }
            self.states_buf = None;
            self.weights_buf = None;
            self.num_states = 0;
            self.cap_states = 0;
            self.rho = Some(rho);
            self.rho_scale = 1.0;
            self.rho_dirty = true;
            return Ok(());
        }

        if let (Some(sbuf), Some(wbuf)) = (&mut self.states_buf, &mut self.weights_buf) {
            if self.num_states < dim_x {
                if self.num_states == self.cap_states {
                    let new_cap = dim_x.min(self.cap_states * 2);
                    sbuf.resize(new_cap * dim_x, 0.0);
                    wbuf.resize(new_cap, 0.0);
                    self.cap_states = new_cap;
                }
                self.rho_scale *= 1.0 - self.alpha;
                if self.rho_scale < 1e-100 {
                    for w in wbuf[..self.num_states].iter_mut() {
                        *w *= self.rho_scale;
                    }
                    self.rho_scale = 1.0;
                }
                sbuf[self.num_states * dim_x..(self.num_states + 1) * dim_x].copy_from_slice(psi);
                wbuf[self.num_states] = self.alpha / self.rho_scale;
                self.num_states += 1;
                return Ok(());
            }
        }

        if self.states_buf.is_some() {
            self.materialize_rho();
        }
        let Some(rho) = &mut self.rho else {
            return Err(KernelError::NotFitted(
                "Inqmad density matrix is not initialized.".into(),
            ));
        };
        self.rho_scale *= 1.0 - self.alpha;
        if self.rho_scale < 1e-100 {
            for v in rho.iter_mut() {
                *v *= self.rho_scale;
            }
            self.rho_scale = 1.0;
        }
        let coef = self.alpha / self.rho_scale;
        for i in 0..dim_x {
            let scale_i = coef * psi[i];
            let row = &mut rho[i * dim_x..i * dim_x + i + 1];
            for (dst, &pj) in row.iter_mut().zip(psi[..=i].iter()) {
                *dst += scale_i * pj;
            }
        }
        self.rho_dirty = true;
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.input_shape);
        w.write_usize(self.dim_x);
        w.write_f64(self.gamma);
        w.write_usize(self.initial_size);
        w.write_f64(self.alpha);
        w.write_f64(self.beta);
        w.write_f64(self.learning_rate);
        self.rng.write_snapshot(&mut w);
        w.write_vec_f64(&self.weights);
        w.write_vec_f64(&self.offset);
        w.write_usize(self.initial_len);
        w.write_bool(self.initial_buf.is_some());
        if let Some(buf) = &self.initial_buf {
            w.write_vec_f64(&buf[..self.initial_len * self.input_shape]);
        }
        w.write_bool(self.warmup_min.is_some());
        if let (Some(wmin), Some(wmax)) = (&self.warmup_min, &self.warmup_max) {
            w.write_vec_f64(wmin);
            w.write_vec_f64(wmax);
        }
        w.write_bool(self.feature_min.is_some());
        if let (Some(fmin), Some(frng)) = (&self.feature_min, &self.feature_range) {
            w.write_vec_f64(fmin);
            w.write_vec_f64(frng);
        }
        w.write_usize(self.num_states);
        w.write_usize(self.cap_states);
        w.write_bool(self.states_buf.is_some());
        if let (Some(sbuf), Some(wbuf)) = (&self.states_buf, &self.weights_buf) {
            w.write_vec_f64(&sbuf[..self.num_states * self.dim_x]);
            w.write_vec_f64(&wbuf[..self.num_states]);
        }
        w.write_bool(self.rho.is_some());
        if let Some(rho) = &self.rho {
            w.write_vec_f64(rho);
        }
        w.write_f64(self.rho_scale);
        w.write_bool(self.rho_dirty);
        w.write_option_f64(self.tau);
        w.finish(ModelTag::Inqmad)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Inqmad)?;
        let input_shape = r.read_usize()?;
        let dim_x = r.read_usize()?;
        let gamma = r.read_f64()?;
        let initial_size = r.read_usize()?;
        let alpha = r.read_f64()?;
        let beta = r.read_f64()?;
        let learning_rate = r.read_f64()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        let weights = r.read_vec_f64(50_000_000)?;
        let offset = r.read_vec_f64(1_000_000)?;
        let initial_len = r.read_usize()?;
        let has_init = r.read_bool()?;
        let initial_buf = if has_init {
            let v = r.read_vec_f64(50_000_000)?;
            let mut buf = Vec::with_capacity(initial_size.max(initial_len) * input_shape);
            buf.extend_from_slice(&v);
            Some(buf)
        } else {
            None
        };
        let has_wbounds = r.read_bool()?;
        let (warmup_min, warmup_max) = if has_wbounds {
            (Some(r.read_vec_f64(1_000_000)?), Some(r.read_vec_f64(1_000_000)?))
        } else {
            (None, None)
        };
        let has_fbounds = r.read_bool()?;
        let (feature_min, feature_range) = if has_fbounds {
            (Some(r.read_vec_f64(1_000_000)?), Some(r.read_vec_f64(1_000_000)?))
        } else {
            (None, None)
        };
        let num_states = r.read_usize()?;
        let cap_states = r.read_usize()?;
        let has_sbuf = r.read_bool()?;
        let (states_buf, weights_buf) = if has_sbuf {
            let sv = r.read_vec_f64(100_000_000)?;
            let wv = r.read_vec_f64(1_000_000)?;
            let cap = cap_states.max(num_states);
            let mut sbuf = vec![0.0f64; cap * dim_x];
            sbuf[..sv.len()].copy_from_slice(&sv);
            let mut wbuf = vec![0.0f64; cap];
            wbuf[..wv.len()].copy_from_slice(&wv);
            (Some(sbuf), Some(wbuf))
        } else {
            (None, None)
        };
        let has_rho = r.read_bool()?;
        let rho = if has_rho {
            Some(r.read_vec_f64(100_000_000)?)
        } else {
            None
        };
        let rho_scale = r.read_f64()?;
        let rho_dirty = r.read_bool()?;
        let tau = r.read_option_f64()?;
        r.finish()?;
        Ok(Self {
            input_shape,
            dim_x,
            gamma,
            initial_size,
            alpha,
            beta,
            learning_rate,
            rng,
            weights,
            offset,
            initial_buf,
            initial_len,
            warmup_min,
            warmup_max,
            feature_min,
            feature_range,
            states_buf,
            weights_buf,
            num_states,
            cap_states,
            rho,
            rho_scale,
            rho_dirty,
            tau,
        })
    }
}

impl StreamingDetector for InqmadEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.check_input(x)?;
        let mut psi = Vec::new();
        let (has_psi, density) = self.measure(x, &mut psi)?;
        self.fit_measured(x, &psi, density, has_psi)
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        self.check_input(x)?;
        let mut psi = Vec::new();
        let (_, density) = self.measure(x, &mut psi)?;
        Ok(-density)
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        self.check_input(x)?;
        let mut psi = Vec::new();
        let (has_psi, density) = self.measure(x, &mut psi)?;
        self.fit_measured(x, &psi, density, has_psi)?;
        Ok(-density)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "InqmadEngine", module = "pysad_kernels")]
pub struct PyInqmadEngine {
    pub(crate) inner: InqmadEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyInqmadEngine {
    #[new]
    #[pyo3(signature = (input_shape=None, dim_x=2000, sigma=1.0, initial_size=500, alpha=0.01, beta=0.1, learning_rate=1e-3, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        input_shape: Option<usize>,
        dim_x: usize,
        sigma: f64,
        initial_size: usize,
        alpha: f64,
        beta: f64,
        learning_rate: f64,
        seed: u32,
        mt_keys: Option<Vec<u32>>,
        mt_pos: usize,
        mt_has_gauss: i32,
        mt_gauss: f64,
    ) -> PyResult<Self> {
        let Some(d) = input_shape else {
            return Ok(Self {
                inner: InqmadEngine::default(),
            });
        };
        let rng = match mt_keys {
            Some(keys) => Mt19937::from_state_slice(&keys, mt_pos, mt_has_gauss, mt_gauss)?,
            None => Mt19937::from_seed(seed),
        };
        Ok(Self {
            inner: InqmadEngine::new_with_rng(
                d,
                dim_x,
                sigma,
                initial_size,
                alpha,
                beta,
                learning_rate,
                rng,
            )?,
        })
    }

    #[getter]
    fn tau(&self) -> Option<f64> {
        self.inner.tau
    }

    fn get_initial<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match self.inner.initial_slice() {
            None => Ok(None),
            Some(sl) => {
                let arr = PyArray1::from_slice(py, sl)
                    .reshape([self.inner.initial_len, self.inner.input_shape])?;
                Ok(Some(arr))
            }
        }
    }

    fn set_initial(&mut self, data: Option<PyReadonlyArray2<'_, f64>>) -> PyResult<()> {
        match data {
            None => self.inner.set_initial(None)?,
            Some(arr) => {
                let view = arr.as_array();
                let (rows, cols) = view.dim();
                if cols != self.inner.input_shape {
                    return Err(KernelError::ShapeMismatch(format!(
                        "Expected {} columns, got {cols}",
                        self.inner.input_shape
                    ))
                    .into());
                }
                let slice: Vec<f64> = view.iter().copied().collect();
                self.inner.set_initial(Some((&slice, rows)))?;
            }
        }
        Ok(())
    }

    fn get_rho<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        let dim_x = self.inner.dim_x;
        match self.inner.materialize_rho() {
            None => Ok(None),
            Some(sl) => Ok(Some(PyArray1::from_slice(py, sl).reshape([dim_x, dim_x])?)),
        }
    }

    fn set_rho(&mut self, value: Option<PyReadonlyArray2<'_, f64>>) -> PyResult<()> {
        match value {
            None => self.inner.set_rho(None)?,
            Some(arr) => {
                let view = arr.as_array();
                let (r, c) = view.dim();
                if r != self.inner.dim_x || c != self.inner.dim_x {
                    return Err(KernelError::ShapeMismatch(format!(
                        "Expected rho of shape ({}, {}), got ({r}, {c})",
                        self.inner.dim_x, self.inner.dim_x
                    ))
                    .into());
                }
                let slice: Vec<f64> = view.iter().copied().collect();
                self.inner.set_rho(Some(&slice))?;
            }
        }
        Ok(())
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        Ok(self.inner.fit_partial(x.as_slice()?)?)
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(self.inner.score_partial(x.as_slice()?)?)
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(self.inner.fit_score_partial(x.as_slice()?)?)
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
            inner: InqmadEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = InqmadEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inqmad_warmup_adaptation_and_snapshot() {
        let mut eng = InqmadEngine::new(2, 16, 1.0, 8, 0.05, 0.1, 1e-3, 42).unwrap();
        assert_eq!(eng.score_partial(&[0.0, 0.0]).unwrap(), 0.0);
        for i in 0..12 {
            let v = (i as f64) * 0.05;
            let s = eng.fit_score_partial(&[v, -v]).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_partial(&[0.1, -0.1]).unwrap();
        let s_anom = eng.score_partial(&[50.0, 50.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = InqmadEngine::from_bytes(&snap).unwrap();
        assert!((eng.score_partial(&[0.1, -0.1]).unwrap() - restored.score_partial(&[0.1, -0.1]).unwrap()).abs() < 1e-12);
    }
}
