use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dgemm_rm(
    m: usize,
    k: usize,
    n: usize,
    a: &[f64],
    rsa: isize,
    csa: isize,
    b: &[f64],
    rsb: isize,
    csb: isize,
    c: &mut [f64],
    rsc: isize,
    csc: isize,
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    matrixmultiply::dgemm(
        m,
        k,
        n,
        1.0,
        a.as_ptr(),
        rsa,
        csa,
        b.as_ptr(),
        rsb,
        csb,
        0.0,
        c.as_mut_ptr(),
        rsc,
        csc,
    );
}

#[derive(Debug, Clone, Default)]
pub struct MemStreamEngine {
    pub window_size: usize,
    pub beta: f64,
    pub num_neighbors: usize,
    pub gamma: f64,
    pub learning_rate: f64,
    pub num_epochs: usize,
    pub num_features: usize,
    pub num_seen: usize,
    next: usize,
    neighbor_weights: Vec<f64>,
    data: Vec<f64>,
    mean: Vec<f64>,
    std_dev: Vec<f64>,
    encoder_weights: Vec<f64>,
    encoder_bias: Vec<f64>,
    memory: Vec<f64>,
    rng: Mt19937,
}

impl MemStreamEngine {
    pub fn new(
        window_size: usize,
        beta: f64,
        num_neighbors: usize,
        gamma: f64,
        learning_rate: f64,
        num_epochs: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        if window_size == 0 || num_neighbors == 0 || num_neighbors > window_size {
            return Err(KernelError::InvalidArgument(
                "num_neighbors must be between 1 and window_size.".into(),
            ));
        }
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(KernelError::InvalidArgument(
                "gamma must be between 0 and 1.".into(),
            ));
        }
        if !beta.is_finite() {
            return Err(KernelError::InvalidArgument("beta must be finite.".into()));
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "learning_rate must be positive and finite.".into(),
            ));
        }
        let mut weights = Vec::with_capacity(num_neighbors);
        let mut total = 0.0f64;
        for i in 0..num_neighbors {
            let w = if i == 0 { 1.0 } else { gamma.powi(i as i32) };
            weights.push(w);
            total += w;
        }
        for w in &mut weights {
            *w /= total;
        }
        Ok(Self {
            window_size,
            beta,
            num_neighbors,
            gamma,
            learning_rate,
            num_epochs,
            num_features: 0,
            num_seen: 0,
            next: 0,
            neighbor_weights: weights,
            data: Vec::new(),
            mean: Vec::new(),
            std_dev: Vec::new(),
            encoder_weights: Vec::new(),
            encoder_bias: Vec::new(),
            memory: Vec::new(),
            rng: Mt19937::from_seed(seed),
        })
    }

    fn normalize_memory(&mut self) {
        let n = self.window_size;
        let d = self.num_features;
        let inv_n = 1.0 / (n as f64);
        let inv_var = if n > 1 { 1.0 / ((n - 1) as f64) } else { 1.0 };

        for v in &mut self.mean {
            *v = 0.0;
        }
        for row in self.data.chunks_exact(d).take(n) {
            for (m, &val) in self.mean.iter_mut().zip(row.iter()) {
                *m += val;
            }
        }
        for m in &mut self.mean {
            *m *= inv_n;
        }

        if n <= 1 {
            for s in &mut self.std_dev {
                *s = 1.0;
            }
            return;
        }

        for s in &mut self.std_dev {
            *s = 0.0;
        }
        for row in self.data.chunks_exact(d).take(n) {
            for (j, (&val, &m)) in row.iter().zip(self.mean.iter()).enumerate() {
                let diff = val - m;
                self.std_dev[j] += diff * diff;
            }
        }
        for s in &mut self.std_dev {
            let sd = (*s * inv_var).sqrt();
            *s = if sd == 0.0 { 1.0 } else { sd };
        }
    }

    fn encode_into(&self, x: &[f64], out: &mut [f64], norm_buf: &mut [f64]) {
        let d = self.num_features;
        let h = 2 * d;
        for j in 0..d {
            norm_buf[j] = (x[j] - self.mean[j]) / self.std_dev[j];
        }
        out.copy_from_slice(&self.encoder_bias);
        for (j, &nj) in norm_buf.iter().enumerate() {
            let row = &self.encoder_weights[j * h..(j + 1) * h];
            for (dst, &w) in out.iter_mut().zip(row.iter()) {
                *dst += nj * w;
            }
        }
        for v in out.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }

    fn distance_encoded(&self, encoding: &[f64]) -> f64 {
        let n = self.window_size;
        let h = 2 * self.num_features;
        if self.num_neighbors == 1 || self.gamma == 0.0 {
            let mut best = f64::INFINITY;
            for row in self.memory.chunks_exact(h).take(n) {
                let mut dist = 0.0f64;
                for (&a, &b) in row.iter().zip(encoding.iter()) {
                    dist += (a - b).abs();
                }
                if dist < best {
                    best = dist;
                }
            }
            return best;
        }

        let mut dists = Vec::with_capacity(n);
        for row in self.memory.chunks_exact(h).take(n) {
            let mut dist = 0.0f64;
            for (&a, &b) in row.iter().zip(encoding.iter()) {
                dist += (a - b).abs();
            }
            dists.push(dist);
        }
        let k = self.num_neighbors;
        dists.select_nth_unstable_by(k - 1, |a, b| a.total_cmp(b));
        let top = &mut dists[..k];
        top.sort_by(|a, b| a.total_cmp(b));
        let mut total = 0.0f64;
        for (&d_val, &w) in top.iter().zip(self.neighbor_weights.iter()) {
            total += d_val * w;
        }
        total
    }

    fn train(&mut self) {
        let n = self.window_size;
        let d = self.num_features;
        let h = 2 * d;

        let bound_enc = 1.0 / (d as f64).sqrt();
        self.encoder_weights = (0..(d * h))
            .map(|_| self.rng.uniform(-bound_enc, bound_enc))
            .collect();
        self.encoder_bias = (0..h)
            .map(|_| self.rng.uniform(-bound_enc, bound_enc))
            .collect();

        let bound_dec = 1.0 / (h as f64).sqrt();
        let mut dec_weights: Vec<f64> = (0..(h * d))
            .map(|_| self.rng.uniform(-bound_dec, bound_dec))
            .collect();
        let mut dec_bias: Vec<f64> = (0..d)
            .map(|_| self.rng.uniform(-bound_dec, bound_dec))
            .collect();

        let mut target = vec![0.0f64; n * d];
        for i in 0..n {
            for j in 0..d {
                target[i * d + j] = (self.data[i * d + j] - self.mean[j]) / self.std_dev[j];
            }
        }

        let mut m_we = vec![0.0f64; d * h];
        let mut v_we = vec![0.0f64; d * h];
        let mut m_be = vec![0.0f64; h];
        let mut v_be = vec![0.0f64; h];
        let mut m_wd = vec![0.0f64; h * d];
        let mut v_wd = vec![0.0f64; h * d];
        let mut m_bd = vec![0.0f64; d];
        let mut v_bd = vec![0.0f64; d];

        let mut noisy = vec![0.0f64; n * d];
        let mut hidden = vec![0.0f64; n * h];
        let mut output = vec![0.0f64; n * d];
        let mut delta = vec![0.0f64; n * d];
        let mut hidden_delta = vec![0.0f64; n * h];
        let mut grad_we = vec![0.0f64; d * h];
        let mut grad_be = vec![0.0f64; h];
        let mut grad_wd = vec![0.0f64; h * d];
        let mut grad_bd = vec![0.0f64; d];

        let scale = 2.0 / ((n * d) as f64);
        let lr = self.learning_rate;
        let di = d as isize;
        let hi = h as isize;

        for epoch in 1..=self.num_epochs {
            for (dst, &t_val) in noisy.iter_mut().zip(target.iter()) {
                *dst = t_val + 0.001 * self.rng.standard_normal();
            }

            // hidden = max(noisy @ W_enc + b_enc, 0.0)
            unsafe {
                dgemm_rm(
                    n,
                    d,
                    h,
                    &noisy,
                    di,
                    1,
                    &self.encoder_weights,
                    hi,
                    1,
                    &mut hidden,
                    hi,
                    1,
                );
            }
            for row in hidden.chunks_exact_mut(h) {
                for (val, &b) in row.iter_mut().zip(self.encoder_bias.iter()) {
                    let s = *val + b;
                    *val = if s > 0.0 { s } else { 0.0 };
                }
            }

            // output = max(hidden @ W_dec + b_dec, 0.0)
            unsafe {
                dgemm_rm(n, h, d, &hidden, hi, 1, &dec_weights, di, 1, &mut output, di, 1);
            }
            for row in output.chunks_exact_mut(d) {
                for (val, &b) in row.iter_mut().zip(dec_bias.iter()) {
                    let s = *val + b;
                    *val = if s > 0.0 { s } else { 0.0 };
                }
            }

            // delta = scale * (output - target) * (output > 0.0)
            grad_bd.fill(0.0);
            for i in 0..n {
                for j in 0..d {
                    let idx = i * d + j;
                    let o = output[idx];
                    let dv = if o > 0.0 { scale * (o - target[idx]) } else { 0.0 };
                    delta[idx] = dv;
                    grad_bd[j] += dv;
                }
            }

            // hidden_delta = (delta @ W_dec^T) * (hidden > 0.0)
            unsafe {
                dgemm_rm(
                    n,
                    d,
                    h,
                    &delta,
                    di,
                    1,
                    &dec_weights,
                    1,
                    di,
                    &mut hidden_delta,
                    hi,
                    1,
                );
            }
            grad_be.fill(0.0);
            for i in 0..n {
                for j in 0..h {
                    let idx = i * h + j;
                    let hv = if hidden[idx] > 0.0 {
                        hidden_delta[idx]
                    } else {
                        0.0
                    };
                    hidden_delta[idx] = hv;
                    grad_be[j] += hv;
                }
            }

            // grad_we = noisy^T @ hidden_delta, grad_wd = hidden^T @ delta
            unsafe {
                dgemm_rm(
                    d,
                    n,
                    h,
                    &noisy,
                    1,
                    di,
                    &hidden_delta,
                    hi,
                    1,
                    &mut grad_we,
                    hi,
                    1,
                );
                dgemm_rm(h, n, d, &hidden, 1, hi, &delta, di, 1, &mut grad_wd, di, 1);
            }

            let inv_b1 = 1.0 / (1.0 - 0.9f64.powi(epoch as i32));
            let inv_b2 = 1.0 / (1.0 - 0.999f64.powi(epoch as i32));
            adam_step(
                &mut self.encoder_weights,
                &grad_we,
                &mut m_we,
                &mut v_we,
                lr,
                inv_b1,
                inv_b2,
            );
            adam_step(
                &mut self.encoder_bias,
                &grad_be,
                &mut m_be,
                &mut v_be,
                lr,
                inv_b1,
                inv_b2,
            );
            adam_step(
                &mut dec_weights,
                &grad_wd,
                &mut m_wd,
                &mut v_wd,
                lr,
                inv_b1,
                inv_b2,
            );
            adam_step(
                &mut dec_bias,
                &grad_bd,
                &mut m_bd,
                &mut v_bd,
                lr,
                inv_b1,
                inv_b2,
            );
        }

        self.memory = vec![0.0f64; n * h];
        let mut norm_buf = vec![0.0f64; d];
        for i in 0..n {
            let src = &self.data[i * d..(i + 1) * d];
            // Temporary slice split avoids aliasing self fields.
            let mut enc = vec![0.0f64; h];
            self.encode_into(src, &mut enc, &mut norm_buf);
            self.memory[i * h..(i + 1) * h].copy_from_slice(&enc);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_f64(self.beta);
        w.write_usize(self.num_neighbors);
        w.write_f64(self.gamma);
        w.write_f64(self.learning_rate);
        w.write_usize(self.num_epochs);
        w.write_usize(self.num_features);
        w.write_usize(self.num_seen);
        w.write_usize(self.next);
        w.write_vec_f64(&self.neighbor_weights);
        w.write_vec_f64(&self.data);
        w.write_vec_f64(&self.mean);
        w.write_vec_f64(&self.std_dev);
        w.write_vec_f64(&self.encoder_weights);
        w.write_vec_f64(&self.encoder_bias);
        w.write_vec_f64(&self.memory);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::MemStream)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::MemStream)?;
        let window_size = r.read_usize()?;
        let beta = r.read_f64()?;
        let num_neighbors = r.read_usize()?;
        let gamma = r.read_f64()?;
        let learning_rate = r.read_f64()?;
        let num_epochs = r.read_usize()?;
        let num_features = r.read_usize()?;
        let num_seen = r.read_usize()?;
        let next = r.read_usize()?;
        let neighbor_weights = r.read_vec_f64(1_000_000)?;
        let data = r.read_vec_f64(20_000_000)?;
        let mean = r.read_vec_f64(1_000_000)?;
        let std_dev = r.read_vec_f64(1_000_000)?;
        let encoder_weights = r.read_vec_f64(20_000_000)?;
        let encoder_bias = r.read_vec_f64(1_000_000)?;
        let memory = r.read_vec_f64(20_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            window_size,
            beta,
            num_neighbors,
            gamma,
            learning_rate,
            num_epochs,
            num_features,
            num_seen,
            next,
            neighbor_weights,
            data,
            mean,
            std_dev,
            encoder_weights,
            encoder_bias,
            memory,
            rng,
        })
    }
}

#[inline]
fn adam_step(
    params: &mut [f64],
    grads: &[f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    inv_b1: f64,
    inv_b2: f64,
) {
    for (((p, &g), mi), vi) in params
        .iter_mut()
        .zip(grads.iter())
        .zip(m.iter_mut())
        .zip(v.iter_mut())
    {
        *mi = *mi * 0.9 + 0.1 * g;
        *vi = *vi * 0.999 + 0.001 * g * g;
        *p -= lr * (*mi * inv_b1) / ((*vi * inv_b2).sqrt() + 1e-8);
    }
}

impl StreamingDetector for MemStreamEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.data = vec![0.0f64; self.window_size * d];
            self.mean = vec![0.0f64; d];
            self.std_dev = vec![1.0f64; d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        if self.num_seen < self.window_size {
            let slot = self.num_seen;
            self.data[slot * d..(slot + 1) * d].copy_from_slice(x);
            self.num_seen += 1;
            if self.num_seen == self.window_size {
                self.normalize_memory();
                self.train();
            }
            return Ok(());
        }

        let h = 2 * d;
        let mut enc = vec![0.0f64; h];
        let mut norm_buf = vec![0.0f64; d];
        self.encode_into(x, &mut enc, &mut norm_buf);
        if self.distance_encoded(&enc) < self.beta {
            let slot = self.next;
            self.data[slot * d..(slot + 1) * d].copy_from_slice(x);
            self.memory[slot * h..(slot + 1) * h].copy_from_slice(&enc);
            self.next = (self.next + 1) % self.window_size;
            self.normalize_memory();
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_seen < self.window_size {
            return Ok(0.0);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let d = self.num_features;
        let h = 2 * d;
        let mut enc = vec![0.0f64; h];
        let mut norm_buf = vec![0.0f64; d];
        self.encode_into(x, &mut enc, &mut norm_buf);
        Ok(self.distance_encoded(&enc))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "MemStreamEngine", module = "pysad_kernels")]
pub struct PyMemStreamEngine {
    pub inner: MemStreamEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMemStreamEngine {
    #[new]
    #[pyo3(signature = (window_size=64, beta=0.1, num_neighbors=1, gamma=0.0, learning_rate=0.01, num_epochs=5000, seed=0))]
    fn new(
        window_size: usize,
        beta: f64,
        num_neighbors: usize,
        gamma: f64,
        learning_rate: f64,
        num_epochs: usize,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: MemStreamEngine::new(
                window_size,
                beta,
                num_neighbors,
                gamma,
                learning_rate,
                num_epochs,
                seed,
            )?,
        })
    }

    #[getter]
    fn num_seen(&self) -> usize {
        self.inner.num_seen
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

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "MemStream")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "MemStream")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "MemStream")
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
            inner: MemStreamEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = MemStreamEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memstream_warmup_discrimination_and_snapshot() {
        let mut eng = MemStreamEngine::new(12, 0.1, 2, 0.5, 0.01, 40, 42).unwrap();
        assert_eq!(eng.score_partial(&[0.0, 0.0, 0.0]).unwrap(), 0.0);

        let mut rng = Mt19937::from_seed(7);
        for _ in 0..20 {
            let x = [
                rng.standard_normal() * 0.2,
                rng.standard_normal() * 0.2,
                rng.standard_normal() * 0.2,
            ];
            let s = eng.fit_score_partial(&x).unwrap();
            assert!(s.is_finite());
        }
        assert_eq!(eng.num_seen, 12);
        let s_norm = eng.score_partial(&[0.0, 0.0, 0.0]).unwrap();
        let s_anom = eng.score_partial(&[8.0, -8.0, 8.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = MemStreamEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[1.0, -1.0, 0.5]).unwrap(),
            restored.score_partial(&[1.0, -1.0, 0.5]).unwrap()
        );
    }
}
