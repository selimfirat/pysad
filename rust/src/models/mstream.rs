use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct MStreamEngine {
    pub num_hash_fns: usize,
    pub num_buckets: usize,
    pub alpha: f64,
    pub tick_size: usize,
    pub log_transform: bool,
    pub num_fitted: usize,
    pub num_features: usize,
    num_bits: usize,
    hyperplanes: Vec<f64>, // (num_hash_fns * num_bits * num_features)
    bit_values: Vec<usize>,
    min_vals: Vec<f64>,
    max_vals: Vec<f64>,
    feature_current: Vec<f64>, // (num_features * num_buckets)
    feature_total: Vec<f64>,   // (num_features * num_buckets)
    record_current: Vec<f64>,  // (num_hash_fns * num_buckets)
    record_total: Vec<f64>,    // (num_hash_fns * num_buckets)
    rng: Mt19937,
}

impl MStreamEngine {
    pub fn new(
        num_hash_fns: usize,
        num_buckets: usize,
        alpha: f64,
        tick_size: usize,
        log_transform: bool,
        seed: u32,
        precomputed_hyperplanes: Option<(Vec<f64>, usize)>,
    ) -> KernelResult<Self> {
        if num_hash_fns == 0 || num_buckets == 0 || tick_size == 0 {
            return Err(KernelError::InvalidArgument(
                "num_hash_fns, num_buckets, and tick_size must be >= 1".into(),
            ));
        }
        if !(alpha > 0.0 && alpha < 1.0) {
            return Err(KernelError::InvalidArgument("alpha must be in (0, 1)".into()));
        }
        let num_bits = (num_buckets as f64).log2().ceil() as usize;
        let bit_values: Vec<usize> = (0..num_bits).map(|b| 1usize << b).collect();
        let (nf, hyps) = match precomputed_hyperplanes {
            Some((h, d)) => {
                if d == 0 || h.len() != num_hash_fns * num_bits * d {
                    return Err(KernelError::ShapeMismatch(
                        "Invalid MStream hyperplanes shape".into(),
                    ));
                }
                (d, h)
            }
            None => (0, Vec::new()),
        };
        Ok(Self {
            num_hash_fns,
            num_buckets,
            alpha,
            tick_size,
            log_transform,
            num_fitted: 0,
            num_features: nf,
            num_bits,
            hyperplanes: hyps,
            bit_values,
            min_vals: Vec::new(),
            max_vals: Vec::new(),
            feature_current: Vec::new(),
            feature_total: Vec::new(),
            record_current: Vec::new(),
            record_total: Vec::new(),
            rng: Mt19937::from_seed(seed),
        })
    }

    fn init_state(&mut self, x: &[f64]) {
        let d = x.len();
        self.num_features = d;
        if self.hyperplanes.is_empty() {
            let len = self.num_hash_fns * self.num_bits * d;
            self.hyperplanes = Vec::with_capacity(len);
            for _ in 0..len {
                self.hyperplanes.push(self.rng.standard_normal());
            }
        }
        self.min_vals = x.to_vec();
        self.max_vals = x.to_vec();
        self.feature_current = vec![0.0f64; d * self.num_buckets];
        self.feature_total = vec![0.0f64; d * self.num_buckets];
        self.record_current = vec![0.0f64; self.num_hash_fns * self.num_buckets];
        self.record_total = vec![0.0f64; self.num_hash_fns * self.num_buckets];
    }

    #[inline]
    fn transform_x(&self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if !self.log_transform {
            out.copy_from_slice(x);
            return Ok(());
        }
        for (i, &v) in x.iter().enumerate() {
            if v <= -1.0 {
                return Err(KernelError::InvalidArgument(
                    "MStream log_transform=True requires every value > -1".into(),
                ));
            }
            out[i] = v.ln_1p();
        }
        Ok(())
    }

    #[inline]
    fn compute_buckets(
        &self,
        xt: &[f64],
        mins: &[f64],
        maxs: &[f64],
        f_buckets: &mut [usize],
        r_buckets: &mut [usize],
    ) {
        let d = self.num_features;
        let nb = self.num_buckets;
        let mut scaled = vec![0.0f64; d];
        for j in 0..d {
            let span = maxs[j] - mins[j];
            let sc = if span > 0.0 {
                (xt[j] - mins[j]) / span
            } else {
                0.0
            };
            scaled[j] = sc;
            let raw = (sc * (nb as f64)) as isize;
            f_buckets[j] = raw.rem_euclid(nb as isize) as usize;
        }
        for h in 0..self.num_hash_fns {
            let mut sum_bits = 0usize;
            for b in 0..self.num_bits {
                let row = &self.hyperplanes[(h * self.num_bits + b) * d..(h * self.num_bits + b + 1) * d];
                let dot = crate::core::linalg::dot_f64(row, &scaled);
                if dot > 0.0 {
                    sum_bits += self.bit_values[b];
                }
            }
            r_buckets[h] = sum_bits % nb;
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_hash_fns);
        w.write_usize(self.num_buckets);
        w.write_f64(self.alpha);
        w.write_usize(self.tick_size);
        w.write_bool(self.log_transform);
        w.write_usize(self.num_fitted);
        w.write_usize(self.num_features);
        w.write_vec_f64(&self.hyperplanes);
        w.write_vec_f64(&self.min_vals);
        w.write_vec_f64(&self.max_vals);
        w.write_vec_f64(&self.feature_current);
        w.write_vec_f64(&self.feature_total);
        w.write_vec_f64(&self.record_current);
        w.write_vec_f64(&self.record_total);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::MStream)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::MStream)?;
        let num_hash_fns = r.read_usize()?;
        let num_buckets = r.read_usize()?;
        let alpha = r.read_f64()?;
        let tick_size = r.read_usize()?;
        let log_transform = r.read_bool()?;
        let num_fitted = r.read_usize()?;
        let num_features = r.read_usize()?;
        let hyperplanes = r.read_vec_f64(50_000_000)?;
        let min_vals = r.read_vec_f64(100_000)?;
        let max_vals = r.read_vec_f64(100_000)?;
        let feature_current = r.read_vec_f64(100_000_000)?;
        let feature_total = r.read_vec_f64(100_000_000)?;
        let record_current = r.read_vec_f64(100_000_000)?;
        let record_total = r.read_vec_f64(100_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        let mut eng = Self::new(
            num_hash_fns,
            num_buckets,
            alpha,
            tick_size,
            log_transform,
            0,
            None,
        )?;
        eng.num_fitted = num_fitted;
        eng.num_features = num_features;
        eng.hyperplanes = hyperplanes;
        eng.min_vals = min_vals;
        eng.max_vals = max_vals;
        eng.feature_current = feature_current;
        eng.feature_total = feature_total;
        eng.record_current = record_current;
        eng.record_total = record_total;
        eng.rng = rng;
        Ok(eng)
    }
}

impl StreamingDetector for MStreamEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        let d = x.len();
        if d == 0 {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let mut xt = vec![0.0f64; d];
        self.transform_x(x, &mut xt)?;
        if self.num_fitted == 0 {
            self.init_state(&xt);
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        } else if self.num_fitted % self.tick_size == 0 {
            for v in &mut self.feature_current {
                *v *= self.alpha;
            }
            for v in &mut self.record_current {
                *v *= self.alpha;
            }
        }
        for j in 0..d {
            if xt[j] < self.min_vals[j] {
                self.min_vals[j] = xt[j];
            }
            if xt[j] > self.max_vals[j] {
                self.max_vals[j] = xt[j];
            }
        }
        let mut f_buckets = vec![0usize; d];
        let mut r_buckets = vec![0usize; self.num_hash_fns];
        let mins = self.min_vals.clone();
        let maxs = self.max_vals.clone();
        self.compute_buckets(&xt, &mins, &maxs, &mut f_buckets, &mut r_buckets);
        let nb = self.num_buckets;
        for (&fb, (fc, ft)) in f_buckets
            .iter()
            .zip(self.feature_current.chunks_exact_mut(nb).zip(self.feature_total.chunks_exact_mut(nb)))
        {
            fc[fb] += 1.0;
            ft[fb] += 1.0;
        }
        for (&rb, (rc, rt)) in r_buckets
            .iter()
            .zip(self.record_current.chunks_exact_mut(nb).zip(self.record_total.chunks_exact_mut(nb)))
        {
            rc[rb] += 1.0;
            rt[rb] += 1.0;
        }
        self.num_fitted += 1;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let d = x.len();
        if d == 0 {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let mut xt = vec![0.0f64; d];
        self.transform_x(x, &mut xt)?;
        let t = self.num_fitted / self.tick_size + 1;
        if t == 1 {
            return Ok(0.0);
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let decay = if self.num_fitted % self.tick_size == 0 {
            self.alpha
        } else {
            1.0
        };
        let mins: Vec<f64> = (0..d).map(|j| self.min_vals[j].min(xt[j])).collect();
        let maxs: Vec<f64> = (0..d).map(|j| self.max_vals[j].max(xt[j])).collect();
        let mut f_buckets = vec![0usize; d];
        let mut r_buckets = vec![0usize; self.num_hash_fns];
        self.compute_buckets(&xt, &mins, &maxs, &mut f_buckets, &mut r_buckets);

        let nb = self.num_buckets;
        let t_f = t as f64;
        let mut sum = 0.0f64;
        for (j, &fb) in f_buckets.iter().enumerate() {
            let idx = j * nb + fb;
            let cur = decay * self.feature_current[idx] + 1.0;
            let tot = self.feature_total[idx] + 1.0;
            let diff = cur - tot / t_f;
            sum += diff * diff / tot;
        }
        let mut min_rc = f64::INFINITY;
        let mut min_rt = f64::INFINITY;
        for (h, &rb) in r_buckets.iter().enumerate() {
            let idx = h * nb + rb;
            if self.record_current[idx] < min_rc {
                min_rc = self.record_current[idx];
            }
            if self.record_total[idx] < min_rt {
                min_rt = self.record_total[idx];
            }
        }
        let r_cur = decay * min_rc + 1.0;
        let r_tot = min_rt + 1.0;
        let diff = r_cur - r_tot / t_f;
        sum += diff * diff / r_tot;
        Ok(sum * t_f * t_f / ((t - 1) as f64))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "MStreamEngine", module = "pysad_kernels")]
pub struct PyMStreamEngine {
    pub inner: MStreamEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMStreamEngine {
    #[new]
    #[pyo3(signature = (num_hash_fns=2, num_buckets=1024, alpha=0.85, tick_size=1, log_transform=true, seed=0, hyperplanes=None))]
    fn new(
        num_hash_fns: usize,
        num_buckets: usize,
        alpha: f64,
        tick_size: usize,
        log_transform: bool,
        seed: u32,
        hyperplanes: Option<PyReadonlyArray3<'_, f64>>,
    ) -> PyResult<Self> {
        let pre = match hyperplanes {
            Some(arr) => {
                let v = arr.as_array();
                let (_, _, d) = v.dim();
                Some((v.iter().copied().collect(), d))
            }
            None => None,
        };
        Ok(Self {
            inner: MStreamEngine::new(
                num_hash_fns,
                num_buckets,
                alpha,
                tick_size,
                log_transform,
                seed,
                pre,
            )?,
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: MStreamEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = MStreamEngine::from_bytes(state)?;
        Ok(())
    }
}
