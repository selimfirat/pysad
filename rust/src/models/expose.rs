use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::{dot_f64, matmul_nt};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct ExposeEngine {
    pub num_random_features: usize,
    pub gamma: f64,
    pub decay: Option<f64>,
    pub num_features: usize,
    pub frequencies: Vec<f64>, // (num_random_features, num_features)
    pub emb_re: Vec<f64>,
    pub emb_im: Vec<f64>,
    pub num_seen: usize,
    rng: Mt19937,
    dots_scratch: Vec<f64>,
}

impl ExposeEngine {
    pub fn new(
        num_random_features: usize,
        gamma: f64,
        decay: Option<f64>,
        seed: u32,
        frequencies: Option<(Vec<f64>, usize)>,
    ) -> KernelResult<Self> {
        if num_random_features == 0 {
            return Err(KernelError::InvalidArgument(
                "num_random_features must be >= 1".into(),
            ));
        }
        if let Some(d) = decay {
            if !(0.0..1.0).contains(&d) {
                return Err(KernelError::InvalidArgument(
                    "decay must be in [0, 1)".into(),
                ));
            }
        }
        let (nf, freqs) = match frequencies {
            Some((f, d)) => {
                if d == 0 || f.len() != num_random_features * d {
                    return Err(KernelError::ShapeMismatch(
                        "Invalid precomputed EXPoSE frequencies".into(),
                    ));
                }
                (d, f)
            }
            None => (0, Vec::new()),
        };
        Ok(Self {
            num_random_features,
            gamma,
            decay,
            num_features: nf,
            frequencies: freqs,
            emb_re: vec![0.0f64; num_random_features],
            emb_im: vec![0.0f64; num_random_features],
            num_seen: 0,
            rng: Mt19937::from_seed(seed),
            dots_scratch: vec![0.0f64; num_random_features],
        })
    }

    fn init_freqs(&mut self, d: usize) -> KernelResult<()> {
        if d == 0 {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        self.num_features = d;
        let scale = (2.0 * self.gamma).sqrt();
        self.frequencies = Vec::with_capacity(self.num_random_features * d);
        for _ in 0..(self.num_random_features * d) {
            self.frequencies.push(self.rng.standard_normal() * scale);
        }
        Ok(())
    }

    #[inline]
    fn score_from_dots(&self, dots: &[f64]) -> f64 {
        if self.num_seen == 0 {
            return 0.0;
        }
        let mut sim = 0.0f64;
        let mut norm2 = 0.0f64;
        for j in 0..self.num_random_features {
            let (sin_d, cos_d) = dots[j].sin_cos();
            let wr = self.emb_re[j];
            let wi = self.emb_im[j];
            sim += cos_d * wr + sin_d * wi;
            norm2 += wr * wr + wi * wi;
        }
        let sim_scaled = sim / (self.num_random_features as f64).sqrt();
        -sim_scaled / norm2
    }

    #[inline]
    fn fit_from_dots(&mut self, dots: &[f64]) {
        self.num_seen += 1;
        let rate = match self.decay {
            None => 1.0 / (self.num_seen as f64),
            Some(_) if self.num_seen == 1 => 1.0,
            Some(d) => d,
        };
        let keep = 1.0 - rate;
        let add_scale = rate / (self.num_random_features as f64).sqrt();
        for j in 0..self.num_random_features {
            let (sin_d, cos_d) = dots[j].sin_cos();
            self.emb_re[j] = keep * self.emb_re[j] + add_scale * cos_d;
            self.emb_im[j] = keep * self.emb_im[j] + add_scale * sin_d;
        }
    }

    #[inline]
    fn fit_score_from_dots(&mut self, dots: &[f64]) -> f64 {
        let had_seen = self.num_seen > 0;
        self.num_seen += 1;
        let rate = match self.decay {
            None => 1.0 / (self.num_seen as f64),
            Some(_) if self.num_seen == 1 => 1.0,
            Some(d) => d,
        };
        let keep = 1.0 - rate;
        let sqrt_nrf = (self.num_random_features as f64).sqrt();
        let add_scale = rate / sqrt_nrf;
        let mut sim = 0.0f64;
        let mut norm2 = 0.0f64;
        for j in 0..self.num_random_features {
            let (sin_d, cos_d) = dots[j].sin_cos();
            let wr = self.emb_re[j];
            let wi = self.emb_im[j];
            if had_seen {
                sim += cos_d * wr + sin_d * wi;
                norm2 += wr * wr + wi * wi;
            }
            self.emb_re[j] = keep * wr + add_scale * cos_d;
            self.emb_im[j] = keep * wi + add_scale * sin_d;
        }
        if had_seen {
            let sim_scaled = sim / sqrt_nrf;
            -sim_scaled / norm2
        } else {
            0.0
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_random_features);
        w.write_f64(self.gamma);
        match self.decay {
            Some(d) => {
                w.write_bool(true);
                w.write_f64(d);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.num_features);
        w.write_usize(self.num_seen);
        w.write_vec_f64(&self.frequencies);
        w.write_vec_f64(&self.emb_re);
        w.write_vec_f64(&self.emb_im);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Expose)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Expose)?;
        let num_random_features = r.read_usize()?;
        let gamma = r.read_f64()?;
        let decay = if r.read_bool()? { Some(r.read_f64()?) } else { None };
        let num_features = r.read_usize()?;
        let num_seen = r.read_usize()?;
        let frequencies = r.read_vec_f64(100_000_000)?;
        let emb_re = r.read_vec_f64(10_000_000)?;
        let emb_im = r.read_vec_f64(10_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            num_random_features,
            gamma,
            decay,
            num_features,
            frequencies,
            emb_re,
            emb_im,
            num_seen,
            rng,
            dots_scratch: vec![0.0f64; num_random_features],
        })
    }
}

impl StreamingDetector for ExposeEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if self.num_features == 0 {
            self.init_freqs(x.len())?;
        } else if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let d = self.num_features;
        let mut dots = std::mem::take(&mut self.dots_scratch);
        for j in 0..self.num_random_features {
            dots[j] = dot_f64(&self.frequencies[j * d..(j + 1) * d], x);
        }
        self.fit_from_dots(&dots);
        self.dots_scratch = dots;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_features == 0 || self.num_seen == 0 {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let mut sim = 0.0f64;
        let mut norm2 = 0.0f64;
        for j in 0..self.num_random_features {
            let dot = dot_f64(&self.frequencies[j * d..(j + 1) * d], x);
            let (sin_d, cos_d) = dot.sin_cos();
            let wr = self.emb_re[j];
            let wi = self.emb_im[j];
            sim += cos_d * wr + sin_d * wi;
            norm2 += wr * wr + wi * wi;
        }
        let sim_scaled = sim / (self.num_random_features as f64).sqrt();
        Ok(-sim_scaled / norm2)
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if self.num_features == 0 {
            self.init_freqs(x.len())?;
        } else if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let d = self.num_features;
        let mut dots = std::mem::take(&mut self.dots_scratch);
        for j in 0..self.num_random_features {
            dots[j] = dot_f64(&self.frequencies[j * d..(j + 1) * d], x);
        }
        let score = self.fit_score_from_dots(&dots);
        self.dots_scratch = dots;
        Ok(score)
    }

    fn score_batch(&self, x: &[f64], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if self.num_features == 0 || self.num_seen == 0 {
            out[..n].fill(0.0);
            return Ok(());
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        if n < 32 {
            for (i, dst) in out[..n].iter_mut().enumerate() {
                *dst = self.score_partial(&x[i * d..(i + 1) * d])?;
            }
            return Ok(());
        }
        let k = self.num_random_features;
        const CHUNK: usize = 128;
        let mut dots_chunk = vec![0.0f64; CHUNK * k];
        let mut pos = 0usize;
        while pos < n {
            let chunk = (n - pos).min(CHUNK);
            matmul_nt(
                &x[pos * d..(pos + chunk) * d],
                &self.frequencies,
                &mut dots_chunk[..chunk * k],
                chunk,
                d,
                k,
            );
            for r in 0..chunk {
                out[pos + r] = self.score_from_dots(&dots_chunk[r * k..(r + 1) * k]);
            }
            pos += chunk;
        }
        Ok(())
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if self.num_features == 0 {
            self.init_freqs(d)?;
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        if n < 32 {
            for (i, dst) in out[..n].iter_mut().enumerate() {
                *dst = self.fit_score_partial(&x[i * d..(i + 1) * d])?;
            }
            return Ok(());
        }
        let k = self.num_random_features;
        const CHUNK: usize = 128;
        let mut dots_chunk = vec![0.0f64; CHUNK * k];
        let mut pos = 0usize;
        while pos < n {
            let chunk = (n - pos).min(CHUNK);
            matmul_nt(
                &x[pos * d..(pos + chunk) * d],
                &self.frequencies,
                &mut dots_chunk[..chunk * k],
                chunk,
                d,
                k,
            );
            for r in 0..chunk {
                out[pos + r] = self.fit_score_from_dots(&dots_chunk[r * k..(r + 1) * k]);
            }
            pos += chunk;
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ExposeEngine", module = "pysad_kernels")]
pub struct PyExposeEngine {
    pub inner: ExposeEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyExposeEngine {
    #[new]
    #[pyo3(signature = (num_random_features=2000, gamma=1.0, decay=None, seed=0, frequencies=None))]
    fn new(
        num_random_features: usize,
        gamma: f64,
        decay: Option<f64>,
        seed: u32,
        frequencies: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let pre = match frequencies {
            Some(arr) => {
                let v = arr.as_array();
                let (r, c) = v.dim();
                if r != num_random_features {
                    return Err(KernelError::ShapeMismatch(format!(
                        "Expected {num_random_features} rows, got {r}"
                    ))
                    .into());
                }
                Some((v.iter().copied().collect(), c))
            }
            None => None,
        };
        Ok(Self {
            inner: ExposeEngine::new(num_random_features, gamma, decay, seed, pre)?,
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

    fn score_batch<'py>(
        &self,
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
        py.detach(|| self.inner.score_batch(slice, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    #[getter]
    fn initialized(&self) -> bool {
        self.inner.num_features > 0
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
            inner: ExposeEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ExposeEngine::from_bytes(state)?;
        Ok(())
    }
}
