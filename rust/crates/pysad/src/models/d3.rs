use std::collections::VecDeque;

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

#[derive(Debug, Clone, Default)]
pub struct D3Engine {
    pub window_size: usize,
    pub sample_fraction: f64,
    pub max_radius: f64,
    pub num_samples: usize,
    pub num_features: usize,
    pub num_seen: usize,
    chains: Vec<VecDeque<(usize, Vec<f64>)>>,
    successors: Vec<usize>,
    sample_indices: Vec<usize>,
    sample: Vec<f64>,
    window: Vec<f64>,
    mean: Vec<f64>,
    m2: Vec<f64>,
    rng: Mt19937,
}

impl D3Engine {
    pub fn new(
        window_size: usize,
        sample_fraction: f64,
        max_radius: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be a positive integer.".into(),
            ));
        }
        let num_samples = (sample_fraction * (window_size as f64)).round().max(1.0) as usize;
        Ok(Self {
            window_size,
            sample_fraction,
            max_radius,
            num_samples,
            num_features: 0,
            num_seen: 0,
            chains: vec![VecDeque::new(); num_samples],
            successors: vec![0usize; num_samples],
            sample_indices: vec![0usize; num_samples],
            sample: Vec::new(),
            window: Vec::new(),
            mean: Vec::new(),
            m2: Vec::new(),
            rng: Mt19937::from_seed(seed),
        })
    }

    pub fn set_mt_state(
        &mut self,
        keys: &[u32],
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> KernelResult<()> {
        self.rng = Mt19937::from_state_slice(keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    fn update_moments(&mut self, x: &[f64]) {
        let d = self.num_features;
        let slot = (self.num_seen - 1) % self.window_size;
        if self.num_seen <= self.window_size {
            let n = self.num_seen as f64;
            for f in 0..d {
                let delta = x[f] - self.mean[f];
                self.mean[f] += delta / n;
                self.m2[f] += delta * (x[f] - self.mean[f]);
            }
        } else {
            let w_f = self.window_size as f64;
            for f in 0..d {
                let exp = self.window[slot * d + f];
                let new_mean = self.mean[f] + (x[f] - exp) / w_f;
                self.m2[f] += (x[f] - exp) * (x[f] - new_mean + exp - self.mean[f]);
                if self.m2[f] < 0.0 {
                    self.m2[f] = 0.0;
                }
                self.mean[f] = new_mean;
            }
        }
        self.window[slot * d..(slot + 1) * d].copy_from_slice(x);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_f64(self.sample_fraction);
        w.write_f64(self.max_radius);
        w.write_usize(self.num_samples);
        w.write_usize(self.num_features);
        w.write_usize(self.num_seen);
        for ch in &self.chains {
            w.write_usize(ch.len());
            for (idx, vec) in ch {
                w.write_usize(*idx);
                w.write_vec_f64(vec);
            }
        }
        w.write_vec_usize(&self.successors);
        w.write_vec_usize(&self.sample_indices);
        w.write_vec_f64(&self.sample);
        w.write_vec_f64(&self.window);
        w.write_vec_f64(&self.mean);
        w.write_vec_f64(&self.m2);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::D3)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::D3)?;
        let window_size = r.read_usize()?;
        let sample_fraction = r.read_f64()?;
        let max_radius = r.read_f64()?;
        let num_samples = r.read_usize()?;
        let num_features = r.read_usize()?;
        let num_seen = r.read_usize()?;
        let mut chains = Vec::with_capacity(num_samples);
        for _ in 0..num_samples {
            let clen = r.read_usize()?;
            let mut ch = VecDeque::with_capacity(clen);
            for _ in 0..clen {
                let idx = r.read_usize()?;
                let vec = r.read_vec_f64(1_000_000)?;
                ch.push_back((idx, vec));
            }
            chains.push(ch);
        }
        let successors = r.read_vec_usize(20_000_000)?;
        let sample_indices = r.read_vec_usize(20_000_000)?;
        let sample = r.read_vec_f64(100_000_000)?;
        let window = r.read_vec_f64(100_000_000)?;
        let mean = r.read_vec_f64(1_000_000)?;
        let m2 = r.read_vec_f64(1_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            window_size,
            sample_fraction,
            max_radius,
            num_samples,
            num_features,
            num_seen,
            chains,
            successors,
            sample_indices,
            sample,
            window,
            mean,
            m2,
            rng,
        })
    }
}

impl StreamingDetector for D3Engine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_seen == 0 {
            self.num_features = d;
            self.sample = vec![0.0f64; self.num_samples * d];
            self.window = vec![0.0f64; self.window_size * d];
            self.mean = vec![0.0f64; d];
            self.m2 = vec![0.0f64; d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        self.num_seen += 1;
        let i = self.num_seen;
        let w = self.window_size;
        self.update_moments(x);

        let x_vec = x.to_vec();
        for j in 0..self.num_samples {
            if self.successors[j] == i {
                self.chains[j].push_back((i, x_vec.clone()));
                self.successors[j] = i + self.rng.randint_usize(1, w + 1);
            }
        }
        let prob = 1.0 / (i.min(w) as f64);
        let draws: Vec<f64> = (0..self.num_samples).map(|_| self.rng.next_f64()).collect();
        for (j, &u) in draws.iter().enumerate() {
            if u < prob {
                self.chains[j].clear();
                self.chains[j].push_back((i, x_vec.clone()));
                self.successors[j] = i + self.rng.randint_usize(1, w + 1);
                self.sample_indices[j] = i;
                self.sample[j * d..(j + 1) * d].copy_from_slice(x);
            }
        }
        if i >= w {
            let cutoff = i - w;
            for j in 0..self.num_samples {
                if self.sample_indices[j] <= cutoff {
                    self.chains[j].pop_front();
                    let (new_idx, ref new_val) = self.chains[j][0];
                    self.sample_indices[j] = new_idx;
                    self.sample[j * d..(j + 1) * d].copy_from_slice(new_val);
                }
            }
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_seen == 0 {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let count = self.num_seen.min(self.window_size) as f64;
        let bw_factor = 5.0_f64.sqrt() * (self.num_samples as f64).powf(-1.0 / ((d + 4) as f64));
        let mut bw = Vec::with_capacity(d);
        for &m2_val in &self.m2 {
            bw.push((m2_val / count).sqrt() * bw_factor);
        }

        let mut total = 0.0f64;
        for s in 0..self.num_samples {
            let samp = &self.sample[s * d..(s + 1) * d];
            let mut prod = 1.0f64;
            for f in 0..d {
                let lo_raw = x[f] - self.max_radius - samp[f];
                let hi_raw = x[f] + self.max_radius - samp[f];
                let (lo, hi) = if bw[f] > 0.0 {
                    ((lo_raw / bw[f]).clamp(-1.0, 1.0), (hi_raw / bw[f]).clamp(-1.0, 1.0))
                } else {
                    (
                        if lo_raw > 0.0 { 1.0 } else if lo_raw < 0.0 { -1.0 } else { 0.0 },
                        if hi_raw > 0.0 { 1.0 } else if hi_raw < 0.0 { -1.0 } else { 0.0 },
                    )
                };
                let mass = 0.75 * (hi - lo) - 0.25 * (hi * hi * hi - lo * lo * lo);
                prod *= mass;
            }
            total += prod;
        }
        Ok(-(count * (total / (self.num_samples as f64))))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "D3Engine", module = "pysad_kernels")]
pub struct PyD3Engine {
    pub inner: D3Engine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyD3Engine {
    #[new]
    #[pyo3(signature = (window_size=10000, sample_fraction=0.05, max_radius=0.01, seed=0))]
    fn new(
        window_size: usize,
        sample_fraction: f64,
        max_radius: f64,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: D3Engine::new(window_size, sample_fraction, max_radius, seed)?,
        })
    }

    fn set_mt_state(
        &mut self,
        keys: Vec<u32>,
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> PyResult<()> {
        self.inner.set_mt_state(&keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "D3")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "D3")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "D3")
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

    #[getter]
    fn num_seen(&self) -> usize {
        self.inner.num_seen
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: D3Engine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = D3Engine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3_smoke_and_roundtrip() {
        let mut eng = D3Engine::new(20, 0.5, 0.3, 42).unwrap();
        assert_eq!(eng.score_partial(&[0.5, 0.5]).unwrap(), 0.0);
        for i in 0..35 {
            let s = eng.fit_score_partial(&[(i % 5) as f64 * 0.2, ((i * 3) % 4) as f64 * 0.25]).unwrap();
            assert!(s.is_finite());
        }
        let cloned = D3Engine::from_bytes(&eng.to_bytes()).unwrap();
        assert!((eng.score_partial(&[3.0, 3.0]).unwrap() - cloned.score_partial(&[3.0, 3.0]).unwrap()).abs() < 1e-12);
    }
}
