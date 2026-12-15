use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct AdwinEngine {
    pub delta: f64,
    pub max_buckets: usize,
    pub width: usize,
    pub drift_detected: bool,
    sum: f64,
    sq_dev: f64,
    buckets: Vec<VecDeque<(f64, f64)>>,
}

impl Default for AdwinEngine {
    fn default() -> Self {
        Self::new(0.002, 5).unwrap()
    }
}

impl AdwinEngine {
    pub fn new(delta: f64, max_buckets: usize) -> KernelResult<Self> {
        if delta <= 0.0 || delta >= 1.0 || delta.is_nan() {
            return Err(KernelError::InvalidArgument("delta must be in (0, 1)".into()));
        }
        if max_buckets == 0 {
            return Err(KernelError::InvalidArgument(
                "max_buckets must be >= 1".into(),
            ));
        }
        Ok(Self {
            delta,
            max_buckets,
            width: 0,
            drift_detected: false,
            sum: 0.0,
            sq_dev: 0.0,
            buckets: Vec::new(),
        })
    }

    #[inline]
    pub fn update_scalar(&mut self, num: f64) {
        if self.width > 0 {
            let diff = num - self.sum / (self.width as f64);
            let wf = self.width as f64;
            self.sq_dev += diff * diff * wf / (wf + 1.0);
        }
        self.sum += num;
        self.width += 1;

        if self.buckets.is_empty() {
            self.buckets.push(VecDeque::new());
        }
        self.buckets[0].push_back((num, 0.0));
        self.compress();

        self.drift_detected = false;
        while self.has_cut() {
            self.drop_oldest();
            self.drift_detected = true;
        }
    }

    #[inline]
    pub fn get(&self) -> f64 {
        if self.width > 0 {
            self.sum / (self.width as f64)
        } else {
            0.0
        }
    }

    fn compress(&mut self) {
        let mut level = 0usize;
        while level < self.buckets.len() {
            if self.buckets[level].len() <= self.max_buckets {
                return;
            }
            let size = (1usize << level) as f64;
            let (sum0, sq_dev0) = self.buckets[level].pop_front().unwrap();
            let (sum1, sq_dev1) = self.buckets[level].pop_front().unwrap();
            let diff = sum0 - sum1;
            let merged = (sum0 + sum1, sq_dev0 + sq_dev1 + diff * diff / (2.0 * size));
            if level + 1 == self.buckets.len() {
                self.buckets.push(VecDeque::new());
            }
            self.buckets[level + 1].push_back(merged);
            level += 1;
        }
    }

    fn has_cut(&self) -> bool {
        let n = self.width;
        if n < 2 {
            return false;
        }
        let nf = n as f64;
        let variance = self.sq_dev / nf;
        let log_term = (2.0 * nf.ln() / self.delta).ln();
        let mut n0 = 0usize;
        let mut sum0 = 0.0f64;
        for level in (0..self.buckets.len()).rev() {
            let size = 1usize << level;
            for &(bucket_sum, _) in &self.buckets[level] {
                n0 += size;
                sum0 += bucket_sum;
                let n1 = n - n0;
                if n1 == 0 {
                    return false;
                }
                let inv_m = 1.0 / (n0 as f64) + 1.0 / (n1 as f64);
                let eps_cut =
                    (2.0 * inv_m * variance * log_term).sqrt() + (2.0 / 3.0) * inv_m * log_term;
                if ((sum0 / (n0 as f64)) - ((self.sum - sum0) / (n1 as f64))).abs() > eps_cut {
                    return true;
                }
            }
        }
        false
    }

    fn drop_oldest(&mut self) {
        let mut level = self.buckets.len();
        while level > 0 && self.buckets[level - 1].is_empty() {
            level -= 1;
        }
        if level == 0 {
            return;
        }
        let lvl = level - 1;
        let size = 1usize << lvl;
        let (bucket_sum, bucket_sq_dev) = self.buckets[lvl].pop_front().unwrap();
        let rest = self.width - size;
        if rest > 0 {
            let diff = bucket_sum / (size as f64) - (self.sum - bucket_sum) / (rest as f64);
            self.sq_dev = (self.sq_dev
                - bucket_sq_dev
                - diff * diff * (size as f64) * (rest as f64) / (self.width as f64))
                .max(0.0);
        } else {
            self.sq_dev = 0.0;
        }
        self.sum -= bucket_sum;
        self.width = rest;
        while self.buckets.last().is_some_and(|q| q.is_empty()) {
            self.buckets.pop();
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.delta);
        w.write_usize(self.max_buckets);
        w.write_usize(self.width);
        w.write_bool(self.drift_detected);
        w.write_f64(self.sum);
        w.write_f64(self.sq_dev);
        w.write_usize(self.buckets.len());
        for q in &self.buckets {
            w.write_usize(q.len());
            for &(s, sd) in q {
                w.write_f64(s);
                w.write_f64(sd);
            }
        }
        w.finish(ModelTag::Adwin)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Adwin)?;
        let delta = r.read_f64()?;
        let max_buckets = r.read_usize()?;
        let width = r.read_usize()?;
        let drift_detected = r.read_bool()?;
        let sum = r.read_f64()?;
        let sq_dev = r.read_f64()?;
        let n_lvl = r.read_usize()?;
        if n_lvl > 128 {
            return Err(KernelError::CorruptSnapshot("Too many ADWIN levels".into()));
        }
        let mut buckets = Vec::with_capacity(n_lvl);
        for _ in 0..n_lvl {
            let m = r.read_usize()?;
            if m > 10_000 {
                return Err(KernelError::CorruptSnapshot("Too many ADWIN buckets".into()));
            }
            let mut q = VecDeque::with_capacity(m);
            for _ in 0..m {
                q.push_back((r.read_f64()?, r.read_f64()?));
            }
            buckets.push(q);
        }
        r.finish()?;
        Ok(Self {
            delta,
            max_buckets,
            width,
            drift_detected,
            sum,
            sq_dev,
            buckets,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "AdwinEngine", module = "pysad_kernels")]
pub struct PyAdwinEngine {
    pub inner: AdwinEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyAdwinEngine {
    #[new]
    #[pyo3(signature = (delta=0.002, max_buckets=5))]
    fn new(delta: f64, max_buckets: usize) -> PyResult<Self> {
        Ok(Self {
            inner: AdwinEngine::new(delta, max_buckets)?,
        })
    }

    fn update(&mut self, num: f64) -> f64 {
        self.inner.update_scalar(num);
        self.inner.get()
    }

    fn update_batch<'py>(
        &mut self,
        py: Python<'py>,
        values: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<bool>> {
        let arr = values.as_array();
        let n = arr.len();
        let mut flags = Vec::with_capacity(n);
        if let Some(sl) = arr.as_slice() {
            py.detach(|| {
                for &v in sl {
                    self.inner.update_scalar(v);
                    flags.push(self.inner.drift_detected);
                }
            });
        } else {
            let vec_v: Vec<f64> = arr.iter().copied().collect();
            py.detach(|| {
                for &v in &vec_v {
                    self.inner.update_scalar(v);
                    flags.push(self.inner.drift_detected);
                }
            });
        }
        flags.into_pyarray(py)
    }

    fn get(&self) -> f64 {
        self.inner.get()
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.width
    }

    #[getter]
    fn drift_detected(&self) -> bool {
        self.inner.drift_detected
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: AdwinEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = AdwinEngine::from_bytes(state)?;
        Ok(())
    }
}
