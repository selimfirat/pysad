use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct SadEngine {
    pub window_size: usize,
    pub use_median: bool,
    pub absolute: bool,
    queue: VecDeque<f64>,
    sorted: Vec<f64>,
    // Global population Welford `VarianceMeter`.
    count: usize,
    mean: f64,
    m2: f64,
}

impl SadEngine {
    pub fn new(window_size: usize, use_median: bool, absolute: bool) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be >= 1".into(),
            ));
        }
        Ok(Self {
            window_size,
            use_median,
            absolute,
            queue: if use_median {
                VecDeque::with_capacity(window_size)
            } else {
                VecDeque::new()
            },
            sorted: if use_median {
                Vec::with_capacity(window_size)
            } else {
                Vec::new()
            },
            count: 0,
            mean: 0.0,
            m2: 0.0,
        })
    }

    pub fn fit_scalar(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        self.m2 += delta * (x - self.mean);

        if self.use_median {
            if self.queue.len() == self.window_size {
                if let Some(old) = self.queue.pop_front() {
                    if let Ok(pos) = self.sorted.binary_search_by(|v| v.total_cmp(&old)) {
                        self.sorted.remove(pos);
                    }
                }
            }
            self.queue.push_back(x);
            let ins = self
                .sorted
                .binary_search_by(|v| v.total_cmp(&x))
                .unwrap_or_else(|e| e);
            self.sorted.insert(ins, x);
        }
    }

    #[inline]
    pub fn score_scalar(&self, x: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let sub = if self.use_median {
            let n = self.sorted.len();
            if n == 0 {
                0.0
            } else if n % 2 == 1 {
                self.sorted[n / 2]
            } else {
                0.5 * (self.sorted[n / 2 - 1] + self.sorted[n / 2])
            }
        } else {
            self.mean
        };
        // Exact `VarianceMeter.get() ** 0.5`: population variance `m2 / count`.
        let dev = (self.m2 / (self.count as f64)).max(0.0).sqrt();
        let denom = if dev > 0.0 { dev } else { 1e-10 };
        let z = (x - sub) / denom;
        if self.absolute { z.abs() } else { z }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_bool(self.use_median);
        w.write_bool(self.absolute);
        w.write_usize(self.count);
        w.write_f64(self.mean);
        w.write_f64(self.m2);
        let q: Vec<f64> = self.queue.iter().copied().collect();
        w.write_vec_f64(&q);
        w.write_vec_f64(&self.sorted);
        w.finish(ModelTag::Sad)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Sad)?;
        let window_size = r.read_usize()?;
        let use_median = r.read_bool()?;
        let absolute = r.read_bool()?;
        let count = r.read_usize()?;
        let mean = r.read_f64()?;
        let m2 = r.read_f64()?;
        let q = r.read_vec_f64(50_000_000)?;
        let sorted = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            use_median,
            absolute,
            queue: VecDeque::from(q),
            sorted,
            count,
            mean,
            m2,
        })
    }
}

impl StreamingDetector for SadEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SAD expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SAD expects 1 feature, got {}",
                x.len()
            )));
        }
        Ok(self.score_scalar(x[0]))
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if d != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "SAD expects 1 feature, got {d}"
            )));
        }
        for i in 0..n {
            let v = x[i];
            out[i] = self.score_scalar(v);
            self.fit_scalar(v);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SadEngine", module = "pysad_kernels")]
pub struct PySadEngine {
    pub inner: SadEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySadEngine {
    #[new]
    #[pyo3(signature = (window_size=500, use_median=false, absolute=true))]
    fn new(window_size: usize, use_median: bool, absolute: bool) -> PyResult<Self> {
        Ok(Self {
            inner: SadEngine::new(window_size, use_median, absolute)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("SAD expects 1 feature".into()).into());
        }
        self.inner.fit_scalar(arr[0]);
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("SAD expects 1 feature".into()).into());
        }
        Ok(self.inner.score_scalar(arr[0]))
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("SAD expects 1 feature".into()).into());
        }
        self.inner.fit_score_partial(&[arr[0]]).map_err(Into::into)
    }

    fn fit_scalar(&mut self, x: f64) {
        self.inner.fit_scalar(x);
    }

    fn score_scalar(&self, x: f64) -> f64 {
        self.inner.score_scalar(x)
    }

    fn fit_score_scalar(&mut self, x: f64) -> f64 {
        let s = self.inner.score_scalar(x);
        self.inner.fit_scalar(x);
        s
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

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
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
            inner: SadEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SadEngine::from_bytes(state)?;
        Ok(())
    }
}
