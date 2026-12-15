use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct ConformalEngine {
    pub window_size: usize,
    window: VecDeque<f64>,
    sorted: Vec<f64>,
}

impl ConformalEngine {
    pub fn new(window_size: usize) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be >= 1".into(),
            ));
        }
        Ok(Self {
            window_size,
            window: VecDeque::with_capacity(window_size),
            sorted: Vec::with_capacity(window_size),
        })
    }

    pub fn fit_scalar(&mut self, score: f64) {
        if self.window.len() == self.window_size {
            if let Some(old) = self.window.pop_front() {
                if !old.is_nan() {
                    let pos = self.sorted.partition_point(|&v| v < old);
                    if pos < self.sorted.len() && self.sorted[pos] == old {
                        self.sorted.remove(pos);
                    }
                }
            }
        }
        self.window.push_back(score);
        if !score.is_nan() {
            let pos = self.sorted.partition_point(|&v| v < score);
            self.sorted.insert(pos, score);
        }
    }

    #[inline]
    pub fn transform_scalar(&self, score: f64) -> f64 {
        let n = self.window.len();
        if n == 0 || score.is_nan() {
            return 0.0;
        }
        let rank = self.sorted.partition_point(|&v| v < score);
        (rank as f64) / (n as f64)
    }

    #[inline]
    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        self.fit_scalar(score);
        self.transform_scalar(score)
    }

    pub fn fit_batch(&mut self, scores: &[f64]) {
        if scores.len() >= self.window_size {
            let tail = &scores[scores.len() - self.window_size..];
            self.window.clear();
            self.window.extend(tail.iter().copied());
            self.sorted.clear();
            self.sorted.extend(tail.iter().copied().filter(|v| !v.is_nan()));
            self.sorted.sort_by(|a, b| a.total_cmp(b));
        } else {
            for &s in scores {
                self.fit_scalar(s);
            }
        }
    }

    pub fn transform_batch(&self, scores: &[f64], out: &mut [f64]) {
        let n = self.window.len();
        if n == 0 || self.sorted.is_empty() {
            out.fill(0.0);
            return;
        }
        let n_f = n as f64;
        for (i, &s) in scores.iter().enumerate() {
            if s.is_nan() {
                out[i] = 0.0;
            } else {
                out[i] = (self.sorted.partition_point(|&v| v < s) as f64) / n_f;
            }
        }
    }

    pub fn fit_transform_batch(&mut self, scores: &[f64], out: &mut [f64]) {
        for (i, &s) in scores.iter().enumerate() {
            out[i] = self.fit_transform_scalar(s);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        let win: Vec<f64> = self.window.iter().copied().collect();
        w.write_vec_f64(&win);
        w.write_vec_f64(&self.sorted);
        w.finish(ModelTag::Conformal)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Conformal)?;
        let window_size = r.read_usize()?;
        let win = r.read_vec_f64(50_000_000)?;
        let sorted = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            window: VecDeque::from(win),
            sorted,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ConformalEngine", module = "pysad_kernels")]
pub struct PyConformalEngine {
    pub inner: ConformalEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyConformalEngine {
    #[new]
    #[pyo3(signature = (window_size=300))]
    fn new(window_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: ConformalEngine::new(window_size)?,
        })
    }

    fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
        let arr = scores.as_array();
        if let Some(sl) = arr.as_slice() {
            py.detach(|| self.inner.fit_batch(sl));
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            py.detach(|| self.inner.fit_batch(&v));
        }
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let arr = scores.as_array();
        let owned;
        let slice = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; slice.len()];
        py.detach(|| self.inner.transform_batch(slice, &mut out));
        out.into_pyarray(py)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let arr = scores.as_array();
        let owned;
        let slice = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; slice.len()];
        py.detach(|| self.inner.fit_transform_batch(slice, &mut out));
        out.into_pyarray(py)
    }

    fn window_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let v: Vec<f64> = self.inner.window.iter().copied().collect();
        PyArray1::from_vec(py, v)
    }

    fn sorted_values(&self) -> Vec<f64> {
        self.inner.sorted.clone()
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: ConformalEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ConformalEngine::from_bytes(state)?;
        Ok(())
    }
}
