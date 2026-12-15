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
pub struct AveragePostprocessorEngine {
    pub window_size: Option<usize>,
    pub num_seen: usize,
    sum: f64,
    window: VecDeque<f64>,
}

impl AveragePostprocessorEngine {
    pub fn new(window_size: Option<usize>) -> KernelResult<Self> {
        if let Some(w) = window_size {
            if w == 0 {
                return Err(KernelError::InvalidArgument(
                    "window_size must be >= 1".into(),
                ));
            }
        }
        Ok(Self {
            window_size,
            num_seen: 0,
            sum: 0.0,
            window: VecDeque::with_capacity(window_size.unwrap_or(0).min(1024)),
        })
    }

    #[inline]
    pub fn fit_scalar(&mut self, score: f64) {
        if let Some(w) = self.window_size {
            if self.window.len() == w {
                if let Some(old) = self.window.pop_front() {
                    self.sum -= old;
                }
            }
            self.window.push_back(score);
        }
        self.sum += score;
        self.num_seen += 1;
    }

    #[inline]
    pub fn transform_scalar(&self) -> f64 {
        if self.num_seen == 0 {
            return 0.0;
        }
        match self.window_size {
            Some(_) => {
                if self.window.is_empty() {
                    0.0
                } else {
                    self.sum / (self.window.len() as f64)
                }
            }
            None => self.sum / (self.num_seen as f64),
        }
    }

    #[inline]
    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        self.fit_scalar(score);
        self.transform_scalar()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        match self.window_size {
            Some(ws) => {
                w.write_bool(true);
                w.write_usize(ws);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.num_seen);
        w.write_f64(self.sum);
        let q: Vec<f64> = self.window.iter().copied().collect();
        w.write_vec_f64(&q);
        w.finish(ModelTag::AveragePost)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::AveragePost)?;
        let window_size = if r.read_bool()? {
            Some(r.read_usize()?)
        } else {
            None
        };
        let num_seen = r.read_usize()?;
        let sum = r.read_f64()?;
        let q = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            num_seen,
            sum,
            window: VecDeque::from(q),
        })
    }
}

#[derive(Debug, Clone)]
pub struct MaxPostprocessorEngine {
    pub window_size: Option<usize>,
    pub num_seen: usize,
    max_val: f64,
    window: VecDeque<f64>,
    mono: VecDeque<(usize, f64)>,
    total_pushed: usize,
}

impl Default for MaxPostprocessorEngine {
    fn default() -> Self {
        Self::new(None).unwrap()
    }
}

impl MaxPostprocessorEngine {
    pub fn new(window_size: Option<usize>) -> KernelResult<Self> {
        if let Some(w) = window_size {
            if w == 0 {
                return Err(KernelError::InvalidArgument(
                    "window_size must be >= 1".into(),
                ));
            }
        }
        Ok(Self {
            window_size,
            num_seen: 0,
            max_val: f64::NEG_INFINITY,
            window: VecDeque::with_capacity(window_size.unwrap_or(0).min(1024)),
            mono: VecDeque::new(),
            total_pushed: 0,
        })
    }

    #[inline]
    pub fn fit_scalar(&mut self, score: f64) {
        if let Some(w) = self.window_size {
            let idx = self.total_pushed;
            self.total_pushed += 1;
            if self.window.len() == w {
                self.window.pop_front();
                let expired = idx - w;
                while self.mono.front().is_some_and(|&(i, _)| i <= expired) {
                    self.mono.pop_front();
                }
            }
            self.window.push_back(score);
            while self.mono.back().is_some_and(|&(_, v)| v <= score) {
                self.mono.pop_back();
            }
            self.mono.push_back((idx, score));
        } else if score > self.max_val || self.num_seen == 0 {
            self.max_val = score;
        }
        self.num_seen += 1;
    }

    #[inline]
    pub fn transform_scalar(&self) -> f64 {
        if self.num_seen == 0 {
            return 0.0;
        }
        if self.window_size.is_some() {
            self.mono.front().map(|&(_, v)| v).unwrap_or(0.0)
        } else {
            self.max_val
        }
    }

    #[inline]
    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        self.fit_scalar(score);
        self.transform_scalar()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        match self.window_size {
            Some(ws) => {
                w.write_bool(true);
                w.write_usize(ws);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.num_seen);
        w.write_f64(self.max_val);
        w.write_usize(self.total_pushed);
        let q: Vec<f64> = self.window.iter().copied().collect();
        w.write_vec_f64(&q);
        w.finish(ModelTag::MaxPost)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::MaxPost)?;
        let window_size = if r.read_bool()? {
            Some(r.read_usize()?)
        } else {
            None
        };
        let num_seen = r.read_usize()?;
        let max_val = r.read_f64()?;
        let total_pushed = r.read_usize()?;
        let q = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        let mut mono: VecDeque<(usize, f64)> = VecDeque::new();
        let start = total_pushed.saturating_sub(q.len());
        for (offset, &val) in q.iter().enumerate() {
            let idx = start + offset;
            while mono.back().is_some_and(|&(_, v)| v <= val) {
                mono.pop_back();
            }
            mono.push_back((idx, val));
        }
        Ok(Self {
            window_size,
            num_seen,
            max_val,
            window: VecDeque::from(q),
            mono,
            total_pushed,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct ZScorePostprocessorEngine {
    pub window_size: Option<usize>,
    pub num_seen: usize,
    count: usize,
    mean: f64,
    m2: f64,
    window: VecDeque<f64>,
}

impl ZScorePostprocessorEngine {
    pub fn new(window_size: Option<usize>) -> KernelResult<Self> {
        if let Some(w) = window_size {
            if w == 0 {
                return Err(KernelError::InvalidArgument(
                    "window_size must be >= 1".into(),
                ));
            }
        }
        Ok(Self {
            window_size,
            num_seen: 0,
            count: 0,
            mean: 0.0,
            m2: 0.0,
            window: VecDeque::with_capacity(window_size.unwrap_or(0).min(1024)),
        })
    }

    fn update_variance(&mut self, value: f64) {
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    fn remove_variance(&mut self, value: f64) {
        if self.count <= 1 {
            self.count = 0;
            self.mean = 0.0;
            self.m2 = 0.0;
            return;
        }
        self.count -= 1;
        let delta = value - self.mean;
        self.mean -= delta / (self.count as f64);
        self.m2 = (self.m2 - delta * (value - self.mean)).max(0.0);
    }

    #[inline]
    pub fn fit_scalar(&mut self, score: f64) {
        if let Some(w) = self.window_size {
            if self.window.len() == w {
                if let Some(old) = self.window.pop_front() {
                    self.remove_variance(old);
                }
            }
            self.window.push_back(score);
        }
        self.update_variance(score);
        self.num_seen += 1;
    }

    #[inline]
    pub fn transform_scalar(&self, score: f64) -> f64 {
        if self.num_seen < 2 || self.count < 2 {
            return 0.0;
        }
        let std = (self.m2 / (self.count as f64)).sqrt();
        if std > 0.0 {
            (score - self.mean) / std
        } else {
            0.0
        }
    }

    #[inline]
    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        let out = self.transform_scalar(score);
        self.fit_scalar(score);
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        match self.window_size {
            Some(ws) => {
                w.write_bool(true);
                w.write_usize(ws);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.num_seen);
        w.write_usize(self.count);
        w.write_f64(self.mean);
        w.write_f64(self.m2);
        let q: Vec<f64> = self.window.iter().copied().collect();
        w.write_vec_f64(&q);
        w.finish(ModelTag::ZScorePost)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ZScorePost)?;
        let window_size = if r.read_bool()? {
            Some(r.read_usize()?)
        } else {
            None
        };
        let num_seen = r.read_usize()?;
        let count = r.read_usize()?;
        let mean = r.read_f64()?;
        let m2 = r.read_f64()?;
        let q = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            num_seen,
            count,
            mean,
            m2,
            window: VecDeque::from(q),
        })
    }
}

#[cfg(feature = "python")]
macro_rules! impl_py_postprocessor {
    ($py_name:ident, $rs_name:ident, $mod_lit:literal, $py_export:literal, stat) => {
        #[pyclass(name = $py_export, module = $mod_lit)]
        pub struct $py_name {
            pub inner: $rs_name,
        }

        #[pymethods]
        impl $py_name {
            #[new]
            #[pyo3(signature = (window_size=None))]
            fn new(window_size: Option<usize>) -> PyResult<Self> {
                Ok(Self {
                    inner: $rs_name::new(window_size)?,
                })
            }

            fn fit_partial(&mut self, score: f64) {
                self.inner.fit_scalar(score);
            }

            fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
                let arr = scores.as_array();
                if let Some(sl) = arr.as_slice() {
                    py.detach(|| {
                        for &s in sl {
                            self.inner.fit_scalar(s);
                        }
                    });
                } else {
                    let v: Vec<f64> = arr.iter().copied().collect();
                    py.detach(|| {
                        for &s in &v {
                            self.inner.fit_scalar(s);
                        }
                    });
                }
            }

            #[pyo3(signature = (score=None))]
            fn transform_partial(&self, score: Option<f64>) -> f64 {
                let _ = score;
                self.inner.transform_scalar()
            }

            fn fit_transform_partial(&mut self, score: f64) -> f64 {
                self.inner.fit_transform_scalar(score)
            }

            fn transform_batch<'py>(
                &self,
                py: Python<'py>,
                scores: PyReadonlyArray1<'_, f64>,
            ) -> Bound<'py, PyArray1<f64>> {
                let n = scores.as_array().len();
                let val = self.inner.transform_scalar();
                vec![val; n].into_pyarray(py)
            }

            fn fit_transform_batch<'py>(
                &mut self,
                py: Python<'py>,
                scores: PyReadonlyArray1<'_, f64>,
            ) -> Bound<'py, PyArray1<f64>> {
                let arr = scores.as_array();
                let mut out = Vec::with_capacity(arr.len());
                if let Some(sl) = arr.as_slice() {
                    py.detach(|| {
                        for &s in sl {
                            out.push(self.inner.fit_transform_scalar(s));
                        }
                    });
                } else {
                    let v: Vec<f64> = arr.iter().copied().collect();
                    py.detach(|| {
                        for &s in &v {
                            out.push(self.inner.fit_transform_scalar(s));
                        }
                    });
                }
                out.into_pyarray(py)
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
                    inner: $rs_name::from_bytes(data)?,
                })
            }

            fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                self.to_bytes(py)
            }

            fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
                self.inner = $rs_name::from_bytes(state)?;
                Ok(())
            }
        }
    };
    ($py_name:ident, $rs_name:ident, $mod_lit:literal, $py_export:literal, arg) => {
        #[pyclass(name = $py_export, module = $mod_lit)]
        pub struct $py_name {
            pub inner: $rs_name,
        }

        #[pymethods]
        impl $py_name {
            #[new]
            #[pyo3(signature = (window_size=None))]
            fn new(window_size: Option<usize>) -> PyResult<Self> {
                Ok(Self {
                    inner: $rs_name::new(window_size)?,
                })
            }

            fn fit_partial(&mut self, score: f64) {
                self.inner.fit_scalar(score);
            }

            fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) {
                let arr = scores.as_array();
                if let Some(sl) = arr.as_slice() {
                    py.detach(|| {
                        for &s in sl {
                            self.inner.fit_scalar(s);
                        }
                    });
                } else {
                    let v: Vec<f64> = arr.iter().copied().collect();
                    py.detach(|| {
                        for &s in &v {
                            self.inner.fit_scalar(s);
                        }
                    });
                }
            }

            fn transform_partial(&self, score: f64) -> f64 {
                self.inner.transform_scalar(score)
            }

            fn fit_transform_partial(&mut self, score: f64) -> f64 {
                self.inner.fit_transform_scalar(score)
            }

            fn transform_batch<'py>(
                &self,
                py: Python<'py>,
                scores: PyReadonlyArray1<'_, f64>,
            ) -> Bound<'py, PyArray1<f64>> {
                let arr = scores.as_array();
                let mut out = Vec::with_capacity(arr.len());
                if let Some(sl) = arr.as_slice() {
                    py.detach(|| {
                        for &s in sl {
                            out.push(self.inner.transform_scalar(s));
                        }
                    });
                } else {
                    let v: Vec<f64> = arr.iter().copied().collect();
                    py.detach(|| {
                        for &s in &v {
                            out.push(self.inner.transform_scalar(s));
                        }
                    });
                }
                out.into_pyarray(py)
            }

            fn fit_transform_batch<'py>(
                &mut self,
                py: Python<'py>,
                scores: PyReadonlyArray1<'_, f64>,
            ) -> Bound<'py, PyArray1<f64>> {
                let arr = scores.as_array();
                let mut out = Vec::with_capacity(arr.len());
                if let Some(sl) = arr.as_slice() {
                    py.detach(|| {
                        for &s in sl {
                            out.push(self.inner.fit_transform_scalar(s));
                        }
                    });
                } else {
                    let v: Vec<f64> = arr.iter().copied().collect();
                    py.detach(|| {
                        for &s in &v {
                            out.push(self.inner.fit_transform_scalar(s));
                        }
                    });
                }
                out.into_pyarray(py)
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
                    inner: $rs_name::from_bytes(data)?,
                })
            }

            fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                self.to_bytes(py)
            }

            fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
                self.inner = $rs_name::from_bytes(state)?;
                Ok(())
            }
        }
    };
}

#[cfg(feature = "python")]
impl_py_postprocessor!(
    PyAveragePostprocessorEngine,
    AveragePostprocessorEngine,
    "pysad_kernels",
    "AveragePostprocessorEngine",
    stat
);

#[cfg(feature = "python")]
impl_py_postprocessor!(
    PyMaxPostprocessorEngine,
    MaxPostprocessorEngine,
    "pysad_kernels",
    "MaxPostprocessorEngine",
    stat
);

#[cfg(feature = "python")]
impl_py_postprocessor!(
    PyZScorePostprocessorEngine,
    ZScorePostprocessorEngine,
    "pysad_kernels",
    "ZScorePostprocessorEngine",
    arg
);
