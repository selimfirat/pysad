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
        self.update_variance(score);
        if let Some(w) = self.window_size {
            self.window.push_back(score);
            if self.window.len() > w {
                if let Some(old) = self.window.pop_front() {
                    self.remove_variance(old);
                }
            }
        }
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

#[derive(Debug, Clone, Default)]
pub struct MedianPostprocessorEngine {
    pub window_size: Option<usize>,
    pub num_seen: usize,
    window: VecDeque<f64>,
    sorted: Vec<f64>,
}

impl MedianPostprocessorEngine {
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
            window: VecDeque::with_capacity(window_size.unwrap_or(0).min(1024)),
            sorted: Vec::with_capacity(window_size.unwrap_or(256).min(1024)),
        })
    }

    #[inline]
    pub fn fit_scalar(&mut self, score: f64) {
        if let Some(w) = self.window_size {
            if self.window.len() == w {
                if let Some(old) = self.window.pop_front() {
                    if old.is_nan() {
                        if let Some(pos) = self.sorted.iter().position(|v| v.is_nan()) {
                            self.sorted.remove(pos);
                        }
                    } else {
                        let pos = self.sorted.partition_point(|&v| v < old);
                        if pos < self.sorted.len() && self.sorted[pos] == old {
                            self.sorted.remove(pos);
                        }
                    }
                }
            }
            self.window.push_back(score);
        }
        if score.is_nan() {
            self.sorted.push(score);
        } else {
            let pos = self.sorted.partition_point(|&v| !v.is_nan() && v < score);
            self.sorted.insert(pos, score);
        }
        self.num_seen += 1;
    }

    #[inline]
    pub fn transform_scalar(&self) -> f64 {
        let n = self.sorted.len();
        if self.num_seen == 0 || n == 0 {
            return 0.0;
        }
        if n % 2 == 1 {
            self.sorted[n / 2]
        } else {
            0.5 * (self.sorted[n / 2] + self.sorted[n / 2 - 1])
        }
    }

    #[inline]
    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        self.fit_scalar(score);
        self.transform_scalar()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_option_usize(self.window_size);
        w.write_usize(self.num_seen);
        let q: Vec<f64> = self.window.iter().copied().collect();
        w.write_vec_f64(&q);
        w.write_vec_f64(&self.sorted);
        w.finish(ModelTag::MedianPost)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::MedianPost)?;
        let window_size = r.read_option_usize()?;
        let num_seen = r.read_usize()?;
        let q = r.read_vec_f64(50_000_000)?;
        let sorted = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            num_seen,
            window: VecDeque::from(q),
            sorted,
        })
    }
}

#[cfg(feature = "python")]
impl_py_postprocessor!(
    PyMedianPostprocessorEngine,
    MedianPostprocessorEngine,
    "pysad_kernels",
    "MedianPostprocessorEngine",
    stat
);

#[derive(Debug, Clone, Default)]
pub struct ThresholdFilterEngine {
    pub threshold: f64,
}

impl ThresholdFilterEngine {
    pub fn new(threshold: f64) -> Self {
        Self { threshold }
    }

    #[inline]
    pub fn fit_scalar(&mut self, _score: f64) {}

    #[inline]
    pub fn transform_scalar(&self, score: f64) -> f64 {
        if score >= self.threshold {
            1.0
        } else {
            0.0
        }
    }

    #[inline]
    pub fn fit_transform_scalar(&mut self, score: f64) -> f64 {
        self.transform_scalar(score)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.threshold);
        w.finish(ModelTag::ThresholdFilter)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ThresholdFilter)?;
        let threshold = r.read_f64()?;
        r.finish()?;
        Ok(Self { threshold })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ThresholdFilterEngine", module = "pysad_kernels")]
pub struct PyThresholdFilterEngine {
    pub inner: ThresholdFilterEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyThresholdFilterEngine {
    #[new]
    #[pyo3(signature = (threshold=0.0))]
    fn new(threshold: f64) -> Self {
        Self {
            inner: ThresholdFilterEngine::new(threshold),
        }
    }

    fn fit_partial(&mut self, _score: f64) {}

    fn fit_batch(&mut self, _scores: PyReadonlyArray1<'_, f64>) {}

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
        let out: Vec<f64> = arr.iter().map(|&s| self.inner.transform_scalar(s)).collect();
        out.into_pyarray(py)
    }

    fn fit_transform_batch<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        self.transform_batch(py, scores)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: ThresholdFilterEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ThresholdFilterEngine::from_bytes(state)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct QuantileFilterEngine {
    pub q: f64,
    pub num_items: usize,
    sample: Vec<f64>,
    heights: [f64; 5],
    positions: [i64; 5],
    desired: [f64; 5],
    increments: [f64; 5],
}

impl Default for QuantileFilterEngine {
    fn default() -> Self {
        Self::new(0.95).expect("default QuantileFilter is valid")
    }
}

impl QuantileFilterEngine {
    pub fn new(q: f64) -> KernelResult<Self> {
        if !(q > 0.0 && q < 1.0) {
            return Err(KernelError::InvalidArgument(
                "q must be in the open interval (0, 1).".into(),
            ));
        }
        Ok(Self {
            q,
            num_items: 0,
            sample: Vec::with_capacity(5),
            heights: [0.0; 5],
            positions: [0; 5],
            desired: [0.0; 5],
            increments: [0.0; 5],
        })
    }

    fn initialize_markers(&mut self) {
        let p = self.q;
        self.heights.copy_from_slice(&self.sample[..5]);
        self.positions = [1, 2, 3, 4, 5];
        self.desired = [1.0, 1.0 + 2.0 * p, 1.0 + 4.0 * p, 3.0 + 2.0 * p, 5.0];
        self.increments = [0.0, p / 2.0, p, (1.0 + p) / 2.0, 1.0];
    }

    fn locate_cell(&mut self, num: f64) -> usize {
        if num < self.heights[0] {
            self.heights[0] = num;
            return 0;
        }
        if num >= self.heights[4] {
            self.heights[4] = num;
            return 3;
        }
        for i in 0..4 {
            if self.heights[i] <= num && num < self.heights[i + 1] {
                return i;
            }
        }
        3
    }

    fn predicted_height(&self, i: usize, d: i64) -> f64 {
        let hi = self.heights[i];
        let hm = self.heights[i - 1];
        let hp = self.heights[i + 1];
        let pi = self.positions[i] as f64;
        let pm = self.positions[i - 1] as f64;
        let pp = self.positions[i + 1] as f64;
        let df = d as f64;
        let parabolic = hi
            + (df / (pp - pm))
                * ((pi - pm + df) * (hp - hi) / (pp - pi)
                    + (pp - pi - df) * (hi - hm) / (pi - pm));
        if hm < parabolic && parabolic < hp {
            return parabolic;
        }
        let neighbor = ((i as isize) + (d as isize)) as usize;
        hi + df * (self.heights[neighbor] - hi)
            / ((self.positions[neighbor] - self.positions[i]) as f64)
    }

    fn adjust_interior_markers(&mut self) {
        for i in 1..4 {
            let d = self.desired[i] - (self.positions[i] as f64);
            let can_inc = d >= 1.0 && (self.positions[i + 1] - self.positions[i]) > 1;
            let can_dec = d <= -1.0 && (self.positions[i - 1] - self.positions[i]) < -1;
            if can_inc || can_dec {
                let step = if d > 0.0 { 1i64 } else { -1i64 };
                self.heights[i] = self.predicted_height(i, step);
                self.positions[i] += step;
            }
        }
    }

    pub fn fit_scalar(&mut self, score: f64) {
        self.num_items += 1;
        if self.num_items <= 5 {
            let pos = self.sample.partition_point(|&v| v < score);
            self.sample.insert(pos, score);
            if self.num_items == 5 {
                self.initialize_markers();
            }
            return;
        }
        for i in 0..5 {
            self.desired[i] += self.increments[i];
        }
        let cell = self.locate_cell(score);
        for pos in &mut self.positions[(cell + 1)..] {
            *pos += 1;
        }
        self.adjust_interior_markers();
    }

    pub fn meter_get(&self) -> f64 {
        if self.num_items == 0 {
            return 0.0;
        }
        if self.num_items < 5 {
            let h = ((self.sample.len() - 1) as f64) * self.q;
            let lower = h as usize;
            let fraction = h - (lower as f64);
            if fraction == 0.0 {
                return self.sample[lower];
            }
            return self.sample[lower] + fraction * (self.sample[lower + 1] - self.sample[lower]);
        }
        self.heights[2]
    }

    #[inline]
    pub fn transform_scalar(&self, score: f64) -> f64 {
        if self.num_items > 0 && score >= self.meter_get() {
            1.0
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
        w.write_f64(self.q);
        w.write_usize(self.num_items);
        w.write_vec_f64(&self.sample);
        w.write_vec_f64(&self.heights);
        w.write_vec_i64(&self.positions);
        w.write_vec_f64(&self.desired);
        w.write_vec_f64(&self.increments);
        w.finish(ModelTag::QuantileFilter)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::QuantileFilter)?;
        let q = r.read_f64()?;
        let num_items = r.read_usize()?;
        let sample = r.read_vec_f64(16)?;
        let h = r.read_vec_f64(8)?;
        let p = r.read_vec_i64(8)?;
        let d = r.read_vec_f64(8)?;
        let inc = r.read_vec_f64(8)?;
        r.finish()?;
        if h.len() != 5 || p.len() != 5 || d.len() != 5 || inc.len() != 5 {
            return Err(KernelError::CorruptSnapshot(
                "Corrupt P2 arrays in QuantileFilter snapshot".into(),
            ));
        }
        Ok(Self {
            q,
            num_items,
            sample,
            heights: h.try_into().unwrap(),
            positions: p.try_into().unwrap(),
            desired: d.try_into().unwrap(),
            increments: inc.try_into().unwrap(),
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "QuantileFilterEngine", module = "pysad_kernels")]
pub struct PyQuantileFilterEngine {
    pub inner: QuantileFilterEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyQuantileFilterEngine {
    #[new]
    #[pyo3(signature = (q=0.95))]
    fn new(q: f64) -> PyResult<Self> {
        Ok(Self {
            inner: QuantileFilterEngine::new(q)?,
        })
    }

    #[getter]
    fn num_items(&self) -> usize {
        self.inner.num_items
    }

    fn quantile_value(&self) -> f64 {
        self.inner.meter_get()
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
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let qv = self.inner.meter_get();
        let has_items = self.inner.num_items > 0;
        let out: Vec<f64> = if !has_items {
            vec![0.0; sl.len()]
        } else {
            sl.iter()
                .map(|&s| if s >= qv { 1.0 } else { 0.0 })
                .collect()
        };
        out.into_pyarray(py)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let arr = scores.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        py.detach(|| {
            for (dst, &s) in out.iter_mut().zip(sl.iter()) {
                *dst = self.inner.fit_transform_scalar(s);
            }
        });
        out.into_pyarray(py)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: QuantileFilterEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = QuantileFilterEngine::from_bytes(state)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct NonparametricDynamicThresholdEngine {
    pub window_size: usize,
    pub span: f64,
    pub p: f64,
    z_sorted: Vec<f64>,
    pub num_seen: usize,
    ewma_sum: f64,
    ewma_weight: f64,
    current: f64,
    buffer: VecDeque<f64>,
}

impl Default for NonparametricDynamicThresholdEngine {
    fn default() -> Self {
        Self::new(2100, 105.0, 0.13, None).expect("default NDT config is valid")
    }
}

impl NonparametricDynamicThresholdEngine {
    pub fn new(
        window_size: usize,
        span: f64,
        p: f64,
        z_values: Option<Vec<f64>>,
    ) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be >= 1".into(),
            ));
        }
        let mut z = z_values.unwrap_or_else(|| (5..=20).map(|v| (v as f64) * 0.5).collect());
        z.sort_by(|a, b| a.total_cmp(b));
        Ok(Self {
            window_size,
            span,
            p,
            z_sorted: z,
            num_seen: 0,
            ewma_sum: 0.0,
            ewma_weight: 0.0,
            current: 0.0,
            buffer: VecDeque::with_capacity(window_size.min(4096)),
        })
    }

    pub fn fit_scalar(&mut self, score: f64) -> KernelResult<()> {
        if score < 0.0 {
            return Err(KernelError::InvalidArgument(format!(
                "The scores must be nonnegative, got {score}."
            )));
        }
        let decay = 1.0 - 2.0 / (self.span + 1.0);
        self.ewma_sum = score + decay * self.ewma_sum;
        self.ewma_weight = 1.0 + decay * self.ewma_weight;
        self.current = self.ewma_sum / self.ewma_weight;
        if self.buffer.len() == self.window_size {
            self.buffer.pop_front();
        }
        self.buffer.push_back(self.current);
        self.num_seen += 1;
        Ok(())
    }

    pub fn transform_scalar(&self) -> f64 {
        if self.num_seen == 0 || self.buffer.is_empty() || self.z_sorted.is_empty() {
            return 0.0;
        }
        let n = self.buffer.len();
        let n_f = n as f64;
        let mean = self.buffer.iter().sum::<f64>() / n_f;
        let var = self
            .buffer
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / n_f;
        let std = var.sqrt();

        let approx_thresh = mean + self.z_sorted[0] * std;
        let cutoff = approx_thresh - 1e-12 * approx_thresh.abs() - 1e-15;
        if self.current.is_nan() || cutoff.is_nan() || self.current <= cutoff {
            return 0.0;
        }

        let last_val = self.buffer.back().copied().unwrap_or(0.0);
        if last_val.is_nan() || approx_thresh.is_nan() || last_val <= approx_thresh {
            return 0.0;
        }

        let win_max = self
            .buffer
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);

        let mut best_thresh: Option<f64> = None;
        let mut best_obj = f64::NEG_INFINITY;
        let mut found_nan = false;

        // Scan from largest z down so ties pick the largest z, matching Python `objective[::-1].argmax()`.
        for &z in self.z_sorted.iter().rev() {
            let th = mean + z * std;
            if th >= win_max || th.is_nan() || win_max.is_nan() {
                continue;
            }
            let mut num_anomalies = 0usize;
            let mut num_sequences = 0usize;
            let mut prev_above = false;
            let mut sum_below = 0.0f64;
            let mut sum_below_sq = 0.0f64;

            for &v in &self.buffer {
                if v > th {
                    num_anomalies += 1;
                    if !prev_above {
                        num_sequences += 1;
                    }
                    prev_above = true;
                } else {
                    prev_above = false;
                    let diff = v - mean;
                    sum_below += diff;
                    sum_below_sq += diff * diff;
                }
            }

            let num_below = (n - num_anomalies) as f64;
            let mean_shift = sum_below / num_below;
            let std_below = (sum_below_sq / num_below - mean_shift * mean_shift)
                .max(0.0)
                .sqrt();
            let obj = (-mean_shift / mean + (std - std_below) / std)
                / ((num_anomalies + num_sequences * num_sequences) as f64);

            if obj.is_nan() {
                found_nan = true;
                best_thresh = Some(th);
            } else if !found_nan && (best_thresh.is_none() || obj > best_obj) {
                best_obj = obj;
                best_thresh = Some(th);
            }
        }

        let Some(best_th) = best_thresh else {
            return 0.0;
        };
        if last_val <= best_th || last_val.is_nan() || best_th.is_nan() {
            return 0.0;
        }

        let mut seq_maxes: Vec<f64> = Vec::new();
        let mut below_max = f64::NEG_INFINITY;
        let mut in_seq = false;
        let mut cur_seq_max = f64::NEG_INFINITY;
        for &v in &self.buffer {
            if v > best_th {
                if !in_seq {
                    in_seq = true;
                    cur_seq_max = v;
                } else if v > cur_seq_max {
                    cur_seq_max = v;
                }
            } else {
                if in_seq {
                    seq_maxes.push(cur_seq_max);
                    in_seq = false;
                }
                if v > below_max {
                    below_max = v;
                }
            }
        }
        if in_seq {
            seq_maxes.push(cur_seq_max);
        }
        let last_seq_max = match seq_maxes.last().copied() {
            Some(v) => v,
            None => return 0.0,
        };

        let mut e_max = seq_maxes;
        e_max.sort_by(|a, b| b.total_cmp(a));
        e_max.push(below_max);

        let mut last_exceeded: Option<usize> = None;
        for i in 0..e_max.len().saturating_sub(1) {
            let dec = (e_max[i] - e_max[i + 1]) / e_max[i];
            if dec > self.p {
                last_exceeded = Some(i);
            }
        }
        let Some(idx) = last_exceeded else {
            return 0.0;
        };
        if last_seq_max < e_max[idx] {
            return 0.0;
        }
        (last_seq_max - best_th) / (mean + std)
    }

    #[inline]
    pub fn fit_transform_scalar(&mut self, score: f64) -> KernelResult<f64> {
        self.fit_scalar(score)?;
        Ok(self.transform_scalar())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_f64(self.span);
        w.write_f64(self.p);
        w.write_vec_f64(&self.z_sorted);
        w.write_usize(self.num_seen);
        w.write_f64(self.ewma_sum);
        w.write_f64(self.ewma_weight);
        w.write_f64(self.current);
        let buf: Vec<f64> = self.buffer.iter().copied().collect();
        w.write_vec_f64(&buf);
        w.finish(ModelTag::NonparametricDynamicThreshold)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::NonparametricDynamicThreshold)?;
        let window_size = r.read_usize()?;
        let span = r.read_f64()?;
        let p = r.read_f64()?;
        let z_sorted = r.read_vec_f64(1_000_000)?;
        let num_seen = r.read_usize()?;
        let ewma_sum = r.read_f64()?;
        let ewma_weight = r.read_f64()?;
        let current = r.read_f64()?;
        let buf = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            span,
            p,
            z_sorted,
            num_seen,
            ewma_sum,
            ewma_weight,
            current,
            buffer: VecDeque::from(buf),
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "NonparametricDynamicThresholdEngine", module = "pysad_kernels")]
pub struct PyNonparametricDynamicThresholdEngine {
    pub inner: NonparametricDynamicThresholdEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyNonparametricDynamicThresholdEngine {
    #[new]
    #[pyo3(signature = (window_size=2100, span=105.0, p=0.13, z_values=None))]
    fn new(
        window_size: usize,
        span: f64,
        p: f64,
        z_values: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: NonparametricDynamicThresholdEngine::new(window_size, span, p, z_values)?,
        })
    }

    #[getter]
    fn num_seen(&self) -> usize {
        self.inner.num_seen
    }

    fn fit_partial(&mut self, score: f64) -> PyResult<()> {
        Ok(self.inner.fit_scalar(score)?)
    }

    fn fit_batch(&mut self, py: Python<'_>, scores: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = scores.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        py.detach(|| -> KernelResult<()> {
            for &s in sl {
                self.inner.fit_scalar(s)?;
            }
            Ok(())
        })?;
        Ok(())
    }

    #[pyo3(signature = (score=None))]
    fn transform_partial(&self, score: Option<f64>) -> f64 {
        let _ = score;
        self.inner.transform_scalar()
    }

    fn fit_transform_partial(&mut self, score: f64) -> PyResult<f64> {
        Ok(self.inner.fit_transform_scalar(score)?)
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> Bound<'py, PyArray1<f64>> {
        let n = scores.as_array().len();
        vec![self.inner.transform_scalar(); n].into_pyarray(py)
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = scores.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        py.detach(|| -> KernelResult<()> {
            for (dst, &s) in out.iter_mut().zip(sl.iter()) {
                *dst = self.inner.fit_transform_scalar(s)?;
            }
            Ok(())
        })?;
        Ok(out.into_pyarray(py))
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: NonparametricDynamicThresholdEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = NonparametricDynamicThresholdEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postprocessors_wave_f_roundtrip() {
        let mut med = MedianPostprocessorEngine::new(Some(3)).unwrap();
        assert_eq!(med.fit_transform_scalar(3.0), 3.0);
        assert_eq!(med.fit_transform_scalar(1.0), 2.0);
        assert_eq!(med.fit_transform_scalar(4.0), 3.0);
        assert_eq!(med.fit_transform_scalar(1.0), 1.0);
        let med2 = MedianPostprocessorEngine::from_bytes(&med.to_bytes()).unwrap();
        assert_eq!(med.transform_scalar(), med2.transform_scalar());

        let mut tf = ThresholdFilterEngine::new(4.0);
        assert_eq!(tf.fit_transform_scalar(3.9), 0.0);
        assert_eq!(tf.fit_transform_scalar(4.0), 1.0);
        let tf2 = ThresholdFilterEngine::from_bytes(&tf.to_bytes()).unwrap();
        assert_eq!(tf.transform_scalar(5.0), tf2.transform_scalar(5.0));

        let mut qf = QuantileFilterEngine::new(0.5).unwrap();
        assert_eq!(qf.fit_transform_scalar(3.0), 0.0);
        assert_eq!(qf.fit_transform_scalar(1.0), 0.0);
        assert_eq!(qf.fit_transform_scalar(4.0), 1.0);
        assert_eq!(qf.fit_transform_scalar(2.0), 0.0);
        assert_eq!(qf.fit_transform_scalar(2.5), 1.0);
        let qf2 = QuantileFilterEngine::from_bytes(&qf.to_bytes()).unwrap();
        assert_eq!(qf.transform_scalar(2.5), qf2.transform_scalar(2.5));

        let mut ndt = NonparametricDynamicThresholdEngine::new(41, 1.0, 0.13, None).unwrap();
        assert!(ndt.fit_scalar(-1.0).is_err());
        for _ in 0..20 {
            assert_eq!(ndt.fit_transform_scalar(1.0).unwrap(), 0.0);
            assert_eq!(ndt.fit_transform_scalar(2.0).unwrap(), 0.0);
        }
        let spike = ndt.fit_transform_scalar(10.0).unwrap();
        assert!(spike > 0.0);
        let ndt2 = NonparametricDynamicThresholdEngine::from_bytes(&ndt.to_bytes()).unwrap();
        assert!((ndt.transform_scalar() - ndt2.transform_scalar()).abs() < 1e-12);
    }
}
