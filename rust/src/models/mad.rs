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

#[inline]
fn kth_abs_dev(sub: &[f64], center: f64, h: usize, k: usize) -> f64 {
    let left_len = h;
    let right_len = sub.len() - h;
    let mut low = k.saturating_sub(right_len);
    let mut high = k.min(left_len);
    while low < high {
        let i = (low + high) >> 1;
        let j = k - i;
        if sub[h + j - 1] - center > center - sub[h - 1 - i] {
            low = i + 1;
        } else {
            high = i;
        }
    }
    let i = low;
    let j = k - i;
    if i == left_len {
        return sub[h + j] - center;
    }
    if j == right_len {
        return center - sub[h - 1 - i];
    }
    let a_val = center - sub[h - 1 - i];
    let b_val = sub[h + j] - center;
    if a_val <= b_val { a_val } else { b_val }
}

#[inline]
fn median_and_mad_sorted(sub: &[f64]) -> (f64, f64) {
    let m = sub.len();
    let h = m >> 1;
    let center = if (m & 1) == 1 {
        sub[h]
    } else {
        0.5 * (sub[h - 1] + sub[h])
    };
    let mad = if (m & 1) == 1 {
        kth_abs_dev(sub, center, h, h)
    } else {
        0.5 * (kth_abs_dev(sub, center, h, h - 1) + kth_abs_dev(sub, center, h, h))
    };
    (center, mad)
}

#[derive(Debug, Clone, Default)]
pub struct MadEngine {
    pub window_size: usize,
    pub b: f64,
    pub absolute: bool,
    queue: VecDeque<f64>,
    sorted: Vec<f64>,
}

impl MadEngine {
    pub fn new(window_size: usize, b: f64, absolute: bool) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be >= 1".into(),
            ));
        }
        Ok(Self {
            window_size,
            b,
            absolute,
            queue: VecDeque::with_capacity(window_size),
            sorted: Vec::with_capacity(window_size),
        })
    }

    pub fn fit_scalar(&mut self, x: f64) {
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

    #[inline]
    pub fn score_scalar(&self, x: f64) -> f64 {
        if self.sorted.is_empty() {
            return 0.0;
        }
        let (median, mad) = median_and_mad_sorted(&self.sorted);
        let scale = self.b * mad;
        let denom = if scale > 0.0 { scale } else { 1e-10 };
        let z = (x - median) / denom;
        if self.absolute { z.abs() } else { z }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_f64(self.b);
        w.write_bool(self.absolute);
        let q: Vec<f64> = self.queue.iter().copied().collect();
        w.write_vec_f64(&q);
        w.write_vec_f64(&self.sorted);
        w.finish(ModelTag::Mad)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Mad)?;
        let window_size = r.read_usize()?;
        let b = r.read_f64()?;
        let absolute = r.read_bool()?;
        let q = r.read_vec_f64(50_000_000)?;
        let sorted = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            b,
            absolute,
            queue: VecDeque::from(q),
            sorted,
        })
    }
}

impl StreamingDetector for MadEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "MAD expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0]);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "MAD expects 1 feature, got {}",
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
                "MAD expects 1 feature, got {d}"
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
#[pyclass(name = "MadEngine", module = "pysad_kernels")]
pub struct PyMadEngine {
    pub inner: MadEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMadEngine {
    #[new]
    #[pyo3(signature = (window_size=500, absolute=true, b=1.4826))]
    fn new(window_size: usize, absolute: bool, b: f64) -> PyResult<Self> {
        Ok(Self {
            inner: MadEngine::new(window_size, b, absolute)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("MAD expects 1 feature".into()).into());
        }
        self.inner.fit_scalar(arr[0]);
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("MAD expects 1 feature".into()).into());
        }
        Ok(self.inner.score_scalar(arr[0]))
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        if arr.len() != 1 {
            return Err(KernelError::ShapeMismatch("MAD expects 1 feature".into()).into());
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: MadEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = MadEngine::from_bytes(state)?;
        Ok(())
    }
}
