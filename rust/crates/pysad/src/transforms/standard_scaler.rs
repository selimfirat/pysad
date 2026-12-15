use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct StandardScalerEngine {
    pub num_features: usize,
    pub count: usize,
    pub sum: Vec<f64>,
    pub mean: Vec<f64>,
    pub m2: Vec<f64>,
}

impl StandardScalerEngine {
    pub fn new() -> Self {
        Self {
            num_features: 0,
            count: 0,
            sum: Vec::new(),
            mean: Vec::new(),
            m2: Vec::new(),
        }
    }

    pub fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.count == 0 && self.num_features == 0 {
            self.num_features = d;
            self.sum = vec![0.0f64; d];
            self.mean = vec![0.0f64; d];
            self.m2 = vec![0.0f64; d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        self.count += 1;
        let n_f = self.count as f64;
        for j in 0..d {
            let v = x[j];
            self.sum[j] += v;
            let delta = v - self.mean[j];
            self.mean[j] += delta / n_f;
            self.m2[j] += delta * (v - self.mean[j]);
        }
        Ok(())
    }

    pub fn transform_into(&self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if self.count == 0 {
            out.copy_from_slice(x);
            return Ok(());
        }
        let d = self.num_features;
        if x.len() != d || out.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let n_f = self.count as f64;
        for j in 0..d {
            let var = self.m2[j] / n_f;
            if var == 0.0 {
                out[j] = 0.0;
            } else {
                let m = self.sum[j] / n_f;
                out[j] = (x[j] - m) / var.sqrt();
            }
        }
        Ok(())
    }

    pub fn fit_transform_partial_into(&mut self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        self.fit_partial(x)?;
        self.transform_into(x, out)
    }

    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.fit_transform_partial_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn transform_batch(
        &self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.transform_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_features);
        w.write_usize(self.count);
        w.write_vec_f64(&self.sum);
        w.write_vec_f64(&self.mean);
        w.write_vec_f64(&self.m2);
        w.finish(ModelTag::StandardScaler)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::StandardScaler)?;
        let num_features = r.read_usize()?;
        let count = r.read_usize()?;
        let sum = r.read_vec_f64(10_000_000)?;
        let mean = r.read_vec_f64(10_000_000)?;
        let m2 = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Ok(Self {
            num_features,
            count,
            sum,
            mean,
            m2,
        })
    }
}

impl Default for StandardScalerEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StandardScalerEngine", module = "pysad_kernels")]
pub struct PyStandardScalerEngine {
    pub inner: StandardScalerEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStandardScalerEngine {
    #[new]
    fn new() -> Self {
        Self {
            inner: StandardScalerEngine::new(),
        }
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

    fn transform_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.transform_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_transform_partial<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.fit_transform_partial_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| self.inner.fit_transform_batch(sl, n, d, &mut out))?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn fit_transform_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f32>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| -> KernelResult<()> {
            const CHUNK: usize = 64;
            let mut buf = vec![0.0f64; CHUNK.min(n.max(1)) * d];
            let mut pos = 0usize;
            while pos < n {
                let take = (n - pos).min(CHUNK);
                let src = &sl[pos * d..(pos + take) * d];
                let dst_f64 = &mut buf[..take * d];
                for (dst, &v) in dst_f64.iter_mut().zip(src.iter()) {
                    *dst = v as f64;
                }
                self.inner.fit_transform_batch(dst_f64, take, d, &mut out[pos * d..(pos + take) * d])?;
                pos += take;
            }
            Ok(())
        })?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| self.inner.transform_batch(sl, n, d, &mut out))?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: StandardScalerEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = StandardScalerEngine::from_bytes(state)?;
        Ok(())
    }
}
