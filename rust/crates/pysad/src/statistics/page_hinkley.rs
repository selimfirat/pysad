use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct PageHinkleyEngine {
    pub delta: f64,
    pub threshold: f64,
    pub min_instances: usize,
    pub num_items: usize,
    pub mean: f64,
    pub g_plus: f64,
    pub g_minus: f64,
    pub drift_detected: bool,
}

impl Default for PageHinkleyEngine {
    fn default() -> Self {
        Self::new(0.0, 50.0, 30).unwrap()
    }
}

impl PageHinkleyEngine {
    pub fn new(delta: f64, threshold: f64, min_instances: usize) -> KernelResult<Self> {
        if delta < 0.0 {
            return Err(KernelError::InvalidArgument(
                "delta must be non-negative.".into(),
            ));
        }
        if threshold <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "threshold must be positive.".into(),
            ));
        }
        if min_instances < 1 {
            return Err(KernelError::InvalidArgument(
                "min_instances must be >= 1.".into(),
            ));
        }
        Ok(Self {
            delta,
            threshold,
            min_instances,
            num_items: 0,
            mean: 0.0,
            g_plus: 0.0,
            g_minus: 0.0,
            drift_detected: false,
        })
    }

    #[inline]
    pub fn reset(&mut self) {
        self.num_items = 0;
        self.mean = 0.0;
        self.g_plus = 0.0;
        self.g_minus = 0.0;
        self.drift_detected = false;
    }

    #[inline]
    pub fn update_scalar(&mut self, num: f64) {
        if self.drift_detected {
            self.g_plus = 0.0;
            self.g_minus = 0.0;
            self.num_items = 0;
            self.mean = 0.0;
        }
        self.num_items += 1;
        self.mean += (num - self.mean) / (self.num_items as f64);

        let deviation = num - self.mean;
        self.g_plus = (self.g_plus + deviation - self.delta).max(0.0);
        self.g_minus = (self.g_minus + deviation + self.delta).min(0.0);

        if self.num_items >= self.min_instances {
            self.drift_detected = self.get() > self.threshold;
        } else {
            self.drift_detected = false;
        }
    }

    #[inline]
    pub fn get(&self) -> f64 {
        self.g_plus.max(-self.g_minus)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.delta);
        w.write_f64(self.threshold);
        w.write_usize(self.min_instances);
        w.write_usize(self.num_items);
        w.write_f64(self.mean);
        w.write_f64(self.g_plus);
        w.write_f64(self.g_minus);
        w.write_bool(self.drift_detected);
        w.finish(ModelTag::PageHinkley)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::PageHinkley)?;
        let delta = r.read_f64()?;
        let threshold = r.read_f64()?;
        let min_instances = r.read_usize()?;
        let num_items = r.read_usize()?;
        let mean = r.read_f64()?;
        let g_plus = r.read_f64()?;
        let g_minus = r.read_f64()?;
        let drift_detected = r.read_bool()?;
        r.finish()?;
        Ok(Self {
            delta,
            threshold,
            min_instances,
            num_items,
            mean,
            g_plus,
            g_minus,
            drift_detected,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "PageHinkleyEngine", module = "pysad_kernels")]
pub struct PyPageHinkleyEngine {
    pub inner: PageHinkleyEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyPageHinkleyEngine {
    #[new]
    #[pyo3(signature = (delta=0.0, threshold=50.0, min_instances=30))]
    fn new(delta: f64, threshold: f64, min_instances: usize) -> PyResult<Self> {
        Ok(Self {
            inner: PageHinkleyEngine::new(delta, threshold, min_instances)?,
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
        let mut flags = Vec::with_capacity(arr.len());
        if let Some(sl) = arr.as_slice() {
            py.detach(|| {
                for &v in sl {
                    self.inner.update_scalar(v);
                    flags.push(self.inner.drift_detected);
                }
            });
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            py.detach(|| {
                for &x in &v {
                    self.inner.update_scalar(x);
                    flags.push(self.inner.drift_detected);
                }
            });
        }
        flags.into_pyarray(py)
    }

    fn get(&self) -> f64 {
        self.inner.get()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[getter]
    fn num_items(&self) -> usize {
        self.inner.num_items
    }
    #[getter]
    fn mean(&self) -> f64 {
        self.inner.mean
    }
    #[getter]
    fn g_plus(&self) -> f64 {
        self.inner.g_plus
    }
    #[getter]
    fn g_minus(&self) -> f64 {
        self.inner.g_minus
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
            inner: PageHinkleyEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = PageHinkleyEngine::from_bytes(state)?;
        Ok(())
    }
}
