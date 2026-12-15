use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct DdmEngine {
    pub warning_level: f64,
    pub drift_level: f64,
    pub min_num_items: usize,
    pub num_items: usize,
    pub drift_detected: bool,
    pub warning_detected: bool,
    num_errors: f64,
    p_min: f64,
    s_min: f64,
}

impl Default for DdmEngine {
    fn default() -> Self {
        Self::new(2.0, 3.0, 30).unwrap()
    }
}

impl DdmEngine {
    pub fn new(warning_level: f64, drift_level: f64, min_num_items: usize) -> KernelResult<Self> {
        if drift_level <= warning_level {
            return Err(KernelError::InvalidArgument(
                "Expected warning_level < drift_level.".into(),
            ));
        }
        Ok(Self {
            warning_level,
            drift_level,
            min_num_items,
            num_items: 0,
            drift_detected: false,
            warning_detected: false,
            num_errors: 0.0,
            p_min: f64::INFINITY,
            s_min: f64::INFINITY,
        })
    }

    fn reset(&mut self) {
        self.num_items = 0;
        self.num_errors = 0.0;
        self.p_min = f64::INFINITY;
        self.s_min = f64::INFINITY;
    }

    #[inline]
    pub fn update_scalar(&mut self, num: f64) {
        if self.drift_detected {
            self.reset();
        }
        self.num_items += 1;
        self.num_errors += num;
        if self.num_items <= self.min_num_items {
            self.drift_detected = false;
            self.warning_detected = false;
            return;
        }
        let n = self.num_items as f64;
        let p = self.num_errors / n;
        let s = (p * (1.0 - p) / n).sqrt();
        if p + s < self.p_min + self.s_min {
            self.p_min = p;
            self.s_min = s;
        }
        self.drift_detected = p + s > self.p_min + self.drift_level * self.s_min;
        self.warning_detected =
            !self.drift_detected && (p + s > self.p_min + self.warning_level * self.s_min);
    }

    #[inline]
    pub fn get(&self) -> f64 {
        if self.num_items > 0 {
            self.num_errors / (self.num_items as f64)
        } else {
            0.0
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.warning_level);
        w.write_f64(self.drift_level);
        w.write_usize(self.min_num_items);
        w.write_usize(self.num_items);
        w.write_bool(self.drift_detected);
        w.write_bool(self.warning_detected);
        w.write_f64(self.num_errors);
        w.write_f64(self.p_min);
        w.write_f64(self.s_min);
        w.finish(ModelTag::Ddm)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Ddm)?;
        let warning_level = r.read_f64()?;
        let drift_level = r.read_f64()?;
        let min_num_items = r.read_usize()?;
        let num_items = r.read_usize()?;
        let drift_detected = r.read_bool()?;
        let warning_detected = r.read_bool()?;
        let num_errors = r.read_f64()?;
        let p_min = r.read_f64()?;
        let s_min = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            warning_level,
            drift_level,
            min_num_items,
            num_items,
            drift_detected,
            warning_detected,
            num_errors,
            p_min,
            s_min,
        })
    }
}

#[derive(Debug, Clone)]
pub struct EddmEngine {
    pub warning_threshold: f64,
    pub drift_threshold: f64,
    pub min_num_errors: usize,
    pub num_items: usize,
    pub num_errors: usize,
    pub drift_detected: bool,
    pub warning_detected: bool,
    last_error: usize,
    mean: f64,
    sum_squares: f64,
    max_level: f64,
}

impl Default for EddmEngine {
    fn default() -> Self {
        Self::new(0.95, 0.9, 30).unwrap()
    }
}

impl EddmEngine {
    pub fn new(
        warning_threshold: f64,
        drift_threshold: f64,
        min_num_errors: usize,
    ) -> KernelResult<Self> {
        if !(0.0 < drift_threshold && drift_threshold <= warning_threshold && warning_threshold <= 1.0) {
            return Err(KernelError::InvalidArgument(
                "Expected 0 < drift_threshold <= warning_threshold <= 1.".into(),
            ));
        }
        Ok(Self {
            warning_threshold,
            drift_threshold,
            min_num_errors,
            num_items: 0,
            num_errors: 0,
            drift_detected: false,
            warning_detected: false,
            last_error: 0,
            mean: 0.0,
            sum_squares: 0.0,
            max_level: 0.0,
        })
    }

    fn reset(&mut self) {
        self.num_items = 0;
        self.num_errors = 0;
        self.warning_detected = false;
        self.last_error = 0;
        self.mean = 0.0;
        self.sum_squares = 0.0;
        self.max_level = 0.0;
    }

    #[inline]
    pub fn update_scalar(&mut self, num: f64) {
        if self.drift_detected {
            self.drift_detected = false;
            self.reset();
        }
        self.num_items += 1;
        if num == 0.0 {
            return;
        }
        self.num_errors += 1;
        let distance = (self.num_items - self.last_error) as f64;
        self.last_error = self.num_items;
        let delta = distance - self.mean;
        self.mean += delta / (self.num_errors as f64);
        self.sum_squares += delta * (distance - self.mean);
        if self.num_errors < self.min_num_errors {
            return;
        }
        let std = (self.sum_squares / (self.num_errors as f64)).sqrt();
        let level = self.mean + 2.0 * std;
        if level > self.max_level {
            self.max_level = level;
            self.warning_detected = false;
        } else if self.max_level > 0.0 {
            let ratio = level / self.max_level;
            self.drift_detected = ratio < self.drift_threshold;
            self.warning_detected = !self.drift_detected && (ratio < self.warning_threshold);
        }
    }

    #[inline]
    pub fn get(&self) -> f64 {
        self.mean
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.warning_threshold);
        w.write_f64(self.drift_threshold);
        w.write_usize(self.min_num_errors);
        w.write_usize(self.num_items);
        w.write_usize(self.num_errors);
        w.write_bool(self.drift_detected);
        w.write_bool(self.warning_detected);
        w.write_usize(self.last_error);
        w.write_f64(self.mean);
        w.write_f64(self.sum_squares);
        w.write_f64(self.max_level);
        w.finish(ModelTag::Eddm)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Eddm)?;
        let warning_threshold = r.read_f64()?;
        let drift_threshold = r.read_f64()?;
        let min_num_errors = r.read_usize()?;
        let num_items = r.read_usize()?;
        let num_errors = r.read_usize()?;
        let drift_detected = r.read_bool()?;
        let warning_detected = r.read_bool()?;
        let last_error = r.read_usize()?;
        let mean = r.read_f64()?;
        let sum_squares = r.read_f64()?;
        let max_level = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            warning_threshold,
            drift_threshold,
            min_num_errors,
            num_items,
            num_errors,
            drift_detected,
            warning_detected,
            last_error,
            mean,
            sum_squares,
            max_level,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "DdmEngine", module = "pysad_kernels")]
pub struct PyDdmEngine {
    pub inner: DdmEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyDdmEngine {
    #[new]
    #[pyo3(signature = (warning_level=2.0, drift_level=3.0, min_num_items=30))]
    fn new(warning_level: f64, drift_level: f64, min_num_items: usize) -> PyResult<Self> {
        Ok(Self {
            inner: DdmEngine::new(warning_level, drift_level, min_num_items)?,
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

    #[getter]
    fn num_items(&self) -> usize {
        self.inner.num_items
    }
    #[getter]
    fn drift_detected(&self) -> bool {
        self.inner.drift_detected
    }
    #[getter]
    fn warning_detected(&self) -> bool {
        self.inner.warning_detected
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: DdmEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = DdmEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "EddmEngine", module = "pysad_kernels")]
pub struct PyEddmEngine {
    pub inner: EddmEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyEddmEngine {
    #[new]
    #[pyo3(signature = (warning_threshold=0.95, drift_threshold=0.9, min_num_errors=30))]
    fn new(warning_threshold: f64, drift_threshold: f64, min_num_errors: usize) -> PyResult<Self> {
        Ok(Self {
            inner: EddmEngine::new(warning_threshold, drift_threshold, min_num_errors)?,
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

    #[getter]
    fn num_items(&self) -> usize {
        self.inner.num_items
    }
    #[getter]
    fn num_errors(&self) -> usize {
        self.inner.num_errors
    }
    #[getter]
    fn drift_detected(&self) -> bool {
        self.inner.drift_detected
    }
    #[getter]
    fn warning_detected(&self) -> bool {
        self.inner.warning_detected
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: EddmEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = EddmEngine::from_bytes(state)?;
        Ok(())
    }
}
