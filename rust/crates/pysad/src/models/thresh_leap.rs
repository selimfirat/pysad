use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::exact_storm::RadiusCalibrator;
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct ThreshLeapEngine {
    pub window_size: usize,
    pub max_radius: Option<f64>,
    pub num_neighbors: usize,
    pub calibration_size: usize,
    pub outlier_fraction: f64,
    pub num_features: usize,
    ring: Vec<f64>,
    head: usize,
    len: usize,
    pub radius: Option<f64>,
    calibrator: RadiusCalibrator,
}

impl ThreshLeapEngine {
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be >= 1".into(),
            ));
        }
        let calibrator = RadiusCalibrator::new(max_radius, calibration_size, outlier_fraction)?;
        Ok(Self {
            window_size,
            max_radius,
            num_neighbors,
            calibration_size,
            outlier_fraction,
            num_features: 0,
            ring: Vec::new(),
            head: 0,
            len: 0,
            radius: max_radius,
            calibrator,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_option_f64(self.max_radius);
        w.write_usize(self.num_neighbors);
        w.write_usize(self.calibration_size);
        w.write_f64(self.outlier_fraction);
        w.write_usize(self.num_features);
        w.write_usize(self.head);
        w.write_usize(self.len);
        w.write_option_f64(self.radius);
        self.calibrator.write_snapshot(&mut w);
        w.write_vec_f64(&self.ring);
        w.finish(ModelTag::ThreshLeap)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ThreshLeap)?;
        let window_size = r.read_usize()?;
        let max_radius = r.read_option_f64()?;
        let num_neighbors = r.read_usize()?;
        let calibration_size = r.read_usize()?;
        let outlier_fraction = r.read_f64()?;
        let num_features = r.read_usize()?;
        let head = r.read_usize()?;
        let len = r.read_usize()?;
        let radius = r.read_option_f64()?;
        let calibrator =
            RadiusCalibrator::read_snapshot(&mut r, max_radius, calibration_size, outlier_fraction)?;
        let ring = r.read_vec_f64(100_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            max_radius,
            num_neighbors,
            calibration_size,
            outlier_fraction,
            num_features,
            ring,
            head,
            len,
            radius,
            calibrator,
        })
    }
}

impl StreamingDetector for ThreshLeapEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.ring = vec![0.0f64; self.window_size * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let slot = self.head * d;
        self.ring[slot..slot + d].copy_from_slice(x);
        self.head = (self.head + 1) % self.window_size;
        if self.len < self.window_size {
            self.len += 1;
        }
        if self.calibrator.is_active() {
            self.radius = self.calibrator.update(x);
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_features > 0 && x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let Some(radius) = self.radius else {
            return Ok(1.0);
        };
        let k = self.num_neighbors;
        if k == 0 {
            return Ok(0.0);
        }
        let d = self.num_features;
        let num_window = self.len.saturating_sub(usize::from(self.len == self.window_size));
        let mut found = 0usize;
        let mut start = 0usize;
        let mut size = k;
        while found < k && start < num_window {
            let stop = (start + size).min(num_window);
            for offset in start..stop {
                let slot = (self.head + self.window_size - 1 - offset) % self.window_size;
                let base = slot * d;
                if sq_dist_f64(&self.ring[base..base + d], x).sqrt() <= radius {
                    found += 1;
                }
            }
            start = stop;
            size = size.saturating_mul(2).max(1);
        }
        Ok(1.0 - (found.min(k) as f64) / (k as f64))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ThreshLeapEngine", module = "pysad_kernels")]
pub struct PyThreshLeapEngine {
    pub inner: ThreshLeapEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyThreshLeapEngine {
    #[new]
    #[pyo3(signature = (window_size=10000, max_radius=None, num_neighbors=50, calibration_size=256, outlier_fraction=0.05))]
    fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ThreshLeapEngine::new(
                window_size,
                max_radius,
                num_neighbors,
                calibration_size,
                outlier_fraction,
            )?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "ThreshLEAP")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "ThreshLEAP")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "ThreshLEAP")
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
    fn radius(&self) -> Option<f64> {
        self.inner.radius
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: ThreshLeapEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ThreshLeapEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thresh_leap_roundtrip_and_score() {
        let mut eng = ThreshLeapEngine::new(20, Some(0.5), 3, 256, 0.05).unwrap();
        for i in 0..10 {
            let s = eng.fit_score_partial(&[0.1 * (i as f64), 0.2]).unwrap();
            assert!((0.0..=1.0).contains(&s));
        }
        let cloned = ThreshLeapEngine::from_bytes(&eng.to_bytes()).unwrap();
        let a = eng.score_partial(&[5.0, 5.0]).unwrap();
        let b = cloned.score_partial(&[5.0, 5.0]).unwrap();
        assert!((a - b).abs() < 1e-12);
        assert!((a - 1.0).abs() < 1e-12);
    }
}
