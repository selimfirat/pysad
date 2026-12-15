use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

/// Linear quantile matching `np.quantile(vals, q, method="linear")`.
pub(crate) fn linear_quantile(vals: &[f64], q: f64) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Shared online nearest-neighbor quantile radius calibrator matching `_RadiusCalibrator`.
#[derive(Debug, Clone, Default)]
pub(crate) struct RadiusCalibrator {
    pub max_radius: Option<f64>,
    pub calibration_size: usize,
    pub outlier_fraction: f64,
    pub radius: Option<f64>,
    pub count: usize,
    pub points: Vec<f64>,
    pub nearest: Vec<f64>,
}

impl RadiusCalibrator {
    pub fn new(
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> KernelResult<Self> {
        if let Some(r) = max_radius {
            if !r.is_finite() || r < 0.0 {
                return Err(KernelError::InvalidArgument(
                    "max_radius must be non-negative and finite".into(),
                ));
            }
        }
        Ok(Self {
            max_radius,
            calibration_size,
            outlier_fraction,
            radius: max_radius,
            count: 0,
            points: Vec::new(),
            nearest: Vec::new(),
        })
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.max_radius.is_none() && self.count < self.calibration_size
    }

    pub fn update(&mut self, x: &[f64]) -> Option<f64> {
        if !self.is_active() {
            return self.radius;
        }
        let d = x.len();
        if self.count == 0 {
            self.points = vec![0.0f64; self.calibration_size * d];
            self.nearest = vec![f64::INFINITY; self.calibration_size];
        } else {
            let mut min_d = f64::INFINITY;
            for i in 0..self.count {
                let dist = sq_dist_f64(&self.points[i * d..(i + 1) * d], x).sqrt();
                if dist < self.nearest[i] {
                    self.nearest[i] = dist;
                }
                if dist < min_d {
                    min_d = dist;
                }
            }
            self.nearest[self.count] = min_d;
        }
        let slot = self.count * d;
        self.points[slot..slot + d].copy_from_slice(x);
        self.count += 1;
        if self.count >= 2 {
            self.radius = Some(linear_quantile(
                &self.nearest[..self.count],
                1.0 - self.outlier_fraction,
            ));
        }
        if self.count == self.calibration_size {
            self.points = Vec::new();
            self.nearest = Vec::new();
        }
        self.radius
    }

    pub fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_option_f64(self.radius);
        w.write_usize(self.count);
        w.write_vec_f64(&self.points);
        w.write_vec_f64(&self.nearest);
    }

    pub fn read_snapshot(
        r: &mut SnapshotReader<'_>,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> KernelResult<Self> {
        let radius = r.read_option_f64()?;
        let count = r.read_usize()?;
        let points = r.read_vec_f64(50_000_000)?;
        let nearest = r.read_vec_f64(10_000_000)?;
        Ok(Self {
            max_radius,
            calibration_size,
            outlier_fraction,
            radius,
            count,
            points,
            nearest,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExactStormEngine {
    pub window_size: usize,
    pub max_radius: Option<f64>,
    pub calibration_size: usize,
    pub outlier_fraction: f64,
    pub num_features: usize,
    /// Circular ring buffer of shape `(window_size, num_features)`.
    ring: Vec<f64>,
    head: usize,
    len: usize,
    /// Current radius (None until calibrated when `max_radius` is None).
    pub radius: Option<f64>,
    calibrator: RadiusCalibrator,
}

impl ExactStormEngine {
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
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

    fn update_calibrator(&mut self, x: &[f64]) {
        self.radius = self.calibrator.update(x);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        match self.max_radius {
            Some(v) => {
                w.write_bool(true);
                w.write_f64(v);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.calibration_size);
        w.write_f64(self.outlier_fraction);
        w.write_usize(self.num_features);
        w.write_usize(self.head);
        w.write_usize(self.len);
        match self.radius {
            Some(r) => {
                w.write_bool(true);
                w.write_f64(r);
            }
            None => w.write_bool(false),
        }
        w.write_usize(self.calibrator.count);
        w.write_vec_f64(&self.ring);
        w.write_vec_f64(&self.calibrator.points);
        w.write_vec_f64(&self.calibrator.nearest);
        w.finish(ModelTag::ExactStorm)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ExactStorm)?;
        let window_size = r.read_usize()?;
        let max_radius = if r.read_bool()? { Some(r.read_f64()?) } else { None };
        let calibration_size = r.read_usize()?;
        let outlier_fraction = r.read_f64()?;
        let num_features = r.read_usize()?;
        let head = r.read_usize()?;
        let len = r.read_usize()?;
        let radius = if r.read_bool()? { Some(r.read_f64()?) } else { None };
        let cal_count = r.read_usize()?;
        let ring = r.read_vec_f64(100_000_000)?;
        let cal_points = r.read_vec_f64(50_000_000)?;
        let cal_nearest = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            max_radius,
            calibration_size,
            outlier_fraction,
            num_features,
            ring,
            head,
            len,
            radius,
            calibrator: RadiusCalibrator {
                max_radius,
                calibration_size,
                outlier_fraction,
                radius,
                count: cal_count,
                points: cal_points,
                nearest: cal_nearest,
            },
        })
    }
}

impl StreamingDetector for ExactStormEngine {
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
        self.update_calibrator(x);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let Some(radius) = self.radius else {
            return Ok(1.0);
        };
        if self.len == 0 {
            return Ok(1.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }

        // Match `RingBuffer.active_slices()`: when full, skip `head` (oldest item about to expire).
        let (num_window, inside) = if self.len < self.window_size {
            let cnt = crate::core::linalg::count_within_radius(
                &self.ring,
                self.len,
                d,
                x,
                radius,
            );
            (self.len, cnt)
        } else {
            let mut cnt = 0usize;
            for i in 0..self.head {
                if sq_dist_f64(&self.ring[i * d..(i + 1) * d], x).sqrt() <= radius {
                    cnt += 1;
                }
            }
            for i in (self.head + 1)..self.window_size {
                if sq_dist_f64(&self.ring[i * d..(i + 1) * d], x).sqrt() <= radius {
                    cnt += 1;
                }
            }
            (self.window_size - 1, cnt)
        };
        if num_window == 0 {
            return Ok(1.0);
        }
        Ok(1.0 - (inside as f64) / (num_window as f64))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ExactStormEngine", module = "pysad_kernels")]
pub struct PyExactStormEngine {
    pub inner: ExactStormEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyExactStormEngine {
    #[new]
    #[pyo3(signature = (window_size=10000, max_radius=None, calibration_size=256, outlier_fraction=0.05))]
    fn new(
        window_size: usize,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ExactStormEngine::new(
                window_size,
                max_radius,
                calibration_size,
                outlier_fraction,
            )?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "ExactStorm")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "ExactStorm")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "ExactStorm")
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f64(&mut self.inner, py, x)
    }

    #[getter]
    fn radius(&self) -> Option<f64> {
        self.inner.radius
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
            inner: ExactStormEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ExactStormEngine::from_bytes(state)?;
        Ok(())
    }
}
