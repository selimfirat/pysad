use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

/// Linear quantile matching `np.quantile(vals, q, method="linear")`.
fn linear_quantile(vals: &[f64], q: f64) -> f64 {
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
    // Incremental `_RadiusCalibrator` state
    cal_count: usize,
    cal_points: Vec<f64>,
    cal_nearest: Vec<f64>,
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
        if let Some(r) = max_radius {
            if !r.is_finite() || r < 0.0 {
                return Err(KernelError::InvalidArgument(
                    "max_radius must be non-negative and finite".into(),
                ));
            }
        }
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
            cal_count: 0,
            cal_points: Vec::new(),
            cal_nearest: Vec::new(),
        })
    }

    fn update_calibrator(&mut self, x: &[f64]) {
        if self.max_radius.is_some() || self.cal_count >= self.calibration_size {
            return;
        }
        let d = self.num_features;
        if self.cal_count == 0 {
            self.cal_points = vec![0.0f64; self.calibration_size * d];
            self.cal_nearest = vec![f64::INFINITY; self.calibration_size];
        } else {
            let mut min_d = f64::INFINITY;
            for i in 0..self.cal_count {
                let dist = sq_dist_f64(&self.cal_points[i * d..(i + 1) * d], x).sqrt();
                if dist < self.cal_nearest[i] {
                    self.cal_nearest[i] = dist;
                }
                if dist < min_d {
                    min_d = dist;
                }
            }
            self.cal_nearest[self.cal_count] = min_d;
        }
        let slot = self.cal_count * d;
        self.cal_points[slot..slot + d].copy_from_slice(x);
        self.cal_count += 1;
        if self.cal_count >= 2 {
            self.radius = Some(linear_quantile(
                &self.cal_nearest[..self.cal_count],
                1.0 - self.outlier_fraction,
            ));
        }
        if self.cal_count == self.calibration_size {
            self.cal_points = Vec::new();
            self.cal_nearest = Vec::new();
        }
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
        w.write_usize(self.cal_count);
        w.write_vec_f64(&self.ring);
        w.write_vec_f64(&self.cal_points);
        w.write_vec_f64(&self.cal_nearest);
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
            cal_count,
            cal_points,
            cal_nearest,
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
        let arr = x.as_array();
        if let Some(sl) = arr.as_slice() {
            self.inner.fit_partial(sl)?;
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.fit_partial(&v)?;
        }
        Ok(())
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        let s = if let Some(sl) = arr.as_slice() {
            self.inner.score_partial(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.score_partial(&v)?
        };
        Ok(s)
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        let arr = x.as_array();
        let s = if let Some(sl) = arr.as_slice() {
            self.inner.fit_score_partial(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.fit_score_partial(&v)?
        };
        Ok(s)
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
