use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::rng::Mt19937;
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
pub struct ApproxStormEngine {
    pub window_size: usize,
    pub max_radius: Option<f64>,
    pub num_neighbors: usize,
    pub sample_fraction: f64,
    pub num_safe_inliers: usize,
    pub calibration_size: usize,
    pub outlier_fraction: f64,
    pub num_features: usize,
    points: Vec<f64>,
    kept: Vec<u8>,
    count_after: Vec<i64>,
    next: usize,
    pub radius: Option<f64>,
    calibrator: RadiusCalibrator,
    rng: Mt19937,
}

impl ApproxStormEngine {
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        sample_fraction: f64,
        calibration_size: usize,
        outlier_fraction: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        let num_safe_inliers = (sample_fraction * (window_size as f64)) as usize;
        if num_safe_inliers < 1 {
            return Err(KernelError::InvalidArgument(
                "sample_fraction * window_size must be at least 1, so that a safe inlier can be kept.".into(),
            ));
        }
        let calibrator = RadiusCalibrator::new(max_radius, calibration_size, outlier_fraction)?;
        Ok(Self {
            window_size,
            max_radius,
            num_neighbors,
            sample_fraction,
            num_safe_inliers,
            calibration_size,
            outlier_fraction,
            num_features: 0,
            points: Vec::new(),
            kept: vec![0u8; window_size],
            count_after: vec![0i64; window_size],
            next: 0,
            radius: max_radius,
            calibrator,
            rng: Mt19937::from_seed(seed),
        })
    }

    pub fn set_mt_state(
        &mut self,
        keys: &[u32],
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> KernelResult<()> {
        self.rng = Mt19937::from_state_slice(keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_option_f64(self.max_radius);
        w.write_usize(self.num_neighbors);
        w.write_f64(self.sample_fraction);
        w.write_usize(self.num_safe_inliers);
        w.write_usize(self.calibration_size);
        w.write_f64(self.outlier_fraction);
        w.write_usize(self.num_features);
        w.write_option_f64(self.radius);
        self.calibrator.write_snapshot(&mut w);
        w.write_vec_f64(&self.points);
        w.write_vec_u8(&self.kept);
        w.write_vec_i64(&self.count_after);
        w.write_usize(self.next);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::ApproxStorm)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ApproxStorm)?;
        let window_size = r.read_usize()?;
        let max_radius = r.read_option_f64()?;
        let num_neighbors = r.read_usize()?;
        let sample_fraction = r.read_f64()?;
        let num_safe_inliers = r.read_usize()?;
        let calibration_size = r.read_usize()?;
        let outlier_fraction = r.read_f64()?;
        let num_features = r.read_usize()?;
        let radius = r.read_option_f64()?;
        let calibrator =
            RadiusCalibrator::read_snapshot(&mut r, max_radius, calibration_size, outlier_fraction)?;
        let points = r.read_vec_f64(100_000_000)?;
        let kept = r.read_bytes(20_000_000)?;
        let count_after = r.read_vec_i64(20_000_000)?;
        let next = r.read_usize()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            window_size,
            max_radius,
            num_neighbors,
            sample_fraction,
            num_safe_inliers,
            calibration_size,
            outlier_fraction,
            num_features,
            points,
            kept,
            count_after,
            next,
            radius,
            calibrator,
            rng,
        })
    }
}

impl StreamingDetector for ApproxStormEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.points = vec![0.0f64; self.window_size * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        let i = self.next;
        if let Some(radius) = self.radius {
            for slot in 0..self.window_size {
                if slot != i
                    && self.kept[slot] != 0
                    && sq_dist_f64(&self.points[slot * d..(slot + 1) * d], x).sqrt() <= radius
                {
                    self.count_after[slot] += 1;
                }
            }
        }

        self.points[i * d..(i + 1) * d].copy_from_slice(x);
        self.kept[i] = 1;
        self.count_after[i] = 1;
        self.next = (i + 1) % self.window_size;

        let k_thresh = self.num_neighbors as i64;
        let mut safe = Vec::new();
        for slot in 0..self.window_size {
            if self.kept[slot] != 0 && self.count_after[slot] >= k_thresh {
                safe.push(slot);
            }
        }
        if safe.len() > self.num_safe_inliers {
            let num_remove = safe.len() - self.num_safe_inliers;
            let chosen = self.rng.choice_without_replacement(safe.len(), num_remove);
            for idx in chosen {
                self.kept[safe[idx]] = 0;
            }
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
        if self.num_features == 0 {
            return Ok(1.0);
        }
        let d = self.num_features;
        let k_thresh = self.num_neighbors as i64;
        let mut num_safe = 0usize;
        let mut safe_neighbors = 0usize;
        for slot in 0..self.window_size {
            if slot == self.next || self.kept[slot] == 0 {
                continue;
            }
            let is_neighbor =
                sq_dist_f64(&self.points[slot * d..(slot + 1) * d], x).sqrt() <= radius;
            let after = self.count_after[slot] + i64::from(is_neighbor);
            if after >= k_thresh {
                num_safe += 1;
                if is_neighbor {
                    safe_neighbors += 1;
                }
            }
        }
        if num_safe == 0 {
            return Ok(1.0);
        }
        Ok(1.0 - (safe_neighbors as f64) / (num_safe as f64))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ApproxStormEngine", module = "pysad_kernels")]
pub struct PyApproxStormEngine {
    pub inner: ApproxStormEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyApproxStormEngine {
    #[new]
    #[pyo3(signature = (window_size=10000, max_radius=None, num_neighbors=50, sample_fraction=0.05, calibration_size=256, outlier_fraction=0.05, seed=0))]
    fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        sample_fraction: f64,
        calibration_size: usize,
        outlier_fraction: f64,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ApproxStormEngine::new(
                window_size,
                max_radius,
                num_neighbors,
                sample_fraction,
                calibration_size,
                outlier_fraction,
                seed,
            )?,
        })
    }

    fn set_mt_state(
        &mut self,
        keys: Vec<u32>,
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> PyResult<()> {
        self.inner.set_mt_state(&keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "ApproxStorm")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "ApproxStorm")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "ApproxStorm")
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
            inner: ApproxStormEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ApproxStormEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approx_storm_smoke_and_roundtrip() {
        let mut eng = ApproxStormEngine::new(20, Some(0.5), 3, 0.2, 10, 0.05, 42).unwrap();
        for i in 0..30 {
            let s = eng.fit_score_partial(&[(i % 5) as f64 * 0.2, 0.1]).unwrap();
            assert!((0.0..=1.0).contains(&s));
        }
        let cloned = ApproxStormEngine::from_bytes(&eng.to_bytes()).unwrap();
        assert!((eng.score_partial(&[3.0, 3.0]).unwrap() - cloned.score_partial(&[3.0, 3.0]).unwrap()).abs() < 1e-12);
    }
}
