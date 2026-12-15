use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct OnlineKMeansEngine {
    pub num_clusters: usize,
    pub max_centers: usize,
    pub num_features: usize,
    centers: Vec<f64>,
    num_added: usize,
    pub num_centers: usize,
    pub num_seen: usize,
    pub facility_cost: f64,
    pub num_opened: usize,
    rng: Mt19937,
}

impl OnlineKMeansEngine {
    pub fn new(num_clusters: usize, max_centers: usize, seed: u32) -> KernelResult<Self> {
        if max_centers <= num_clusters {
            return Err(KernelError::InvalidArgument(format!(
                "max_centers ({max_centers}) must be greater than num_clusters ({num_clusters})."
            )));
        }
        Ok(Self {
            num_clusters,
            max_centers,
            num_features: 0,
            centers: Vec::new(),
            num_added: 0,
            num_centers: 0,
            num_seen: 0,
            facility_cost: 0.0,
            num_opened: 0,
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

    #[inline]
    fn min_sq_dist(&self, x: &[f64]) -> f64 {
        let d = self.num_features;
        let mut best = f64::INFINITY;
        for c in 0..self.num_centers {
            let sq = sq_dist_f64(&self.centers[c * d..(c + 1) * d], x);
            if sq < best {
                best = sq;
            }
        }
        best
    }

    #[inline]
    fn add_center(&mut self, x: &[f64]) {
        let d = self.num_features;
        let slot = (self.num_added % self.max_centers) * d;
        self.centers[slot..slot + d].copy_from_slice(x);
        self.num_added += 1;
        self.num_centers = self.num_added.min(self.max_centers);
    }

    fn init_facility_cost(&mut self) {
        let d = self.num_features;
        let mut min_sq = f64::INFINITY;
        for a in 0..self.num_centers {
            for b in (a + 1)..self.num_centers {
                let sq = sq_dist_f64(&self.centers[a * d..(a + 1) * d], &self.centers[b * d..(b + 1) * d]);
                if sq < min_sq {
                    min_sq = sq;
                }
            }
        }
        self.facility_cost = min_sq / 2.0 / (self.num_clusters as f64);
        self.num_seen = self.num_clusters + 1;
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_clusters);
        w.write_usize(self.max_centers);
        w.write_usize(self.num_features);
        w.write_vec_f64(&self.centers);
        w.write_usize(self.num_added);
        w.write_usize(self.num_centers);
        w.write_usize(self.num_seen);
        w.write_f64(self.facility_cost);
        w.write_usize(self.num_opened);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::OnlineKMeans)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::OnlineKMeans)?;
        let num_clusters = r.read_usize()?;
        let max_centers = r.read_usize()?;
        let num_features = r.read_usize()?;
        let centers = r.read_vec_f64(100_000_000)?;
        let num_added = r.read_usize()?;
        let num_centers = r.read_usize()?;
        let num_seen = r.read_usize()?;
        let facility_cost = r.read_f64()?;
        let num_opened = r.read_usize()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            num_clusters,
            max_centers,
            num_features,
            centers,
            num_added,
            num_centers,
            num_seen,
            facility_cost,
            num_opened,
            rng,
        })
    }
}

impl StreamingDetector for OnlineKMeansEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.centers = vec![0.0f64; self.max_centers * d];
            self.add_center(x);
            return Ok(());
        }
        if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let nearest = self.min_sq_dist(x);
        if self.num_centers <= self.num_clusters {
            if nearest > 0.0 {
                self.add_center(x);
                if self.num_centers == self.num_clusters + 1 {
                    self.init_facility_cost();
                }
            }
            return Ok(());
        }
        self.num_seen += 1;
        if self.rng.next_f64() < nearest / self.facility_cost {
            self.add_center(x);
            self.num_opened += 1;
            let limit = 3.0 * (self.num_clusters as f64) * (1.0 + (self.num_seen as f64).ln());
            if (self.num_opened as f64) >= limit {
                self.num_opened = 0;
                self.facility_cost *= 2.0;
            }
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.num_centers == 0 {
            return Ok(0.0);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        Ok(self.min_sq_dist(x))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "OnlineKMeansEngine", module = "pysad_kernels")]
pub struct PyOnlineKMeansEngine {
    pub inner: OnlineKMeansEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyOnlineKMeansEngine {
    #[new]
    #[pyo3(signature = (num_clusters=10, max_centers=100, seed=0))]
    fn new(num_clusters: usize, max_centers: usize, seed: u32) -> PyResult<Self> {
        Ok(Self {
            inner: OnlineKMeansEngine::new(num_clusters, max_centers, seed)?,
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "OnlineKMeans")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "OnlineKMeans")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "OnlineKMeans")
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
    fn num_centers(&self) -> usize {
        self.inner.num_centers
    }

    #[getter]
    fn num_seen(&self) -> usize {
        self.inner.num_seen
    }

    #[getter]
    fn facility_cost(&self) -> f64 {
        self.inner.facility_cost
    }

    #[getter]
    fn num_opened(&self) -> usize {
        self.inner.num_opened
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: OnlineKMeansEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = OnlineKMeansEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_kmeans_smoke_and_roundtrip() {
        let mut eng = OnlineKMeansEngine::new(2, 10, 42).unwrap();
        assert_eq!(eng.score_partial(&[1.0, 2.0]).unwrap(), 0.0);
        for i in 0..30 {
            let s = eng.fit_score_partial(&[(i as f64) * 0.1, ((i * 2) % 5) as f64]).unwrap();
            assert!(s >= 0.0 && s.is_finite());
        }
        let cloned = OnlineKMeansEngine::from_bytes(&eng.to_bytes()).unwrap();
        assert!((eng.score_partial(&[5.0, 5.0]).unwrap() - cloned.score_partial(&[5.0, 5.0]).unwrap()).abs() < 1e-12);
    }
}
