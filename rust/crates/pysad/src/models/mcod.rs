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

const EMPTY: i64 = -2;
const PD: i64 = -1;

#[derive(Debug, Clone, Default)]
pub struct McodEngine {
    pub window_size: usize,
    pub max_radius: Option<f64>,
    pub num_neighbors: usize,
    pub calibration_size: usize,
    pub outlier_fraction: f64,
    pub num_features: usize,
    pub radius: Option<f64>,
    calibrator: RadiusCalibrator,
    points: Vec<f64>,
    cluster: Vec<i64>,
    centers: Vec<f64>,
    sizes: Vec<i64>,
    next: usize,
    filled: usize,
    pd_slots: Vec<usize>,
    num_pd: usize,
    pos: Vec<usize>,
    members: Vec<Vec<usize>>,
    active_clusters: Vec<usize>,
    active_pos: Vec<usize>,
    num_active: usize,
    free_clusters: Vec<usize>,
}

impl McodEngine {
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be a positive integer.".into(),
            ));
        }
        let calibrator = RadiusCalibrator::new(max_radius, calibration_size, outlier_fraction)?;
        let max_clusters = window_size / (num_neighbors + 1) + 1;
        Ok(Self {
            window_size,
            max_radius,
            num_neighbors,
            calibration_size,
            outlier_fraction,
            num_features: 0,
            radius: max_radius,
            calibrator,
            points: Vec::new(),
            cluster: vec![EMPTY; window_size],
            centers: Vec::new(),
            sizes: vec![0i64; max_clusters],
            next: 0,
            filled: 0,
            pd_slots: vec![0usize; window_size],
            num_pd: 0,
            pos: vec![0usize; window_size],
            members: vec![Vec::new(); max_clusters],
            active_clusters: vec![0usize; max_clusters],
            active_pos: vec![0usize; max_clusters],
            num_active: 0,
            free_clusters: (0..max_clusters).rev().collect(),
        })
    }

    #[inline]
    fn add_pd(&mut self, i: usize) {
        self.cluster[i] = PD;
        let p = self.num_pd;
        self.pd_slots[p] = i;
        self.pos[i] = p;
        self.num_pd = p + 1;
    }

    #[inline]
    fn remove_pd(&mut self, i: usize) {
        let p = self.pos[i];
        let last = self.num_pd - 1;
        if p != last {
            let moved = self.pd_slots[last];
            self.pd_slots[p] = moved;
            self.pos[moved] = p;
        }
        self.num_pd = last;
    }

    #[inline]
    fn add_to_cluster(&mut self, c: usize, i: usize) {
        let len = self.members[c].len();
        self.pos[i] = len;
        self.members[c].push(i);
        self.cluster[i] = c as i64;
        self.sizes[c] += 1;
    }

    fn expire(&mut self, i: usize) {
        let c = self.cluster[i];
        self.cluster[i] = EMPTY;
        if c < 0 {
            if c == PD {
                self.remove_pd(i);
            }
            return;
        }
        let cu = c as usize;
        let p = self.pos[i];
        let last_member = self.members[cu].pop().expect("non-empty cluster");
        if p < self.members[cu].len() {
            self.members[cu][p] = last_member;
            self.pos[last_member] = p;
        }
        self.sizes[cu] -= 1;
        if self.sizes[cu] > self.num_neighbors as i64 {
            return;
        }

        self.sizes[cu] = 0;
        let apos = self.active_pos[cu];
        let last_active = self.num_active - 1;
        if apos != last_active {
            let moved_c = self.active_clusters[last_active];
            self.active_clusters[apos] = moved_c;
            self.active_pos[moved_c] = apos;
        }
        self.num_active = last_active;
        self.free_clusters.push(cu);

        let mut dissolved = std::mem::take(&mut self.members[cu]);
        dissolved.sort_unstable();
        for &j in &dissolved {
            self.add_pd(j);
        }
        for &j in &dissolved {
            if self.cluster[j] == PD {
                self.insert(j);
            }
        }
    }

    fn insert(&mut self, i: usize) {
        let r = self.radius.expect("radius initialized");
        let half_r = r * 0.5;
        let d = self.num_features;
        let pt = &self.points[i * d..(i + 1) * d];
        if self.num_active > 0 {
            let mut closest = 0usize;
            let mut min_dist = f64::INFINITY;
            for k in 0..self.num_active {
                let c = self.active_clusters[k];
                let dist = sq_dist_f64(&self.centers[c * d..(c + 1) * d], pt).sqrt();
                if dist < min_dist {
                    min_dist = dist;
                    closest = c;
                }
            }
            if min_dist <= half_r {
                self.remove_pd(i);
                self.add_to_cluster(closest, i);
                return;
            }
        }
        self.form(i);
    }

    fn form(&mut self, i: usize) {
        let r = self.radius.expect("radius initialized");
        let half_r = r * 0.5;
        if self.num_pd < self.num_neighbors + 2 {
            return;
        }
        let d = self.num_features;
        let pt = &self.points[i * d..(i + 1) * d];
        let mut close = Vec::new();
        for k in 0..self.num_pd {
            let slot = self.pd_slots[k];
            if slot != i && sq_dist_f64(&self.points[slot * d..(slot + 1) * d], pt).sqrt() <= half_r {
                close.push(slot);
            }
        }
        if close.len() <= self.num_neighbors {
            return;
        }

        let c = self.free_clusters.pop().expect("free cluster slot");
        let apos = self.num_active;
        self.active_clusters[apos] = c;
        self.active_pos[c] = apos;
        self.num_active = apos + 1;
        let (pt_slice, centers_slice) = (&self.points[i * d..(i + 1) * d], &mut self.centers);
        centers_slice[c * d..(c + 1) * d].copy_from_slice(pt_slice);
        for &j in &close {
            self.remove_pd(j);
            self.add_to_cluster(c, j);
        }
        self.remove_pd(i);
        self.add_to_cluster(c, i);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_option_f64(self.max_radius);
        w.write_usize(self.num_neighbors);
        w.write_usize(self.calibration_size);
        w.write_f64(self.outlier_fraction);
        w.write_usize(self.num_features);
        w.write_option_f64(self.radius);
        self.calibrator.write_snapshot(&mut w);
        w.write_vec_f64(&self.points);
        w.write_vec_i64(&self.cluster);
        w.write_vec_f64(&self.centers);
        w.write_vec_i64(&self.sizes);
        w.write_usize(self.next);
        w.write_usize(self.filled);
        w.write_vec_usize(&self.pd_slots);
        w.write_usize(self.num_pd);
        w.write_vec_usize(&self.pos);
        w.write_usize(self.members.len());
        for m in &self.members {
            w.write_vec_usize(m);
        }
        w.write_vec_usize(&self.active_clusters);
        w.write_vec_usize(&self.active_pos);
        w.write_usize(self.num_active);
        w.write_vec_usize(&self.free_clusters);
        w.finish(ModelTag::Mcod)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Mcod)?;
        let window_size = r.read_usize()?;
        let max_radius = r.read_option_f64()?;
        let num_neighbors = r.read_usize()?;
        let calibration_size = r.read_usize()?;
        let outlier_fraction = r.read_f64()?;
        let num_features = r.read_usize()?;
        let radius = r.read_option_f64()?;
        let calibrator =
            RadiusCalibrator::read_snapshot(&mut r, max_radius, calibration_size, outlier_fraction)?;
        let points = r.read_vec_f64(100_000_000)?;
        let cluster = r.read_vec_i64(20_000_000)?;
        let centers = r.read_vec_f64(100_000_000)?;
        let sizes = r.read_vec_i64(20_000_000)?;
        let next = r.read_usize()?;
        let filled = r.read_usize()?;
        let pd_slots = r.read_vec_usize(20_000_000)?;
        let num_pd = r.read_usize()?;
        let pos = r.read_vec_usize(20_000_000)?;
        let n_members = r.read_usize()?;
        if n_members > 20_000_000 {
            return Err(KernelError::CorruptSnapshot("members len overflow".into()));
        }
        let mut members = Vec::with_capacity(n_members);
        for _ in 0..n_members {
            members.push(r.read_vec_usize(20_000_000)?);
        }
        let active_clusters = r.read_vec_usize(20_000_000)?;
        let active_pos = r.read_vec_usize(20_000_000)?;
        let num_active = r.read_usize()?;
        let free_clusters = r.read_vec_usize(20_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            max_radius,
            num_neighbors,
            calibration_size,
            outlier_fraction,
            num_features,
            radius,
            calibrator,
            points,
            cluster,
            centers,
            sizes,
            next,
            filled,
            pd_slots,
            num_pd,
            pos,
            members,
            active_clusters,
            active_pos,
            num_active,
            free_clusters,
        })
    }
}

impl StreamingDetector for McodEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.points = vec![0.0f64; self.window_size * d];
            self.centers = vec![0.0f64; self.sizes.len() * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        let i = self.next;
        if self.filled == self.window_size {
            self.expire(i);
        } else {
            self.filled += 1;
        }
        self.points[i * d..(i + 1) * d].copy_from_slice(x);
        self.add_pd(i);
        self.next = (i + 1) % self.window_size;

        if self.calibrator.is_active() {
            self.radius = self.calibrator.update(x);
            if !self.calibrator.is_active() && self.radius.is_some() {
                let mut init_pd = self.pd_slots[..self.num_pd].to_vec();
                init_pd.sort_unstable();
                for j in init_pd {
                    if self.cluster[j] == PD {
                        self.insert(j);
                    }
                }
            }
        } else if self.radius.is_some() {
            self.insert(i);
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
        let expiring = self.filled == self.window_size;
        let num_window = self.filled - usize::from(expiring);
        let Some(r) = self.radius else {
            return Ok(1.0);
        };
        if num_window == 0 {
            return Ok(1.0);
        }
        let d = self.num_features;
        let half_r = 0.5 * r;
        let near_r = 1.5 * r;
        let expiring_slot = if expiring { Some(self.next) } else { None };
        let expiring_cluster = expiring_slot.map_or(EMPTY, |s| self.cluster[s]);

        let mut num_neighbors = 0i64;
        for k in 0..self.num_pd {
            let slot = self.pd_slots[k];
            if Some(slot) == expiring_slot {
                continue;
            }
            if sq_dist_f64(&self.points[slot * d..(slot + 1) * d], x).sqrt() <= r {
                num_neighbors += 1;
            }
        }

        for k in 0..self.num_active {
            let c = self.active_clusters[k];
            let dist = sq_dist_f64(&self.centers[c * d..(c + 1) * d], x).sqrt();
            if dist <= half_r {
                num_neighbors += self.sizes[c];
                if expiring_cluster == c as i64 {
                    num_neighbors -= 1;
                }
            } else if dist <= near_r {
                for &slot in &self.members[c] {
                    if Some(slot) == expiring_slot {
                        continue;
                    }
                    if sq_dist_f64(&self.points[slot * d..(slot + 1) * d], x).sqrt() <= r {
                        num_neighbors += 1;
                    }
                }
            }
        }
        Ok(1.0 - (num_neighbors as f64) / (num_window as f64))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "McodEngine", module = "pysad_kernels")]
pub struct PyMcodEngine {
    pub inner: McodEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMcodEngine {
    #[new]
    #[pyo3(signature = (window_size=10000, max_radius=None, num_neighbors=10, calibration_size=256, outlier_fraction=0.05))]
    fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: McodEngine::new(
                window_size,
                max_radius,
                num_neighbors,
                calibration_size,
                outlier_fraction,
            )?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "MCOD")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "MCOD")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "MCOD")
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
            inner: McodEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = McodEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcod_matches_exact_storm() {
        let mut mcod = McodEngine::new(20, None, 2, 6, 0.1).unwrap();
        let mut es = crate::models::exact_storm::ExactStormEngine::new(20, None, 6, 0.1).unwrap();
        for i in 0..45 {
            let pt = [(i % 6) as f64 * 0.12, ((i * 2) % 5) as f64 * 0.18];
            let s1 = mcod.fit_score_partial(&pt).unwrap();
            let s2 = es.fit_score_partial(&pt).unwrap();
            assert!((s1 - s2).abs() < 1e-12, "step {i}: {s1} vs {s2}");
        }
        let cloned = McodEngine::from_bytes(&mcod.to_bytes()).unwrap();
        assert!(
            (mcod.score_partial(&[0.2, 0.2]).unwrap() - cloned.score_partial(&[0.2, 0.2]).unwrap()).abs()
                < 1e-12
        );
    }
}
