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
pub struct CpodEngine {
    pub window_size: usize,
    pub max_radius: Option<f64>,
    pub calibration_size: usize,
    pub outlier_fraction: f64,
    pub num_features: usize,
    pub radius: Option<f64>,
    calibrator: RadiusCalibrator,
    points: Vec<f64>,
    cores: Vec<f64>,
    rings: Vec<u8>,
    half: Vec<i64>,
    linked: Vec<i64>,
    num: usize,
    next: usize,
}

impl CpodEngine {
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> KernelResult<Self> {
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be a positive integer.".into(),
            ));
        }
        let calibrator = RadiusCalibrator::new(max_radius, calibration_size, outlier_fraction)?;
        Ok(Self {
            window_size,
            max_radius,
            calibration_size,
            outlier_fraction,
            num_features: 0,
            radius: max_radius,
            calibrator,
            points: Vec::new(),
            cores: Vec::new(),
            rings: Vec::new(),
            half: Vec::new(),
            linked: Vec::new(),
            num: 0,
            next: 0,
        })
    }

    #[inline]
    fn ring_of(dist: f64, r: f64) -> u8 {
        if dist <= 0.5 * r {
            0
        } else if dist <= r {
            1
        } else if dist <= 1.5 * r {
            2
        } else if dist <= 2.0 * r {
            3
        } else {
            4
        }
    }

    fn grow_cores(&mut self) -> usize {
        let cur = self.linked.len();
        let add = cur.max(1);
        let d = self.num_features;
        self.cores.resize((cur + add) * d, 0.0);
        self.rings.resize((cur + add) * self.window_size, 4);
        self.half.resize(cur + add, 0);
        self.linked.resize(cur + add, 0);
        cur
    }

    fn rebuild(&mut self) {
        let Some(r) = self.radius else {
            return;
        };
        let m = self.num;
        let cap = self.linked.len();
        for c in 0..cap {
            self.rings[c * self.window_size..c * self.window_size + m].fill(4);
        }
        self.half.fill(0);
        self.linked.fill(0);
        if m == 0 {
            return;
        }
        let d = self.num_features;
        let w = self.window_size;
        let mut core_pts: Vec<usize> = Vec::new();
        for i in 0..m {
            let pt_i = &self.points[i * d..(i + 1) * d];
            let mut joined = false;
            for (c, &cp) in core_pts.iter().enumerate() {
                let dist = sq_dist_f64(&self.points[cp * d..(cp + 1) * d], pt_i).sqrt();
                let ring = Self::ring_of(dist, r);
                self.rings[c * w + i] = ring;
                if ring == 0 {
                    self.half[c] += 1;
                }
                if ring <= 1 {
                    self.linked[c] += 1;
                    joined = true;
                }
            }
            if joined {
                continue;
            }
            let c = core_pts.len();
            if c == self.linked.len() {
                self.grow_cores();
            }
            self.cores[c * d..(c + 1) * d].copy_from_slice(&self.points[i * d..(i + 1) * d]);
            self.rings[c * w..c * w + m].fill(4);
            self.half[c] = 1;
            self.linked[c] = 1;
            if c > 0 {
                let near3: Vec<usize> = core_pts
                    .iter()
                    .enumerate()
                    .filter_map(|(cc, &cp)| {
                        let dist = sq_dist_f64(
                            &self.points[cp * d..(cp + 1) * d],
                            &self.points[i * d..(i + 1) * d],
                        )
                        .sqrt();
                        (dist <= 3.0 * r).then_some(cc)
                    })
                    .collect();
                if !near3.is_empty() {
                    for s in 0..i {
                        if near3.iter().any(|&cc| self.rings[cc * w + s] <= 1) {
                            let dist = sq_dist_f64(
                                &self.points[s * d..(s + 1) * d],
                                &self.points[i * d..(i + 1) * d],
                            )
                            .sqrt();
                            let ring = Self::ring_of(dist, r);
                            self.rings[c * w + s] = ring;
                            if ring == 0 {
                                self.half[c] += 1;
                            }
                            if ring <= 1 {
                                self.linked[c] += 1;
                            }
                        }
                    }
                }
            }
            self.rings[c * w + i] = 0;
            core_pts.push(i);
        }
    }

    fn remove_slot(&mut self, i: usize) {
        let w = self.window_size;
        for c in 0..self.linked.len() {
            let idx = c * w + i;
            let ring = self.rings[idx];
            if ring == 0 {
                self.half[c] -= 1;
            }
            if ring <= 1 {
                self.linked[c] -= 1;
            }
            self.rings[idx] = 4;
        }
    }

    fn add_slot(&mut self, i: usize, pre_active_dists: Option<(&[usize], &[f64])>) {
        let Some(r) = self.radius else {
            return;
        };
        let d = self.num_features;
        let w = self.window_size;
        let pt = self.points[i * d..(i + 1) * d].to_vec();

        let (active, dists): (Vec<usize>, Vec<f64>) = match pre_active_dists {
            Some((a, ds)) => (a.to_vec(), ds.to_vec()),
            None => {
                let mut a = Vec::new();
                let mut ds = Vec::new();
                for (c, &lk) in self.linked.iter().enumerate() {
                    if lk > 0 {
                        a.push(c);
                        ds.push(sq_dist_f64(&self.cores[c * d..(c + 1) * d], &pt).sqrt());
                    }
                }
                (a, ds)
            }
        };

        let mut joined = false;
        for (&c, &dist) in active.iter().zip(dists.iter()) {
            let ring = Self::ring_of(dist, r);
            self.rings[c * w + i] = ring;
            if ring == 0 {
                self.half[c] += 1;
            }
            if ring <= 1 {
                self.linked[c] += 1;
                joined = true;
            }
        }
        if joined {
            return;
        }

        let c = self
            .linked
            .iter()
            .position(|&lk| lk == 0)
            .unwrap_or_else(|| self.grow_cores());
        self.cores[c * d..(c + 1) * d].copy_from_slice(&pt);
        self.rings[c * w..c * w + self.num].fill(4);
        let sub3: Vec<usize> = active
            .iter()
            .zip(dists.iter())
            .filter_map(|(&cc, &dist)| (dist <= 3.0 * r).then_some(cc))
            .collect();
        let mut h = 1i64;
        let mut lk = 1i64;
        if !sub3.is_empty() {
            for s in 0..self.num {
                if sub3.iter().any(|&cc| self.rings[cc * w + s] <= 1) {
                    let dist = sq_dist_f64(&self.points[s * d..(s + 1) * d], &pt).sqrt();
                    let ring = Self::ring_of(dist, r);
                    self.rings[c * w + s] = ring;
                    if ring == 0 {
                        h += 1;
                    }
                    if ring <= 1 {
                        lk += 1;
                    }
                }
            }
        }
        self.half[c] = h;
        self.linked[c] = lk;
        self.rings[c * w + i] = 0;
    }

    fn score_with_dists(&self, x: &[f64]) -> (f64, Vec<usize>, Vec<f64>) {
        let expiring = self.num == self.window_size;
        let num_window = self.num - usize::from(expiring);
        let Some(r) = self.radius else {
            return (1.0, Vec::new(), Vec::new());
        };
        if num_window == 0 {
            return (1.0, Vec::new(), Vec::new());
        }
        let d = self.num_features;
        let w = self.window_size;
        let mut active = Vec::new();
        let mut dists = Vec::new();
        let mut min_dist = f64::INFINITY;
        let mut nearest_c = 0usize;
        for (c, &lk) in self.linked.iter().enumerate() {
            if lk > 0 {
                let dist = sq_dist_f64(&self.cores[c * d..(c + 1) * d], x).sqrt();
                active.push(c);
                dists.push(dist);
                if dist < min_dist {
                    min_dist = dist;
                    nearest_c = c;
                }
            }
        }
        if active.is_empty() || min_dist > 2.0 * r {
            return (1.0, active, dists);
        }

        let mut num_neighbors = 0i64;
        if min_dist <= 0.5 * r {
            num_neighbors = self.half[nearest_c]
                - i64::from(expiring && self.rings[nearest_c * w + self.next] == 0);
            let row = &self.rings[nearest_c * w..nearest_c * w + self.num];
            for s in 0..self.num {
                if expiring && s == self.next {
                    continue;
                }
                if (row[s] == 1 || row[s] == 2)
                    && sq_dist_f64(&self.points[s * d..(s + 1) * d], x).sqrt() <= r
                {
                    num_neighbors += 1;
                }
            }
        } else if min_dist <= r {
            let row = &self.rings[nearest_c * w..nearest_c * w + self.num];
            for s in 0..self.num {
                if expiring && s == self.next {
                    continue;
                }
                if row[s] <= 3 && sq_dist_f64(&self.points[s * d..(s + 1) * d], x).sqrt() <= r {
                    num_neighbors += 1;
                }
            }
        } else {
            let sub2: Vec<usize> = active
                .iter()
                .zip(dists.iter())
                .filter_map(|(&cc, &dist)| (dist <= 2.0 * r).then_some(cc))
                .collect();
            for s in 0..self.num {
                if expiring && s == self.next {
                    continue;
                }
                if sub2.iter().any(|&cc| self.rings[cc * w + s] <= 1)
                    && sq_dist_f64(&self.points[s * d..(s + 1) * d], x).sqrt() <= r
                {
                    num_neighbors += 1;
                }
            }
        }

        (1.0 - (num_neighbors as f64) / (num_window as f64), active, dists)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_option_f64(self.max_radius);
        w.write_usize(self.calibration_size);
        w.write_f64(self.outlier_fraction);
        w.write_usize(self.num_features);
        w.write_option_f64(self.radius);
        self.calibrator.write_snapshot(&mut w);
        w.write_vec_f64(&self.points);
        w.write_vec_f64(&self.cores);
        w.write_vec_u8(&self.rings);
        w.write_vec_i64(&self.half);
        w.write_vec_i64(&self.linked);
        w.write_usize(self.num);
        w.write_usize(self.next);
        w.finish(ModelTag::Cpod)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Cpod)?;
        let window_size = r.read_usize()?;
        let max_radius = r.read_option_f64()?;
        let calibration_size = r.read_usize()?;
        let outlier_fraction = r.read_f64()?;
        let num_features = r.read_usize()?;
        let radius = r.read_option_f64()?;
        let calibrator =
            RadiusCalibrator::read_snapshot(&mut r, max_radius, calibration_size, outlier_fraction)?;
        let points = r.read_vec_f64(100_000_000)?;
        let cores = r.read_vec_f64(100_000_000)?;
        let rings = r.read_bytes(100_000_000)?;
        let half = r.read_vec_i64(20_000_000)?;
        let linked = r.read_vec_i64(20_000_000)?;
        let num = r.read_usize()?;
        let next = r.read_usize()?;
        r.finish()?;
        Ok(Self {
            window_size,
            max_radius,
            calibration_size,
            outlier_fraction,
            num_features,
            radius,
            calibrator,
            points,
            cores,
            rings,
            half,
            linked,
            num,
            next,
        })
    }
}

impl StreamingDetector for CpodEngine {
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
        if self.num == self.window_size {
            self.remove_slot(i);
        } else {
            self.num += 1;
        }
        self.points[i * d..(i + 1) * d].copy_from_slice(x);
        self.next = (i + 1) % self.window_size;

        if self.calibrator.is_active() {
            let prev_r = self.radius;
            self.radius = self.calibrator.update(x);
            if self.radius.is_some() {
                if self.radius != prev_r {
                    self.rebuild();
                } else {
                    self.add_slot(i, None);
                }
            }
        } else if self.radius.is_some() {
            self.add_slot(i, None);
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
        Ok(self.score_with_dists(x).0)
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features > 0 && d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let (score, mut active, mut dists) = self.score_with_dists(x);
        if self.num_features == 0 {
            self.num_features = d;
            self.points = vec![0.0f64; self.window_size * d];
        }
        let i = self.next;
        let has_pre = !active.is_empty();
        if self.num == self.window_size {
            self.remove_slot(i);
            if has_pre {
                let mut w_pos = 0usize;
                for k in 0..active.len() {
                    if self.linked[active[k]] > 0 {
                        active[w_pos] = active[k];
                        dists[w_pos] = dists[k];
                        w_pos += 1;
                    }
                }
                active.truncate(w_pos);
                dists.truncate(w_pos);
            }
        } else {
            self.num += 1;
        }
        self.points[i * d..(i + 1) * d].copy_from_slice(x);
        self.next = (i + 1) % self.window_size;

        if self.calibrator.is_active() {
            let prev_r = self.radius;
            self.radius = self.calibrator.update(x);
            if self.radius.is_some() {
                if self.radius != prev_r {
                    self.rebuild();
                } else {
                    self.add_slot(i, has_pre.then_some((&active, &dists)));
                }
            }
        } else if self.radius.is_some() {
            self.add_slot(i, has_pre.then_some((&active, &dists)));
        }
        Ok(score)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "CpodEngine", module = "pysad_kernels")]
pub struct PyCpodEngine {
    pub inner: CpodEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyCpodEngine {
    #[new]
    #[pyo3(signature = (window_size=10000, max_radius=None, calibration_size=256, outlier_fraction=0.05))]
    fn new(
        window_size: usize,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: CpodEngine::new(window_size, max_radius, calibration_size, outlier_fraction)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "CPOD")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "CPOD")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "CPOD")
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
            inner: CpodEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = CpodEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpod_matches_exact_storm() {
        let mut cpod = CpodEngine::new(20, None, 6, 0.1).unwrap();
        let mut es = crate::models::exact_storm::ExactStormEngine::new(20, None, 6, 0.1).unwrap();
        for i in 0..40 {
            let pt = [(i % 7) as f64 * 0.15, ((i * 3) % 5) as f64 * 0.2];
            let s1 = cpod.fit_score_partial(&pt).unwrap();
            let s2 = es.fit_score_partial(&pt).unwrap();
            assert!((s1 - s2).abs() < 1e-12, "step {i}: {s1} vs {s2}");
        }
        let cloned = CpodEngine::from_bytes(&cpod.to_bytes()).unwrap();
        assert!(
            (cpod.score_partial(&[0.5, 0.5]).unwrap() - cloned.score_partial(&[0.5, 0.5]).unwrap())
                .abs()
                < 1e-12
        );
    }
}
