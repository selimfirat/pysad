use std::collections::HashMap;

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
pub struct NetsEngine {
    pub window_size: usize,
    pub max_radius: Option<f64>,
    pub calibration_size: usize,
    pub outlier_fraction: f64,
    pub num_features: usize,
    points: Vec<f64>,
    cell_of: Vec<i64>,
    cells: Vec<i64>,
    card: Vec<i64>,
    cell_map: HashMap<Vec<i64>, usize>,
    num: usize,
    next: usize,
    pub radius: Option<f64>,
    calibrator: RadiusCalibrator,
}

impl NetsEngine {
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
            points: Vec::new(),
            cell_of: vec![-1i64; window_size],
            cells: Vec::new(),
            card: vec![0i64; window_size],
            cell_map: HashMap::new(),
            num: 0,
            next: 0,
            radius: max_radius,
            calibrator,
        })
    }

    #[inline]
    fn grid_key(x: &[f64], radius: f64, out: &mut Vec<i64>) {
        out.clear();
        if radius == 0.0 {
            for &v in x {
                out.push((v + 0.0).to_bits() as i64);
            }
        } else {
            let side = radius / (x.len() as f64).sqrt();
            for &v in x {
                out.push((v / side).floor() as i64);
            }
        }
    }

    fn rebuild(&mut self) {
        let Some(radius) = self.radius else {
            return;
        };
        let d = self.num_features;
        self.card.fill(0);
        self.cell_map.clear();
        let mut next_cell = 0usize;
        let mut key = Vec::with_capacity(d);
        for slot in 0..self.num {
            let pt = &self.points[slot * d..(slot + 1) * d];
            Self::grid_key(pt, radius, &mut key);
            let c = if let Some(&existing) = self.cell_map.get(&key) {
                existing
            } else {
                let c = next_cell;
                next_cell += 1;
                self.cells[c * d..(c + 1) * d].copy_from_slice(&key);
                self.cell_map.insert(key.clone(), c);
                c
            };
            self.card[c] += 1;
            self.cell_of[slot] = c as i64;
        }
    }

    fn add_slot(&mut self, slot: usize) {
        let Some(radius) = self.radius else {
            return;
        };
        let d = self.num_features;
        let mut key = Vec::with_capacity(d);
        Self::grid_key(&self.points[slot * d..(slot + 1) * d], radius, &mut key);
        let c = if let Some(&existing) = self.cell_map.get(&key) {
            existing
        } else {
            let c = self
                .card
                .iter()
                .position(|&cnt| cnt == 0)
                .expect("free cell must exist");
            self.cells[c * d..(c + 1) * d].copy_from_slice(&key);
            self.cell_map.insert(key, c);
            c
        };
        self.card[c] += 1;
        self.cell_of[slot] = c as i64;
    }

    fn remove_slot(&mut self, slot: usize) {
        let c = self.cell_of[slot];
        self.cell_of[slot] = -1;
        if c < 0 {
            return;
        }
        let cu = c as usize;
        self.card[cu] -= 1;
        if self.card[cu] == 0 {
            let d = self.num_features;
            let key = self.cells[cu * d..(cu + 1) * d].to_vec();
            self.cell_map.remove(&key);
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_option_f64(self.max_radius);
        w.write_usize(self.calibration_size);
        w.write_f64(self.outlier_fraction);
        w.write_usize(self.num_features);
        w.write_usize(self.num);
        w.write_usize(self.next);
        w.write_option_f64(self.radius);
        self.calibrator.write_snapshot(&mut w);
        w.write_vec_f64(&self.points);
        w.write_vec_i64(&self.cell_of);
        w.write_vec_i64(&self.cells);
        w.write_vec_i64(&self.card);
        w.finish(ModelTag::Nets)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Nets)?;
        let window_size = r.read_usize()?;
        let max_radius = r.read_option_f64()?;
        let calibration_size = r.read_usize()?;
        let outlier_fraction = r.read_f64()?;
        let num_features = r.read_usize()?;
        let num = r.read_usize()?;
        let next = r.read_usize()?;
        let radius = r.read_option_f64()?;
        let calibrator =
            RadiusCalibrator::read_snapshot(&mut r, max_radius, calibration_size, outlier_fraction)?;
        let points = r.read_vec_f64(100_000_000)?;
        let cell_of = r.read_vec_i64(20_000_000)?;
        let cells = r.read_vec_i64(100_000_000)?;
        let card = r.read_vec_i64(20_000_000)?;
        r.finish()?;
        let mut cell_map = HashMap::new();
        if num_features > 0 {
            for (c, &cnt) in card.iter().enumerate() {
                if cnt > 0 {
                    cell_map.insert(cells[c * num_features..(c + 1) * num_features].to_vec(), c);
                }
            }
        }
        Ok(Self {
            window_size,
            max_radius,
            calibration_size,
            outlier_fraction,
            num_features,
            points,
            cell_of,
            cells,
            card,
            cell_map,
            num,
            next,
            radius,
            calibrator,
        })
    }
}

impl StreamingDetector for NetsEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.points = vec![0.0f64; self.window_size * d];
            self.cells = vec![0i64; self.window_size * d];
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
            self.radius = self.calibrator.update(x);
            if self.radius.is_some() {
                self.rebuild();
            }
        } else if self.radius.is_some() {
            self.add_slot(i);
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
        let expiring = self.num == self.window_size;
        let num_window = self.num - usize::from(expiring);
        let Some(radius) = self.radius else {
            return Ok(1.0);
        };
        if num_window == 0 {
            return Ok(1.0);
        }
        let d = self.num_features;
        let expired = if expiring { self.cell_of[self.next] } else { -1 };
        let mut key = Vec::with_capacity(d);
        Self::grid_key(x, radius, &mut key);
        let own = self.cell_map.get(&key).copied();
        let mut num_neighbors = match own {
            Some(c) => self.card[c] - i64::from(expired == c as i64),
            None => 0,
        };

        if radius > 0.0 {
            let max_sq = (4 * d) as f64;
            let mut near = vec![false; self.window_size];
            let mut any_near = false;
            for c in 0..self.window_size {
                if self.card[c] == 0 || own == Some(c) {
                    continue;
                }
                let cell_slice = &self.cells[c * d..(c + 1) * d];
                let mut dist_sq = 0.0f64;
                for j in 0..d {
                    let diff = (cell_slice[j] - key[j]) as f64;
                    dist_sq += diff * diff;
                }
                if dist_sq > 0.0 && dist_sq <= max_sq {
                    near[c] = true;
                    any_near = true;
                }
            }
            if any_near {
                for slot in 0..self.num {
                    if expiring && slot == self.next {
                        continue;
                    }
                    let c = self.cell_of[slot];
                    if c >= 0
                        && near[c as usize]
                        && sq_dist_f64(&self.points[slot * d..(slot + 1) * d], x).sqrt() <= radius
                    {
                        num_neighbors += 1;
                    }
                }
            }
        }
        Ok(1.0 - (num_neighbors as f64) / (num_window as f64))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "NetsEngine", module = "pysad_kernels")]
pub struct PyNetsEngine {
    pub inner: NetsEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyNetsEngine {
    #[new]
    #[pyo3(signature = (window_size=10000, max_radius=None, calibration_size=256, outlier_fraction=0.05))]
    fn new(
        window_size: usize,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: NetsEngine::new(window_size, max_radius, calibration_size, outlier_fraction)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "NETS")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "NETS")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "NETS")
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
            inner: NetsEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = NetsEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nets_matches_exact_storm() {
        let mut nets = NetsEngine::new(15, None, 6, 0.1).unwrap();
        let mut es = crate::models::exact_storm::ExactStormEngine::new(15, None, 6, 0.1).unwrap();
        for i in 0..30 {
            let pt = [(i % 7) as f64 * 0.15, ((i * 3) % 5) as f64 * 0.2];
            let s1 = nets.fit_score_partial(&pt).unwrap();
            let s2 = es.fit_score_partial(&pt).unwrap();
            assert!((s1 - s2).abs() < 1e-12, "step {i}: {s1} vs {s2}");
        }
        let cloned = NetsEngine::from_bytes(&nets.to_bytes()).unwrap();
        assert!((nets.score_partial(&[0.5, 0.5]).unwrap() - cloned.score_partial(&[0.5, 0.5]).unwrap()).abs() < 1e-12);
    }
}
