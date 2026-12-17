use std::collections::HashMap;

use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct SedanSpotEngine {
    pub sample_size: usize,
    pub tick_size: usize,
    pub num_walks: usize,
    pub restart_prob: f64,
    pub num_fitted: usize,
    reservoir: Vec<(i64, i64, i64)>,
    node_to_idx: HashMap<i64, usize>,
    adj: Vec<Vec<usize>>,
    deg: Vec<usize>,
    rng: Mt19937,
}

impl Default for SedanSpotEngine {
    fn default() -> Self {
        Self::new(50, 1, 10, 0.15, 0).expect("default SedanSpot config is valid")
    }
}

impl SedanSpotEngine {
    pub fn new(
        sample_size: usize,
        tick_size: usize,
        num_walks: usize,
        restart_prob: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::new_with_rng(
            sample_size,
            tick_size,
            num_walks,
            restart_prob,
            Mt19937::from_seed(seed),
        )
    }

    pub fn new_with_rng(
        sample_size: usize,
        tick_size: usize,
        num_walks: usize,
        restart_prob: f64,
        rng: Mt19937,
    ) -> KernelResult<Self> {
        if sample_size < 1 {
            return Err(KernelError::InvalidArgument(
                "sample_size must be at least 1.".into(),
            ));
        }
        if tick_size < 1 {
            return Err(KernelError::InvalidArgument(
                "tick_size must be at least 1.".into(),
            ));
        }
        if num_walks < 1 {
            return Err(KernelError::InvalidArgument(
                "num_walks must be at least 1.".into(),
            ));
        }
        if !restart_prob.is_finite() || !(0.0 < restart_prob && restart_prob < 1.0) {
            return Err(KernelError::InvalidArgument(format!(
                "restart_prob must be in (0, 1), got {restart_prob}."
            )));
        }
        Ok(Self {
            sample_size,
            tick_size,
            num_walks,
            restart_prob,
            num_fitted: 0,
            reservoir: Vec::with_capacity(sample_size),
            node_to_idx: HashMap::new(),
            adj: Vec::new(),
            deg: Vec::new(),
            rng,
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

    pub fn reservoir(&self) -> &[(i64, i64, i64)] {
        &self.reservoir
    }

    fn rebuild_graph(&mut self) {
        self.node_to_idx.clear();
        self.adj.clear();
        self.deg.clear();
        for &(a, b, _) in &self.reservoir {
            let next_a = self.adj.len();
            let ai = *self.node_to_idx.entry(a).or_insert_with(|| {
                self.adj.push(Vec::new());
                self.deg.push(0);
                next_a
            });
            let next_b = self.adj.len();
            let bi = *self.node_to_idx.entry(b).or_insert_with(|| {
                self.adj.push(Vec::new());
                self.deg.push(0);
                next_b
            });
            self.adj[ai].push(bi);
            self.adj[bi].push(ai);
            self.deg[ai] += 1;
            self.deg[bi] += 1;
        }
    }

    fn reach_probability(&self, u: i64, v: i64) -> f64 {
        let Some(&ui) = self.node_to_idx.get(&u) else {
            return if u == v { 1.0 } else { 0.0 };
        };
        let Some(&vi) = self.node_to_idx.get(&v) else {
            return 0.0;
        };
        let n = self.adj.len();
        let mut p = vec![0.0; n];
        let mut new_p = vec![0.0; n];
        p[ui] = 1.0;
        let restart = self.restart_prob;
        let stay = 1.0 - restart;

        for _ in 0..self.num_walks {
            new_p.fill(0.0);
            new_p[ui] = restart;
            for (node, &prob) in p.iter().enumerate() {
                if prob == 0.0 {
                    continue;
                }
                let neighbors = &self.adj[node];
                if neighbors.is_empty() {
                    new_p[node] += stay * prob;
                } else {
                    let share = stay * prob / neighbors.len() as f64;
                    for &nb in neighbors {
                        new_p[nb] += share;
                    }
                }
            }
            std::mem::swap(&mut p, &mut new_p);
        }
        p[vi]
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.sample_size);
        w.write_usize(self.tick_size);
        w.write_usize(self.num_walks);
        w.write_f64(self.restart_prob);
        w.write_usize(self.num_fitted);
        w.write_usize(self.reservoir.len());
        for &(a, b, t) in &self.reservoir {
            w.write_i64(a);
            w.write_i64(b);
            w.write_i64(t);
        }
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::SedanSpot)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::SedanSpot)?;
        let sample_size = r.read_usize()?;
        let tick_size = r.read_usize()?;
        let num_walks = r.read_usize()?;
        let restart_prob = r.read_f64()?;
        let num_fitted = r.read_usize()?;
        let res_len = r.read_usize()?;
        if res_len > 10_000_000 {
            return Err(KernelError::CorruptSnapshot(
                "SedanSpot reservoir too large".into(),
            ));
        }
        let mut reservoir = Vec::with_capacity(res_len);
        for _ in 0..res_len {
            let a = r.read_i64()?;
            let b = r.read_i64()?;
            let t = r.read_i64()?;
            reservoir.push((a, b, t));
        }
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;

        let mut eng = Self::new_with_rng(sample_size, tick_size, num_walks, restart_prob, rng)?;
        if reservoir.len() > eng.sample_size {
            return Err(KernelError::CorruptSnapshot(
                "SedanSpot reservoir exceeds sample_size".into(),
            ));
        }
        eng.num_fitted = num_fitted;
        eng.reservoir = reservoir;
        eng.rebuild_graph();
        Ok(eng)
    }
}

impl StreamingDetector for SedanSpotEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 2 {
            return Err(KernelError::ShapeMismatch(format!(
                "SedanSpot takes each edge as [source, destination], got {} values.",
                x.len()
            )));
        }
        if x[0].is_nan() || x[1].is_nan() {
            return Err(KernelError::NanInput("SedanSpot does not accept NaN inputs"));
        }
        let edge = (x[0] as i64, x[1] as i64, (self.num_fitted / self.tick_size) as i64);
        let mut modified = false;
        if self.reservoir.len() < self.sample_size {
            self.reservoir.push(edge);
            modified = true;
        } else {
            let j = self.rng.randint_usize(0, self.num_fitted + 1);
            if j < self.sample_size {
                self.reservoir[j] = edge;
                modified = true;
            }
        }
        if modified {
            self.rebuild_graph();
        }
        self.num_fitted += 1;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 2 {
            return Err(KernelError::ShapeMismatch(format!(
                "SedanSpot takes each edge as [source, destination], got {} values.",
                x.len()
            )));
        }
        if x[0].is_nan() || x[1].is_nan() {
            return Err(KernelError::NanInput("SedanSpot does not accept NaN inputs"));
        }
        if self.num_fitted == 0 || self.reservoir.is_empty() {
            return Ok(0.0);
        }
        let u = x[0] as i64;
        let v = x[1] as i64;
        let reach = self.reach_probability(u, v);
        let bridge = 1.0 - reach;
        let deg_u = self.node_to_idx.get(&u).map_or(0, |&idx| self.deg[idx]);
        let deg_v = self.node_to_idx.get(&v).map_or(0, |&idx| self.deg[idx]);
        let burst = 1.0 / (1.0 + deg_u.min(deg_v) as f64);
        Ok(bridge * burst)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SedanSpotEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PySedanSpotEngine {
    pub(crate) inner: SedanSpotEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySedanSpotEngine {
    #[new]
    #[pyo3(signature = (sample_size=50, tick_size=1, num_walks=10, restart_prob=0.15, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        sample_size: usize,
        tick_size: usize,
        num_walks: usize,
        restart_prob: f64,
        seed: u32,
        mt_keys: Option<Vec<u32>>,
        mt_pos: usize,
        mt_has_gauss: i32,
        mt_gauss: f64,
    ) -> PyResult<Self> {
        let rng = match mt_keys {
            Some(keys) => Mt19937::from_state_slice(&keys, mt_pos, mt_has_gauss, mt_gauss)?,
            None => Mt19937::from_seed(seed),
        };
        Ok(Self {
            inner: SedanSpotEngine::new_with_rng(
                sample_size,
                tick_size,
                num_walks,
                restart_prob,
                rng,
            )?,
        })
    }

    #[getter]
    fn num_fitted(&self) -> usize {
        self.inner.num_fitted
    }

    fn reservoir(&self) -> Vec<(i64, i64, i64)> {
        self.inner.reservoir().to_vec()
    }

    fn set_mt_state(
        &mut self,
        keys: Vec<u32>,
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> PyResult<()> {
        Ok(self.inner.set_mt_state(&keys, pos, has_gauss, gauss)?)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "SedanSpot")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "SedanSpot")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "SedanSpot")
    }

    fn fit_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_batch_f64(py, x, |sl, n, d| self.inner.fit_batch(sl, n, d))
    }

    fn score_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f64(&self.inner, py, x)
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f64(&mut self.inner, py, x)
    }

    fn score_batch_f32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f32(&self.inner, py, x)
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
            inner: SedanSpotEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SedanSpotEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sedanspot_bridge_and_snapshot() {
        let mut eng = SedanSpotEngine::new(50, 1, 10, 0.15, 4).unwrap();
        let normal = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 0.0]];
        for e in &normal {
            eng.fit_partial(e).unwrap();
        }
        let s_norm = eng.score_partial(&[0.0, 1.0]).unwrap();
        let s_novel = eng.score_partial(&[0.0, 100.0]).unwrap();
        assert_eq!(s_novel, 1.0);
        assert!(s_novel > s_norm);

        let snap = eng.to_bytes();
        let restored = SedanSpotEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.0, 1.0]).unwrap(),
            restored.score_partial(&[0.0, 1.0]).unwrap()
        );
    }
}
