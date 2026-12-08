use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::sq_dist_f64;
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct SdoStreamEngine {
    pub num_observers: usize,
    pub num_neighbors: usize,
    pub idle_fraction: f64,
    pub time_param: f64,
    fading: f64,
    rate: f64,
    pub num_features: usize,
    pub index: i64,
    pub size: usize,
    observers: Vec<f64>,    // (num_observers, num_features)
    observations: Vec<f64>, // (num_observers)
    touched: Vec<i64>,
    added: Vec<i64>,
    rng: Mt19937,
}

impl SdoStreamEngine {
    pub fn new(
        num_observers: usize,
        num_neighbors: usize,
        idle_fraction: f64,
        time_param: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        if num_observers == 0 || num_neighbors == 0 || time_param <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "Invalid SDOstream parameters".into(),
            ));
        }
        let fading = (-1.0 / time_param).exp();
        let rate = ((num_observers * num_observers) as f64) / ((num_neighbors as f64) * time_param);
        Ok(Self {
            num_observers,
            num_neighbors,
            idle_fraction,
            time_param,
            fading,
            rate,
            num_features: 0,
            index: 0,
            size: 0,
            observers: Vec::new(),
            observations: vec![0.0f64; num_observers],
            touched: vec![0i64; num_observers],
            added: vec![0i64; num_observers],
            rng: Mt19937::from_seed(seed),
        })
    }

    fn closest(&self, sq: &[f64], slots: &[usize]) -> Vec<usize> {
        let k = self.num_neighbors;
        if slots.len() <= k {
            return slots.to_vec();
        }
        let mut items: Vec<(f64, i64, usize)> = slots
            .iter()
            .map(|&s| (sq[s], self.added[s], s))
            .collect();
        items.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        items.into_iter().take(k).map(|x| x.2).collect()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_observers);
        w.write_usize(self.num_neighbors);
        w.write_f64(self.idle_fraction);
        w.write_f64(self.time_param);
        w.write_usize(self.num_features);
        w.write_i64(self.index);
        w.write_usize(self.size);
        w.write_vec_f64(&self.observers);
        w.write_vec_f64(&self.observations);
        w.write_usize(self.touched.len());
        for &v in &self.touched {
            w.write_i64(v);
        }
        w.write_usize(self.added.len());
        for &v in &self.added {
            w.write_i64(v);
        }
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::SdoStream)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::SdoStream)?;
        let num_observers = r.read_usize()?;
        let num_neighbors = r.read_usize()?;
        let idle_fraction = r.read_f64()?;
        let time_param = r.read_f64()?;
        let num_features = r.read_usize()?;
        let index = r.read_i64()?;
        let size = r.read_usize()?;
        let observers = r.read_vec_f64(100_000_000)?;
        let observations = r.read_vec_f64(10_000_000)?;
        let nt = r.read_usize()?;
        let mut touched = Vec::with_capacity(nt);
        for _ in 0..nt {
            touched.push(r.read_i64()?);
        }
        let na = r.read_usize()?;
        let mut added = Vec::with_capacity(na);
        for _ in 0..na {
            added.push(r.read_i64()?);
        }
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        let mut eng = Self::new(num_observers, num_neighbors, idle_fraction, time_param, 0)?;
        eng.num_features = num_features;
        eng.index = index;
        eng.size = size;
        eng.observers = observers;
        eng.observations = observations;
        eng.touched = touched;
        eng.added = added;
        eng.rng = rng;
        Ok(eng)
    }
}

impl StreamingDetector for SdoStreamEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
            self.observers = vec![0.0f64; self.num_observers * d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }

        let now = self.index;
        let n = self.size;
        let mut sq = Vec::with_capacity(n);
        let mut faded = Vec::with_capacity(n);
        for i in 0..n {
            sq.push(sq_dist_f64(&self.observers[i * d..(i + 1) * d], x));
            let dt = (now - self.touched[i]) as f64;
            faded.push(self.observations[i] * self.fading.powf(dt));
        }

        let all_slots: Vec<usize> = (0..n).collect();
        let nearest = self.closest(&sq, &all_slots);
        let obs_sum = faded.iter().sum::<f64>() + (nearest.len() as f64);
        let obs_near_sum: f64 = nearest.iter().map(|&i| faded[i]).sum::<f64>() + (nearest.len() as f64);

        let add = if n == 0 {
            true
        } else {
            self.rng.next_f64() < self.rate * obs_near_sum / obs_sum
        };

        for &idx in &nearest {
            faded[idx] += 1.0;
            self.observations[idx] = faded[idx];
            self.touched[idx] = now;
        }

        if add {
            let slot = if n == self.num_observers {
                let mut best_slot = 0usize;
                let mut best_val = f64::INFINITY;
                for i in 0..n {
                    let age = 1.0 - self.fading.powf((now - self.added[i]) as f64);
                    let ratio = faded[i] / age;
                    if ratio < best_val {
                        best_val = ratio;
                        best_slot = i;
                    }
                }
                best_slot
            } else {
                self.size += 1;
                n
            };
            self.observers[slot * d..(slot + 1) * d].copy_from_slice(x);
            self.observations[slot] = 1.0;
            self.touched[slot] = now;
            self.added[slot] = now;
        }
        self.index = now + 1;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let n = self.size;
        if n == 0 {
            return Ok(0.0);
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let mut sq = Vec::with_capacity(n);
        let mut order: Vec<(f64, i64, usize)> = Vec::with_capacity(n);
        for i in 0..n {
            sq.push(sq_dist_f64(&self.observers[i * d..(i + 1) * d], x));
            let dt = (self.index - self.touched[i]) as f64;
            let f = self.observations[i] * self.fading.powf(dt);
            order.push((-f, self.added[i], i));
        }
        let active_count = (((n - 1) as f64) * (1.0 - self.idle_fraction)).floor() as usize + 1;
        if active_count < order.len() {
            order.select_nth_unstable_by(active_count - 1, |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
        }
        let active: Vec<usize> = order.into_iter().take(active_count).map(|v| v.2).collect();
        let chosen = self.closest(&sq, &active);
        let mut dists: Vec<f64> = chosen.into_iter().map(|s| sq[s].sqrt()).collect();
        let m = dists.len();
        let mid = m / 2;
        dists.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let hi = dists[mid];
        Ok(if m % 2 == 1 {
            hi
        } else {
            let lo = dists[..mid]
                .iter()
                .copied()
                .max_by(|a, b| a.total_cmp(b))
                .unwrap_or(hi);
            0.5 * (lo + hi)
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SdoStreamEngine", module = "pysad_kernels")]
pub struct PySdoStreamEngine {
    pub inner: SdoStreamEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySdoStreamEngine {
    #[new]
    #[pyo3(signature = (num_observers=100, num_neighbors=6, idle_fraction=0.3, time_param=250.0, seed=0))]
    fn new(
        num_observers: usize,
        num_neighbors: usize,
        idle_fraction: f64,
        time_param: f64,
        seed: u32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: SdoStreamEngine::new(
                num_observers,
                num_neighbors,
                idle_fraction,
                time_param,
                seed,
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
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n];
        py.detach(|| self.inner.fit_score_batch(sl, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
    }

    #[pyo3(signature = (keys, pos, has_gauss=0, gauss=0.0))]
    fn set_mt_state(
        &mut self,
        keys: Vec<u32>,
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> PyResult<()> {
        self.inner.rng = crate::core::rng::Mt19937::from_state_slice(&keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: SdoStreamEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SdoStreamEngine::from_bytes(state)?;
        Ok(())
    }
}
