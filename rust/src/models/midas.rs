use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

const EDGE_KEY_PRIME: i128 = 104_729;
const HASH_PRIME: i128 = (1i128 << 61) - 1;

fn next_u64_below(rng: &mut Mt19937, max_exclusive: u64) -> u64 {
    if max_exclusive <= 1 {
        return 0;
    }
    let max_val = max_exclusive - 1;
    let mask = if max_val == 0 {
        0
    } else {
        u64::MAX >> max_val.leading_zeros()
    };
    loop {
        let hi = (rng.next_u32() as u64) << 32;
        let lo = rng.next_u32() as u64;
        let v = (hi | lo) & mask;
        if v <= max_val {
            return v;
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct MidasEngine {
    pub num_hash_fns: usize,
    pub num_buckets: usize,
    pub tick_size: usize,
    pub num_fitted: usize,
    hash_p: Vec<i128>,
    hash_q: Vec<i128>,
    current: Vec<f64>,
    total: Vec<f64>,
}

impl MidasEngine {
    pub fn new(
        num_hash_fns: usize,
        num_buckets: usize,
        tick_size: usize,
        seed: u32,
        precomputed_params: Option<Vec<(u64, u64)>>,
    ) -> KernelResult<Self> {
        Self::new_with_rng(num_hash_fns, num_buckets, tick_size, Mt19937::from_seed(seed), precomputed_params)
    }

    pub fn new_with_rng(
        num_hash_fns: usize,
        num_buckets: usize,
        tick_size: usize,
        mut rng: Mt19937,
        precomputed_params: Option<Vec<(u64, u64)>>,
    ) -> KernelResult<Self> {
        if num_hash_fns == 0 || num_buckets == 0 || tick_size == 0 {
            return Err(KernelError::InvalidArgument(
                "num_hash_fns, num_buckets, and tick_size must be >= 1".into(),
            ));
        }
        let (hp, hq) = match precomputed_params {
            Some(pairs) => {
                if pairs.len() != num_hash_fns {
                    return Err(KernelError::ShapeMismatch(
                        "Invalid hash_params length".into(),
                    ));
                }
                let p: Vec<i128> = pairs.iter().map(|&(a, _)| a as i128).collect();
                let q: Vec<i128> = pairs.iter().map(|&(_, b)| b as i128).collect();
                (p, q)
            }
            None => {
                let mut p = Vec::with_capacity(num_hash_fns);
                let mut q = Vec::with_capacity(num_hash_fns);
                for _ in 0..num_hash_fns {
                    let pa = 1 + next_u64_below(&mut rng, (HASH_PRIME - 1) as u64) as i128;
                    let qb = next_u64_below(&mut rng, HASH_PRIME as u64) as i128;
                    p.push(pa);
                    q.push(qb);
                }
                (p, q)
            }
        };
        Ok(Self {
            num_hash_fns,
            num_buckets,
            tick_size,
            num_fitted: 0,
            hash_p: hp,
            hash_q: hq,
            current: vec![0.0f64; num_hash_fns * num_buckets],
            total: vec![0.0f64; num_hash_fns * num_buckets],
        })
    }

    #[inline]
    fn bucket(&self, row: usize, x0: f64, x1: f64) -> usize {
        let u = x0.trunc() as i128;
        let v = x1.trunc() as i128;
        let key = (u + EDGE_KEY_PRIME * v).rem_euclid(HASH_PRIME);
        let h = (self.hash_p[row] * key + self.hash_q[row]).rem_euclid(HASH_PRIME);
        (h % (self.num_buckets as i128)) as usize
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_hash_fns);
        w.write_usize(self.num_buckets);
        w.write_usize(self.tick_size);
        w.write_usize(self.num_fitted);
        for &p in &self.hash_p {
            w.write_u64(p as u64);
        }
        for &q in &self.hash_q {
            w.write_u64(q as u64);
        }
        w.write_vec_f64(&self.current);
        w.write_vec_f64(&self.total);
        w.finish(ModelTag::Midas)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Midas)?;
        let num_hash_fns = r.read_usize()?;
        let num_buckets = r.read_usize()?;
        let tick_size = r.read_usize()?;
        let num_fitted = r.read_usize()?;
        if num_hash_fns > 1024 {
            return Err(KernelError::CorruptSnapshot("Too many hash rows".into()));
        }
        let mut hash_p = Vec::with_capacity(num_hash_fns);
        let mut hash_q = Vec::with_capacity(num_hash_fns);
        for _ in 0..num_hash_fns {
            hash_p.push(r.read_u64()? as i128);
        }
        for _ in 0..num_hash_fns {
            hash_q.push(r.read_u64()? as i128);
        }
        let current = r.read_vec_f64(100_000_000)?;
        let total = r.read_vec_f64(100_000_000)?;
        r.finish()?;
        Ok(Self {
            num_hash_fns,
            num_buckets,
            tick_size,
            num_fitted,
            hash_p,
            hash_q,
            current,
            total,
        })
    }
}

impl StreamingDetector for MidasEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 2 {
            return Err(KernelError::ShapeMismatch(format!(
                "MIDAS expects 2 features, got {}",
                x.len()
            )));
        }
        if self.num_fitted > 0 && self.num_fitted % self.tick_size == 0 {
            self.current.fill(0.0);
        }
        let nb = self.num_buckets;
        for row in 0..self.num_hash_fns {
            let b = self.bucket(row, x[0], x[1]);
            let idx = row * nb + b;
            self.current[idx] += 1.0;
            self.total[idx] += 1.0;
        }
        self.num_fitted += 1;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 2 {
            return Err(KernelError::ShapeMismatch(format!(
                "MIDAS expects 2 features, got {}",
                x.len()
            )));
        }
        let t = self.num_fitted / self.tick_size + 1;
        if t == 1 {
            return Ok(0.0);
        }
        let new_tick = self.num_fitted % self.tick_size == 0;
        let nb = self.num_buckets;
        let mut min_c = f64::INFINITY;
        let mut min_t = f64::INFINITY;
        for row in 0..self.num_hash_fns {
            let b = self.bucket(row, x[0], x[1]);
            let idx = row * nb + b;
            if !new_tick && self.current[idx] < min_c {
                min_c = self.current[idx];
            }
            if self.total[idx] < min_t {
                min_t = self.total[idx];
            }
        }
        let current = if new_tick { 1.0 } else { min_c + 1.0 };
        let total = min_t + 1.0;
        let t_f = t as f64;
        let diff = current - total / t_f;
        Ok(diff * diff * t_f * t_f / (total * ((t - 1) as f64)))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "MidasEngine", module = "pysad_kernels")]
pub struct PyMidasEngine {
    pub inner: MidasEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMidasEngine {
    #[new]
    #[pyo3(signature = (num_hash_fns=2, num_buckets=2719, tick_size=1, seed=0, hash_params=None, mt_state=None))]
    fn new(
        num_hash_fns: usize,
        num_buckets: usize,
        tick_size: usize,
        seed: u32,
        hash_params: Option<Vec<(u64, u64)>>,
        mt_state: Option<(Vec<u32>, usize, i32, f64)>,
    ) -> PyResult<Self> {
        let rng = match mt_state {
            Some((keys, pos, hg, g)) => Mt19937::from_state_slice(&keys, pos, hg, g)?,
            None => Mt19937::from_seed(seed),
        };
        Ok(Self {
            inner: MidasEngine::new_with_rng(
                num_hash_fns,
                num_buckets,
                tick_size,
                rng,
                hash_params,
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: MidasEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = MidasEngine::from_bytes(state)?;
        Ok(())
    }
}
