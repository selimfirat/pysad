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

/// Pure-Rust `erf(x)` accurate to ~1.5e-16 across the full real line (no libm/Accelerate dependency).
#[inline]
fn erf_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }
    if ax < 2.2 {
        // Taylor series for erf(x) converges in < 35 terms to < 1e-16 for |x| < 2.2
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = term;
        for n in 1..45 {
            term *= -x2 * (2 * n - 1) as f64 / ((n * (2 * n + 1)) as f64);
            sum += term;
            if term.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        return sign * (2.0 / std::f64::consts::PI.sqrt()) * sum;
    }
    // Gauss-Legendre / continued fraction for erfc(ax) for |x| >= 2.2:
    // erfc(x) = exp(-x^2) / sqrt(pi) * (1 / (x + 1/2 / (x + 1 / (x + 3/2 / ...))))
    let e = (-ax * ax).exp() * (1.0 / std::f64::consts::PI.sqrt());
    // Modified Lentz's method for CF: x + (0.5 / (x + 1.0 / (x + 1.5 / ...)))
    let tiny = 1e-300;
    let mut c = ax.max(tiny);
    let mut d = 0.0f64;
    let mut f = c;
    for k in 1..80 {
        let a = 0.5 * (k as f64);
        d = ax + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = ax + a / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    let erfc_ax = e / f;
    sign * (1.0 - erfc_ax)
}

#[derive(Debug, Clone, Default)]
pub struct LoopEngine {
    pub num_neighbors: usize,
    pub extent: f64,
    pub n_initial: usize,
    pub num_features: usize,
    initial_x: Vec<f64>,
    pub prob_distance_ev: f64,
    pub norm_prob_outlier_factor: f64,
}

impl LoopEngine {
    pub fn new(
        initial_x: &[f64],
        n_initial: usize,
        num_features: usize,
        num_neighbors: usize,
        extent: f64,
    ) -> KernelResult<Self> {
        if n_initial <= num_neighbors || num_neighbors == 0 || num_features == 0 {
            return Err(KernelError::InvalidArgument(
                "initial_X must have more instances than num_neighbors".into(),
            ));
        }
        let k = num_neighbors;
        let n = n_initial;
        let d = num_features;
        let mut neighbors = vec![0usize; n * k];
        let mut prob_distances = vec![0.0f64; n];

        let mut dists_row = vec![(0.0f64, 0usize); n];
        for i in 0..n {
            let xi = &initial_x[i * d..(i + 1) * d];
            for j in 0..n {
                dists_row[j] = if i == j {
                    (f64::INFINITY, j)
                } else {
                    (sq_dist_f64(xi, &initial_x[j * d..(j + 1) * d]).sqrt(), j)
                };
            }
            dists_row.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
            let mut sum_sq = 0.0f64;
            for t in 0..k {
                let (dist_val, j_idx) = dists_row[t];
                neighbors[i * k + t] = j_idx;
                sum_sq += dist_val * dist_val;
            }
            prob_distances[i] = extent * (sum_sq / (k as f64)).sqrt();
        }

        let mut prob_distances_ev = vec![0.0f64; n];
        let mut sum_ev = 0.0f64;
        for i in 0..n {
            let mut s = 0.0f64;
            for t in 0..k {
                s += prob_distances[neighbors[i * k + t]];
            }
            let ev = s / (k as f64);
            prob_distances_ev[i] = ev;
            sum_ev += ev;
        }
        let prob_distance_ev = sum_ev / (n as f64);

        let all_equal = (0..n).all(|i| prob_distances[i] == prob_distances_ev[i]);
        let norm_pof = if all_equal {
            0.0
        } else {
            let mut sum_plof_sq = 0.0f64;
            for i in 0..n {
                let ev = if prob_distances_ev[i] == 0.0 {
                    1e-8
                } else {
                    prob_distances_ev[i]
                };
                let plof = prob_distances[i] / ev - 1.0;
                sum_plof_sq += plof * plof;
            }
            extent * (sum_plof_sq / (n as f64)).sqrt()
        };

        Ok(Self {
            num_neighbors,
            extent,
            n_initial,
            num_features,
            initial_x: initial_x.to_vec(),
            prob_distance_ev,
            norm_prob_outlier_factor: norm_pof,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_neighbors);
        w.write_f64(self.extent);
        w.write_usize(self.n_initial);
        w.write_usize(self.num_features);
        w.write_vec_f64(&self.initial_x);
        w.write_f64(self.prob_distance_ev);
        w.write_f64(self.norm_prob_outlier_factor);
        w.finish(ModelTag::Loop)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Loop)?;
        let num_neighbors = r.read_usize()?;
        let extent = r.read_f64()?;
        let n_initial = r.read_usize()?;
        let num_features = r.read_usize()?;
        let initial_x = r.read_vec_f64(100_000_000)?;
        let prob_distance_ev = r.read_f64()?;
        let norm_prob_outlier_factor = r.read_f64()?;
        r.finish()?;
        Ok(Self {
            num_neighbors,
            extent,
            n_initial,
            num_features,
            initial_x,
            prob_distance_ev,
            norm_prob_outlier_factor,
        })
    }
}

impl StreamingDetector for LoopEngine {
    fn fit_partial(&mut self, _x: &[f64]) -> KernelResult<()> {
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let k = self.num_neighbors;
        let mut neighbor_dists = vec![9e10f64; k];
        for i in 0..self.n_initial {
            let dist = sq_dist_f64(&self.initial_x[i * d..(i + 1) * d], x).sqrt();
            // Match `argmax` replace-the-largest loop for bit parity.
            let mut largest_idx = 0usize;
            let mut largest_val = neighbor_dists[0];
            for (j, &nv) in neighbor_dists.iter().enumerate().skip(1) {
                if nv > largest_val {
                    largest_val = nv;
                    largest_idx = j;
                }
            }
            if dist < largest_val {
                neighbor_dists[largest_idx] = dist;
            }
        }
        let ssd: f64 = neighbor_dists.iter().map(|&v| v * v).sum();
        let prob_distance = self.extent * (ssd / (k as f64)).sqrt();
        let plof = if prob_distance == self.prob_distance_ev {
            0.0
        } else {
            let ev = if self.prob_distance_ev == 0.0 {
                1e-8
            } else {
                self.prob_distance_ev
            };
            prob_distance / ev - 1.0
        };
        if plof == self.norm_prob_outlier_factor {
            return Ok(0.0);
        }
        if self.norm_prob_outlier_factor == 0.0 {
            return Ok(if plof > 0.0 { 1.0 } else { 0.0 });
        }
        let arg = plof / (self.norm_prob_outlier_factor * std::f64::consts::SQRT_2);
        Ok(erf_f64(arg).max(0.0))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "LoopEngine", module = "pysad_kernels")]
pub struct PyLoopEngine {
    pub inner: LoopEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyLoopEngine {
    #[new]
    #[pyo3(signature = (initial_x=None, num_neighbors=10, extent=3.0))]
    fn new(
        initial_x: Option<PyReadonlyArray2<'_, f64>>,
        num_neighbors: usize,
        extent: f64,
    ) -> PyResult<Self> {
        let Some(init_x) = initial_x else {
            return Ok(Self {
                inner: LoopEngine::default(),
            });
        };
        let arr = init_x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        Ok(Self {
            inner: LoopEngine::new(sl, n, d, num_neighbors, extent)?,
        })
    }

    fn fit_partial(&mut self, _x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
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
        self.score_partial(x)
    }

    fn score_batch<'py>(
        &self,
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
        py.detach(|| self.inner.score_batch(sl, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
    }

    fn fit_score_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.score_batch(py, x)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: LoopEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = LoopEngine::from_bytes(state)?;
        Ok(())
    }
}
