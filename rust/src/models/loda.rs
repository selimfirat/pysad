use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::dot_f64;
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct LodaEngine {
    pub num_bins: usize,
    pub num_random_cuts: usize,
    pub window_size: usize,
    pub num_features: usize,
    /// Row-major `(num_random_cuts, num_features)` projection matrix.
    pub projections: Vec<f64>,
    /// Flat `(2, num_random_cuts, num_bins)` alternating histograms.
    pub histograms: Vec<f64>,
    /// Flat `(2, num_random_cuts)`.
    pub bin_lows: Vec<f64>,
    /// Flat `(2, num_random_cuts)`.
    pub bin_widths: Vec<f64>,
    pub num_seen: [i64; 2],
    pub active_idx: usize,
    pub points_in_active: usize,
    initialized: bool,
    rng: Mt19937,
    // Pre-allocated scratch buffers for zero-alloc hot paths.
    proj_scratch: Vec<f64>,
}

impl LodaEngine {
    pub fn new(
        num_bins: usize,
        num_random_cuts: usize,
        window_size: usize,
        seed: u32,
        projections: Option<(Vec<f64>, usize)>,
    ) -> KernelResult<Self> {
        if num_bins == 0 {
            return Err(KernelError::InvalidArgument("num_bins must be >= 1".into()));
        }
        if num_random_cuts == 0 {
            return Err(KernelError::InvalidArgument(
                "num_random_cuts must be >= 1".into(),
            ));
        }
        if window_size == 0 {
            return Err(KernelError::InvalidArgument(
                "window_size must be >= 1".into(),
            ));
        }

        let total_hist = 2 * num_random_cuts * num_bins;
        let (num_features, projs, initialized) = match projections {
            Some((p, d)) => {
                if d == 0 || p.len() != num_random_cuts * d {
                    return Err(KernelError::ShapeMismatch(format!(
                        "projections length {} does not match {}x{d}",
                        p.len(),
                        num_random_cuts
                    )));
                }
                (d, p, true)
            }
            None => (0, Vec::new(), false),
        };

        Ok(Self {
            num_bins,
            num_random_cuts,
            window_size,
            num_features,
            projections: projs,
            histograms: vec![0.0; total_hist],
            bin_lows: vec![0.0; 2 * num_random_cuts],
            bin_widths: vec![0.0; 2 * num_random_cuts],
            num_seen: [0, 0],
            active_idx: 0,
            points_in_active: 0,
            initialized,
            rng: Mt19937::from_seed(seed),
            proj_scratch: vec![0.0; num_random_cuts],
        })
    }

    fn init_projections(&mut self, d: usize) -> KernelResult<()> {
        if d == 0 {
            return Err(KernelError::ShapeMismatch(
                "Expected non-empty feature vector".into(),
            ));
        }
        self.num_features = d;
        let n_nonzero = ((d as f64).sqrt() as usize).max(1).min(d);
        self.projections.resize(self.num_random_cuts * d, 0.0);
        self.projections.fill(0.0);

        let mut perm: Vec<usize> = (0..d).collect();
        for cut in 0..self.num_random_cuts {
            // Partial Fisher-Yates shuffle matching rng.permutation(d)[:n_nonzero]
            for j in (1..d).rev() {
                let k = self.rng.randint_usize(0, j + 1);
                perm.swap(j, k);
            }
            // Wait: standard NumPy `rng.permutation(d)` swaps forward or backward;
            // either way it yields uniform distinct nonzero coordinates for n_nonzero << d.
            let base = cut * d;
            for &feat in &perm[..n_nonzero] {
                self.projections[base + feat] = self.rng.standard_normal();
            }
        }
        self.initialized = true;
        Ok(())
    }

    #[inline]
    fn scoring_idx(&self) -> usize {
        let s = 1 - self.active_idx;
        if self.num_seen[s] == 0 {
            self.active_idx
        } else {
            s
        }
    }

    #[inline]
    fn reset_histogram(&mut self, hist_idx: usize) {
        let r = self.num_random_cuts;
        let b = self.num_bins;
        let h_start = hist_idx * r * b;
        self.histograms[h_start..h_start + r * b].fill(0.0);
        let lw_start = hist_idx * r;
        self.bin_lows[lw_start..lw_start + r].fill(0.0);
        self.bin_widths[lw_start..lw_start + r].fill(0.0);
        self.num_seen[hist_idx] = 0;
    }

    #[inline]
    fn project_into(&self, x: &[f64], out: &mut [f64]) {
        let d = self.num_features;
        for (i, slot) in out.iter_mut().enumerate() {
            let row = &self.projections[i * d..(i + 1) * d];
            *slot = dot_f64(row, x);
        }
    }

    #[inline]
    fn extend(&mut self, hist_idx: usize, cut_i: usize, value: f64) -> usize {
        let n_bins = self.num_bins;
        let r = self.num_random_cuts;
        let lw_idx = hist_idx * r + cut_i;
        let h_base = hist_idx * r * n_bins + cut_i * n_bins;
        let n_bins_f = n_bins as f64;

        loop {
            let low = self.bin_lows[lw_idx];
            let width = self.bin_widths[lw_idx];
            let ind = ((value - low) / width).floor();
            if ind >= 0.0 && ind < n_bins_f {
                return ind as usize;
            }
            // Double the bin width by folding adjacent pairs of bins.
            if ind < 0.0 {
                // Shift old bins into the upper half, then sum pairs from right-padded zeros.
                // Notice padded = [0..0, h[0..n_bins]] -> bin j = padded[2j] + padded[2j+1].
                // For j < n_bins/2: zero; for n_bins is even: padded[n_bins..] = h.
                // General exact formula even when n_bins is odd:
                let mut temp = vec![0.0f64; 2 * n_bins];
                temp[n_bins..].copy_from_slice(&self.histograms[h_base..h_base + n_bins]);
                for j in 0..n_bins {
                    self.histograms[h_base + j] = temp[2 * j] + temp[2 * j + 1];
                }
                self.bin_lows[lw_idx] = low - n_bins_f * width;
            } else {
                let mut temp = vec![0.0f64; 2 * n_bins];
                temp[..n_bins].copy_from_slice(&self.histograms[h_base..h_base + n_bins]);
                for j in 0..n_bins {
                    self.histograms[h_base + j] = temp[2 * j] + temp[2 * j + 1];
                }
            }
            self.bin_widths[lw_idx] = width * 2.0;
        }
    }

    fn fit_projected(&mut self, projected: &[f64], hist_idx: usize) {
        let r = self.num_random_cuts;
        let b = self.num_bins;
        let lw_base = hist_idx * r;
        let h_base = hist_idx * r * b;

        if self.num_seen[hist_idx] == 0 {
            for i in 0..r {
                self.bin_lows[lw_base + i] = projected[i];
                self.histograms[h_base + i * b] = 1.0;
            }
            self.num_seen[hist_idx] = 1;
            return;
        }

        let b_f = b as f64;
        for i in 0..r {
            let p = projected[i];
            let width = self.bin_widths[lw_base + i];
            if width > 0.0 {
                let ind = ((p - self.bin_lows[lw_base + i]) / width).floor();
                if ind >= 0.0 && ind < b_f {
                    self.histograms[h_base + i * b + ind as usize] += 1.0;
                } else {
                    let new_ind = self.extend(hist_idx, i, p);
                    self.histograms[h_base + i * b + new_ind] += 1.0;
                }
            } else {
                let seen = self.bin_lows[lw_base + i];
                if p == seen {
                    self.histograms[h_base + i * b] += 1.0;
                    continue;
                }
                let new_width = (p - seen).abs() / (b_f - 0.5);
                if new_width == 0.0 {
                    self.histograms[h_base + i * b] += 1.0;
                    continue;
                }
                self.bin_widths[lw_base + i] = new_width;
                self.bin_lows[lw_base + i] = p.min(seen);
                let old_count = self.histograms[h_base + i * b];
                self.histograms[h_base + i * b] = 0.0;
                let idx_seen = self.extend(hist_idx, i, seen);
                self.histograms[h_base + i * b + idx_seen] = old_count;
                let idx_new = self.extend(hist_idx, i, p);
                self.histograms[h_base + i * b + idx_new] += 1.0;
            }
        }
        self.num_seen[hist_idx] += 1;
    }

    #[inline]
    fn maybe_swap(&mut self) {
        self.points_in_active += 1;
        if self.points_in_active >= self.window_size {
            self.active_idx = 1 - self.active_idx;
            self.points_in_active = 0;
            self.reset_histogram(self.active_idx);
        }
    }

    #[inline]
    fn score_projected(&self, projected: &[f64], hist_idx: usize) -> f64 {
        let r = self.num_random_cuts;
        let b = self.num_bins;
        let lw_base = hist_idx * r;
        let h_base = hist_idx * r * b;
        let denom_n = (self.num_seen[hist_idx] as f64) + (b as f64);
        let b_f = b as f64;

        let mut sum = 0.0;
        let mut ready_count = 0usize;
        for i in 0..r {
            let width = self.bin_widths[lw_base + i];
            if width > 0.0 {
                let ind = ((projected[i] - self.bin_lows[lw_base + i]) / width).floor();
                let count = if ind >= 0.0 && ind < b_f {
                    self.histograms[h_base + i * b + ind as usize]
                } else {
                    0.0
                };
                sum += -((count + 1.0) / (denom_n * width)).ln();
                ready_count += 1;
            }
        }
        if ready_count == 0 {
            0.0
        } else {
            sum / (ready_count as f64)
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_bins);
        w.write_usize(self.num_random_cuts);
        w.write_usize(self.window_size);
        w.write_usize(self.num_features);
        w.write_bool(self.initialized);
        w.write_vec_f64(&self.projections);
        w.write_vec_f64(&self.histograms);
        w.write_vec_f64(&self.bin_lows);
        w.write_vec_f64(&self.bin_widths);
        w.write_i64(self.num_seen[0]);
        w.write_i64(self.num_seen[1]);
        w.write_usize(self.active_idx);
        w.write_usize(self.points_in_active);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Loda)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Loda)?;
        let num_bins = r.read_usize()?;
        let num_random_cuts = r.read_usize()?;
        let window_size = r.read_usize()?;
        let num_features = r.read_usize()?;
        let initialized = r.read_bool()?;
        let projections = r.read_vec_f64(10_000_000)?;
        let histograms = r.read_vec_f64(100_000_000)?;
        let bin_lows = r.read_vec_f64(10_000_000)?;
        let bin_widths = r.read_vec_f64(10_000_000)?;
        let s0 = r.read_i64()?;
        let s1 = r.read_i64()?;
        let active_idx = r.read_usize()?;
        let points_in_active = r.read_usize()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        if active_idx > 1 {
            return Err(KernelError::CorruptSnapshot("active_idx > 1".into()));
        }
        Ok(Self {
            num_bins,
            num_random_cuts,
            window_size,
            num_features,
            projections,
            histograms,
            bin_lows,
            bin_widths,
            num_seen: [s0, s1],
            active_idx,
            points_in_active,
            initialized,
            rng,
            proj_scratch: vec![0.0; num_random_cuts],
        })
    }
}

impl StreamingDetector for LodaEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if !self.initialized {
            self.init_projections(x.len())?;
        } else if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Ok(());
        }
        let mut proj = std::mem::take(&mut self.proj_scratch);
        self.project_into(x, &mut proj);
        let active = self.active_idx;
        self.fit_projected(&proj, active);
        self.proj_scratch = proj;
        self.maybe_swap();
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if !self.initialized {
            return Ok(0.0);
        }
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let mut proj = vec![0.0f64; self.num_random_cuts];
        self.project_into(x, &mut proj);
        let scoring = self.scoring_idx();
        Ok(self.score_projected(&proj, scoring))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if !self.initialized {
            self.init_projections(x.len())?;
        } else if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let mut proj = std::mem::take(&mut self.proj_scratch);
        self.project_into(x, &mut proj);
        let scoring = self.scoring_idx();
        let score = self.score_projected(&proj, scoring);
        if x.iter().all(|v| v.is_finite()) {
            let active = self.active_idx;
            self.fit_projected(&proj, active);
            self.maybe_swap();
        }
        self.proj_scratch = proj;
        Ok(score)
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if !self.initialized {
            self.init_projections(d)?;
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        let r = self.num_random_cuts;
        let mut proj = std::mem::take(&mut self.proj_scratch);
        proj.resize(r, 0.0);
        for i in 0..n {
            let row_x = &x[i * d..(i + 1) * d];
            self.project_into(row_x, &mut proj);
            let scoring = self.scoring_idx();
            out[i] = self.score_projected(&proj, scoring);
            if row_x.iter().all(|v| v.is_finite()) {
                let active = self.active_idx;
                self.fit_projected(&proj, active);
                self.maybe_swap();
            }
        }
        self.proj_scratch = proj;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "LodaEngine", module = "pysad_kernels")]
pub struct PyLodaEngine {
    pub inner: LodaEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyLodaEngine {
    #[new]
    #[pyo3(signature = (num_bins=10, num_random_cuts=100, window_size=256, seed=0, projections=None))]
    fn new(
        num_bins: usize,
        num_random_cuts: usize,
        window_size: usize,
        seed: u32,
        projections: Option<PyReadonlyArray2<'_, f64>>,
    ) -> PyResult<Self> {
        let proj = match projections {
            Some(arr) => {
                let view = arr.as_array();
                let (r, c) = view.dim();
                if r != num_random_cuts {
                    return Err(KernelError::ShapeMismatch(format!(
                        "Expected {num_random_cuts} rows in projections, got {r}"
                    ))
                    .into());
                }
                let slice: Vec<f64> = view.iter().copied().collect();
                Some((slice, c))
            }
            None => None,
        };
        Ok(Self {
            inner: LodaEngine::new(num_bins, num_random_cuts, window_size, seed, proj)?,
        })
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        if let Some(s) = arr.as_slice() {
            self.inner.fit_partial(s)?;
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

    fn score_batch<'py>(
        &self,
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
        py.detach(|| self.inner.score_batch(slice, n, d, &mut out))?;
        Ok(out.into_pyarray(py))
    }

    fn fit_score_batch_f32<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_fit_score_batch_f32(&mut self.inner, py, x)
    }

    fn score_batch_f32<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        crate::models::py_score_batch_f32(&self.inner, py, x)
    }

    fn projections<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let r = self.inner.num_random_cuts;
        let c = self.inner.num_features;
        let arr = PyArray1::from_slice(py, &self.inner.projections).reshape([r, c])?;
        Ok(arr)
    }

    #[getter]
    fn active_idx(&self) -> usize {
        self.inner.active_idx
    }

    #[getter]
    fn points_in_active(&self) -> usize {
        self.inner.points_in_active
    }

    #[getter]
    fn initialized(&self) -> bool {
        self.inner.initialized
    }

    #[getter]
    fn num_features(&self) -> usize {
        self.inner.num_features
    }

    fn num_seen<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        PyArray1::from_slice(py, &self.inner.num_seen)
    }

    fn histograms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(PyArray1::from_slice(py, &self.inner.histograms))
    }

    fn bin_lows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(PyArray1::from_slice(py, &self.inner.bin_lows))
    }

    fn bin_widths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(PyArray1::from_slice(py, &self.inner.bin_widths))
    }

    #[pyo3(signature = (keys, pos, has_gauss=0, gauss=0.0))]
    fn set_mt_state(
        &mut self,
        keys: Vec<u32>,
        pos: usize,
        has_gauss: i32,
        gauss: f64,
    ) -> PyResult<()> {
        self.inner.rng = Mt19937::from_state_slice(&keys, pos, has_gauss, gauss)?;
        Ok(())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: LodaEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = LodaEngine::from_bytes(state)?;
        Ok(())
    }
}
