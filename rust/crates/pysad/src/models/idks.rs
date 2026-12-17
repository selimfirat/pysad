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
pub struct IdksEngine {
    pub input_shape: usize,
    pub window_size: usize,
    pub num_partitions: usize,
    pub num_samples: usize,
    window: Vec<f64>,
    pub window_index: usize,
    pub window_count: usize,
    pub initialized: bool,
    samples: Vec<f64>,
    sample_window_index: Vec<i64>,
    radius_sq: Vec<f64>,
    /// Stored as `-1` when outside radius, else `0..num_samples as i32` for the active sample.
    fmap_slot: Vec<i32>,
    sigma_phi: Vec<f64>,
    pub rng: Mt19937,
}

impl Default for IdksEngine {
    fn default() -> Self {
        Self::new(1, 100, 50, 4, 0).expect("default IDKS config is valid")
    }
}

impl IdksEngine {
    pub fn new(
        input_shape: usize,
        window_size: usize,
        num_partitions: usize,
        num_samples: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::new_with_rng(
            input_shape,
            window_size,
            num_partitions,
            num_samples,
            Mt19937::from_seed(seed),
        )
    }

    pub fn new_with_rng(
        input_shape: usize,
        window_size: usize,
        num_partitions: usize,
        num_samples: usize,
        rng: Mt19937,
    ) -> KernelResult<Self> {
        if input_shape < 1 {
            return Err(KernelError::InvalidArgument(
                "input_shape must be at least 1.".into(),
            ));
        }
        if window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 1.".into(),
            ));
        }
        if num_partitions < 1 {
            return Err(KernelError::InvalidArgument(
                "num_partitions must be at least 1.".into(),
            ));
        }
        if num_samples < 2 {
            return Err(KernelError::InvalidArgument(
                "num_samples must be at least 2.".into(),
            ));
        }
        if window_size <= num_samples {
            return Err(KernelError::InvalidArgument(format!(
                "window_size must be greater than num_samples, got window_size={window_size} and num_samples={num_samples}."
            )));
        }
        Ok(Self {
            input_shape,
            window_size,
            num_partitions,
            num_samples,
            window: vec![0.0; window_size * input_shape],
            window_index: 0,
            window_count: 0,
            initialized: false,
            samples: vec![0.0; num_partitions * num_samples * input_shape],
            sample_window_index: vec![-1; num_partitions * num_samples],
            radius_sq: vec![0.0; num_partitions * num_samples],
            fmap_slot: vec![-1; window_size * num_partitions],
            sigma_phi: vec![0.0; num_partitions * num_samples],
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

    fn check_input(&self, x: &[f64]) -> KernelResult<()> {
        if x.len() != self.input_shape {
            return Err(KernelError::ShapeMismatch(format!(
                "IDKS expects one instance of shape ({},), got {} elements.",
                self.input_shape,
                x.len()
            )));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::NanInput("IDKS does not accept NaN inputs".into()));
        }
        Ok(())
    }

    fn compute_radii(&mut self, part: usize) {
        let d = self.input_shape;
        let k = self.num_samples;
        let p_off = part * k * d;
        for s1 in 0..k {
            let mut min_d2 = f64::INFINITY;
            let a = &self.samples[p_off + s1 * d..p_off + (s1 + 1) * d];
            for s2 in 0..k {
                if s1 == s2 {
                    continue;
                }
                let b = &self.samples[p_off + s2 * d..p_off + (s2 + 1) * d];
                let mut d2 = 0.0f64;
                for (&av, &bv) in a.iter().zip(b.iter()) {
                    let df = av - bv;
                    d2 += df * df;
                }
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            self.radius_sq[part * k + s1] = min_d2;
        }
    }

    #[inline]
    fn slot_for_row(&self, row: &[f64], part: usize) -> i32 {
        let d = self.input_shape;
        let k = self.num_samples;
        let p_off = part * k * d;
        let mut best_s = 0usize;
        let mut best_d2 = f64::INFINITY;
        for s in 0..k {
            let center = &self.samples[p_off + s * d..p_off + (s + 1) * d];
            let mut d2 = 0.0f64;
            for (&cv, &xv) in center.iter().zip(row.iter()) {
                let df = cv - xv;
                d2 += df * df;
            }
            if d2 < best_d2 {
                best_d2 = d2;
                best_s = s;
            }
        }
        if best_d2 < self.radius_sq[part * k + best_s] {
            best_s as i32
        } else {
            -1
        }
    }

    fn update_partition_map(&mut self, part: usize) {
        let d = self.input_shape;
        let k = self.num_samples;
        let np = self.num_partitions;
        self.sigma_phi[part * k..(part + 1) * k].fill(0.0);
        for row_idx in 0..self.window_size {
            let row = &self.window[row_idx * d..(row_idx + 1) * d];
            let slot = self.slot_for_row(row, part);
            self.fmap_slot[row_idx * np + part] = slot;
            if slot >= 0 {
                self.sigma_phi[part * k + (slot as usize)] += 1.0;
            }
        }
    }

    fn initialize(&mut self) {
        let d = self.input_shape;
        let k = self.num_samples;
        let np = self.num_partitions;
        for part in 0..np {
            let choice = self.rng.choice_without_replacement(self.window_size, k);
            for (s, &win_idx) in choice.iter().enumerate() {
                let src = &self.window[win_idx * d..(win_idx + 1) * d];
                let dst = &mut self.samples[(part * k + s) * d..(part * k + s + 1) * d];
                dst.copy_from_slice(src);
                self.sample_window_index[part * k + s] = win_idx as i64;
            }
            self.compute_radii(part);
            self.update_partition_map(part);
        }
        self.initialized = true;
        self.window_index = 0;
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.input_shape);
        w.write_usize(self.window_size);
        w.write_usize(self.num_partitions);
        w.write_usize(self.num_samples);
        w.write_vec_f64(&self.window);
        w.write_usize(self.window_index);
        w.write_usize(self.window_count);
        w.write_bool(self.initialized);
        w.write_vec_f64(&self.samples);
        w.write_vec_i64(&self.sample_window_index);
        w.write_vec_f64(&self.radius_sq);
        w.write_vec_i32(&self.fmap_slot);
        w.write_vec_f64(&self.sigma_phi);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Idks)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Idks)?;
        let input_shape = r.read_usize()?;
        let window_size = r.read_usize()?;
        let num_partitions = r.read_usize()?;
        let num_samples = r.read_usize()?;
        let window = r.read_vec_f64(50_000_000)?;
        let window_index = r.read_usize()?;
        let window_count = r.read_usize()?;
        let initialized = r.read_bool()?;
        let samples = r.read_vec_f64(50_000_000)?;
        let sample_window_index = r.read_vec_i64(50_000_000)?;
        let radius_sq = r.read_vec_f64(50_000_000)?;
        let fmap_slot = r.read_vec_i32(50_000_000)?;
        let sigma_phi = r.read_vec_f64(50_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;

        let mut eng = Self::new_with_rng(
            input_shape,
            window_size,
            num_partitions,
            num_samples,
            rng,
        )?;
        if window.len() != window_size * input_shape
            || samples.len() != num_partitions * num_samples * input_shape
            || sample_window_index.len() != num_partitions * num_samples
            || radius_sq.len() != num_partitions * num_samples
            || fmap_slot.len() != window_size * num_partitions
            || sigma_phi.len() != num_partitions * num_samples
            || window_index >= window_size
            || window_count > window_size
        {
            return Err(KernelError::CorruptSnapshot("Invalid IDKS snapshot state".into()));
        }
        eng.window = window;
        eng.window_index = window_index;
        eng.window_count = window_count;
        eng.initialized = initialized;
        eng.samples = samples;
        eng.sample_window_index = sample_window_index;
        eng.radius_sq = radius_sq;
        eng.fmap_slot = fmap_slot;
        eng.sigma_phi = sigma_phi;
        Ok(eng)
    }
}

impl StreamingDetector for IdksEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.check_input(x)?;
        let d = self.input_shape;
        if !self.initialized {
            let idx = self.window_index;
            self.window[idx * d..(idx + 1) * d].copy_from_slice(x);
            self.window_index += 1;
            self.window_count += 1;
            if self.window_count == self.window_size {
                self.initialize();
            }
            return Ok(());
        }

        let write_pos = self.window_index;
        let wp_i64 = write_pos as i64;
        let np = self.num_partitions;
        let k = self.num_samples;
        let x_slots: Vec<i32> = (0..np).map(|p| self.slot_for_row(x, p)).collect();
        self.window[write_pos * d..(write_pos + 1) * d].copy_from_slice(x);

        for part in 0..np {
            let mut affected = false;
            for s in 0..k {
                if self.sample_window_index[part * k + s] == wp_i64 {
                    self.samples[(part * k + s) * d..(part * k + s + 1) * d].copy_from_slice(x);
                    affected = true;
                }
            }
            if affected {
                self.compute_radii(part);
                self.update_partition_map(part);
            } else {
                let fmap_idx = write_pos * np + part;
                let old_slot = self.fmap_slot[fmap_idx];
                if old_slot >= 0 {
                    self.sigma_phi[part * k + (old_slot as usize)] -= 1.0;
                }
                let new_slot = x_slots[part];
                self.fmap_slot[fmap_idx] = new_slot;
                if new_slot >= 0 {
                    self.sigma_phi[part * k + (new_slot as usize)] += 1.0;
                }
            }
        }
        self.window_index = (write_pos + 1) % self.window_size;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        self.check_input(x)?;
        if !self.initialized {
            return Ok(0.0);
        }
        let k = self.num_samples;
        let mut dot_sum = 0.0f64;
        for part in 0..self.num_partitions {
            let slot = self.slot_for_row(x, part);
            if slot >= 0 {
                dot_sum += self.sigma_phi[part * k + (slot as usize)];
            }
        }
        let denom = (self.num_partitions * self.window_size) as f64;
        Ok(-(dot_sum / denom))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "IdksEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyIdksEngine {
    pub(crate) inner: IdksEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyIdksEngine {
    #[new]
    #[pyo3(signature = (input_shape=1, window_size=100, num_partitions=50, num_samples=4, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        input_shape: usize,
        window_size: usize,
        num_partitions: usize,
        num_samples: usize,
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
            inner: IdksEngine::new_with_rng(
                input_shape,
                window_size,
                num_partitions,
                num_samples,
                rng,
            )?,
        })
    }

    #[getter]
    fn initialized(&self) -> bool {
        self.inner.initialized
    }

    #[getter]
    fn window_count(&self) -> usize {
        self.inner.window_count
    }

    #[getter]
    fn window_index(&self) -> usize {
        self.inner.window_index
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "IDKS")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "IDKS")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "IDKS")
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
            inner: IdksEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = IdksEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idks_discrimination_and_snapshot() {
        let mut eng = IdksEngine::new(3, 24, 15, 4, 42).unwrap();
        let mut rng = Mt19937::from_seed(7);
        for _ in 0..30 {
            let x = [
                rng.standard_normal() * 0.2,
                rng.standard_normal() * 0.2,
                rng.standard_normal() * 0.2,
            ];
            let s = eng.fit_score_partial(&x).unwrap();
            assert!(s.is_finite());
        }
        assert!(eng.initialized);
        let s_norm = eng.score_partial(&[0.0, 0.0, 0.0]).unwrap();
        let s_anom = eng.score_partial(&[10.0, -10.0, 10.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = IdksEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.1, 0.2, -0.1]).unwrap(),
            restored.score_partial(&[0.1, 0.2, -0.1]).unwrap()
        );
    }
}
