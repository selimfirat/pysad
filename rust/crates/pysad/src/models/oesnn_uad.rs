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

#[derive(Debug, Clone)]
pub struct OesnnUadEngine {
    pub window_size: usize,
    pub num_input_neurons: usize,
    pub num_output_neurons: usize,
    pub sim: f64,
    pub mod_factor: f64,
    pub c: f64,
    pub xi: f64,
    pub epsilon: f64,
    gamma: f64,
    powers: Vec<f64>,
    centers: Vec<f64>,
    pub count: usize,
    window: Vec<f64>,
    position: usize,
    errors: Vec<f64>,
    normal: Vec<bool>,
    error_position: usize,
    pub num_neurons: usize,
    weights: Vec<f64>,
    outputs: Vec<f64>,
    update_times: Vec<f64>,
    update_counts: Vec<i64>,
    rng: Mt19937,
}

impl Default for OesnnUadEngine {
    fn default() -> Self {
        Self::new(100, 10, 50, 0.17, 0.6, 0.6, 0.9, 4.0, 0).expect("default OeSNNUAD config is valid")
    }
}

impl OesnnUadEngine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        window_size: usize,
        num_input_neurons: usize,
        num_output_neurons: usize,
        sim: f64,
        mod_factor: f64,
        c: f64,
        xi: f64,
        epsilon: f64,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::new_with_rng(
            window_size,
            num_input_neurons,
            num_output_neurons,
            sim,
            mod_factor,
            c,
            xi,
            epsilon,
            Mt19937::from_seed(seed),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_rng(
        window_size: usize,
        num_input_neurons: usize,
        num_output_neurons: usize,
        sim: f64,
        mod_factor: f64,
        c: f64,
        xi: f64,
        epsilon: f64,
        rng: Mt19937,
    ) -> KernelResult<Self> {
        if window_size < 2 {
            return Err(KernelError::InvalidArgument(
                "window_size must be at least 2.".into(),
            ));
        }
        if num_input_neurons < 3 {
            return Err(KernelError::InvalidArgument(
                "num_input_neurons must be at least 3.".into(),
            ));
        }
        if num_output_neurons < 1 {
            return Err(KernelError::InvalidArgument(
                "num_output_neurons must be at least 1.".into(),
            ));
        }
        if !sim.is_finite() {
            return Err(KernelError::InvalidArgument("sim must be finite.".into()));
        }
        if !mod_factor.is_finite() || !(0.0 < mod_factor && mod_factor < 1.0) {
            return Err(KernelError::InvalidArgument(format!(
                "mod must be in (0, 1), got {mod_factor}."
            )));
        }
        if !c.is_finite() || !(0.0 < c && c <= 1.0) {
            return Err(KernelError::InvalidArgument(format!(
                "c must be in (0, 1], got {c}."
            )));
        }
        if !xi.is_finite() || !(0.0..=1.0).contains(&xi) {
            return Err(KernelError::InvalidArgument(format!(
                "xi must be in [0, 1], got {xi}."
            )));
        }
        if !epsilon.is_finite() {
            return Err(KernelError::InvalidArgument(
                "epsilon must be finite.".into(),
            ));
        }

        let gamma =
            c * (1.0 - mod_factor.powf((2 * num_input_neurons) as f64)) / (1.0 - mod_factor * mod_factor);
        let powers: Vec<f64> = (0..num_input_neurons)
            .map(|j| mod_factor.powi(j as i32))
            .collect();
        let centers: Vec<f64> = (0..num_input_neurons)
            .map(|j| (2.0 * j as f64 - 3.0) / (2.0 * (num_input_neurons as f64 - 2.0)))
            .collect();

        Ok(Self {
            window_size,
            num_input_neurons,
            num_output_neurons,
            sim,
            mod_factor,
            c,
            xi,
            epsilon,
            gamma,
            powers,
            centers,
            count: 0,
            window: vec![0.0; window_size],
            position: 0,
            errors: vec![0.0; window_size - 1],
            normal: vec![false; window_size - 1],
            error_position: 0,
            num_neurons: 0,
            weights: vec![0.0; num_output_neurons * num_input_neurons],
            outputs: vec![0.0; num_output_neurons],
            update_times: vec![0.0; num_output_neurons],
            update_counts: vec![0; num_output_neurons],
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

    fn window_mean_std(&self) -> (f64, f64) {
        let n = self.window_size as f64;
        let mean = self.window.iter().sum::<f64>() / n;
        let var = self
            .window
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        (mean, var.sqrt())
    }

    fn encode(&self, x: f64, override_pos: Option<usize>) -> (Vec<f64>, Vec<usize>) {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for (idx, &val) in self.window.iter().enumerate() {
            let v = if override_pos == Some(idx) { x } else { val };
            if v < low {
                low = v;
            }
            if v > high {
                high = v;
            }
        }
        let scale = high - low;
        let position = if scale > 0.0 { (x - low) / scale } else { 0.0 };

        let ni = self.num_input_neurons;
        let mut firing: Vec<usize> = (0..ni).collect();
        firing.sort_by(|&a, &b| {
            let da = (position - self.centers[a]).abs();
            let db = (position - self.centers[b]).abs();
            da.total_cmp(&db)
        });

        let mut weights = vec![0.0; ni];
        for (order, &neuron_idx) in firing.iter().enumerate() {
            weights[neuron_idx] = self.powers[order];
        }
        (weights, firing)
    }

    fn predict(&self, firing: &[usize]) -> (Option<usize>, usize) {
        let n = self.num_neurons;
        let ni = self.num_input_neurons;
        let mut potentials = vec![0.0; n];
        let mut first_fired: Option<usize> = None;

        for (order, &input_idx) in firing.iter().enumerate() {
            let p_pow = self.powers[order];
            let mut any_fired = false;
            for (i, pot) in potentials.iter_mut().enumerate() {
                let val = *pot + self.weights[i * ni + input_idx] * p_pow;
                *pot = val;
                if val > self.gamma {
                    any_fired = true;
                }
            }
            if first_fired.is_none() && any_fired {
                let mut best_i = 0usize;
                let mut best_v = potentials[0];
                for (i, &v) in potentials.iter().enumerate().skip(1) {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                first_fired = Some(best_i);
            }
        }

        let mut largest = 0usize;
        let mut best_v = potentials[0];
        for (i, &v) in potentials.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                largest = i;
            }
        }
        (first_fired, largest)
    }

    fn normal_error_stats(&self) -> (usize, f64, f64) {
        let mut count = 0usize;
        let mut sum = 0.0f64;
        for (&err, &is_norm) in self.errors.iter().zip(self.normal.iter()) {
            if is_norm {
                count += 1;
                sum += err;
            }
        }
        if count == 0 {
            return (0, 0.0, 0.0);
        }
        let mean = sum / count as f64;
        let mut sq = 0.0f64;
        for (&err, &is_norm) in self.errors.iter().zip(self.normal.iter()) {
            if is_norm {
                let d = err - mean;
                sq += d * d;
            }
        }
        (count, mean, (sq / count as f64).sqrt())
    }

    pub fn fit_scalar(&mut self, x: f64) -> KernelResult<()> {
        if x.is_nan() {
            return Err(KernelError::NanInput("OeSNNUAD does not accept NaN inputs"));
        }
        self.count += 1;
        self.window[self.position] = x;
        self.position = (self.position + 1) % self.window_size;
        if self.count < self.window_size {
            return Ok(());
        }

        let (mean, std) = self.window_mean_std();
        if self.count == self.window_size {
            for i in 0..(self.window_size - 1) {
                let pred = mean + std * self.rng.standard_normal();
                self.errors[i] = (self.window[i + 1] - pred).abs();
                self.normal[i] = true;
            }
            return Ok(());
        }

        let (cand_weights, firing) = self.encode(x, None);
        let fired = if self.num_neurons > 0 {
            self.predict(&firing).0
        } else {
            None
        };
        let (error, anomaly) = match fired {
            None => (f64::INFINITY, true),
            Some(idx) => {
                let err = (x - self.outputs[idx]).abs();
                let (ncount, nmean, nstd) = self.normal_error_stats();
                let is_anom = ncount > 0 && (err - nmean) > self.epsilon * nstd;
                (err, is_anom)
            }
        };

        self.errors[self.error_position] = error;
        self.normal[self.error_position] = !anomaly;
        self.error_position = (self.error_position + 1) % (self.window_size - 1);

        let mut output = mean + std * self.rng.standard_normal();
        if !anomaly {
            output += (x - output) * self.xi;
        }

        let n = self.num_neurons;
        let ni = self.num_input_neurons;
        if n > 0 {
            let mut min_idx = 0usize;
            let mut min_dist = sq_dist_f64(&self.weights[0..ni], &cand_weights).sqrt();
            for i in 1..n {
                let d = sq_dist_f64(&self.weights[i * ni..(i + 1) * ni], &cand_weights).sqrt();
                if d < min_dist {
                    min_dist = d;
                    min_idx = i;
                }
            }
            if min_dist <= self.sim {
                let m = self.update_counts[min_idx] as f64;
                let inv = 1.0 / (m + 1.0);
                let dst = &mut self.weights[min_idx * ni..(min_idx + 1) * ni];
                for (w, &cw) in dst.iter_mut().zip(cand_weights.iter()) {
                    *w = (cw + m * *w) * inv;
                }
                self.outputs[min_idx] = (output + m * self.outputs[min_idx]) * inv;
                self.update_times[min_idx] = (self.count as f64 + m * self.update_times[min_idx]) * inv;
                self.update_counts[min_idx] += 1;
                return Ok(());
            }
        }

        let slot = if n < self.num_output_neurons {
            self.num_neurons += 1;
            n
        } else {
            let mut oldest = 0usize;
            let mut oldest_t = self.update_times[0];
            for (i, &t) in self.update_times.iter().enumerate().skip(1) {
                if t < oldest_t {
                    oldest_t = t;
                    oldest = i;
                }
            }
            oldest
        };

        self.weights[slot * ni..(slot + 1) * ni].copy_from_slice(&cand_weights);
        self.outputs[slot] = output;
        self.update_times[slot] = self.count as f64;
        self.update_counts[slot] = 1;
        Ok(())
    }

    pub fn score_scalar(&self, x: f64) -> KernelResult<f64> {
        if x.is_nan() {
            return Err(KernelError::NanInput("OeSNNUAD does not accept NaN inputs"));
        }
        if self.count < self.window_size || self.num_neurons == 0 {
            return Ok(0.0);
        }
        let (_, firing) = self.encode(x, Some(self.position));
        let (fired, largest) = self.predict(&firing);
        let chosen = fired.unwrap_or(largest);
        let error = (x - self.outputs[chosen]).abs();
        let (ncount, nmean, nstd) = self.normal_error_stats();
        if ncount == 0 || nstd <= 0.0 {
            return Ok(0.0);
        }
        Ok((error - nmean) / nstd)
    }

    #[inline]
    pub fn fit_score_scalar(&mut self, x: f64) -> KernelResult<f64> {
        let score = self.score_scalar(x)?;
        self.fit_scalar(x)?;
        Ok(score)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_usize(self.num_input_neurons);
        w.write_usize(self.num_output_neurons);
        w.write_f64(self.sim);
        w.write_f64(self.mod_factor);
        w.write_f64(self.c);
        w.write_f64(self.xi);
        w.write_f64(self.epsilon);
        w.write_usize(self.count);
        w.write_usize(self.position);
        w.write_usize(self.error_position);
        w.write_usize(self.num_neurons);
        w.write_vec_f64(&self.window);
        w.write_vec_f64(&self.errors);
        let norm_u8: Vec<u8> = self.normal.iter().map(|&b| u8::from(b)).collect();
        w.write_bytes(&norm_u8);
        w.write_vec_f64(&self.weights);
        w.write_vec_f64(&self.outputs);
        w.write_vec_f64(&self.update_times);
        w.write_vec_i64(&self.update_counts);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::OesnnUad)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::OesnnUad)?;
        let window_size = r.read_usize()?;
        let num_input_neurons = r.read_usize()?;
        let num_output_neurons = r.read_usize()?;
        let sim = r.read_f64()?;
        let mod_factor = r.read_f64()?;
        let c = r.read_f64()?;
        let xi = r.read_f64()?;
        let epsilon = r.read_f64()?;
        let count = r.read_usize()?;
        let position = r.read_usize()?;
        let error_position = r.read_usize()?;
        let num_neurons = r.read_usize()?;
        let window = r.read_vec_f64(1_000_000)?;
        let errors = r.read_vec_f64(1_000_000)?;
        let norm_bytes = r.read_bytes(1_000_000)?;
        let normal: Vec<bool> = norm_bytes.into_iter().map(|b| b != 0).collect();
        let weights = r.read_vec_f64(10_000_000)?;
        let outputs = r.read_vec_f64(1_000_000)?;
        let update_times = r.read_vec_f64(1_000_000)?;
        let update_counts = r.read_vec_i64(1_000_000)?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;

        let mut eng = Self::new_with_rng(
            window_size,
            num_input_neurons,
            num_output_neurons,
            sim,
            mod_factor,
            c,
            xi,
            epsilon,
            rng,
        )?;
        if window.len() != eng.window_size
            || errors.len() != eng.window_size - 1
            || normal.len() != eng.window_size - 1
            || position >= eng.window_size
            || error_position >= eng.window_size - 1
            || num_neurons > eng.num_output_neurons
            || weights.len() != eng.num_output_neurons * eng.num_input_neurons
            || outputs.len() != eng.num_output_neurons
            || update_times.len() != eng.num_output_neurons
            || update_counts.len() != eng.num_output_neurons
        {
            return Err(KernelError::CorruptSnapshot(
                "Invalid OeSNNUAD snapshot state".into(),
            ));
        }
        eng.count = count;
        eng.position = position;
        eng.error_position = error_position;
        eng.num_neurons = num_neurons;
        eng.window = window;
        eng.errors = errors;
        eng.normal = normal;
        eng.weights = weights;
        eng.outputs = outputs;
        eng.update_times = update_times;
        eng.update_counts = update_counts;
        Ok(eng)
    }
}

impl StreamingDetector for OesnnUadEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "OeSNNUAD expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_scalar(x[0])
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "OeSNNUAD expects 1 feature, got {}",
                x.len()
            )));
        }
        self.score_scalar(x[0])
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != 1 {
            return Err(KernelError::ShapeMismatch(format!(
                "OeSNNUAD expects 1 feature, got {}",
                x.len()
            )));
        }
        self.fit_score_scalar(x[0])
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "OesnnUadEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyOesnnUadEngine {
    pub(crate) inner: OesnnUadEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyOesnnUadEngine {
    #[new]
    #[pyo3(signature = (window_size=100, num_input_neurons=10, num_output_neurons=50, sim=0.17, mod_factor=0.6, c=0.6, xi=0.9, epsilon=4.0, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        window_size: usize,
        num_input_neurons: usize,
        num_output_neurons: usize,
        sim: f64,
        mod_factor: f64,
        c: f64,
        xi: f64,
        epsilon: f64,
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
            inner: OesnnUadEngine::new_with_rng(
                window_size,
                num_input_neurons,
                num_output_neurons,
                sim,
                mod_factor,
                c,
                xi,
                epsilon,
                rng,
            )?,
        })
    }

    #[getter]
    fn count(&self) -> usize {
        self.inner.count
    }

    #[getter]
    fn num_neurons(&self) -> usize {
        self.inner.num_neurons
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

    fn fit_scalar(&mut self, value: f64) -> PyResult<()> {
        Ok(self.inner.fit_scalar(value)?)
    }

    fn score_scalar(&self, value: f64) -> PyResult<f64> {
        Ok(self.inner.score_scalar(value)?)
    }

    fn fit_score_scalar(&mut self, value: f64) -> PyResult<f64> {
        Ok(self.inner.fit_score_scalar(value)?)
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "OeSNNUAD")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "OeSNNUAD")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "OeSNNUAD")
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
            inner: OesnnUadEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = OesnnUadEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oesnn_uad_discrimination_and_snapshot() {
        let mut eng = OesnnUadEngine::new(20, 5, 10, 0.17, 0.6, 0.6, 0.9, 4.0, 42).unwrap();
        let mut rng = Mt19937::from_seed(7);
        for _ in 0..35 {
            let s = eng.fit_score_partial(&[rng.standard_normal() * 0.2]).unwrap();
            assert!(s.is_finite());
        }
        let s_norm = eng.score_scalar(0.0).unwrap();
        let s_anom = eng.score_scalar(10.0).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = OesnnUadEngine::from_bytes(&snap).unwrap();
        assert_eq!(eng.score_scalar(1.5).unwrap(), restored.score_scalar(1.5).unwrap());
    }
}
