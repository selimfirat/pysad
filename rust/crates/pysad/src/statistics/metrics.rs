use crate::core::error::{KernelError, KernelResult};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::PyReadonlyArray1;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[inline]
pub fn exact_weighted_auroc(labels: &[u8], scores: &[f64], weights: &[f64]) -> KernelResult<f64> {
    let n = labels.len();
    if n == 0 {
        return Err(KernelError::InvalidArgument(
            "Only one class present in y_true. ROC AUC score is not defined in that case.".into(),
        ));
    }
    let mut has_pos = false;
    let mut has_neg = false;
    let mut items: Vec<(f64, u8, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let s = scores[i];
        if !s.is_finite() {
            return Err(KernelError::NonFiniteInput);
        }
        let lbl = labels[i];
        if lbl == 1 {
            has_pos = true;
        } else if lbl == 0 {
            has_neg = true;
        } else {
            return Err(KernelError::InvalidArgument("y_true must be 0 or 1.".into()));
        }
        items.push((s, lbl, weights[i]));
    }
    if !(has_pos && has_neg) {
        return Err(KernelError::InvalidArgument(
            "Only one class present in y_true. ROC AUC score is not defined in that case.".into(),
        ));
    }
    items.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut wins = 0.0f64;
    let mut cum_w0 = 0.0f64;
    let mut tot_w1 = 0.0f64;
    let mut idx = 0usize;
    while idx < n {
        let s = items[idx].0;
        let mut g0 = 0.0f64;
        let mut g1 = 0.0f64;
        while idx < n && items[idx].0 == s {
            if items[idx].1 == 0 {
                g0 += items[idx].2;
            } else {
                g1 += items[idx].2;
            }
            idx += 1;
        }
        wins += g1 * (cum_w0 + 0.5 * g0);
        cum_w0 += g0;
        tot_w1 += g1;
    }
    if cum_w0 == 0.0 || tot_w1 == 0.0 {
        return Err(KernelError::InvalidArgument(
            "Only one class present in weighted y_true.".into(),
        ));
    }
    Ok(wins / (cum_w0 * tot_w1))
}

#[derive(Debug, Clone)]
pub struct TimeDecayedAurocEngine {
    pub decay_factor: f64,
    labels: Vec<u8>,
    scores: Vec<f64>,
    has_pos: bool,
    has_neg: bool,
    last_pos_idx: usize,
    last_neg_idx: usize,
}

impl Default for TimeDecayedAurocEngine {
    fn default() -> Self {
        Self::new(0.99).unwrap()
    }
}

impl TimeDecayedAurocEngine {
    pub fn new(decay_factor: f64) -> KernelResult<Self> {
        if decay_factor <= 0.0 || decay_factor > 1.0 || decay_factor.is_nan() {
            return Err(KernelError::InvalidArgument(
                "decay_factor must be in (0, 1].".into(),
            ));
        }
        Ok(Self {
            decay_factor,
            labels: Vec::new(),
            scores: Vec::new(),
            has_pos: false,
            has_neg: false,
            last_pos_idx: 0,
            last_neg_idx: 0,
        })
    }

    #[inline]
    pub fn has_both_classes(&self) -> bool {
        self.has_pos && self.has_neg
    }

    #[inline]
    pub fn update(&mut self, y_true: i64, y_pred: f64) -> KernelResult<()> {
        let lbl = match y_true {
            0 => {
                self.has_neg = true;
                self.last_neg_idx = self.labels.len();
                0u8
            }
            1 => {
                self.has_pos = true;
                self.last_pos_idx = self.labels.len();
                1u8
            }
            _ => return Err(KernelError::InvalidArgument("y_true must be 0 or 1.".into())),
        };
        self.labels.push(lbl);
        self.scores.push(y_pred);
        Ok(())
    }

    pub fn update_batch(&mut self, y_true: &[i64], y_pred: &[f64]) -> KernelResult<()> {
        if y_true.len() != y_pred.len() {
            return Err(KernelError::ShapeMismatch(
                "y_true and y_pred must have the same length.".into(),
            ));
        }
        self.labels.reserve(y_true.len());
        self.scores.reserve(y_pred.len());
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            self.update(yt, yp)?;
        }
        Ok(())
    }

    pub fn get(&self) -> KernelResult<f64> {
        if !self.has_both_classes() {
            return Err(KernelError::InvalidArgument(
                "Only one class present in y_true. ROC AUC score is not defined in that case."
                    .into(),
            ));
        }
        let n = self.labels.len();
        let mut weights = Vec::with_capacity(n);
        if (self.decay_factor - 1.0).abs() == 0.0 {
            weights.resize(n, 1.0);
        } else {
            for (i, &lbl) in self.labels.iter().enumerate() {
                let last = if lbl == 1 {
                    self.last_pos_idx
                } else {
                    self.last_neg_idx
                };
                weights.push(self.decay_factor.powf((last - i) as f64));
            }
        }
        exact_weighted_auroc(&self.labels, &self.scores, &weights)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.decay_factor);
        w.write_bool(self.has_pos);
        w.write_bool(self.has_neg);
        w.write_usize(self.last_pos_idx);
        w.write_usize(self.last_neg_idx);
        w.write_bytes(&self.labels);
        w.write_vec_f64(&self.scores);
        w.finish(ModelTag::TimeDecayedAuroc)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::TimeDecayedAuroc)?;
        let decay_factor = r.read_f64()?;
        let has_pos = r.read_bool()?;
        let has_neg = r.read_bool()?;
        let last_pos_idx = r.read_usize()?;
        let last_neg_idx = r.read_usize()?;
        let labels = r.read_bytes(50_000_000)?;
        let scores = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            decay_factor,
            labels,
            scores,
            has_pos,
            has_neg,
            last_pos_idx,
            last_neg_idx,
        })
    }
}

#[derive(Debug, Clone)]
pub struct WindowedAurocEngine {
    pub window_size: usize,
    pub ignore_nonempty_last: bool,
    pub step: usize,
    pub num_windows: usize,
    valid_sum: f64,
    valid_count: usize,
    cur_labels: Vec<u8>,
    cur_scores: Vec<f64>,
    has_pos: bool,
    has_neg: bool,
}

impl Default for WindowedAurocEngine {
    fn default() -> Self {
        Self::new(100, true).unwrap()
    }
}

impl WindowedAurocEngine {
    pub fn new(window_size: usize, ignore_nonempty_last: bool) -> KernelResult<Self> {
        if window_size < 1 {
            return Err(KernelError::InvalidArgument(
                "window_size must be a positive integer.".into(),
            ));
        }
        Ok(Self {
            window_size,
            ignore_nonempty_last,
            step: 0,
            num_windows: 1,
            valid_sum: 0.0,
            valid_count: 0,
            cur_labels: Vec::with_capacity(window_size.min(4096)),
            cur_scores: Vec::with_capacity(window_size.min(4096)),
            has_pos: false,
            has_neg: false,
        })
    }

    fn complete_window(&mut self) -> KernelResult<()> {
        self.num_windows += 1;
        if self.has_pos && self.has_neg {
            let weights = vec![1.0f64; self.cur_labels.len()];
            let auc = exact_weighted_auroc(&self.cur_labels, &self.cur_scores, &weights)?;
            self.valid_sum += auc;
            self.valid_count += 1;
        }
        self.cur_labels.clear();
        self.cur_scores.clear();
        self.has_pos = false;
        self.has_neg = false;
        Ok(())
    }

    pub fn update(&mut self, y_true: i64, y_pred: f64) -> KernelResult<()> {
        let lbl = match y_true {
            0 => {
                self.has_neg = true;
                0u8
            }
            1 => {
                self.has_pos = true;
                1u8
            }
            _ => return Err(KernelError::InvalidArgument("y_true must be 0 or 1.".into())),
        };
        self.step += 1;
        self.cur_labels.push(lbl);
        self.cur_scores.push(y_pred);
        if self.step % self.window_size == 0 {
            self.complete_window()?;
        }
        Ok(())
    }

    pub fn update_batch(&mut self, y_true: &[i64], y_pred: &[f64]) -> KernelResult<()> {
        if y_true.len() != y_pred.len() {
            return Err(KernelError::ShapeMismatch(
                "y_true and y_pred must have the same length.".into(),
            ));
        }
        for (&yt, &yp) in y_true.iter().zip(y_pred.iter()) {
            self.update(yt, yp)?;
        }
        Ok(())
    }

    pub fn get(&self) -> KernelResult<Option<f64>> {
        let cur_valid = self.has_pos && self.has_neg;
        if self.num_windows == 1 {
            if cur_valid {
                let weights = vec![1.0f64; self.cur_labels.len()];
                Ok(Some(exact_weighted_auroc(
                    &self.cur_labels,
                    &self.cur_scores,
                    &weights,
                )?))
            } else {
                Ok(None)
            }
        } else if !self.ignore_nonempty_last && self.step % self.window_size != 0 {
            if cur_valid {
                let weights = vec![1.0f64; self.cur_labels.len()];
                let last = exact_weighted_auroc(&self.cur_labels, &self.cur_scores, &weights)?;
                Ok(Some((last + self.valid_sum) / ((self.valid_count + 1) as f64)))
            } else if self.valid_count > 0 {
                Ok(Some(self.valid_sum / (self.valid_count as f64)))
            } else {
                Ok(None)
            }
        } else if self.valid_count > 0 {
            Ok(Some(self.valid_sum / (self.valid_count as f64)))
        } else {
            Ok(None)
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.window_size);
        w.write_bool(self.ignore_nonempty_last);
        w.write_usize(self.step);
        w.write_usize(self.num_windows);
        w.write_f64(self.valid_sum);
        w.write_usize(self.valid_count);
        w.write_bool(self.has_pos);
        w.write_bool(self.has_neg);
        w.write_bytes(&self.cur_labels);
        w.write_vec_f64(&self.cur_scores);
        w.finish(ModelTag::WindowedAuroc)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::WindowedAuroc)?;
        let window_size = r.read_usize()?;
        let ignore_nonempty_last = r.read_bool()?;
        let step = r.read_usize()?;
        let num_windows = r.read_usize()?;
        let valid_sum = r.read_f64()?;
        let valid_count = r.read_usize()?;
        let has_pos = r.read_bool()?;
        let has_neg = r.read_bool()?;
        let cur_labels = r.read_bytes(50_000_000)?;
        let cur_scores = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        Ok(Self {
            window_size,
            ignore_nonempty_last,
            step,
            num_windows,
            valid_sum,
            valid_count,
            cur_labels,
            cur_scores,
            has_pos,
            has_neg,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "TimeDecayedAurocEngine", module = "pysad_kernels")]
pub struct PyTimeDecayedAurocEngine {
    pub inner: TimeDecayedAurocEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyTimeDecayedAurocEngine {
    #[new]
    #[pyo3(signature = (decay_factor=0.99))]
    fn new(decay_factor: f64) -> PyResult<Self> {
        Ok(Self {
            inner: TimeDecayedAurocEngine::new(decay_factor)?,
        })
    }

    fn update(&mut self, y_true: i64, y_pred: f64) -> PyResult<()> {
        self.inner.update(y_true, y_pred).map_err(Into::into)
    }

    fn update_batch(
        &mut self,
        py: Python<'_>,
        y_true: PyReadonlyArray1<'_, i64>,
        y_pred: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        let yt_vec: Vec<i64> = y_true.as_array().iter().copied().collect();
        let yp_vec: Vec<f64> = y_pred.as_array().iter().copied().collect();
        py.detach(|| self.inner.update_batch(&yt_vec, &yp_vec))
            .map_err(Into::into)
    }

    fn has_both_classes(&self) -> bool {
        self.inner.has_both_classes()
    }

    fn get(&self) -> PyResult<f64> {
        self.inner.get().map_err(Into::into)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: TimeDecayedAurocEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = TimeDecayedAurocEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "WindowedAurocEngine", module = "pysad_kernels")]
pub struct PyWindowedAurocEngine {
    pub inner: WindowedAurocEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyWindowedAurocEngine {
    #[new]
    #[pyo3(signature = (window_size=100, ignore_nonempty_last=true))]
    fn new(window_size: usize, ignore_nonempty_last: bool) -> PyResult<Self> {
        Ok(Self {
            inner: WindowedAurocEngine::new(window_size, ignore_nonempty_last)?,
        })
    }

    fn update(&mut self, y_true: i64, y_pred: f64) -> PyResult<()> {
        self.inner.update(y_true, y_pred).map_err(Into::into)
    }

    fn update_batch(
        &mut self,
        py: Python<'_>,
        y_true: PyReadonlyArray1<'_, i64>,
        y_pred: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        let yt_vec: Vec<i64> = y_true.as_array().iter().copied().collect();
        let yp_vec: Vec<f64> = y_pred.as_array().iter().copied().collect();
        py.detach(|| self.inner.update_batch(&yt_vec, &yp_vec))
            .map_err(Into::into)
    }

    fn get(&self) -> PyResult<Option<f64>> {
        self.inner.get().map_err(Into::into)
    }

    #[getter]
    fn step(&self) -> usize {
        self.inner.step
    }

    #[getter]
    fn num_windows(&self) -> usize {
        self.inner.num_windows
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: WindowedAurocEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = WindowedAurocEngine::from_bytes(state)?;
        Ok(())
    }
}
