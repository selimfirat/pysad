use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct GngaEngine {
    pub k: usize,
    pub max_age: i64,
    pub max_neurons: usize,
    capacity: usize,
    max_window: usize,
    pub dim: usize,
    positions: Vec<f64>,
    active: Vec<bool>,
    buffer: VecDeque<usize>,
    errors: Vec<f64>,
    log_relevance: Vec<f64>,
    ages: Vec<i64>,
    wins: Vec<i64>,
    pub time: i64,
    pub last_creation: i64,
    pub threshold_updates: usize,
    pub threshold: f64,
    pub window_size: i64,
    pub rng: Mt19937,
}

impl Default for GngaEngine {
    fn default() -> Self {
        Self::new(10, 10, 100, 0).expect("default GNGA config is valid")
    }
}

#[inline]
fn logaddexp(a: f64, b: f64) -> f64 {
    if a == b {
        a + std::f64::consts::LN_2
    } else if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

impl GngaEngine {
    pub fn new(k: usize, max_age: i64, max_neurons: usize, seed: u32) -> KernelResult<Self> {
        Self::new_with_rng(k, max_age, max_neurons, Mt19937::from_seed(seed))
    }

    pub fn new_with_rng(
        k: usize,
        max_age: i64,
        max_neurons: usize,
        rng: Mt19937,
    ) -> KernelResult<Self> {
        if max_neurons < 2 {
            return Err(KernelError::InvalidArgument(
                "max_neurons must be at least two.".into(),
            ));
        }
        if k < 1 {
            return Err(KernelError::InvalidArgument(
                "k must be at least one.".into(),
            ));
        }
        let capacity = 2 * max_neurons;
        let max_window = (max_neurons / 10 + 1) * 10;
        let neg_win = -(max_window as i64);
        Ok(Self {
            k,
            max_age,
            max_neurons,
            capacity,
            max_window,
            dim: 0,
            positions: Vec::new(),
            active: vec![false; capacity],
            buffer: VecDeque::new(),
            errors: vec![0.0; capacity],
            log_relevance: vec![0.0; capacity],
            ages: vec![-1; capacity * capacity],
            wins: vec![neg_win; capacity * max_window],
            time: 0,
            last_creation: 0,
            threshold_updates: 1,
            threshold: 0.0,
            window_size: 10,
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

    pub fn num_neurons(&self) -> usize {
        self.active.iter().filter(|&&b| b).count()
    }

    pub fn active_neurons_flat(&self) -> Vec<f64> {
        if self.dim == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(self.num_neurons() * self.dim);
        for (slot, &is_active) in self.active.iter().enumerate() {
            if is_active {
                let start = slot * self.dim;
                out.extend_from_slice(&self.positions[start..start + self.dim]);
            }
        }
        out
    }

    fn check_input(&self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch(
                "GNGA input must have at least 1 feature".into(),
            ));
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::NanInput("GNGA does not accept NaN inputs"));
        }
        if self.dim > 0 && x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "GNGA expected {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        Ok(())
    }

    fn add_prototype(&mut self, x: &[f64]) -> usize {
        let mut occupied = self.active.clone();
        for &b in &self.buffer {
            occupied[b] = true;
        }
        let slot = occupied
            .iter()
            .position(|&o| !o)
            .expect("capacity 2 * max_neurons always leaves a free slot");
        let d = self.dim;
        self.positions[slot * d..(slot + 1) * d].copy_from_slice(x);
        self.active[slot] = true;
        self.errors[slot] = 0.0;
        self.log_relevance[slot] = 0.0;
        let neg_win = -(self.max_window as i64);
        self.wins[slot * self.max_window..(slot + 1) * self.max_window].fill(neg_win);
        let cap = self.capacity;
        self.ages[slot * cap..(slot + 1) * cap].fill(-1);
        for row in self.ages.chunks_exact_mut(cap) {
            row[slot] = -1;
        }
        slot
    }

    fn discard_slot(&mut self, slot: usize) {
        let cap = self.capacity;
        self.active[slot] = false;
        self.ages[slot * cap..(slot + 1) * cap].fill(-1);
        for row in self.ages.chunks_exact_mut(cap) {
            row[slot] = -1;
        }
    }

    fn active_slots(&self) -> Vec<usize> {
        self.active
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| if a { Some(i) } else { None })
            .collect()
    }

    fn sq_dist(&self, slot: usize, x: &[f64]) -> f64 {
        let d = self.dim;
        let pos = &self.positions[slot * d..(slot + 1) * d];
        let mut sum = 0.0f64;
        for (&p, &xv) in pos.iter().zip(x.iter()) {
            let diff = p - xv;
            sum += diff * diff;
        }
        sum
    }

    fn remove_phase(&mut self, x: &[f64], distance: f64, counts: &mut [i64]) {
        let rate = 1.0 / ((1 + self.threshold_updates) as f64);
        if !self.buffer.is_empty() {
            let mut best_pos = 0usize;
            let mut min_sq = f64::INFINITY;
            for (pos, &slot) in self.buffer.iter().enumerate() {
                let sq = self.sq_dist(slot, x);
                if sq < min_sq {
                    min_sq = sq;
                    best_pos = pos;
                }
            }
            let nearest = self.buffer[best_pos];
            let col = (self.time as usize) % self.max_window;
            self.wins[nearest * self.max_window + col] = self.time;
            counts[nearest] += 1;
            self.errors[nearest] += min_sq;
            self.log_relevance[nearest] = logaddexp(
                self.log_relevance[nearest],
                distance.max(f64::MIN_POSITIVE).ln(),
            );
            if min_sq < distance && -self.log_relevance[nearest] > self.threshold {
                self.threshold += rate * (-self.log_relevance[nearest] - self.threshold);
                self.threshold_updates += 1;
            }
            let zero_buf = self.buffer.iter().filter(|&&s| counts[s] == 0).count();
            if zero_buf > self.k {
                self.buffer.pop_front();
            }
        }

        let active = self.active_slots();
        if active.is_empty() {
            return;
        }
        let mut candidate = active[0];
        let mut min_rel = self.log_relevance[candidate];
        for &slot in active.iter().skip(1) {
            if self.log_relevance[slot] < min_rel {
                min_rel = self.log_relevance[slot];
                candidate = slot;
            }
        }
        let survival = -min_rel;
        let zero_active = active.iter().filter(|&&s| counts[s] == 0).count();
        if zero_active > self.k && survival <= self.threshold {
            self.threshold += rate * (survival - self.threshold);
            self.threshold_updates += 1;
        }
        if survival <= self.threshold {
            return;
        }

        let remaining: Vec<usize> = active.into_iter().filter(|&s| s != candidate).collect();
        let cap = self.capacity;
        let mut linked = Vec::with_capacity(remaining.len());
        let mut linked_count = 0usize;
        for &r1 in &remaining {
            let has_edge = remaining
                .iter()
                .any(|&r2| self.ages[r1 * cap + r2] >= 0);
            if has_edge {
                linked_count += 1;
            }
            linked.push(has_edge);
        }
        if linked_count < 2 {
            return;
        }
        if self.buffer.len() == self.max_neurons {
            self.buffer.pop_front();
        }
        self.buffer.push_back(candidate);
        self.discard_slot(candidate);
        for (&slot, &is_linked) in remaining.iter().zip(linked.iter()) {
            if !is_linked {
                self.discard_slot(slot);
            }
        }
    }

    fn create_phase(&mut self, counts: &[i64]) {
        let active = self.active_slots();
        if active.len() >= self.max_neurons {
            return;
        }
        let mut active_counts: Vec<i64> = active.iter().map(|&s| counts[s]).collect();
        active_counts.sort_unstable();
        let start = active_counts.len().saturating_sub(self.k);
        let top = &active_counts[start..];
        let top_mean = (top.iter().sum::<i64>() as f64) / (top.len() as f64);
        let probability = top_mean / (self.window_size as f64)
            - 1.0 / ((self.time - self.last_creation) as f64);
        if self.rng.next_f64() >= probability {
            return;
        }

        let mut parent = active[0];
        let mut max_err = self.errors[parent];
        for &slot in active.iter().skip(1) {
            if self.errors[slot] > max_err {
                max_err = self.errors[slot];
                parent = slot;
            }
        }
        let cap = self.capacity;
        let mut neighbor = None;
        let mut nbr_max_err = f64::NEG_INFINITY;
        for j in 0..cap {
            if self.ages[parent * cap + j] >= 0 {
                let err = self.errors[j];
                if neighbor.is_none() || err > nbr_max_err {
                    nbr_max_err = err;
                    neighbor = Some(j);
                }
            }
        }
        let Some(nbr) = neighbor else {
            return;
        };
        let d = self.dim;
        let mut mid = vec![0.0f64; d];
        for (dst, (&p, &q)) in mid
            .iter_mut()
            .zip(self.positions[parent * d..(parent + 1) * d].iter().zip(self.positions[nbr * d..(nbr + 1) * d].iter()))
        {
            *dst = 0.5 * p + 0.5 * q;
        }
        let slot = self.add_prototype(&mid);
        self.errors[slot] = 0.5 * self.errors[parent];
        self.ages[parent * cap + nbr] = -1;
        self.ages[nbr * cap + parent] = -1;
        self.ages[parent * cap + slot] = 0;
        self.ages[slot * cap + parent] = 0;
        self.ages[nbr * cap + slot] = 0;
        self.ages[slot * cap + nbr] = 0;
        self.last_creation = self.time;
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.k);
        w.write_i64(self.max_age);
        w.write_usize(self.max_neurons);
        w.write_usize(self.dim);
        w.write_vec_f64(&self.positions);
        w.write_usize(self.active.len());
        for &a in &self.active {
            w.write_bool(a);
        }
        w.write_usize(self.buffer.len());
        for &b in &self.buffer {
            w.write_usize(b);
        }
        w.write_vec_f64(&self.errors);
        w.write_vec_f64(&self.log_relevance);
        w.write_vec_i64(&self.ages);
        w.write_vec_i64(&self.wins);
        w.write_i64(self.time);
        w.write_i64(self.last_creation);
        w.write_usize(self.threshold_updates);
        w.write_f64(self.threshold);
        w.write_i64(self.window_size);
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::Gnga)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Gnga)?;
        let k = r.read_usize()?;
        let max_age = r.read_i64()?;
        let max_neurons = r.read_usize()?;
        let dim = r.read_usize()?;
        let positions = r.read_vec_f64(50_000_000)?;
        let active_len = r.read_usize()?;
        if active_len > 1_000_000 {
            return Err(KernelError::CorruptSnapshot("GNGA active_len overflow".into()));
        }
        let mut active = Vec::with_capacity(active_len);
        for _ in 0..active_len {
            active.push(r.read_bool()?);
        }
        let buf_len = r.read_usize()?;
        if buf_len > active_len {
            return Err(KernelError::CorruptSnapshot("GNGA buffer overflow".into()));
        }
        let mut buffer = VecDeque::with_capacity(buf_len);
        for _ in 0..buf_len {
            buffer.push_back(r.read_usize()?);
        }
        let errors = r.read_vec_f64(1_000_000)?;
        let log_relevance = r.read_vec_f64(1_000_000)?;
        let ages = r.read_vec_i64(50_000_000)?;
        let wins = r.read_vec_i64(50_000_000)?;
        let time = r.read_i64()?;
        let last_creation = r.read_i64()?;
        let threshold_updates = r.read_usize()?;
        let threshold = r.read_f64()?;
        let window_size = r.read_i64()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;

        let mut eng = Self::new_with_rng(k, max_age, max_neurons, rng)?;
        if active.len() != eng.capacity
            || errors.len() != eng.capacity
            || log_relevance.len() != eng.capacity
            || ages.len() != eng.capacity * eng.capacity
            || wins.len() != eng.capacity * eng.max_window
            || (dim == 0 && !positions.is_empty())
            || (dim > 0 && positions.len() != eng.capacity * dim)
            || buffer.iter().any(|&b| b >= eng.capacity)
        {
            return Err(KernelError::CorruptSnapshot("Invalid GNGA snapshot state".into()));
        }
        eng.dim = dim;
        eng.positions = positions;
        eng.active = active;
        eng.buffer = buffer;
        eng.errors = errors;
        eng.log_relevance = log_relevance;
        eng.ages = ages;
        eng.wins = wins;
        eng.time = time;
        eng.last_creation = last_creation;
        eng.threshold_updates = threshold_updates;
        eng.threshold = threshold;
        eng.window_size = window_size;
        Ok(eng)
    }
}

impl StreamingDetector for GngaEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.check_input(x)?;
        self.time += 1;
        if self.dim == 0 {
            self.dim = x.len();
            self.positions = vec![0.0; self.capacity * self.dim];
            self.threshold = 1.0 - self.rng.next_f64();
        }
        if self.num_neurons() < 2 {
            let slot = self.add_prototype(x);
            if self.num_neurons() == 2 {
                let cap = self.capacity;
                self.ages[slot] = 0;
                self.ages[slot * cap] = 0;
            }
            return Ok(());
        }

        let active = self.active_slots();
        let m = active.len();
        if (m as i64) >= self.window_size {
            self.window_size += 10;
        }
        let d = self.dim;
        let mut diffs = vec![0.0f64; m * d];
        let mut sq = vec![0.0f64; m];
        for (pos, &slot) in active.iter().enumerate() {
            let src = &self.positions[slot * d..(slot + 1) * d];
            let mut s = 0.0f64;
            for (df_slot, (&sv, &xv)) in diffs[pos * d..(pos + 1) * d]
                .iter_mut()
                .zip(src.iter().zip(x.iter()))
            {
                let df = sv - xv;
                *df_slot = df;
                s += df * df;
            }
            sq[pos] = s;
        }

        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| sq[a].total_cmp(&sq[b]).then(a.cmp(&b)));
        let winner_pos = order[0];
        let winner = active[winner_pos];
        let second = active[order[1]];

        self.errors[winner] += sq[winner_pos];
        self.log_relevance[winner] = logaddexp(
            self.log_relevance[winner],
            sq[order[1]].max(f64::MIN_POSITIVE).ln(),
        );
        let column = (self.time as usize) % self.max_window;
        let neg_win = -(self.max_window as i64);
        for slot in 0..self.capacity {
            self.wins[slot * self.max_window + column] = neg_win;
        }
        self.wins[winner * self.max_window + column] = self.time;

        let mut err_order: Vec<usize> = (0..m).collect();
        err_order.sort_by(|&a, &b| {
            (-self.errors[active[a]])
                .total_cmp(&(-self.errors[active[b]]))
                .then(a.cmp(&b))
        });
        let mut rates = vec![0.0f64; m];
        for (rank, &pos) in err_order.iter().enumerate() {
            rates[pos] = 1.0 / ((2 + rank) as f64);
        }
        let winner_rate = rates[winner_pos];
        let cap = self.capacity;

        let mut neighbors = Vec::with_capacity(m);
        for (pos, &slot) in active.iter().enumerate() {
            let is_nbr = self.ages[winner * cap + slot] >= 0;
            neighbors.push(is_nbr);
            if is_nbr || slot == winner {
                let lr = winner_rate.min(rates[pos]);
                let dst = &mut self.positions[slot * d..(slot + 1) * d];
                let df_slice = &diffs[pos * d..(pos + 1) * d];
                for (pv, &df) in dst.iter_mut().zip(df_slice.iter()) {
                    *pv -= lr * df;
                }
            }
        }
        for (&slot, &is_nbr) in active.iter().zip(neighbors.iter()) {
            if is_nbr {
                self.ages[winner * cap + slot] += 1;
                self.ages[slot * cap + winner] += 1;
            }
        }
        self.ages[winner * cap + second] = 0;
        self.ages[second * cap + winner] = 0;
        for age in &mut self.ages {
            if *age > self.max_age {
                *age = -1;
            }
        }
        for &slot in &active {
            let has_edge = (0..cap).any(|j| self.ages[slot * cap + j] >= 0);
            if !has_edge {
                self.discard_slot(slot);
            }
        }

        let cutoff = self.time - self.window_size;
        let mut counts = vec![0i64; cap];
        for (slot, count_slot) in counts.iter_mut().enumerate() {
            let row = &self.wins[slot * self.max_window..(slot + 1) * self.max_window];
            *count_slot = row.iter().filter(|&&w| w > cutoff).count() as i64;
        }
        let winner_sq = self.sq_dist(winner, x);
        self.remove_phase(x, winner_sq, &mut counts);
        self.create_phase(&counts);

        let ln_09 = 0.9f64.ln();
        for slot in 0..cap {
            if self.active[slot] || self.buffer.contains(&slot) {
                self.errors[slot] *= 0.9;
                self.log_relevance[slot] += ln_09;
            }
        }
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        self.check_input(x)?;
        let active = self.active_slots();
        if active.is_empty() {
            return Ok(0.0);
        }
        let mut min_dist = f64::INFINITY;
        for &slot in &active {
            let dist = self.sq_dist(slot, x).sqrt();
            if dist < min_dist {
                min_dist = dist;
            }
        }

        let cap = self.capacity;
        let d = self.dim;
        let mut edge_sum = 0.0f64;
        let mut edge_count = 0usize;
        for l in 0..cap {
            for r in (l + 1)..cap {
                if self.ages[l * cap + r] >= 0 {
                    let p1 = &self.positions[l * d..(l + 1) * d];
                    let p2 = &self.positions[r * d..(r + 1) * d];
                    let mut sq = 0.0f64;
                    for (&a, &b) in p1.iter().zip(p2.iter()) {
                        let df = a - b;
                        sq += df * df;
                    }
                    edge_sum += sq.sqrt();
                    edge_count += 1;
                }
            }
        }
        if edge_count == 0 {
            return Ok(min_dist);
        }
        Ok(min_dist - edge_sum / (edge_count as f64))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "GngaEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyGngaEngine {
    pub(crate) inner: GngaEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyGngaEngine {
    #[new]
    #[pyo3(signature = (k=10, max_age=10, max_neurons=100, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        k: usize,
        max_age: i64,
        max_neurons: usize,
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
            inner: GngaEngine::new_with_rng(k, max_age, max_neurons, rng)?,
        })
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    #[getter]
    fn window_size(&self) -> i64 {
        self.inner.window_size
    }

    #[getter]
    fn num_neurons(&self) -> usize {
        self.inner.num_neurons()
    }

    fn neurons<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.inner.num_neurons();
        let d = self.inner.dim;
        if n == 0 || d == 0 {
            return Ok(PyArray2::zeros(py, [0, d], false));
        }
        let flat = self.inner.active_neurons_flat();
        PyArray1::from_vec(py, flat)
            .reshape([n, d])
            .map_err(|e| KernelError::ShapeMismatch(e.to_string()).into())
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
        crate::models::py_fit_partial_checked(&mut self.inner, x, "GNGA")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "GNGA")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "GNGA")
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
            inner: GngaEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = GngaEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gnga_discrimination_and_snapshot() {
        let mut eng = GngaEngine::new(5, 10, 20, 42).unwrap();
        let mut rng = Mt19937::from_seed(1);
        for _ in 0..40 {
            let x = [rng.standard_normal() * 0.2, rng.standard_normal() * 0.2];
            let s = eng.fit_score_partial(&x).unwrap();
            assert!(s.is_finite());
        }
        assert!(eng.num_neurons() >= 2 && eng.num_neurons() <= 20);
        let s_norm = eng.score_partial(&[0.0, 0.0]).unwrap();
        let s_anom = eng.score_partial(&[10.0, -10.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = GngaEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[0.1, -0.2]).unwrap(),
            restored.score_partial(&[0.1, -0.2]).unwrap()
        );
    }
}
