use std::collections::VecDeque;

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

const TIME_OF_DAY_WIDTH: usize = 21;
const TIME_OF_DAY_SIZE: usize = 54;
const VALUE_SIZE: usize = 400;
const VALUE_WIDTH: usize = 21;
const VALUE_MAX_BUCKETS: usize = 1000;
const NUM_INPUTS: usize = TIME_OF_DAY_SIZE + VALUE_SIZE; // 454

const RANGE_PADDING: f64 = 0.2;
const NUM_BUCKETS: f64 = 130.0;
const MIN_RESOLUTION: f64 = 0.001;
const SPATIAL_TOLERANCE: f64 = 0.05;

const SP_NUM_ACTIVE: usize = 40;
const SP_POTENTIAL_FRACTION: f64 = 0.8;
const SP_CONNECTED_THRESHOLD: f64 = 0.2;
const SP_PERMANENCE_INCREMENT: f64 = 0.003;
const SP_PERMANENCE_DECREMENT: f64 = 0.0005;
const SP_DUTY_CYCLE_PERIOD: usize = 1000;
const SP_MIN_OVERLAP_DUTY_CYCLE: f64 = 0.001;
const SP_PERMANENCE_EPSILON: f64 = 1e-6;
const SP_UPDATE_PERIOD: usize = 50;
const SP_INIT_CONNECTED_FRACTION: f64 = 0.5;
const SP_BUMP: f64 = SP_CONNECTED_THRESHOLD / 10.0;
const SP_TRIM_THRESHOLD: f64 = SP_PERMANENCE_INCREMENT / 2.0;

const TM_ACTIVATION_THRESHOLD: isize = 12;
const TM_LEARNING_THRESHOLD: isize = 10;
const TM_INITIAL_PERMANENCE: f64 = 0.21;
const TM_CONNECTED_PERMANENCE: f64 = 0.5;
const TM_PERMANENCE_INCREMENT: f64 = 0.1;
const TM_PERMANENCE_DECREMENT: f64 = 0.1;
const TM_MAX_SEGMENTS_PER_CELL: usize = 128;
const TM_MAX_SYNAPSES_PER_SEGMENT: usize = 32;
const TM_MAX_NEW_SYNAPSES: usize = 20;

const CAL_WINDOW_SIZE: usize = 8640;
const CAL_REESTIMATION_PERIOD: usize = 100;
const CAL_SHORT_WINDOW_SIZE: usize = 10;

/// Pure-Rust `erfc(x)` for `x >= 0.0` accurate across small and extreme tails.
#[inline]
pub(crate) fn erfc_nonneg_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc_nonneg_f64(-x);
    }
    if x < 2.2 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = term;
        for n in 1..45 {
            term *= -x2 * (2 * n - 1) as f64 / ((n * (2 * n + 1)) as f64);
            sum += term;
            if term.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        let erf_x = (2.0 / std::f64::consts::PI.sqrt()) * sum;
        return 1.0 - erf_x;
    }
    let e = (-x * x).exp() * (1.0 / std::f64::consts::PI.sqrt());
    let tiny = 1e-300;
    let mut c = x.max(tiny);
    let mut d = 0.0f64;
    let mut f = c;
    for k in 1..100 {
        let a = 0.5 * (k as f64);
        d = x + a * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = x + a / c;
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
    e / f
}

#[inline]
fn encode_time_of_day_into(timestamp: f64, out: &mut [usize; TIME_OF_DAY_WIDTH]) {
    let rem = timestamp.rem_euclid(86400.0);
    let hours = (rem / 60.0).floor() / 60.0;
    let center = (hours * (TIME_OF_DAY_SIZE as f64) / 24.0).floor() as isize;
    let half = (TIME_OF_DAY_WIDTH / 2) as isize;
    for (idx, offset) in (-half..=half).enumerate() {
        out[idx] = (center + offset).rem_euclid(TIME_OF_DAY_SIZE as isize) as usize;
    }
}

#[derive(Debug, Clone)]
struct ScalarEncoder {
    resolution: f64,
    offset: Option<f64>,
    buckets: Vec<u16>, // flat (VALUE_MAX_BUCKETS * VALUE_WIDTH)
    min_index: usize,
    max_index: usize,
}

impl ScalarEncoder {
    fn new(resolution: f64, rng: &mut Mt19937) -> Self {
        let middle = VALUE_MAX_BUCKETS / 2;
        let mut buckets = vec![0u16; VALUE_MAX_BUCKETS * VALUE_WIDTH];
        let perm = rng.choice_without_replacement(VALUE_SIZE, VALUE_WIDTH);
        let row = &mut buckets[middle * VALUE_WIDTH..(middle + 1) * VALUE_WIDTH];
        for (dst, src) in row.iter_mut().zip(perm.iter()) {
            *dst = *src as u16;
        }
        Self {
            resolution,
            offset: None,
            buckets,
            min_index: middle,
            max_index: middle,
        }
    }

    fn target_index(&self, value: f64, offset: f64) -> usize {
        let steps = (value - offset) / self.resolution;
        let rounded = (steps.abs() + 0.5).floor().copysign(steps) as isize;
        ((VALUE_MAX_BUCKETS / 2) as isize + rounded).clamp(0, (VALUE_MAX_BUCKETS - 1) as isize)
            as usize
    }

    fn new_bucket(&self, index: usize, new_index: usize, rng: &mut Mt19937) -> [u16; VALUE_WIDTH] {
        let old = &self.buckets[index * VALUE_WIDTH..(index + 1) * VALUE_WIDTH];
        let mut bits = [0u16; VALUE_WIDTH];
        bits.copy_from_slice(old);
        let mut mask = [false; VALUE_SIZE];
        let slot = new_index % VALUE_WIDTH;
        loop {
            let bit = rng.randint_usize(0, VALUE_SIZE) as u16;
            if old.contains(&bit) {
                continue;
            }
            bits[slot] = bit;
            mask.fill(false);
            for &b in &bits {
                mask[b as usize] = true;
            }
            let mut ok = true;
            for b_idx in self.min_index..=self.max_index {
                let b_row = &self.buckets[b_idx * VALUE_WIDTH..(b_idx + 1) * VALUE_WIDTH];
                let mut overlap = 0usize;
                for &b in b_row {
                    if mask[b as usize] {
                        overlap += 1;
                    }
                }
                let dist = b_idx.abs_diff(new_index);
                if dist < VALUE_WIDTH {
                    if overlap != VALUE_WIDTH - dist {
                        ok = false;
                        break;
                    }
                } else if overlap > 2 {
                    ok = false;
                    break;
                }
            }
            if ok {
                return bits;
            }
        }
    }

    fn encode_learn(
        &mut self,
        value: f64,
        rng: &mut Mt19937,
        out: &mut [usize; VALUE_WIDTH],
    ) {
        let offset = self.offset.unwrap_or(value);
        let index = self.target_index(value, offset);
        self.offset = Some(offset);
        while index > self.max_index {
            let bits = self.new_bucket(self.max_index, self.max_index + 1, rng);
            let next = self.max_index + 1;
            self.buckets[next * VALUE_WIDTH..(next + 1) * VALUE_WIDTH].copy_from_slice(&bits);
            self.max_index = next;
        }
        while index < self.min_index {
            let bits = self.new_bucket(self.min_index, self.min_index - 1, rng);
            let prev = self.min_index - 1;
            self.buckets[prev * VALUE_WIDTH..(prev + 1) * VALUE_WIDTH].copy_from_slice(&bits);
            self.min_index = prev;
        }
        let row = &self.buckets[index * VALUE_WIDTH..(index + 1) * VALUE_WIDTH];
        for (dst, &src) in out.iter_mut().zip(row.iter()) {
            *dst = src as usize;
        }
    }

    fn encode_no_learn(&self, value: f64, rng: &Mt19937, out: &mut [usize; VALUE_WIDTH]) {
        let offset = self.offset.unwrap_or(value);
        let index = self.target_index(value, offset);
        if self.offset.is_some() && index >= self.min_index && index <= self.max_index {
            let row = &self.buckets[index * VALUE_WIDTH..(index + 1) * VALUE_WIDTH];
            for (dst, &src) in out.iter_mut().zip(row.iter()) {
                *dst = src as usize;
            }
            return;
        }
        let mut scratch_enc = self.clone();
        let mut scratch_rng = rng.clone();
        scratch_enc.encode_learn(value, &mut scratch_rng, out);
    }

    fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_f64(self.resolution);
        w.write_option_f64(self.offset);
        w.write_usize(self.min_index);
        w.write_usize(self.max_index);
        let active_count = (self.max_index - self.min_index + 1) * VALUE_WIDTH;
        let start = self.min_index * VALUE_WIDTH;
        let active_u32: Vec<u32> = self.buckets[start..start + active_count]
            .iter()
            .map(|&b| b as u32)
            .collect();
        w.write_vec_u32(&active_u32);
    }

    fn read_snapshot(r: &mut SnapshotReader<'_>) -> KernelResult<Self> {
        let resolution = r.read_f64()?;
        let offset = r.read_option_f64()?;
        let min_index = r.read_usize()?;
        let max_index = r.read_usize()?;
        let active = r.read_vec_u32(VALUE_MAX_BUCKETS * VALUE_WIDTH)?;
        if min_index > max_index
            || max_index >= VALUE_MAX_BUCKETS
            || active.len() != (max_index - min_index + 1) * VALUE_WIDTH
        {
            return Err(KernelError::CorruptSnapshot("Corrupt HTM encoder indices".into()));
        }
        let mut buckets = vec![0u16; VALUE_MAX_BUCKETS * VALUE_WIDTH];
        let start = min_index * VALUE_WIDTH;
        for (dst, &src) in buckets[start..start + active.len()].iter_mut().zip(active.iter()) {
            *dst = src as u16;
        }
        Ok(Self {
            resolution,
            offset,
            buckets,
            min_index,
            max_index,
        })
    }
}

#[derive(Debug, Clone)]
struct SpatialPooler {
    num_columns: usize,
    num_active: usize,
    potential: Vec<u8>,   // (num_columns, NUM_INPUTS)
    permanences: Vec<f64>, // (num_columns, NUM_INPUTS)
    connected_t: Vec<u8>, // (NUM_INPUTS, num_columns) transposed for cache-friendly overlap counting
    overlap_duty_cycles: Vec<f64>,
    active_duty_cycles: Vec<f64>,
    min_overlap_duty_cycles: Vec<f64>,
    num_learned: usize,
    overlaps_buf: Vec<u16>,
}

impl SpatialPooler {
    fn new(num_columns: usize, rng: &mut Mt19937) -> Self {
        let num_active = SP_NUM_ACTIVE.min(num_columns / 2);
        let num_potential = ((NUM_INPUTS as f64) * SP_POTENTIAL_FRACTION + 0.5) as usize;
        let total = num_columns * NUM_INPUTS;

        let mut potential = vec![0u8; total];
        let mut indices = vec![0usize; NUM_INPUTS];
        let mut row_draws = vec![0.0f64; NUM_INPUTS];
        for col in 0..num_columns {
            for d in &mut row_draws {
                *d = rng.next_f64();
            }
            for (idx, slot) in indices.iter_mut().enumerate() {
                *slot = idx;
            }
            indices.sort_by(|&a, &b| row_draws[a].total_cmp(&row_draws[b]));
            let p_row = &mut potential[col * NUM_INPUTS..(col + 1) * NUM_INPUTS];
            for &inp in indices.iter().take(num_potential) {
                p_row[inp] = 1;
            }
        }

        let mut draws = vec![0.0f64; total];
        for v in &mut draws {
            *v = rng.next_f64();
        }
        let mut permanences = vec![0.0f64; total];
        let mut connected_t = vec![0u8; NUM_INPUTS * num_columns];
        let thr = SP_CONNECTED_THRESHOLD - SP_PERMANENCE_EPSILON;
        for col in 0..num_columns {
            for inp in 0..NUM_INPUTS {
                let idx = col * NUM_INPUTS + inp;
                let coin = rng.next_f64();
                if potential[idx] == 0 {
                    continue;
                }
                let d = draws[idx];
                let raw = if coin <= SP_INIT_CONNECTED_FRACTION {
                    SP_CONNECTED_THRESHOLD + (1.0 - SP_CONNECTED_THRESHOLD) * d
                } else {
                    SP_CONNECTED_THRESHOLD * d
                };
                let mut p = (raw * 1e5).floor() / 1e5;
                if p < SP_TRIM_THRESHOLD {
                    p = 0.0;
                }
                permanences[idx] = p;
                if p >= thr {
                    connected_t[inp * num_columns + col] = 1;
                }
            }
        }

        Self {
            num_columns,
            num_active,
            potential,
            permanences,
            connected_t,
            overlap_duty_cycles: vec![0.0; num_columns],
            active_duty_cycles: vec![0.0; num_columns],
            min_overlap_duty_cycles: vec![0.0; num_columns],
            num_learned: 0,
            overlaps_buf: vec![0; num_columns],
        }
    }

    fn apply_row_permanences(&mut self, col: usize) {
        let thr = SP_CONNECTED_THRESHOLD - SP_PERMANENCE_EPSILON;
        let row = &mut self.permanences[col * NUM_INPUTS..(col + 1) * NUM_INPUTS];
        for (inp, p_slot) in row.iter_mut().enumerate() {
            let mut p = *p_slot;
            if p < SP_TRIM_THRESHOLD {
                p = 0.0;
            } else if p > 1.0 {
                p = 1.0;
            }
            *p_slot = p;
            self.connected_t[inp * self.num_columns + col] = u8::from(p >= thr);
        }
    }

    fn compute_readonly(&self, active_inputs: &[usize], active_out: &mut Vec<usize>) {
        let ncols = self.num_columns;
        let mut overlaps = vec![0u16; ncols];
        for &inp in active_inputs {
            let conn_row = &self.connected_t[inp * ncols..(inp + 1) * ncols];
            for (ov, &c) in overlaps.iter_mut().zip(conn_row.iter()) {
                *ov += c as u16;
            }
        }
        Self::select_winners(&overlaps, self.num_active, active_out);
    }

    fn select_winners(overlaps: &[u16], k: usize, active_out: &mut Vec<usize>) {
        let ncols = overlaps.len();
        let mut pairs: Vec<(u16, usize)> =
            overlaps.iter().enumerate().map(|(col, &ov)| (ov, col)).collect();
        if k < ncols {
            let kth = ncols - k;
            pairs.select_nth_unstable_by(kth, |a, b| a.cmp(b));
            active_out.clear();
            for &(_, col) in &pairs[kth..] {
                active_out.push(col);
            }
        } else {
            active_out.clear();
            active_out.extend(0..ncols);
        }
        active_out.sort_unstable();
    }

    fn compute(&mut self, active_inputs: &[usize], learn: bool, active_out: &mut Vec<usize>) {
        let ncols = self.num_columns;
        self.overlaps_buf.fill(0);
        for &inp in active_inputs {
            let conn_row = &self.connected_t[inp * ncols..(inp + 1) * ncols];
            for (ov, &c) in self.overlaps_buf.iter_mut().zip(conn_row.iter()) {
                *ov += c as u16;
            }
        }

        // Top `k` by (overlap, col_index) descending (ties go to largest column index), then sort ascending.
        Self::select_winners(&self.overlaps_buf, self.num_active, active_out);

        if !learn {
            return;
        }

        self.num_learned += 1;
        let mut active_input_mask = [false; NUM_INPUTS];
        for &inp in active_inputs {
            active_input_mask[inp] = true;
        }
        for &col in active_out.iter() {
            let base = col * NUM_INPUTS;
            for (inp, &is_act) in active_input_mask.iter().enumerate() {
                if self.potential[base + inp] != 0 {
                    let delta = if is_act {
                        SP_PERMANENCE_INCREMENT
                    } else {
                        -SP_PERMANENCE_DECREMENT
                    };
                    self.permanences[base + inp] =
                        (self.permanences[base + inp] + delta).clamp(0.0, 1.0);
                }
            }
            self.apply_row_permanences(col);
        }

        let period = SP_DUTY_CYCLE_PERIOD.min(self.num_learned) as f64;
        let decay = (period - 1.0) / period;
        let inv_period = 1.0 / period;
        for (odc, &ov) in self
            .overlap_duty_cycles
            .iter_mut()
            .zip(self.overlaps_buf.iter())
        {
            *odc = *odc * decay + if ov > 0 { inv_period } else { 0.0 };
        }
        for adc in &mut self.active_duty_cycles {
            *adc *= decay;
        }
        for &col in active_out.iter() {
            self.active_duty_cycles[col] += inv_period;
        }

        for col in 0..ncols {
            if self.overlap_duty_cycles[col] < self.min_overlap_duty_cycles[col] {
                let base = col * NUM_INPUTS;
                for inp in 0..NUM_INPUTS {
                    if self.potential[base + inp] != 0 {
                        self.permanences[base + inp] += SP_BUMP;
                    }
                }
                self.apply_row_permanences(col);
            }
        }

        if self.num_learned % SP_UPDATE_PERIOD == 0 {
            let mut max_odc = 0.0f64;
            for &odc in &self.overlap_duty_cycles {
                if odc > max_odc {
                    max_odc = odc;
                }
            }
            self.min_overlap_duty_cycles
                .fill(SP_MIN_OVERLAP_DUTY_CYCLE * max_odc);
        }
    }

    fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_usize(self.num_columns);
        w.write_usize(self.num_active);
        w.write_bytes(&self.potential);
        w.write_vec_f64(&self.permanences);
        w.write_vec_f64(&self.overlap_duty_cycles);
        w.write_vec_f64(&self.active_duty_cycles);
        w.write_vec_f64(&self.min_overlap_duty_cycles);
        w.write_usize(self.num_learned);
    }

    fn read_snapshot(r: &mut SnapshotReader<'_>) -> KernelResult<Self> {
        let num_columns = r.read_usize()?;
        let num_active = r.read_usize()?;
        let potential = r.read_bytes(50_000_000)?;
        let permanences = r.read_vec_f64(50_000_000)?;
        let overlap_duty_cycles = r.read_vec_f64(1_000_000)?;
        let active_duty_cycles = r.read_vec_f64(1_000_000)?;
        let min_overlap_duty_cycles = r.read_vec_f64(1_000_000)?;
        let num_learned = r.read_usize()?;
        let total = num_columns * NUM_INPUTS;
        if potential.len() != total
            || permanences.len() != total
            || overlap_duty_cycles.len() != num_columns
            || active_duty_cycles.len() != num_columns
            || min_overlap_duty_cycles.len() != num_columns
        {
            return Err(KernelError::CorruptSnapshot("Corrupt HTM SpatialPooler shape".into()));
        }
        let thr = SP_CONNECTED_THRESHOLD - SP_PERMANENCE_EPSILON;
        let mut connected_t = vec![0u8; total];
        for col in 0..num_columns {
            for inp in 0..NUM_INPUTS {
                if permanences[col * NUM_INPUTS + inp] >= thr {
                    connected_t[inp * num_columns + col] = 1;
                }
            }
        }
        Ok(Self {
            num_columns,
            num_active,
            potential,
            permanences,
            connected_t,
            overlap_duty_cycles,
            active_duty_cycles,
            min_overlap_duty_cycles,
            num_learned,
            overlaps_buf: vec![0; num_columns],
        })
    }
}

#[derive(Debug, Clone)]
struct TemporalMemory {
    num_columns: usize,
    num_cells_per_column: usize,
    segment_cells: Vec<i64>,
    seg_counts: Vec<usize>,
    last_learned: Vec<i64>,
    presynaptic: Vec<i64>, // capacity * TM_MAX_SYNAPSES_PER_SEGMENT
    permanences: Vec<f64>, // capacity * TM_MAX_SYNAPSES_PER_SEGMENT
    free_segments: Vec<usize>,
    num_segments: Vec<usize>,
    outgoing: Vec<Vec<usize>>,
    prev_active: Vec<bool>,
    iteration: i64,
    active_cells: Vec<usize>,
    dirty_segments: Vec<usize>,
    active_segments: Vec<usize>,
    matching_segments: Vec<usize>,
    num_active_connected: Vec<isize>,
    num_active_potential: Vec<isize>,
    predicted_columns: Vec<usize>,
    pot_scratch: Vec<isize>,
    conn_scratch: Vec<isize>,
}

impl TemporalMemory {
    fn new(num_columns: usize, num_cells_per_column: usize) -> Self {
        let num_cells = num_columns * num_cells_per_column;
        let capacity = 1024usize;
        Self {
            num_columns,
            num_cells_per_column,
            segment_cells: vec![-1; capacity],
            seg_counts: vec![0; capacity],
            last_learned: vec![0; capacity],
            presynaptic: vec![-1; capacity * TM_MAX_SYNAPSES_PER_SEGMENT],
            permanences: vec![0.0; capacity * TM_MAX_SYNAPSES_PER_SEGMENT],
            free_segments: (0..capacity).rev().collect(),
            num_segments: vec![0; num_cells],
            outgoing: vec![Vec::new(); num_cells],
            prev_active: vec![false; num_cells],
            iteration: 0,
            active_cells: Vec::new(),
            dirty_segments: Vec::new(),
            active_segments: Vec::new(),
            matching_segments: Vec::new(),
            num_active_connected: vec![0; capacity],
            num_active_potential: vec![0; capacity],
            predicted_columns: Vec::new(),
            pot_scratch: vec![0; capacity],
            conn_scratch: vec![0; capacity],
        }
    }

    fn score(&self, sorted_unique_cols: &[usize]) -> f64 {
        if sorted_unique_cols.is_empty() {
            return 0.0;
        }
        let mut hits = 0usize;
        let mut i = 0usize;
        let mut j = 0usize;
        while i < sorted_unique_cols.len() && j < self.predicted_columns.len() {
            match sorted_unique_cols[i].cmp(&self.predicted_columns[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    hits += 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        1.0 - (hits as f64) / (sorted_unique_cols.len() as f64)
    }

    fn grow_capacity(&mut self) {
        let cap = self.segment_cells.len();
        self.segment_cells.resize(cap * 2, -1);
        self.seg_counts.resize(cap * 2, 0);
        self.last_learned.resize(cap * 2, 0);
        self.presynaptic
            .resize(cap * 2 * TM_MAX_SYNAPSES_PER_SEGMENT, -1);
        self.permanences
            .resize(cap * 2 * TM_MAX_SYNAPSES_PER_SEGMENT, 0.0);
        self.num_active_connected.resize(cap * 2, 0);
        self.num_active_potential.resize(cap * 2, 0);
        self.pot_scratch.resize(cap * 2, 0);
        self.conn_scratch.resize(cap * 2, 0);
        for seg in (cap..2 * cap).rev() {
            self.free_segments.push(seg);
        }
    }

    fn remove_synapse(&mut self, seg: usize, slot: usize) {
        let flat_idx = seg * TM_MAX_SYNAPSES_PER_SEGMENT + slot;
        let cell = self.presynaptic[flat_idx] as usize;
        if let Some(pos) = self.outgoing[cell].iter().position(|&v| v == flat_idx) {
            self.outgoing[cell].remove(pos);
        }
        self.presynaptic[flat_idx] = -1;
        self.permanences[flat_idx] = 0.0;
        self.seg_counts[seg] -= 1;
    }

    fn destroy_segment(&mut self, seg: usize) {
        let base = seg * TM_MAX_SYNAPSES_PER_SEGMENT;
        for slot in 0..TM_MAX_SYNAPSES_PER_SEGMENT {
            if self.presynaptic[base + slot] >= 0 {
                self.remove_synapse(seg, slot);
            }
        }
        self.seg_counts[seg] = 0;
        let owner = self.segment_cells[seg] as usize;
        self.num_segments[owner] -= 1;
        self.segment_cells[seg] = -1;
        self.num_active_connected[seg] = 0;
        self.num_active_potential[seg] = 0;
        self.free_segments.push(seg);
    }

    fn adapt(&mut self, segments: &[usize], increment: f64, decrement: f64) {
        for &seg in segments {
            let base = seg * TM_MAX_SYNAPSES_PER_SEGMENT;
            for slot in 0..TM_MAX_SYNAPSES_PER_SEGMENT {
                let pre = self.presynaptic[base + slot];
                if pre < 0 {
                    continue;
                }
                let cell = pre as usize;
                let delta = if self.prev_active[cell] {
                    increment
                } else {
                    -decrement
                };
                let p = (self.permanences[base + slot] + delta).clamp(0.0, 1.0);
                if p <= 0.0 {
                    if let Some(pos) = self.outgoing[cell]
                        .iter()
                        .position(|&v| v == base + slot)
                    {
                        self.outgoing[cell].remove(pos);
                    }
                    self.presynaptic[base + slot] = -1;
                    self.permanences[base + slot] = 0.0;
                    self.seg_counts[seg] -= 1;
                } else {
                    self.permanences[base + slot] = p;
                }
            }
        }
    }

    fn best_matching(&self, bursting: &[usize]) -> (Vec<usize>, Vec<bool>) {
        if self.matching_segments.is_empty() {
            return (Vec::new(), vec![true; bursting.len()]);
        }
        let m = self.num_cells_per_column;
        let mut records: Vec<(usize, isize, usize)> = Vec::new();
        for &seg in &self.matching_segments {
            let col = (self.segment_cells[seg] as usize) / m;
            if bursting.binary_search(&col).is_ok() {
                records.push((col, -self.num_active_potential[seg], seg));
            }
        }
        if records.is_empty() {
            return (Vec::new(), vec![true; bursting.len()]);
        }
        records.sort_unstable();
        let mut matched = Vec::with_capacity(bursting.len());
        let mut unmatched = vec![true; bursting.len()];
        let mut prev_col = usize::MAX;
        for (col, _, seg) in records {
            if col != prev_col {
                prev_col = col;
                matched.push(seg);
                if let Ok(pos) = bursting.binary_search(&col) {
                    unmatched[pos] = false;
                }
            }
        }
        (matched, unmatched)
    }

    fn create_segments(
        &mut self,
        bursting: &[usize],
        unmatched: &[bool],
        rng: &mut Mt19937,
    ) -> Vec<usize> {
        let m = self.num_cells_per_column;
        let num_unmatched: usize = unmatched.iter().filter(|&&u| u).count();
        if num_unmatched == 0 {
            return Vec::new();
        }
        let mut owners = Vec::with_capacity(num_unmatched);
        for (&col, &is_unm) in bursting.iter().zip(unmatched.iter()) {
            if !is_unm {
                continue;
            }
            let base_cell = col * m;
            let mut best_cell = base_cell;
            let mut best_val = f64::INFINITY;
            for offset in 0..m {
                let cell = base_cell + offset;
                let v = (self.num_segments[cell] as f64) + rng.next_f64();
                if v < best_val {
                    best_val = v;
                    best_cell = cell;
                }
            }
            owners.push(best_cell);
        }
        let mut segments = Vec::with_capacity(owners.len());
        for cell in owners {
            if self.num_segments[cell] >= TM_MAX_SEGMENTS_PER_CELL {
                let mut oldest_seg = usize::MAX;
                let mut oldest_time = i64::MAX;
                for (seg, &sc) in self.segment_cells.iter().enumerate() {
                    if sc == cell as i64 && self.last_learned[seg] < oldest_time {
                        oldest_time = self.last_learned[seg];
                        oldest_seg = seg;
                    }
                }
                if oldest_seg != usize::MAX {
                    self.destroy_segment(oldest_seg);
                }
            }
            if self.free_segments.is_empty() {
                self.grow_capacity();
            }
            let seg = self.free_segments.pop().unwrap();
            self.segment_cells[seg] = cell as i64;
            self.last_learned[seg] = self.iteration;
            self.num_segments[cell] += 1;
            segments.push(seg);
        }
        segments
    }

    fn grow_synapses(&mut self, seg: usize, prev_active_cells: &[usize], rng: &mut Mt19937) {
        let base = seg * TM_MAX_SYNAPSES_PER_SEGMENT;
        if self.seg_counts[seg] == 0 {
            let mut candidates = prev_active_cells.to_vec();
            if candidates.len() > TM_MAX_NEW_SYNAPSES {
                let pick = rng.choice_without_replacement(candidates.len(), TM_MAX_NEW_SYNAPSES);
                candidates = pick.into_iter().map(|i| candidates[i]).collect();
            }
            let k = candidates.len();
            if k == 0 {
                return;
            }
            for (slot, &cell) in candidates.iter().enumerate() {
                self.presynaptic[base + slot] = cell as i64;
                self.permanences[base + slot] = TM_INITIAL_PERMANENCE;
                self.outgoing[cell].push(base + slot);
            }
            self.seg_counts[seg] = k;
            return;
        }

        let mut active_existing = Vec::new();
        for slot in 0..TM_MAX_SYNAPSES_PER_SEGMENT {
            let pre = self.presynaptic[base + slot];
            if pre >= 0 && self.prev_active[pre as usize] {
                active_existing.push(pre as usize);
            }
        }
        let num_new = TM_MAX_NEW_SYNAPSES as isize - active_existing.len() as isize;
        if num_new <= 0 {
            return;
        }
        let num_new = num_new as usize;
        for &cell in &active_existing {
            self.prev_active[cell] = false;
        }
        let mut candidates: Vec<usize> = prev_active_cells
            .iter()
            .copied()
            .filter(|&c| self.prev_active[c])
            .collect();
        for &cell in &active_existing {
            self.prev_active[cell] = true;
        }
        if candidates.len() > num_new {
            let pick = rng.choice_without_replacement(candidates.len(), num_new);
            candidates = pick.into_iter().map(|i| candidates[i]).collect();
        }
        let excess =
            self.seg_counts[seg] as isize + candidates.len() as isize - TM_MAX_SYNAPSES_PER_SEGMENT as isize;
        if excess > 0 {
            let mut existing_slots: Vec<(usize, f64)> = (0..TM_MAX_SYNAPSES_PER_SEGMENT)
                .filter(|&s| self.presynaptic[base + s] >= 0)
                .map(|s| (s, self.permanences[base + s]))
                .collect();
            existing_slots.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            for &(slot, _) in existing_slots.iter().take(excess as usize) {
                self.remove_synapse(seg, slot);
            }
        }
        let mut filled = 0usize;
        for slot in 0..TM_MAX_SYNAPSES_PER_SEGMENT {
            if filled == candidates.len() {
                break;
            }
            if self.presynaptic[base + slot] < 0 {
                let cell = candidates[filled];
                self.presynaptic[base + slot] = cell as i64;
                self.permanences[base + slot] = TM_INITIAL_PERMANENCE;
                self.outgoing[cell].push(base + slot);
                filled += 1;
            }
        }
        self.seg_counts[seg] += filled;
    }

    fn update_activity(&mut self) {
        for &seg in &self.dirty_segments {
            self.num_active_potential[seg] = 0;
            self.num_active_connected[seg] = 0;
        }
        self.dirty_segments.clear();
        self.active_segments.clear();
        self.matching_segments.clear();
        self.predicted_columns.clear();

        let mut unique_segs = Vec::new();
        for &cell in &self.active_cells {
            for &flat_id in &self.outgoing[cell] {
                let seg = flat_id / TM_MAX_SYNAPSES_PER_SEGMENT;
                if self.pot_scratch[seg] == 0 {
                    unique_segs.push(seg);
                }
                self.pot_scratch[seg] += 1;
                if self.permanences[flat_id] > TM_CONNECTED_PERMANENCE {
                    self.conn_scratch[seg] += 1;
                }
            }
        }
        if unique_segs.is_empty() {
            return;
        }
        unique_segs.sort_unstable();
        let m = self.num_cells_per_column;
        for &seg in &unique_segs {
            let pot = self.pot_scratch[seg];
            let conn = self.conn_scratch[seg];
            self.pot_scratch[seg] = 0;
            self.conn_scratch[seg] = 0;
            self.num_active_potential[seg] = pot;
            self.num_active_connected[seg] = conn;
            if conn > TM_ACTIVATION_THRESHOLD {
                self.active_segments.push(seg);
                let col = (self.segment_cells[seg] as usize) / m;
                self.predicted_columns.push(col);
            }
            if pot >= TM_LEARNING_THRESHOLD {
                self.matching_segments.push(seg);
            }
        }
        self.dirty_segments = unique_segs;
        self.predicted_columns.sort_unstable();
        self.predicted_columns.dedup();
    }

    fn fit(&mut self, sorted_unique_cols: &[usize], rng: &mut Mt19937) {
        let m = self.num_cells_per_column;
        let prev_active_cells = std::mem::take(&mut self.active_cells);
        for &cell in &prev_active_cells {
            self.prev_active[cell] = true;
        }

        let mut correct_segs = Vec::new();
        let mut incorrect_segs = Vec::new();
        let mut predicted_cells = Vec::new();
        let mut correct_cols = Vec::new();
        for &seg in &self.active_segments {
            let cell = self.segment_cells[seg] as usize;
            let col = cell / m;
            if sorted_unique_cols.binary_search(&col).is_ok() {
                correct_segs.push(seg);
                predicted_cells.push(cell);
                correct_cols.push(col);
            } else {
                incorrect_segs.push(seg);
            }
        }
        predicted_cells.sort_unstable();
        predicted_cells.dedup();
        correct_cols.sort_unstable();
        correct_cols.dedup();

        let bursting: Vec<usize> = sorted_unique_cols
            .iter()
            .copied()
            .filter(|c| correct_cols.binary_search(c).is_err())
            .collect();
        let mut new_active_cells = Vec::with_capacity(predicted_cells.len() + bursting.len() * m);
        new_active_cells.extend_from_slice(&predicted_cells);
        for &col in &bursting {
            let base = col * m;
            for offset in 0..m {
                new_active_cells.push(base + offset);
            }
        }
        self.active_cells = new_active_cells;

        // `predicted_segment_decrement == 0.0` in HTM so incorrect segments require no adaptation if 0.
        if !incorrect_segs.is_empty() {
            self.adapt(&incorrect_segs, 0.0, 0.0);
        }

        let mut learning_segments = correct_segs;
        if !bursting.is_empty() && !prev_active_cells.is_empty() {
            let (matched, unmatched) = self.best_matching(&bursting);
            learning_segments.extend_from_slice(&matched);
            let new_segs = self.create_segments(&bursting, &unmatched, rng);
            learning_segments.extend_from_slice(&new_segs);
        }
        for &seg in &learning_segments {
            self.last_learned[seg] = self.iteration;
        }
        self.adapt(
            &learning_segments,
            TM_PERMANENCE_INCREMENT,
            TM_PERMANENCE_DECREMENT,
        );
        if !prev_active_cells.is_empty() {
            for &seg in &learning_segments {
                self.grow_synapses(seg, &prev_active_cells, rng);
            }
        }
        for &cell in &prev_active_cells {
            self.prev_active[cell] = false;
        }

        self.update_activity();
        self.iteration += 1;
    }

    fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_usize(self.num_columns);
        w.write_usize(self.num_cells_per_column);
        let cap = self.segment_cells.len();
        w.write_usize(cap);
        for &v in &self.segment_cells {
            w.write_i64(v);
        }
        for &v in &self.last_learned {
            w.write_i64(v);
        }
        for &v in &self.presynaptic {
            w.write_i64(v);
        }
        w.write_vec_f64(&self.permanences);
        w.write_i64(self.iteration);
        let ac_u32: Vec<u32> = self.active_cells.iter().map(|&v| v as u32).collect();
        w.write_vec_u32(&ac_u32);
    }

    fn read_snapshot(r: &mut SnapshotReader<'_>) -> KernelResult<Self> {
        let num_columns = r.read_usize()?;
        let num_cells_per_column = r.read_usize()?;
        let cap = r.read_usize()?;
        let num_cells = num_columns * num_cells_per_column;
        let mut segment_cells = vec![0i64; cap];
        for v in &mut segment_cells {
            *v = r.read_i64()?;
        }
        let mut last_learned = vec![0i64; cap];
        for v in &mut last_learned {
            *v = r.read_i64()?;
        }
        let mut presynaptic = vec![0i64; cap * TM_MAX_SYNAPSES_PER_SEGMENT];
        for v in &mut presynaptic {
            *v = r.read_i64()?;
        }
        let permanences = r.read_vec_f64(100_000_000)?;
        let iteration = r.read_i64()?;
        let ac_u32 = r.read_vec_u32(10_000_000)?;
        if permanences.len() != cap * TM_MAX_SYNAPSES_PER_SEGMENT {
            return Err(KernelError::CorruptSnapshot("Corrupt HTM TM permanences".into()));
        }

        let mut seg_counts = vec![0usize; cap];
        let mut free_segments = Vec::new();
        let mut num_segments = vec![0usize; num_cells];
        let mut outgoing = vec![Vec::new(); num_cells];
        for seg in (0..cap).rev() {
            let owner = segment_cells[seg];
            if owner < 0 {
                free_segments.push(seg);
            } else {
                let oc = owner as usize;
                if oc >= num_cells {
                    return Err(KernelError::CorruptSnapshot("Invalid TM owner cell".into()));
                }
                num_segments[oc] += 1;
                let base = seg * TM_MAX_SYNAPSES_PER_SEGMENT;
                for slot in 0..TM_MAX_SYNAPSES_PER_SEGMENT {
                    let pre = presynaptic[base + slot];
                    if pre >= 0 {
                        let pc = pre as usize;
                        if pc >= num_cells {
                            return Err(KernelError::CorruptSnapshot("Invalid TM presyn cell".into()));
                        }
                        seg_counts[seg] += 1;
                        outgoing[pc].push(base + slot);
                    }
                }
            }
        }
        let active_cells: Vec<usize> = ac_u32.into_iter().map(|v| v as usize).collect();

        let mut tm = Self {
            num_columns,
            num_cells_per_column,
            segment_cells,
            seg_counts,
            last_learned,
            presynaptic,
            permanences,
            free_segments,
            num_segments,
            outgoing,
            prev_active: vec![false; num_cells],
            iteration,
            active_cells,
            dirty_segments: Vec::new(),
            active_segments: Vec::new(),
            matching_segments: Vec::new(),
            num_active_connected: vec![0; cap],
            num_active_potential: vec![0; cap],
            predicted_columns: Vec::new(),
            pot_scratch: vec![0; cap],
            conn_scratch: vec![0; cap],
        };
        tm.update_activity();
        Ok(tm)
    }
}

#[derive(Debug, Clone)]
struct AnomalyLikelihoodCalibrator {
    learning_period: usize,
    num_estimation_samples: usize,
    scores: Vec<f64>,
    short_window: VecDeque<f64>,
    num_scores: usize,
    mean: f64,
    std_dev: f64,
}

impl AnomalyLikelihoodCalibrator {
    fn new(learning_period: usize, num_estimation_samples: usize) -> Self {
        Self {
            learning_period,
            num_estimation_samples,
            scores: vec![0.0; CAL_WINDOW_SIZE],
            short_window: VecDeque::with_capacity(CAL_SHORT_WINDOW_SIZE),
            num_scores: 0,
            mean: 0.0,
            std_dev: 0.0,
        }
    }

    #[inline]
    fn tail(&self, average: f64) -> f64 {
        let z = (average - self.mean).abs() / (self.std_dev * std::f64::consts::SQRT_2);
        0.5 * erfc_nonneg_f64(z)
    }

    fn fit_gaussian(&mut self) {
        let start = self.num_scores % CAL_WINDOW_SIZE;
        let ordered: Vec<f64> = if self.num_scores < CAL_WINDOW_SIZE {
            self.scores[..start].to_vec()
        } else {
            let mut v = Vec::with_capacity(CAL_WINDOW_SIZE);
            v.extend_from_slice(&self.scores[start..]);
            v.extend_from_slice(&self.scores[..start]);
            v
        };
        let expired = self.num_scores.saturating_sub(CAL_WINDOW_SIZE);
        let skip = self.learning_period.saturating_sub(expired);
        if ordered.len() <= skip {
            self.mean = 0.5;
            self.std_dev = 1e3;
            return;
        }
        let mut rolling_sum = 0.0f64;
        let count = ordered.len() - skip;
        let mut averages = Vec::with_capacity(count);
        for (i, &s) in ordered.iter().enumerate() {
            rolling_sum += s;
            if i >= CAL_SHORT_WINDOW_SIZE {
                rolling_sum -= ordered[i - CAL_SHORT_WINDOW_SIZE];
            }
            if i >= skip {
                let denom = (i + 1).min(CAL_SHORT_WINDOW_SIZE) as f64;
                averages.push(rolling_sum / denom);
            }
        }
        let avg_mean = averages.iter().sum::<f64>() / (count as f64);
        let avg_var = averages
            .iter()
            .map(|&a| {
                let d = a - avg_mean;
                d * d
            })
            .sum::<f64>()
            / (count as f64);
        self.mean = avg_mean.max(0.03);
        self.std_dev = avg_var.max(0.0003).sqrt();
    }

    fn fit_partial(&mut self, score: f64) {
        self.scores[self.num_scores % CAL_WINDOW_SIZE] = score;
        if self.short_window.len() == CAL_SHORT_WINDOW_SIZE {
            self.short_window.pop_front();
        }
        self.short_window.push_back(score);
        self.num_scores += 1;

        let num_init = self.learning_period + self.num_estimation_samples;
        if self.num_scores == num_init
            || (self.num_scores > num_init && self.num_scores % CAL_REESTIMATION_PERIOD == 0)
        {
            self.fit_gaussian();
        }
    }

    fn transform_partial(&self, score: f64) -> f64 {
        if self.num_scores < self.learning_period + self.num_estimation_samples {
            return 0.5;
        }
        let total: f64 = self.short_window.iter().sum();
        let prev_tail = self.tail(total / (self.short_window.len() as f64));
        let mut tail = if self.short_window.len() == CAL_SHORT_WINDOW_SIZE {
            let trimmed = total - self.short_window.front().copied().unwrap_or(0.0);
            self.tail((trimmed + score) / (CAL_SHORT_WINDOW_SIZE as f64))
        } else {
            self.tail((total + score) / ((self.short_window.len() + 1) as f64))
        };
        if tail <= 1e-5 && prev_tail <= 1e-5 {
            tail = 1e-3;
        }
        1.0 - tail
    }

    fn fit_transform_partial(&mut self, score: f64) -> f64 {
        let out = self.transform_partial(score);
        self.fit_partial(score);
        out
    }

    fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_usize(self.learning_period);
        w.write_usize(self.num_estimation_samples);
        w.write_usize(self.num_scores);
        let filled = self.num_scores.min(CAL_WINDOW_SIZE);
        w.write_vec_f64(&self.scores[..filled]);
        let sw: Vec<f64> = self.short_window.iter().copied().collect();
        w.write_vec_f64(&sw);
        w.write_f64(self.mean);
        w.write_f64(self.std_dev);
    }

    fn read_snapshot(r: &mut SnapshotReader<'_>) -> KernelResult<Self> {
        let learning_period = r.read_usize()?;
        let num_estimation_samples = r.read_usize()?;
        let num_scores = r.read_usize()?;
        let stored = r.read_vec_f64(CAL_WINDOW_SIZE)?;
        let sw = r.read_vec_f64(CAL_SHORT_WINDOW_SIZE)?;
        let mean = r.read_f64()?;
        let std_dev = r.read_f64()?;
        let mut scores = vec![0.0; CAL_WINDOW_SIZE];
        let copy_len = stored.len().min(CAL_WINDOW_SIZE);
        scores[..copy_len].copy_from_slice(&stored[..copy_len]);
        let mut short_window = VecDeque::with_capacity(CAL_SHORT_WINDOW_SIZE);
        for v in sw {
            short_window.push_back(v);
        }
        Ok(Self {
            learning_period,
            num_estimation_samples,
            scores,
            short_window,
            num_scores,
            mean,
            std_dev,
        })
    }
}

#[derive(Debug, Clone)]
pub struct HtmEngine {
    pub min_val: f64,
    pub max_val: f64,
    pub probationary_period: usize,
    pub likelihood: bool,
    pub num_columns: usize,
    pub num_cells_per_column: usize,
    rng: Mt19937,
    encoder: ScalarEncoder,
    spatial_pooler: SpatialPooler,
    temporal_memory: TemporalMemory,
    calibrator: AnomalyLikelihoodCalibrator,
    value_min: Option<f64>,
    value_max: Option<f64>,
}

impl Default for HtmEngine {
    fn default() -> Self {
        Self {
            min_val: 0.0,
            max_val: 1.0,
            probationary_period: 1,
            likelihood: true,
            num_columns: 2,
            num_cells_per_column: 1,
            rng: Mt19937::default(),
            encoder: ScalarEncoder {
                resolution: 1.0,
                offset: None,
                buckets: Vec::new(),
                min_index: 0,
                max_index: 0,
            },
            spatial_pooler: SpatialPooler {
                num_columns: 0,
                num_active: 0,
                potential: Vec::new(),
                permanences: Vec::new(),
                connected_t: Vec::new(),
                overlap_duty_cycles: Vec::new(),
                active_duty_cycles: Vec::new(),
                min_overlap_duty_cycles: Vec::new(),
                num_learned: 0,
                overlaps_buf: Vec::new(),
            },
            temporal_memory: TemporalMemory {
                num_columns: 0,
                num_cells_per_column: 0,
                segment_cells: Vec::new(),
                seg_counts: Vec::new(),
                last_learned: Vec::new(),
                presynaptic: Vec::new(),
                permanences: Vec::new(),
                free_segments: Vec::new(),
                num_segments: Vec::new(),
                outgoing: Vec::new(),
                prev_active: Vec::new(),
                iteration: 0,
                active_cells: Vec::new(),
                dirty_segments: Vec::new(),
                active_segments: Vec::new(),
                matching_segments: Vec::new(),
                num_active_connected: Vec::new(),
                num_active_potential: Vec::new(),
                predicted_columns: Vec::new(),
                pot_scratch: Vec::new(),
                conn_scratch: Vec::new(),
            },
            calibrator: AnomalyLikelihoodCalibrator {
                learning_period: 0,
                num_estimation_samples: 0,
                scores: Vec::new(),
                short_window: VecDeque::new(),
                num_scores: 0,
                mean: 0.0,
                std_dev: 0.0,
            },
            value_min: None,
            value_max: None,
        }
    }
}

impl HtmEngine {
    pub fn new(
        min_val: f64,
        max_val: f64,
        probationary_period: usize,
        likelihood: bool,
        num_columns: usize,
        num_cells_per_column: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        Self::new_with_rng(
            min_val,
            max_val,
            probationary_period,
            likelihood,
            num_columns,
            num_cells_per_column,
            Mt19937::from_seed(seed),
        )
    }

    pub fn new_with_rng(
        min_val: f64,
        max_val: f64,
        probationary_period: usize,
        likelihood: bool,
        num_columns: usize,
        num_cells_per_column: usize,
        mut rng: Mt19937,
    ) -> KernelResult<Self> {
        if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
            return Err(KernelError::InvalidArgument(format!(
                "min_val ({min_val}) must be finite and at most max_val ({max_val})."
            )));
        }
        if probationary_period == 0 {
            return Err(KernelError::InvalidArgument(
                "probationary_period must be >= 1.".into(),
            ));
        }
        if num_columns < 2 {
            return Err(KernelError::InvalidArgument(
                "num_columns must be >= 2.".into(),
            ));
        }
        if num_cells_per_column == 0 {
            return Err(KernelError::InvalidArgument(
                "num_cells_per_column must be >= 1.".into(),
            ));
        }
        let span = (max_val - min_val) * (1.0 + 2.0 * RANGE_PADDING);
        let resolution = (if span > 0.0 { span } else { 1.0 } / NUM_BUCKETS).max(MIN_RESOLUTION);
        let encoder = ScalarEncoder::new(resolution, &mut rng);
        let spatial_pooler = SpatialPooler::new(num_columns, &mut rng);
        let temporal_memory = TemporalMemory::new(num_columns, num_cells_per_column);
        let learning_period = probationary_period / 2;
        let calibrator = AnomalyLikelihoodCalibrator::new(
            learning_period,
            probationary_period - learning_period,
        );
        Ok(Self {
            min_val,
            max_val,
            probationary_period,
            likelihood,
            num_columns,
            num_cells_per_column,
            rng,
            encoder,
            spatial_pooler,
            temporal_memory,
            calibrator,
            value_min: None,
            value_max: None,
        })
    }

    #[inline]
    fn check_input(x: &[f64]) -> KernelResult<(f64, f64)> {
        if x.len() != 2 {
            return Err(KernelError::ShapeMismatch(format!(
                "HTM expects 2 features [timestamp, value], got {}",
                x.len()
            )));
        }
        if x[0].is_nan() || x[1].is_nan() {
            return Err(KernelError::NanInput("HTM"));
        }
        if !x[0].is_finite() || !x[1].is_finite() {
            return Err(KernelError::NonFiniteInput);
        }
        Ok((x[0], x[1]))
    }

    #[inline]
    fn active_inputs(&mut self, timestamp: f64, value: f64, learn: bool) -> [usize; 42] {
        let mut tod = [0usize; TIME_OF_DAY_WIDTH];
        let mut val_bits = [0usize; VALUE_WIDTH];
        encode_time_of_day_into(timestamp, &mut tod);
        if learn {
            self.encoder.encode_learn(value, &mut self.rng, &mut val_bits);
        } else {
            self.encoder.encode_no_learn(value, &self.rng, &mut val_bits);
        }
        let mut combined = [0usize; TIME_OF_DAY_WIDTH + VALUE_WIDTH];
        combined[..TIME_OF_DAY_WIDTH].copy_from_slice(&tod);
        for (dst, &src) in combined[TIME_OF_DAY_WIDTH..].iter_mut().zip(val_bits.iter()) {
            *dst = TIME_OF_DAY_SIZE + src;
        }
        combined
    }

    #[inline]
    fn is_spatial_anomaly(&self, value: f64) -> bool {
        if let (Some(vmin), Some(vmax)) = (self.value_min, self.value_max) {
            let tol = (vmax - vmin) * SPATIAL_TOLERANCE;
            return tol > 0.0 && (value < vmin - tol || value > vmax + tol);
        }
        false
    }

    #[inline]
    fn update_bounds(&mut self, value: f64) {
        self.value_min = Some(self.value_min.map_or(value, |v| v.min(value)));
        self.value_max = Some(self.value_max.map_or(value, |v| v.max(value)));
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.min_val);
        w.write_f64(self.max_val);
        w.write_usize(self.probationary_period);
        w.write_bool(self.likelihood);
        w.write_usize(self.num_columns);
        w.write_usize(self.num_cells_per_column);
        self.rng.write_snapshot(&mut w);
        self.encoder.write_snapshot(&mut w);
        self.spatial_pooler.write_snapshot(&mut w);
        self.temporal_memory.write_snapshot(&mut w);
        self.calibrator.write_snapshot(&mut w);
        w.write_option_f64(self.value_min);
        w.write_option_f64(self.value_max);
        w.finish(ModelTag::Htm)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Htm)?;
        let min_val = r.read_f64()?;
        let max_val = r.read_f64()?;
        let probationary_period = r.read_usize()?;
        let likelihood = r.read_bool()?;
        let num_columns = r.read_usize()?;
        let num_cells_per_column = r.read_usize()?;
        let rng = Mt19937::read_snapshot(&mut r)?;
        let encoder = ScalarEncoder::read_snapshot(&mut r)?;
        let spatial_pooler = SpatialPooler::read_snapshot(&mut r)?;
        let temporal_memory = TemporalMemory::read_snapshot(&mut r)?;
        let calibrator = AnomalyLikelihoodCalibrator::read_snapshot(&mut r)?;
        let value_min = r.read_option_f64()?;
        let value_max = r.read_option_f64()?;
        r.finish()?;
        Ok(Self {
            min_val,
            max_val,
            probationary_period,
            likelihood,
            num_columns,
            num_cells_per_column,
            rng,
            encoder,
            spatial_pooler,
            temporal_memory,
            calibrator,
            value_min,
            value_max,
        })
    }
}

impl StreamingDetector for HtmEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        let (ts, value) = Self::check_input(x)?;
        let inputs = self.active_inputs(ts, value, true);
        let mut cols = Vec::with_capacity(self.spatial_pooler.num_active);
        self.spatial_pooler.compute(&inputs, true, &mut cols);
        let raw = self.temporal_memory.score(&cols);
        self.temporal_memory.fit(&cols, &mut self.rng);
        self.calibrator.fit_partial(raw);
        self.update_bounds(value);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        let (ts, value) = Self::check_input(x)?;
        if self.is_spatial_anomaly(value) {
            return Ok(1.0);
        }
        let mut tod = [0usize; TIME_OF_DAY_WIDTH];
        let mut val_bits = [0usize; VALUE_WIDTH];
        encode_time_of_day_into(ts, &mut tod);
        self.encoder.encode_no_learn(value, &self.rng, &mut val_bits);
        let mut inputs = [0usize; TIME_OF_DAY_WIDTH + VALUE_WIDTH];
        inputs[..TIME_OF_DAY_WIDTH].copy_from_slice(&tod);
        for (dst, &src) in inputs[TIME_OF_DAY_WIDTH..].iter_mut().zip(val_bits.iter()) {
            *dst = TIME_OF_DAY_SIZE + src;
        }
        let mut cols = Vec::with_capacity(self.spatial_pooler.num_active);
        self.spatial_pooler.compute_readonly(&inputs, &mut cols);
        let raw = self.temporal_memory.score(&cols);
        Ok(if self.likelihood {
            self.calibrator.transform_partial(raw)
        } else {
            raw
        })
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        let (ts, value) = Self::check_input(x)?;
        let spatial_anom = self.is_spatial_anomaly(value);
        let inputs = self.active_inputs(ts, value, true);
        let mut cols = Vec::with_capacity(self.spatial_pooler.num_active);
        self.spatial_pooler.compute(&inputs, true, &mut cols);
        let raw = self.temporal_memory.score(&cols);
        let out = if spatial_anom {
            self.calibrator.fit_partial(raw);
            1.0
        } else if self.likelihood {
            self.calibrator.fit_transform_partial(raw)
        } else {
            self.calibrator.fit_partial(raw);
            raw
        };
        self.temporal_memory.fit(&cols, &mut self.rng);
        self.update_bounds(value);
        Ok(out)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "HtmEngine", module = "pysad_kernels")]
pub struct PyHtmEngine {
    pub(crate) inner: HtmEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyHtmEngine {
    #[new]
    #[pyo3(signature = (min_val=None, max_val=None, probationary_period=750, likelihood=true, num_columns=2048, num_cells_per_column=32, seed=0, mt_keys=None, mt_pos=624, mt_has_gauss=0, mt_gauss=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        min_val: Option<f64>,
        max_val: Option<f64>,
        probationary_period: usize,
        likelihood: bool,
        num_columns: usize,
        num_cells_per_column: usize,
        seed: u32,
        mt_keys: Option<Vec<u32>>,
        mt_pos: usize,
        mt_has_gauss: i32,
        mt_gauss: f64,
    ) -> PyResult<Self> {
        let (Some(lo), Some(hi)) = (min_val, max_val) else {
            if min_val.is_none() && max_val.is_none() {
                return Ok(Self {
                    inner: HtmEngine::default(),
                });
            }
            return Err(KernelError::InvalidArgument(
                "min_val and max_val must both be provided".into(),
            )
            .into());
        };
        let rng = match mt_keys {
            Some(keys) => Mt19937::from_state_slice(&keys, mt_pos, mt_has_gauss, mt_gauss)?,
            None => Mt19937::from_seed(seed),
        };
        Ok(Self {
            inner: HtmEngine::new_with_rng(
                lo,
                hi,
                probationary_period,
                likelihood,
                num_columns,
                num_cells_per_column,
                rng,
            )?,
        })
    }

    #[getter]
    fn value_min(&self) -> Option<f64> {
        self.inner.value_min
    }

    #[getter]
    fn value_max(&self) -> Option<f64> {
        self.inner.value_max
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        Ok(self.inner.fit_partial(x.as_slice()?)?)
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(self.inner.score_partial(x.as_slice()?)?)
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(self.inner.fit_score_partial(x.as_slice()?)?)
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
            inner: HtmEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = HtmEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_matches_known_values() {
        assert!((erfc_nonneg_f64(0.0) - 1.0).abs() < 1e-14);
        assert!((erfc_nonneg_f64(1.0) - 0.1572992070502851).abs() < 1e-14);
        assert!((erfc_nonneg_f64(3.0) - 2.209049699858544e-5).abs() < 1e-14);
        assert!((erfc_nonneg_f64(4.5) - 1.9661604421912554e-10).abs() < 1e-18);
    }

    #[test]
    fn htm_fit_score_spatial_anomaly_and_snapshot() {
        let mut eng = HtmEngine::new(0.0, 1.0, 10, true, 64, 4, 0).unwrap();
        for i in 0..20 {
            let v = 0.2 + 0.05 * ((i % 3) as f64);
            let s = eng.fit_score_partial(&[(i as f64) * 3600.0, v]).unwrap();
            assert!(s.is_finite());
        }
        assert_eq!(eng.score_partial(&[72000.0, 5.0]).unwrap(), 1.0);
        let snap = eng.to_bytes();
        let restored = HtmEngine::from_bytes(&snap).unwrap();
        assert_eq!(
            eng.score_partial(&[72000.0, 0.2]).unwrap(),
            restored.score_partial(&[72000.0, 0.2]).unwrap()
        );
    }
}
