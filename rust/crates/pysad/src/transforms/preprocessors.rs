use std::collections::VecDeque;

use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::dot_f64;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone, Default)]
pub struct MinMaxScalerEngine {
    pub num_features: usize,
    pub count: usize,
    pub mins: Vec<f64>,
    pub maxs: Vec<f64>,
}

impl MinMaxScalerEngine {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.count == 0 && self.num_features == 0 {
            self.num_features = d;
            self.mins = vec![f64::INFINITY; d];
            self.maxs = vec![f64::NEG_INFINITY; d];
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        self.count += 1;
        for (j, &v) in x.iter().enumerate() {
            if v < self.mins[j] {
                self.mins[j] = v;
            }
            if v > self.maxs[j] {
                self.maxs[j] = v;
            }
        }
        Ok(())
    }

    pub fn transform_into(&self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if out.len() != x.len() {
            return Err(KernelError::ShapeMismatch(format!(
                "Output length {} does not match input {}",
                out.len(),
                x.len()
            )));
        }
        if self.count == 0 {
            out.copy_from_slice(x);
            return Ok(());
        }
        let d = self.num_features;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        for j in 0..d {
            let range = self.maxs[j] - self.mins[j];
            out[j] = if range == 0.0 {
                0.0
            } else {
                (x[j] - self.mins[j]) / range
            };
        }
        Ok(())
    }

    pub fn fit_transform_partial_into(&mut self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        self.fit_partial(x)?;
        self.transform_into(x, out)
    }

    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.fit_transform_partial_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn transform_batch(
        &self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.transform_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_features);
        w.write_usize(self.count);
        w.write_vec_f64(&self.mins);
        w.write_vec_f64(&self.maxs);
        w.finish(ModelTag::MinMaxScaler)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::MinMaxScaler)?;
        let num_features = r.read_usize()?;
        let count = r.read_usize()?;
        let mins = r.read_vec_f64(10_000_000)?;
        let maxs = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Ok(Self {
            num_features,
            count,
            mins,
            maxs,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct InstanceStandardScalerEngine;

impl InstanceStandardScalerEngine {
    pub fn new() -> Self {
        Self
    }

    pub fn fit_partial(&mut self, _x: &[f64]) -> KernelResult<()> {
        Ok(())
    }

    pub fn transform_into(&self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if out.len() != x.len() {
            return Err(KernelError::ShapeMismatch(format!(
                "Output length {} does not match input {}",
                out.len(),
                x.len()
            )));
        }
        let d = x.len();
        if d == 0 {
            return Ok(());
        }
        if x[0].is_finite() && x.iter().all(|&v| v == x[0]) {
            out.fill(0.0);
            return Ok(());
        }
        let d_f = d as f64;
        let mean = x.iter().sum::<f64>() / d_f;
        let var = x
            .iter()
            .map(|&v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f64>()
            / d_f;
        let std = var.sqrt();
        for (dst, &v) in out.iter_mut().zip(x.iter()) {
            *dst = (v - mean) / std;
        }
        Ok(())
    }

    pub fn fit_transform_partial_into(&mut self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        self.transform_into(x, out)
    }

    pub fn transform_batch(
        &self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.transform_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        SnapshotWriter::new().finish(ModelTag::InstanceStandardScaler)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let r = SnapshotReader::open(bytes, ModelTag::InstanceStandardScaler)?;
        r.finish()?;
        Ok(Self)
    }
}

#[derive(Debug, Clone)]
pub struct InstanceUnitNormScalerEngine {
    pub pow: f64,
}

impl Default for InstanceUnitNormScalerEngine {
    fn default() -> Self {
        Self { pow: 2.0 }
    }
}

impl InstanceUnitNormScalerEngine {
    pub fn new(pow: f64) -> Self {
        Self { pow }
    }

    pub fn fit_partial(&mut self, _x: &[f64]) -> KernelResult<()> {
        Ok(())
    }

    #[inline]
    fn vector_norm(&self, x: &[f64]) -> f64 {
        let p = self.pow;
        if p == 2.0 {
            x.iter().map(|&v| v * v).sum::<f64>().sqrt()
        } else if p == 1.0 {
            x.iter().map(|&v| v.abs()).sum::<f64>()
        } else if p == f64::INFINITY {
            x.iter().map(|&v| v.abs()).fold(0.0_f64, f64::max)
        } else if p == f64::NEG_INFINITY {
            x.iter().map(|&v| v.abs()).fold(f64::INFINITY, f64::min)
        } else if p == 0.0 {
            x.iter().filter(|&&v| v != 0.0).count() as f64
        } else {
            x.iter().map(|&v| v.abs().powf(p)).sum::<f64>().powf(1.0 / p)
        }
    }

    pub fn transform_into(&self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if out.len() != x.len() {
            return Err(KernelError::ShapeMismatch(format!(
                "Output length {} does not match input {}",
                out.len(),
                x.len()
            )));
        }
        if x.is_empty() {
            return Ok(());
        }
        let norm = self.vector_norm(x);
        if norm == 0.0 {
            out.copy_from_slice(x);
            return Ok(());
        }
        for (dst, &v) in out.iter_mut().zip(x.iter()) {
            *dst = v / norm;
        }
        Ok(())
    }

    pub fn fit_transform_partial_into(&mut self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        self.transform_into(x, out)
    }

    pub fn transform_batch(
        &self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.transform_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.pow);
        w.finish(ModelTag::InstanceUnitNormScaler)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::InstanceUnitNormScaler)?;
        let pow = r.read_f64()?;
        r.finish()?;
        Ok(Self { pow })
    }
}

#[derive(Debug, Clone)]
pub struct ShingleTransformerEngine {
    pub shingle_size: usize,
    recent: VecDeque<Vec<f64>>,
}

impl Default for ShingleTransformerEngine {
    fn default() -> Self {
        Self::new(1).expect("default shingle_size is valid")
    }
}

impl ShingleTransformerEngine {
    pub fn new(shingle_size: usize) -> KernelResult<Self> {
        if shingle_size < 1 {
            return Err(KernelError::InvalidArgument(format!(
                "shingle_size must be at least 1, got {shingle_size}."
            )));
        }
        Ok(Self {
            shingle_size,
            recent: VecDeque::with_capacity(shingle_size - 1),
        })
    }

    pub fn full(&self) -> bool {
        self.recent.len() == self.shingle_size - 1
    }

    fn validate_point(&self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::InvalidArgument(
                "ShingleTransformer expected a 1-D point, got an input of shape (0,).".into(),
            ));
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(KernelError::InvalidArgument(
                "ShingleTransformer got a point with non-finite values.".into(),
            ));
        }
        if let Some(first) = self.recent.front() {
            if x.len() != first.len() {
                return Err(KernelError::InvalidArgument(format!(
                    "ShingleTransformer got a point with {} features after points with {}.",
                    x.len(),
                    first.len()
                )));
            }
        }
        Ok(())
    }

    pub fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        self.validate_point(x)?;
        if self.shingle_size > 1 {
            if self.recent.len() == self.shingle_size - 1 {
                self.recent.pop_front();
            }
            self.recent.push_back(x.to_vec());
        }
        Ok(())
    }

    pub fn transform_into(&self, x: &[f64], out: &mut Vec<f64>) -> KernelResult<()> {
        self.validate_point(x)?;
        let d = x.len();
        out.clear();
        out.reserve(self.shingle_size * d);
        let missing = (self.shingle_size - 1).saturating_sub(self.recent.len());
        let fill = self.recent.front().map(Vec::as_slice).unwrap_or(x);
        for _ in 0..missing {
            out.extend_from_slice(fill);
        }
        for prev in &self.recent {
            out.extend_from_slice(prev);
        }
        out.extend_from_slice(x);
        Ok(())
    }

    pub fn fit_transform_partial_into(&mut self, x: &[f64], out: &mut Vec<f64>) -> KernelResult<()> {
        self.transform_into(x, out)?;
        self.fit_partial(x)
    }

    fn validate_batch(&self, x: &[f64], n: usize, d: usize) -> KernelResult<()> {
        if n == 0 {
            return Ok(());
        }
        if d == 0 {
            return Err(KernelError::InvalidArgument(
                "ShingleTransformer expected a 1-D point, got an input of shape (0,).".into(),
            ));
        }
        if let Some(first) = self.recent.front() {
            if d != first.len() {
                return Err(KernelError::InvalidArgument(format!(
                    "ShingleTransformer got a point with {d} features after points with {}.",
                    first.len()
                )));
            }
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(KernelError::InvalidArgument(
                "ShingleTransformer got a point with non-finite values.".into(),
            ));
        }
        Ok(())
    }

    fn build_prefix(&self, d: usize, first_row: &[f64]) -> Vec<f64> {
        let k = self.shingle_size;
        let mut prefix = Vec::with_capacity((k - 1) * d);
        let missing = (k - 1).saturating_sub(self.recent.len());
        let fill = self.recent.front().map(Vec::as_slice).unwrap_or(first_row);
        for _ in 0..missing {
            prefix.extend_from_slice(fill);
        }
        for prev in &self.recent {
            prefix.extend_from_slice(prev);
        }
        prefix
    }

    pub fn fit_batch(&mut self, x: &[f64], n: usize, d: usize) -> KernelResult<()> {
        self.validate_batch(x, n, d)?;
        let k = self.shingle_size;
        if n > 0 && k > 1 {
            let keep = (k - 1).min(n);
            for i in (n - keep)..n {
                if self.recent.len() == k - 1 {
                    self.recent.pop_front();
                }
                self.recent.push_back(x[i * d..(i + 1) * d].to_vec());
            }
        }
        Ok(())
    }

    pub fn transform_batch(&self, x: &[f64], n: usize, d: usize) -> KernelResult<Vec<f64>> {
        self.validate_batch(x, n, d)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let k = self.shingle_size;
        if k == 1 {
            return Ok(x.to_vec());
        }
        let out_d = k * d;
        let prefix_len = (k - 1) * d;
        let mut out = vec![0.0f64; n * out_d];
        if self.recent.is_empty() {
            for (i, dst) in out.chunks_exact_mut(out_d).enumerate() {
                let row = &x[i * d..(i + 1) * d];
                for slot in dst.chunks_exact_mut(d) {
                    slot.copy_from_slice(row);
                }
            }
            return Ok(out);
        }
        let prefix = self.build_prefix(d, &x[..d]);
        for (i, dst) in out.chunks_exact_mut(out_d).enumerate() {
            dst[..prefix_len].copy_from_slice(&prefix);
            dst[prefix_len..].copy_from_slice(&x[i * d..(i + 1) * d]);
        }
        Ok(out)
    }

    pub fn fit_transform_batch(&mut self, x: &[f64], n: usize, d: usize) -> KernelResult<Vec<f64>> {
        self.validate_batch(x, n, d)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let k = self.shingle_size;
        if k == 1 {
            return Ok(x.to_vec());
        }
        let out_d = k * d;
        let mut out = vec![0.0f64; n * out_d];
        let prefix = self.build_prefix(d, &x[..d]);
        let warmup = (k - 1).min(n);
        for (i, dst) in out.chunks_exact_mut(out_d).take(warmup).enumerate() {
            let p_start = i * d;
            let p_len = prefix.len() - p_start;
            dst[..p_len].copy_from_slice(&prefix[p_start..]);
            dst[p_len..].copy_from_slice(&x[..(i + 1) * d]);
        }
        for i in warmup..n {
            let src_start = (i + 1 - k) * d;
            let dst_start = i * out_d;
            out[dst_start..dst_start + out_d].copy_from_slice(&x[src_start..src_start + out_d]);
        }
        let keep = warmup;
        for i in (n - keep)..n {
            if self.recent.len() == k - 1 {
                self.recent.pop_front();
            }
            self.recent.push_back(x[i * d..(i + 1) * d].to_vec());
        }
        Ok(out)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.shingle_size);
        w.write_usize(self.recent.len());
        let dim = self.recent.front().map_or(0, Vec::len);
        w.write_usize(dim);
        for item in &self.recent {
            w.write_vec_f64(item);
        }
        w.finish(ModelTag::ShingleTransformer)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::ShingleTransformer)?;
        let shingle_size = r.read_usize()?;
        if shingle_size < 1 {
            return Err(KernelError::CorruptSnapshot(
                "ShingleTransformer shingle_size must be >= 1".into(),
            ));
        }
        let len = r.read_usize()?;
        let _dim = r.read_usize()?;
        if len > shingle_size {
            return Err(KernelError::CorruptSnapshot(
                "ShingleTransformer history length exceeds capacity".into(),
            ));
        }
        let mut recent = VecDeque::with_capacity(shingle_size - 1);
        for _ in 0..len {
            recent.push_back(r.read_vec_f64(10_000_000)?);
        }
        r.finish()?;
        Ok(Self {
            shingle_size,
            recent,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SeasonalTrendDecomposerEngine {
    pub season_length: usize,
    pub trend_window: usize,
    pub num_seen: usize,
    dim: usize,
    window: VecDeque<Vec<f64>>,
    window_sum: Vec<f64>,
    seasonal_sums: Vec<f64>,
    seasonal_counts: Vec<f64>,
}

impl Default for SeasonalTrendDecomposerEngine {
    fn default() -> Self {
        Self::new(1, None).expect("default SeasonalTrendDecomposer is valid")
    }
}

impl SeasonalTrendDecomposerEngine {
    pub fn new(season_length: usize, trend_window: Option<usize>) -> KernelResult<Self> {
        if season_length < 1 {
            return Err(KernelError::InvalidArgument(
                "season_length must be greater than 0.".into(),
            ));
        }
        let tw = match trend_window {
            Some(v) => {
                if v < 1 {
                    return Err(KernelError::InvalidArgument(
                        "trend_window must be greater than 0.".into(),
                    ));
                }
                v
            }
            None => season_length,
        };
        Ok(Self {
            season_length,
            trend_window: tw,
            num_seen: 0,
            dim: 0,
            window: VecDeque::with_capacity(tw.min(4096)),
            window_sum: Vec::new(),
            seasonal_sums: Vec::new(),
            seasonal_counts: Vec::new(),
        })
    }

    fn init_state(&mut self, d: usize) {
        self.dim = d;
        self.window_sum = vec![0.0; d];
        self.seasonal_sums = vec![0.0; self.season_length * d];
        self.seasonal_counts = vec![0.0; self.season_length];
    }

    fn push_window(&mut self, x: &[f64]) {
        let d = self.dim;
        if self.window.len() == self.trend_window {
            let evicted = self.window.pop_front().unwrap();
            self.window.push_back(x.to_vec());
            if (self.num_seen & 4095) == 4095 {
                self.window_sum.fill(0.0);
                for row in &self.window {
                    for (acc, &v) in self.window_sum.iter_mut().zip(row.iter()) {
                        *acc += v;
                    }
                }
            } else {
                for j in 0..d {
                    self.window_sum[j] = self.window_sum[j] - evicted[j] + x[j];
                }
            }
        } else {
            self.window.push_back(x.to_vec());
            for j in 0..d {
                self.window_sum[j] += x[j];
            }
        }
    }

    pub fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if self.dim == 0 && self.seasonal_sums.is_empty() {
            self.init_state(x.len());
        } else if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        let d = self.dim;
        let phase = self.num_seen % self.season_length;
        self.push_window(x);
        if self.window.len() == self.trend_window {
            let wlen = self.window.len() as f64;
            let row = &mut self.seasonal_sums[phase * d..(phase + 1) * d];
            for j in 0..d {
                row[j] += x[j] - self.window_sum[j] / wlen;
            }
            self.seasonal_counts[phase] += 1.0;
        }
        self.num_seen += 1;
        Ok(())
    }

    pub fn transform_into(&self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if out.len() != x.len() {
            return Err(KernelError::ShapeMismatch(format!(
                "Output length {} does not match input {}",
                out.len(),
                x.len()
            )));
        }
        if self.dim == 0 && self.seasonal_sums.is_empty() {
            out.copy_from_slice(x);
            return Ok(());
        }
        let d = self.dim;
        if x.len() != d {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {d} features, got {}",
                x.len()
            )));
        }
        let phase = self.num_seen % self.season_length;
        let has_win = !self.window.is_empty();
        let wlen = self.window.len() as f64;
        let sc = self.seasonal_counts[phase];
        let srow = &self.seasonal_sums[phase * d..(phase + 1) * d];
        for j in 0..d {
            let tr = if has_win {
                self.window_sum[j] / wlen
            } else {
                0.0
            };
            let se = if sc == 0.0 { 0.0 } else { srow[j] / sc };
            out[j] = x[j] - tr - se;
        }
        Ok(())
    }

    pub fn fit_transform_partial_into(&mut self, x: &[f64], out: &mut [f64]) -> KernelResult<()> {
        if out.len() != x.len() {
            return Err(KernelError::ShapeMismatch(format!(
                "Output length {} does not match input {}",
                out.len(),
                x.len()
            )));
        }
        if self.dim == 0 && self.seasonal_sums.is_empty() {
            self.init_state(x.len());
        } else if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        let d = self.dim;
        let phase = self.num_seen % self.season_length;
        self.push_window(x);
        let wlen = self.window.len() as f64;
        if self.window.len() == self.trend_window {
            let row = &mut self.seasonal_sums[phase * d..(phase + 1) * d];
            for j in 0..d {
                row[j] += x[j] - self.window_sum[j] / wlen;
            }
            self.seasonal_counts[phase] += 1.0;
        }
        let sc = self.seasonal_counts[phase];
        let srow = &self.seasonal_sums[phase * d..(phase + 1) * d];
        for j in 0..d {
            let tr = self.window_sum[j] / wlen;
            let se = if sc == 0.0 { 0.0 } else { srow[j] / sc };
            out[j] = x[j] - tr - se;
        }
        self.num_seen += 1;
        Ok(())
    }

    pub fn transform_batch(
        &self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.transform_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            self.fit_transform_partial_into(&x[i * d..(i + 1) * d], &mut out[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.season_length);
        w.write_usize(self.trend_window);
        w.write_usize(self.num_seen);
        w.write_usize(self.dim);
        w.write_usize(self.window.len());
        for row in &self.window {
            w.write_vec_f64(row);
        }
        w.write_vec_f64(&self.window_sum);
        w.write_vec_f64(&self.seasonal_sums);
        w.write_vec_f64(&self.seasonal_counts);
        w.finish(ModelTag::SeasonalTrendDecomposer)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::SeasonalTrendDecomposer)?;
        let season_length = r.read_usize()?;
        let trend_window = r.read_usize()?;
        let num_seen = r.read_usize()?;
        let dim = r.read_usize()?;
        let wlen = r.read_usize()?;
        let mut window = VecDeque::with_capacity(wlen);
        for _ in 0..wlen {
            window.push_back(r.read_vec_f64(10_000_000)?);
        }
        let window_sum = r.read_vec_f64(10_000_000)?;
        let seasonal_sums = r.read_vec_f64(10_000_000)?;
        let seasonal_counts = r.read_vec_f64(10_000_000)?;
        r.finish()?;
        Ok(Self {
            season_length,
            trend_window,
            num_seen,
            dim,
            window,
            window_sum,
            seasonal_sums,
            seasonal_counts,
        })
    }
}

#[inline]
fn murmurhash3_x86_32(seed: u32, key: &[u8]) -> u32 {
    const C1: u32 = 0xCC9E_2D51;
    const C2: u32 = 0x1B87_3593;
    let mut h1 = seed;
    let nblocks = key.len() / 4;
    for block in 0..nblocks {
        let off = block * 4;
        let mut k1 = u32::from_le_bytes([key[off], key[off + 1], key[off + 2], key[off + 3]]);
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(13).wrapping_mul(5).wrapping_add(0xE654_6B64);
    }
    let tail = &key[nblocks * 4..];
    if !tail.is_empty() {
        let mut k1 = 0u32;
        if tail.len() >= 3 {
            k1 ^= (tail[2] as u32) << 16;
        }
        if tail.len() >= 2 {
            k1 ^= (tail[1] as u32) << 8;
        }
        k1 ^= tail[0] as u32;
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h1 ^= k1;
    }
    h1 ^= key.len() as u32;
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85EB_CA6B);
    h1 ^= h1 >> 13;
    h1 = h1.wrapping_mul(0xC2B2_AE35);
    h1 ^= h1 >> 16;
    h1
}

#[derive(Debug, Clone)]
pub struct StreamhashProjectorEngine {
    pub num_components: usize,
    pub density: f64,
    constant: f64,
    cached_ndim: Option<usize>,
    r_mat: Vec<f64>,
    pos_offsets: Vec<usize>,
    pos_cols: Vec<usize>,
    neg_offsets: Vec<usize>,
    neg_cols: Vec<usize>,
}

impl Default for StreamhashProjectorEngine {
    fn default() -> Self {
        Self::new(1, 1.0 / 3.0).expect("default StreamhashProjector is valid")
    }
}

impl StreamhashProjectorEngine {
    pub fn new(num_components: usize, density: f64) -> KernelResult<Self> {
        if num_components < 1 {
            return Err(KernelError::InvalidArgument(
                "num_components must be at least 1.".into(),
            ));
        }
        if !density.is_finite() || density <= 0.0 {
            return Err(KernelError::InvalidArgument(
                "density must be positive.".into(),
            ));
        }
        let constant = (1.0 / density).sqrt() / (num_components as f64).sqrt();
        Ok(Self {
            num_components,
            density,
            constant,
            cached_ndim: None,
            r_mat: Vec::new(),
            pos_offsets: Vec::new(),
            pos_cols: Vec::new(),
            neg_offsets: Vec::new(),
            neg_cols: Vec::new(),
        })
    }

    fn rebuild_sparse(&mut self) {
        let Some(ndim) = self.cached_ndim else {
            self.pos_offsets.clear();
            self.pos_cols.clear();
            self.neg_offsets.clear();
            self.neg_cols.clear();
            return;
        };
        let m = self.num_components;
        self.pos_offsets.clear();
        self.pos_offsets.reserve(m + 1);
        self.neg_offsets.clear();
        self.neg_offsets.reserve(m + 1);
        self.pos_cols.clear();
        self.neg_cols.clear();
        self.pos_offsets.push(0);
        self.neg_offsets.push(0);
        for i in 0..m {
            let row = &self.r_mat[i * ndim..(i + 1) * ndim];
            for (j, &v) in row.iter().enumerate() {
                if v > 0.0 {
                    self.pos_cols.push(j);
                } else if v < 0.0 {
                    self.neg_cols.push(j);
                }
            }
            self.pos_offsets.push(self.pos_cols.len());
            self.neg_offsets.push(self.neg_cols.len());
        }
    }

    fn ensure_matrix(&mut self, ndim: usize) {
        if self.cached_ndim == Some(ndim) {
            return;
        }
        let m = self.num_components;
        let half_d = self.density / 2.0;
        let mut r = vec![0.0f64; m * ndim];
        let mut key_buf = Vec::with_capacity(16);
        let keys: Vec<Vec<u8>> = (0..ndim)
            .map(|col| {
                key_buf.clear();
                key_buf.extend_from_slice(col.to_string().as_bytes());
                key_buf.clone()
            })
            .collect();
        for (i, row) in r.chunks_exact_mut(ndim).enumerate() {
            let seed = i as u32;
            for (j, cell) in row.iter_mut().enumerate() {
                let h = murmurhash3_x86_32(seed, &keys[j]);
                let hv = (h as f64) / 4_294_967_295.0;
                *cell = if hv <= half_d {
                    -self.constant
                } else if hv <= self.density {
                    self.constant
                } else {
                    0.0
                };
            }
        }
        self.r_mat = r;
        self.cached_ndim = Some(ndim);
        self.rebuild_sparse();
    }

    #[inline]
    fn project_row_sparse(&self, row: &[f64], dst: &mut [f64]) {
        let c = self.constant;
        for (i, out_val) in dst.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for &col in &self.pos_cols[self.pos_offsets[i]..self.pos_offsets[i + 1]] {
                acc += row[col];
            }
            for &col in &self.neg_cols[self.neg_offsets[i]..self.neg_offsets[i + 1]] {
                acc -= row[col];
            }
            *out_val = acc * c;
        }
    }

    pub fn fit_partial(&mut self, _x: &[f64]) -> KernelResult<()> {
        Ok(())
    }

    pub fn transform_into(&mut self, x: &[f64], out: &mut Vec<f64>) -> KernelResult<()> {
        let d = x.len();
        self.ensure_matrix(d);
        out.resize(self.num_components, 0.0);
        if x.iter().all(|v| v.is_finite()) {
            self.project_row_sparse(x, out);
        } else {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = dot_f64(&self.r_mat[i * d..(i + 1) * d], x);
            }
        }
        Ok(())
    }

    pub fn fit_transform_partial_into(&mut self, x: &[f64], out: &mut Vec<f64>) -> KernelResult<()> {
        self.transform_into(x, out)
    }

    pub fn transform_batch(&mut self, x: &[f64], n: usize, d: usize) -> Vec<f64> {
        let m = self.num_components;
        if n == 0 {
            return Vec::new();
        }
        self.ensure_matrix(d);
        let mut out = vec![0.0f64; n * m];
        if x.iter().all(|v| v.is_finite()) {
            for (r_idx, dst) in out.chunks_exact_mut(m).enumerate() {
                self.project_row_sparse(&x[r_idx * d..(r_idx + 1) * d], dst);
            }
        } else {
            for (r_idx, dst) in out.chunks_exact_mut(m).enumerate() {
                let row = &x[r_idx * d..(r_idx + 1) * d];
                for (c_idx, out_val) in dst.iter_mut().enumerate() {
                    *out_val = dot_f64(&self.r_mat[c_idx * d..(c_idx + 1) * d], row);
                }
            }
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.num_components);
        w.write_f64(self.density);
        w.write_option_usize(self.cached_ndim);
        w.write_vec_f64(&self.r_mat);
        w.finish(ModelTag::StreamhashProjector)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::StreamhashProjector)?;
        let num_components = r.read_usize()?;
        let density = r.read_f64()?;
        let cached_ndim = r.read_option_usize()?;
        let r_mat = r.read_vec_f64(50_000_000)?;
        r.finish()?;
        let mut eng = Self::new(num_components, density)?;
        eng.cached_ndim = cached_ndim;
        eng.r_mat = r_mat;
        eng.rebuild_sparse();
        Ok(eng)
    }
}

#[cfg(feature = "python")]
macro_rules! impl_py_stateless_row_scaler {
    ($py_name:ident, $rs_name:ident, $export:literal) => {
        #[pyclass(name = $export, module = "pysad_kernels")]
        pub struct $py_name {
            pub inner: $rs_name,
        }

        #[pymethods]
        impl $py_name {
            #[new]
            fn new() -> Self {
                Self {
                    inner: $rs_name::new(),
                }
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

            fn transform_partial<'py>(
                &self,
                py: Python<'py>,
                x: PyReadonlyArray1<'_, f64>,
            ) -> PyResult<Bound<'py, PyArray1<f64>>> {
                let arr = x.as_array();
                let owned;
                let sl = if let Some(s) = arr.as_slice() {
                    s
                } else {
                    owned = arr.iter().copied().collect::<Vec<f64>>();
                    &owned
                };
                let mut out = vec![0.0f64; sl.len()];
                self.inner.transform_into(sl, &mut out)?;
                Ok(out.into_pyarray(py))
            }

            fn fit_transform_partial<'py>(
                &mut self,
                py: Python<'py>,
                x: PyReadonlyArray1<'_, f64>,
            ) -> PyResult<Bound<'py, PyArray1<f64>>> {
                let arr = x.as_array();
                let owned;
                let sl = if let Some(s) = arr.as_slice() {
                    s
                } else {
                    owned = arr.iter().copied().collect::<Vec<f64>>();
                    &owned
                };
                let mut out = vec![0.0f64; sl.len()];
                self.inner.fit_transform_partial_into(sl, &mut out)?;
                Ok(out.into_pyarray(py))
            }

            fn transform_batch<'py>(
                &self,
                py: Python<'py>,
                x: PyReadonlyArray2<'_, f64>,
            ) -> PyResult<Bound<'py, PyArray2<f64>>> {
                let arr = x.as_array();
                let (n, d) = arr.dim();
                let owned;
                let sl = if let Some(s) = arr.as_slice() {
                    s
                } else {
                    owned = arr.iter().copied().collect::<Vec<f64>>();
                    &owned
                };
                let mut out = vec![0.0f64; n * d];
                py.detach(|| self.inner.transform_batch(sl, n, d, &mut out))?;
                PyArray1::from_vec(py, out).reshape([n, d])
            }

            fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                PyBytes::new(py, &self.inner.to_bytes())
            }

            #[classmethod]
            fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
                Ok(Self {
                    inner: $rs_name::from_bytes(data)?,
                })
            }

            fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
                self.to_bytes(py)
            }

            fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
                self.inner = $rs_name::from_bytes(state)?;
                Ok(())
            }
        }
    };
}

#[cfg(feature = "python")]
#[pyclass(name = "MinMaxScalerEngine", module = "pysad_kernels")]
pub struct PyMinMaxScalerEngine {
    pub inner: MinMaxScalerEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMinMaxScalerEngine {
    #[new]
    fn new() -> Self {
        Self {
            inner: MinMaxScalerEngine::new(),
        }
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

    fn transform_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.transform_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_transform_partial<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.fit_transform_partial_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| self.inner.transform_batch(sl, n, d, &mut out))?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| self.inner.fit_transform_batch(sl, n, d, &mut out))?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: MinMaxScalerEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = MinMaxScalerEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
impl_py_stateless_row_scaler!(
    PyInstanceStandardScalerEngine,
    InstanceStandardScalerEngine,
    "InstanceStandardScalerEngine"
);

#[cfg(feature = "python")]
#[pyclass(name = "InstanceUnitNormScalerEngine", module = "pysad_kernels")]
pub struct PyInstanceUnitNormScalerEngine {
    pub inner: InstanceUnitNormScalerEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyInstanceUnitNormScalerEngine {
    #[new]
    #[pyo3(signature = (pow=2.0))]
    fn new(pow: f64) -> Self {
        Self {
            inner: InstanceUnitNormScalerEngine::new(pow),
        }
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

    fn transform_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.transform_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_transform_partial<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.fit_transform_partial_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| self.inner.transform_batch(sl, n, d, &mut out))?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: InstanceUnitNormScalerEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = InstanceUnitNormScalerEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "ShingleTransformerEngine", module = "pysad_kernels")]
pub struct PyShingleTransformerEngine {
    pub inner: ShingleTransformerEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyShingleTransformerEngine {
    #[new]
    #[pyo3(signature = (shingle_size=1))]
    fn new(shingle_size: usize) -> PyResult<Self> {
        Ok(Self {
            inner: ShingleTransformerEngine::new(shingle_size)?,
        })
    }

    #[getter]
    fn full(&self) -> bool {
        self.inner.full()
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

    fn transform_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = Vec::new();
        self.inner.transform_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_transform_partial<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = Vec::new();
        self.inner.fit_transform_partial_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        py.detach(|| self.inner.fit_batch(sl, n, d))?;
        Ok(())
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let out = py.detach(|| self.inner.transform_batch(sl, n, d))?;
        PyArray1::from_vec(py, out).reshape([n, self.inner.shingle_size * d])
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let out = py.detach(|| self.inner.fit_transform_batch(sl, n, d))?;
        PyArray1::from_vec(py, out).reshape([n, self.inner.shingle_size * d])
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: ShingleTransformerEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = ShingleTransformerEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SeasonalTrendDecomposerEngine", module = "pysad_kernels")]
pub struct PySeasonalTrendDecomposerEngine {
    pub inner: SeasonalTrendDecomposerEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySeasonalTrendDecomposerEngine {
    #[new]
    #[pyo3(signature = (season_length=1, trend_window=None))]
    fn new(season_length: usize, trend_window: Option<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: SeasonalTrendDecomposerEngine::new(season_length, trend_window)?,
        })
    }

    #[getter]
    fn num_seen(&self) -> usize {
        self.inner.num_seen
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

    fn transform_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.transform_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_transform_partial<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; sl.len()];
        self.inner.fit_transform_partial_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn transform_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| self.inner.transform_batch(sl, n, d, &mut out))?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn fit_transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = vec![0.0f64; n * d];
        py.detach(|| self.inner.fit_transform_batch(sl, n, d, &mut out))?;
        PyArray1::from_vec(py, out).reshape([n, d])
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: SeasonalTrendDecomposerEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = SeasonalTrendDecomposerEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StreamhashProjectorEngine", module = "pysad_kernels")]
pub struct PyStreamhashProjectorEngine {
    pub inner: StreamhashProjectorEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStreamhashProjectorEngine {
    #[new]
    #[pyo3(signature = (num_components=1, density=None))]
    fn new(num_components: usize, density: Option<f64>) -> PyResult<Self> {
        Ok(Self {
            inner: StreamhashProjectorEngine::new(num_components, density.unwrap_or(1.0 / 3.0))?,
        })
    }

    fn fit_partial(&mut self, _x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        Ok(())
    }

    fn transform_partial<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let mut out = Vec::new();
        self.inner.transform_into(sl, &mut out)?;
        Ok(out.into_pyarray(py))
    }

    fn fit_transform_partial<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.transform_partial(py, x)
    }

    fn transform_batch<'py>(
        &mut self,
        py: Python<'py>,
        x: PyReadonlyArray2<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arr = x.as_array();
        let (n, d) = arr.dim();
        let owned;
        let sl = if let Some(s) = arr.as_slice() {
            s
        } else {
            owned = arr.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let out = py.detach(|| self.inner.transform_batch(sl, n, d));
        PyArray1::from_vec(py, out).reshape([n, self.inner.num_components])
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: StreamhashProjectorEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = StreamhashProjectorEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocessors_and_streamhash_roundtrip() {
        let mut mm = MinMaxScalerEngine::new();
        mm.fit_partial(&[0.0, 10.0]).unwrap();
        mm.fit_partial(&[4.0, 30.0]).unwrap();
        let mut out = vec![0.0; 2];
        mm.transform_into(&[2.0, 20.0], &mut out).unwrap();
        assert_eq!(out, vec![0.5, 0.5]);
        let mm2 = MinMaxScalerEngine::from_bytes(&mm.to_bytes()).unwrap();
        mm2.transform_into(&[2.0, 20.0], &mut out).unwrap();
        assert_eq!(out, vec![0.5, 0.5]);

        let iss = InstanceStandardScalerEngine::new();
        let mut vout = vec![0.0; 3];
        iss.transform_into(&[1.0, 2.0, 3.0], &mut vout).unwrap();
        assert!((vout[0] + 1.224744871391589).abs() < 1e-12);
        let _ = InstanceStandardScalerEngine::from_bytes(&iss.to_bytes()).unwrap();

        let uns = InstanceUnitNormScalerEngine::new(2.0);
        let mut uout = vec![0.0; 2];
        uns.transform_into(&[3.0, 4.0], &mut uout).unwrap();
        assert!((uout[0] - 0.6).abs() < 1e-12 && (uout[1] - 0.8).abs() < 1e-12);
        let _ = InstanceUnitNormScalerEngine::from_bytes(&uns.to_bytes()).unwrap();

        let mut sh = ShingleTransformerEngine::new(2).unwrap();
        let mut shout = Vec::new();
        sh.fit_transform_partial_into(&[1.0, 2.0], &mut shout).unwrap();
        assert_eq!(shout, vec![1.0, 2.0, 1.0, 2.0]);
        sh.transform_into(&[3.0, 4.0], &mut shout).unwrap();
        assert_eq!(shout, vec![1.0, 2.0, 3.0, 4.0]);
        let sh2 = ShingleTransformerEngine::from_bytes(&sh.to_bytes()).unwrap();
        sh2.transform_into(&[3.0, 4.0], &mut shout).unwrap();
        assert_eq!(shout, vec![1.0, 2.0, 3.0, 4.0]);

        let mut dec = SeasonalTrendDecomposerEngine::new(2, Some(2)).unwrap();
        dec.fit_partial(&[1.0, 1.0]).unwrap();
        let mut dec_out = vec![0.0; 2];
        dec.transform_into(&[3.0, 3.0], &mut dec_out).unwrap();
        assert_eq!(dec_out, vec![2.0, 2.0]);
        let dec2 = SeasonalTrendDecomposerEngine::from_bytes(&dec.to_bytes()).unwrap();
        dec2.transform_into(&[3.0, 3.0], &mut dec_out).unwrap();
        assert_eq!(dec_out, vec![2.0, 2.0]);

        let mut sp = StreamhashProjectorEngine::new(2, 1.0 / 3.0).unwrap();
        let mut sout = Vec::new();
        sp.transform_into(&[1.0, 2.0, 3.0, 4.0], &mut sout).unwrap();
        assert_eq!(sout.len(), 2);
        let mut sp2 = StreamhashProjectorEngine::from_bytes(&sp.to_bytes()).unwrap();
        let mut sout2 = Vec::new();
        sp2.transform_into(&[1.0, 2.0, 3.0, 4.0], &mut sout2).unwrap();
        assert_eq!(sout, sout2);
    }
}
