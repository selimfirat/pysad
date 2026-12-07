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

const MERSENNE_P: u128 = (1u128 << 61) - 1;

#[inline]
fn hash_cell_key(comp_idx: usize, coords: &[i64]) -> u128 {
    // 128-bit SplitMix/FNV avalanche over component index and zigzag coordinates
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (comp_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &c in coords {
        let mut x = (c as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= x ^ (x >> 31);
        h = h.rotate_left(17).wrapping_mul(0x0100_0000_01b3);
    }
    (h as u128) % MERSENNE_P
}

#[derive(Debug, Clone, Default)]
pub struct RsHashEngine {
    pub minimum: Vec<f64>,
    pub maximum: Vec<f64>,
    pub range: Vec<f64>,
    pub dim: usize,
    pub decay: f64,
    pub num_components: usize,
    pub num_hash: usize,
    pub hash_range: usize,
    /// Subspace dimensions flattened across components (`comp_offsets` delimits each).
    v_flat: Vec<usize>,
    alpha_flat: Vec<f64>,
    f_flat: Vec<f64>,
    comp_offsets: Vec<usize>, // len = num_components + 1
    hash_a: Vec<u128>,
    hash_b: Vec<u128>,
    sketch_timestamps: Vec<i64>, // (num_hash, hash_range)
    sketch_counts: Vec<f64>,     // (num_hash, hash_range)
    pub index: i64,
}

impl RsHashEngine {
    pub fn new(
        minimum: &[f64],
        maximum: &[f64],
        decay: f64,
        num_components: usize,
        num_hash: usize,
        hash_range: usize,
        seed: u32,
    ) -> KernelResult<Self> {
        let dim = minimum.len();
        if dim == 0 || maximum.len() != dim {
            return Err(KernelError::ShapeMismatch(
                "feature_mins and feature_maxes must have equal non-zero length".into(),
            ));
        }
        if decay <= 0.0 || 2.0f64.powf(-decay) == 1.0 {
            return Err(KernelError::InvalidArgument("decay must be positive".into()));
        }
        if num_components == 0 || num_hash == 0 || hash_range == 0 {
            return Err(KernelError::InvalidArgument(
                "num_components, num_hash_fns, and hash_range must be >= 1".into(),
            ));
        }
        let mut range = vec![0.0f64; dim];
        for i in 0..dim {
            if maximum[i] < minimum[i] {
                return Err(KernelError::InvalidArgument(
                    "feature_maxes must be >= feature_mins".into(),
                ));
            }
            let diff = maximum[i] - minimum[i];
            range[i] = if diff == 0.0 { 1.0 } else { diff };
        }

        let eff_s = (1.0 / (1.0 - 2.0f64.powf(-decay))).max(1000.0);
        let mut rng = Mt19937::from_seed(seed);
        let lo_f = 1.0 / eff_s.sqrt();
        let hi_f = 1.0 - lo_f;
        let f: Vec<f64> = (0..num_components).map(|_| rng.uniform(lo_f, hi_f)).collect();

        let mut choice_feats: Vec<usize> = (0..dim)
            .filter(|&i| minimum[i] != maximum[i])
            .collect();
        if choice_feats.is_empty() {
            choice_feats = (0..dim).collect();
        }

        let mut v_flat = Vec::new();
        let mut alpha_flat = Vec::new();
        let mut f_flat = Vec::new();
        let mut comp_offsets = Vec::with_capacity(num_components + 1);
        comp_offsets.push(0);

        let mut pool = choice_feats.clone();
        for &fc in f.iter().take(num_components) {
            let max_term = (1.0 / fc).max(2.0);
            let common = eff_s.ln() / max_term.ln();
            let high_val = common.floor() as usize;
            let low_val = ((1.0 + 0.5 * common).ceil() as usize).min(high_val);
            let r_c = rng
                .randint_usize(low_val, high_val + 1)
                .min(choice_feats.len())
                .max(1);

            // Sample `r_c` distinct dimensions without replacement
            pool.copy_from_slice(&choice_feats);
            for k in 0..r_c {
                let pick = k + rng.randint_usize(0, pool.len() - k);
                pool.swap(k, pick);
                v_flat.push(pool[k]);
                f_flat.push(fc);
            }
            comp_offsets.push(v_flat.len());
        }
        for c in 0..num_components {
            let len = comp_offsets[c + 1] - comp_offsets[c];
            for _ in 0..len {
                alpha_flat.push(rng.uniform(0.0, f[c]));
            }
        }

        let mut hash_a = Vec::with_capacity(num_hash);
        let mut hash_b = Vec::with_capacity(num_hash);
        for _ in 0..num_hash {
            let hi_a = (rng.next_u32() as u128) & 0x1fff_ffff;
            let lo_a = rng.next_u32() as u128;
            let a = (((hi_a << 32) | lo_a) % (MERSENNE_P - 1)) + 1;
            let hi_b = (rng.next_u32() as u128) & 0x1fff_ffff;
            let lo_b = rng.next_u32() as u128;
            let b = ((hi_b << 32) | lo_b) % MERSENNE_P;
            hash_a.push(a);
            hash_b.push(b);
        }

        Ok(Self {
            minimum: minimum.to_vec(),
            maximum: maximum.to_vec(),
            range,
            dim,
            decay,
            num_components,
            num_hash,
            hash_range,
            v_flat,
            alpha_flat,
            f_flat,
            comp_offsets,
            hash_a,
            hash_b,
            sketch_timestamps: vec![0i64; num_hash * hash_range],
            sketch_counts: vec![0.0f64; num_hash * hash_range],
            index: 1,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_components(
        minimum: Vec<f64>,
        maximum: Vec<f64>,
        decay: f64,
        num_components: usize,
        num_hash: usize,
        hash_range: usize,
        v_flat: Vec<usize>,
        alpha_flat: Vec<f64>,
        f_flat: Vec<f64>,
        comp_offsets: Vec<usize>,
        hash_a: Vec<u64>,
        hash_b: Vec<u64>,
    ) -> KernelResult<Self> {
        let dim = minimum.len();
        let mut range = vec![0.0; dim];
        for i in 0..dim {
            let diff = maximum[i] - minimum[i];
            range[i] = if diff == 0.0 { 1.0 } else { diff };
        }
        Ok(Self {
            minimum,
            maximum,
            range,
            dim,
            decay,
            num_components,
            num_hash,
            hash_range,
            v_flat,
            alpha_flat,
            f_flat,
            comp_offsets,
            hash_a: hash_a.into_iter().map(|v| v as u128).collect(),
            hash_b: hash_b.into_iter().map(|v| v as u128).collect(),
            sketch_timestamps: vec![0i64; num_hash * hash_range],
            sketch_counts: vec![0.0f64; num_hash * hash_range],
            index: 1,
        })
    }

    #[inline]
    fn decayed_count(&self, w: usize, slot: usize) -> f64 {
        let idx = w * self.hash_range + slot;
        let ts = self.sketch_timestamps[idx];
        let wt = self.sketch_counts[idx];
        wt * 2.0f64.powf(-self.decay * ((self.index - ts) as f64))
    }

    #[inline]
    fn compute_slots(&self, x: &[f64], slots_out: &mut [usize]) {
        let mut coords = [0i64; 64];
        let mut norm = [0.0f64; 256];
        let use_stack = self.dim <= 256;
        let mut heap_norm: Vec<f64>;
        let x_norm: &mut [f64] = if use_stack {
            for j in 0..self.dim {
                norm[j] = (x[j] - self.minimum[j]) / self.range[j];
            }
            &mut norm[..self.dim]
        } else {
            heap_norm = (0..self.dim)
                .map(|j| (x[j] - self.minimum[j]) / self.range[j])
                .collect();
            &mut heap_norm
        };

        let mut coords_heap = Vec::new();
        for r in 0..self.num_components {
            let start = self.comp_offsets[r];
            let end = self.comp_offsets[r + 1];
            let len = end - start;
            let c_slice: &mut [i64] = if len <= 64 {
                &mut coords[..len]
            } else {
                coords_heap.resize(len, 0);
                &mut coords_heap
            };
            for k in 0..len {
                let fid = self.v_flat[start + k];
                let v = ((x_norm[fid] + self.alpha_flat[start + k]) / self.f_flat[start + k]).floor();
                let y = v as i64;
                c_slice[k] = if y >= 0 { 2 * y } else { -2 * y - 1 };
            }
            let h = hash_cell_key(r, c_slice);
            let p_range = self.hash_range as u128;
            for w in 0..self.num_hash {
                let slot = (((self.hash_a[w] * h + self.hash_b[w]) % MERSENNE_P) % p_range) as usize;
                slots_out[r * self.num_hash + w] = slot;
            }
        }
    }

    #[inline]
    fn score_from_slots(&self, slots: &[usize]) -> f64 {
        let mut total = 0.0f64;
        for r in 0..self.num_components {
            let mut min_c = f64::INFINITY;
            for w in 0..self.num_hash {
                let c = self.decayed_count(w, slots[r * self.num_hash + w]);
                if c < min_c {
                    min_c = c;
                }
            }
            total += (1.0 + min_c).log2();
        }
        -total / (self.num_components as f64)
    }

    #[inline]
    fn fit_from_slots(&mut self, slots: &[usize]) {
        for r in 0..self.num_components {
            for w in 0..self.num_hash {
                let slot = slots[r * self.num_hash + w];
                let dec = self.decayed_count(w, slot);
                let idx = w * self.hash_range + slot;
                self.sketch_timestamps[idx] = self.index;
                self.sketch_counts[idx] = dec + 1.0;
            }
        }
        self.index += 1;
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_vec_f64(&self.minimum);
        w.write_vec_f64(&self.maximum);
        w.write_vec_f64(&self.range);
        w.write_usize(self.dim);
        w.write_f64(self.decay);
        w.write_usize(self.num_components);
        w.write_usize(self.num_hash);
        w.write_usize(self.hash_range);
        w.write_vec_usize(&self.v_flat);
        w.write_vec_f64(&self.alpha_flat);
        w.write_vec_f64(&self.f_flat);
        w.write_vec_usize(&self.comp_offsets);
        let ha: Vec<u64> = self.hash_a.iter().map(|&v| v as u64).collect();
        let hb: Vec<u64> = self.hash_b.iter().map(|&v| v as u64).collect();
        w.write_usize(ha.len());
        for &v in &ha {
            w.write_u64(v);
        }
        w.write_usize(hb.len());
        for &v in &hb {
            w.write_u64(v);
        }
        w.write_usize(self.sketch_timestamps.len());
        for &v in &self.sketch_timestamps {
            w.write_i64(v);
        }
        w.write_vec_f64(&self.sketch_counts);
        w.write_i64(self.index);
        w.finish(ModelTag::RsHash)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::RsHash)?;
        let minimum = r.read_vec_f64(100_000)?;
        let maximum = r.read_vec_f64(100_000)?;
        let range = r.read_vec_f64(100_000)?;
        let dim = r.read_usize()?;
        let decay = r.read_f64()?;
        let num_components = r.read_usize()?;
        let num_hash = r.read_usize()?;
        let hash_range = r.read_usize()?;
        let v_flat = r.read_vec_usize(10_000_000)?;
        let alpha_flat = r.read_vec_f64(10_000_000)?;
        let f_flat = r.read_vec_f64(10_000_000)?;
        let comp_offsets = r.read_vec_usize(10_000_000)?;
        let nha = r.read_usize()?;
        let mut hash_a = Vec::with_capacity(nha);
        for _ in 0..nha {
            hash_a.push(r.read_u64()? as u128);
        }
        let nhb = r.read_usize()?;
        let mut hash_b = Vec::with_capacity(nhb);
        for _ in 0..nhb {
            hash_b.push(r.read_u64()? as u128);
        }
        let nts = r.read_usize()?;
        if nts > 100_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many timestamps".into()));
        }
        let mut sketch_timestamps = Vec::with_capacity(nts);
        for _ in 0..nts {
            sketch_timestamps.push(r.read_i64()?);
        }
        let sketch_counts = r.read_vec_f64(100_000_000)?;
        let index = r.read_i64()?;
        r.finish()?;
        Ok(Self {
            minimum,
            maximum,
            range,
            dim,
            decay,
            num_components,
            num_hash,
            hash_range,
            v_flat,
            alpha_flat,
            f_flat,
            comp_offsets,
            hash_a,
            hash_b,
            sketch_timestamps,
            sketch_counts,
            index,
        })
    }
}

impl StreamingDetector for RsHashEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        let mut slots = vec![0usize; self.num_components * self.num_hash];
        self.compute_slots(x, &mut slots);
        self.fit_from_slots(&slots);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        let mut slots = vec![0usize; self.num_components * self.num_hash];
        self.compute_slots(x, &mut slots);
        Ok(self.score_from_slots(&slots))
    }

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        let mut slots = vec![0usize; self.num_components * self.num_hash];
        self.compute_slots(x, &mut slots);
        let score = self.score_from_slots(&slots);
        self.fit_from_slots(&slots);
        Ok(score)
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if d != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.dim
            )));
        }
        let mut slots = vec![0usize; self.num_components * self.num_hash];
        for i in 0..n {
            self.compute_slots(&x[i * d..(i + 1) * d], &mut slots);
            out[i] = self.score_from_slots(&slots);
            self.fit_from_slots(&slots);
        }
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "RsHashEngine", module = "pysad_kernels")]
pub struct PyRsHashEngine {
    pub inner: RsHashEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRsHashEngine {
    #[new]
    #[pyo3(signature = (feature_mins=None, feature_maxes=None, decay=0.015, num_components=100, num_hash_fns=1, hash_range=10000, seed=0))]
    fn new(
        feature_mins: Option<PyReadonlyArray1<'_, f64>>,
        feature_maxes: Option<PyReadonlyArray1<'_, f64>>,
        decay: f64,
        num_components: usize,
        num_hash_fns: usize,
        hash_range: usize,
        seed: u32,
    ) -> PyResult<Self> {
        let (Some(fmin), Some(fmax)) = (feature_mins, feature_maxes) else {
            return Ok(Self {
                inner: RsHashEngine::default(),
            });
        };
        let mins: Vec<f64> = fmin.as_array().iter().copied().collect();
        let maxes: Vec<f64> = fmax.as_array().iter().copied().collect();
        Ok(Self {
            inner: RsHashEngine::new(
                &mins,
                &maxes,
                decay,
                num_components,
                num_hash_fns,
                hash_range,
                seed,
            )?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (feature_mins, feature_maxes, decay, num_components, num_hash_fns, hash_range, v_flat, alpha_flat, f_flat, comp_offsets, hash_a, hash_b))]
    #[allow(clippy::too_many_arguments)]
    fn from_components(
        feature_mins: PyReadonlyArray1<'_, f64>,
        feature_maxes: PyReadonlyArray1<'_, f64>,
        decay: f64,
        num_components: usize,
        num_hash_fns: usize,
        hash_range: usize,
        v_flat: Vec<usize>,
        alpha_flat: Vec<f64>,
        f_flat: Vec<f64>,
        comp_offsets: Vec<usize>,
        hash_a: Vec<u64>,
        hash_b: Vec<u64>,
    ) -> PyResult<Self> {
        let mins: Vec<f64> = feature_mins.as_array().iter().copied().collect();
        let maxes: Vec<f64> = feature_maxes.as_array().iter().copied().collect();
        Ok(Self {
            inner: RsHashEngine::with_components(
                mins,
                maxes,
                decay,
                num_components,
                num_hash_fns,
                hash_range,
                v_flat,
                alpha_flat,
                f_flat,
                comp_offsets,
                hash_a,
                hash_b,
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

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: RsHashEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = RsHashEngine::from_bytes(state)?;
        Ok(())
    }
}
