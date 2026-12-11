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

#[derive(Debug, Clone)]
pub struct MicroCluster {
    pub linear_sum: Vec<f64>,
    pub squared_sum: Vec<f64>,
    pub weight: f64,
    pub last_edit_time: i64,
    pub creation_time: i64,
    pub decaying_factor: f64,
    center_cache: Vec<f64>,
    center_valid: bool,
}

impl MicroCluster {
    fn new(x: &[f64], timestamp: i64, decaying_factor: f64) -> Self {
        let squared_sum: Vec<f64> = x.iter().map(|&v| v * v).collect();
        let inv = 1.0f64;
        let _ = inv;
        Self {
            linear_sum: x.to_vec(),
            squared_sum,
            weight: 1.0,
            last_edit_time: timestamp,
            creation_time: timestamp,
            decaying_factor,
            center_cache: x.to_vec(),
            center_valid: true,
        }
    }

    #[inline]
    fn fading_factor(&self, timestamp: i64) -> f64 {
        2.0f64.powf(-self.decaying_factor * ((timestamp - self.last_edit_time) as f64))
    }

    #[inline]
    fn creation_fading_factor(&self, timestamp: i64) -> f64 {
        2.0f64.powf(-self.decaying_factor * ((timestamp - self.creation_time) as f64))
    }

    #[inline]
    fn calc_weight(&self, timestamp: i64) -> f64 {
        self.weight * self.fading_factor(timestamp)
    }

    #[inline]
    fn center(&mut self) -> &[f64] {
        if !self.center_valid {
            let inv = 1.0 / self.weight;
            self.center_cache.resize(self.linear_sum.len(), 0.0);
            for (dst, &ls) in self.center_cache.iter_mut().zip(self.linear_sum.iter()) {
                *dst = ls * inv;
            }
            self.center_valid = true;
        }
        &self.center_cache
    }

    #[inline]
    fn center_read(&self) -> &[f64] {
        &self.center_cache
    }

    fn radius_with(&self, x: &[f64], timestamp: i64) -> f64 {
        let ff = self.fading_factor(timestamp);
        let new_weight = self.weight * ff + 1.0;
        let inv_nw = 1.0 / new_weight;
        let mut diff = 0.0f64;
        for j in 0..x.len() {
            let new_ls = self.linear_sum[j] * ff + x[j];
            let new_ss = self.squared_sum[j] * ff + x[j] * x[j];
            let mean = new_ls * inv_nw;
            diff += new_ss * inv_nw - mean * mean;
        }
        diff.max(0.0).sqrt()
    }

    fn insert(&mut self, x: &[f64], timestamp: i64) {
        let ff = self.fading_factor(timestamp);
        for j in 0..x.len() {
            self.linear_sum[j] = self.linear_sum[j] * ff + x[j];
            self.squared_sum[j] = self.squared_sum[j] * ff + x[j] * x[j];
        }
        self.weight = self.weight * ff + 1.0;
        self.last_edit_time = timestamp;
        let inv = 1.0 / self.weight;
        for (dst, &ls) in self.center_cache.iter_mut().zip(self.linear_sum.iter()) {
            *dst = ls * inv;
        }
        self.center_valid = true;
    }

    fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_vec_f64(&self.linear_sum);
        w.write_vec_f64(&self.squared_sum);
        w.write_f64(self.weight);
        w.write_i64(self.last_edit_time);
        w.write_i64(self.creation_time);
        w.write_f64(self.decaying_factor);
    }

    fn read_snapshot(r: &mut SnapshotReader) -> KernelResult<Self> {
        let linear_sum = r.read_vec_f64(1_000_000)?;
        let squared_sum = r.read_vec_f64(1_000_000)?;
        let weight = r.read_f64()?;
        let last_edit_time = r.read_i64()?;
        let creation_time = r.read_i64()?;
        let decaying_factor = r.read_f64()?;
        let inv = 1.0 / weight;
        let center_cache: Vec<f64> = linear_sum.iter().map(|&v| v * inv).collect();
        Ok(Self {
            linear_sum,
            squared_sum,
            weight,
            last_edit_time,
            creation_time,
            decaying_factor,
            center_cache,
            center_valid: true,
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct DenStreamEngine {
    pub decaying_factor: f64,
    pub epsilon: f64,
    pub beta: f64,
    pub mu: f64,
    pub init_samples: usize,
    pub stream_speed: usize,
    pub prune_interval: usize,
    core_threshold: f64,
    pub timestamp: i64,
    pub initialized: bool,
    pub num_features: usize,
    pub n_samples_seen: usize,
    init_buffer: Vec<f64>,
    pub p_clusters: Vec<MicroCluster>,
    pub o_clusters: Vec<MicroCluster>,
}

impl DenStreamEngine {
    pub fn new(
        decaying_factor: f64,
        epsilon: f64,
        beta: f64,
        mu: f64,
        init_samples: usize,
        stream_speed: usize,
        prune_interval: Option<usize>,
    ) -> KernelResult<Self> {
        if decaying_factor <= 0.0 || decaying_factor > 1.0 || decaying_factor.is_nan() {
            return Err(KernelError::InvalidArgument(
                "decaying_factor must be in (0, 1]".into(),
            ));
        }
        if epsilon <= 0.0 || epsilon.is_nan() {
            return Err(KernelError::InvalidArgument(
                "epsilon must be positive".into(),
            ));
        }
        if beta <= 0.0 || beta > 1.0 || beta.is_nan() || beta * mu <= 1.0 {
            return Err(KernelError::InvalidArgument(
                "beta in (0, 1] and beta * mu > 1 required".into(),
            ));
        }
        if init_samples < 1 || stream_speed < 1 {
            return Err(KernelError::InvalidArgument(
                "init_samples and stream_speed must be >= 1".into(),
            ));
        }
        let tp = prune_interval.unwrap_or_else(|| {
            ((1.0 / decaying_factor) * ((beta * mu) / (beta * mu - 1.0)).ln()).ceil() as usize
        });
        Ok(Self {
            decaying_factor,
            epsilon,
            beta,
            mu,
            init_samples,
            stream_speed,
            prune_interval: tp,
            core_threshold: beta * mu,
            timestamp: -1,
            initialized: false,
            num_features: 0,
            n_samples_seen: 0,
            init_buffer: Vec::new(),
            p_clusters: Vec::new(),
            o_clusters: Vec::new(),
        })
    }

    fn nearest_cluster(x: &[f64], clusters: &[MicroCluster]) -> Option<(usize, f64)> {
        let mut min_dist = f64::INFINITY;
        let mut best_idx = None;
        for (i, c) in clusters.iter().enumerate() {
            let d = sq_dist_f64(x, c.center_read()).sqrt();
            if d < min_dist {
                min_dist = d;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| (i, min_dist))
    }

    fn initialize_clusters(&mut self) {
        let d = self.num_features;
        let n_points = self.init_buffer.len() / d;
        if n_points < 2 {
            for i in 0..n_points {
                let pt = &self.init_buffer[i * d..(i + 1) * d];
                self.o_clusters
                    .push(MicroCluster::new(pt, self.timestamp, self.decaying_factor));
            }
            return;
        }
        let mut labels = vec![-1isize; n_points];
        let mut cluster_id = 0isize;
        let eps_sq = self.epsilon * self.epsilon;

        for i in 0..n_points {
            if labels[i] != -1 {
                continue;
            }
            let xi = &self.init_buffer[i * d..(i + 1) * d];
            let mut seed_set = Vec::new();
            for j in 0..n_points {
                if sq_dist_f64(xi, &self.init_buffer[j * d..(j + 1) * d]).sqrt() <= self.epsilon {
                    seed_set.push(j);
                }
            }
            let _ = eps_sq;
            if (seed_set.len() as f64) < self.mu {
                continue;
            }
            labels[i] = cluster_id;
            let mut pos = 0usize;
            while pos < seed_set.len() {
                let idx = seed_set[pos];
                pos += 1;
                if labels[idx] != -1 {
                    continue;
                }
                labels[idx] = cluster_id;
                let x_idx = &self.init_buffer[idx * d..(idx + 1) * d];
                let mut nbs = Vec::new();
                for j in 0..n_points {
                    if sq_dist_f64(x_idx, &self.init_buffer[j * d..(j + 1) * d]).sqrt()
                        <= self.epsilon
                    {
                        nbs.push(j);
                    }
                }
                if (nbs.len() as f64) < self.mu {
                    continue;
                }
                for n_idx in nbs {
                    if labels[n_idx] == -1 {
                        labels[n_idx] = cluster_id;
                        seed_set.push(n_idx);
                    }
                }
            }
            cluster_id += 1;
        }

        for cid in 0..cluster_id {
            let mut mc_opt: Option<MicroCluster> = None;
            for i in 0..n_points {
                if labels[i] == cid {
                    let pt = &self.init_buffer[i * d..(i + 1) * d];
                    match mc_opt {
                        None => {
                            mc_opt = Some(MicroCluster::new(
                                pt,
                                self.timestamp,
                                self.decaying_factor,
                            ))
                        }
                        Some(ref mut mc) => mc.insert(pt, self.timestamp),
                    }
                }
            }
            if let Some(mut mc) = mc_opt {
                let _ = mc.center();
                self.p_clusters.push(mc);
            }
        }
        for i in 0..n_points {
            if labels[i] == -1 {
                let pt = &self.init_buffer[i * d..(i + 1) * d];
                self.o_clusters
                    .push(MicroCluster::new(pt, self.timestamp, self.decaying_factor));
            }
        }
    }

    fn insert_online(&mut self, x: &[f64]) {
        if let Some((idx, _)) = Self::nearest_cluster(x, &self.p_clusters) {
            if self.p_clusters[idx].radius_with(x, self.timestamp) <= self.epsilon {
                self.p_clusters[idx].insert(x, self.timestamp);
                return;
            }
        }
        if let Some((idx, _)) = Self::nearest_cluster(x, &self.o_clusters) {
            if self.o_clusters[idx].radius_with(x, self.timestamp) <= self.epsilon {
                self.o_clusters[idx].insert(x, self.timestamp);
                if self.o_clusters[idx].calc_weight(self.timestamp) > self.core_threshold {
                    let promoted = self.o_clusters.remove(idx);
                    self.p_clusters.push(promoted);
                }
                return;
            }
        }
        self.o_clusters
            .push(MicroCluster::new(x, self.timestamp, self.decaying_factor));
    }

    fn prune_clusters(&mut self) {
        let ts = self.timestamp;
        let core_th = self.core_threshold;
        self.p_clusters.retain(|c| c.calc_weight(ts) >= core_th);

        let tp = self.prune_interval as f64;
        let denom = 2.0f64.powf(-self.decaying_factor * tp) - 1.0;
        if denom.abs() <= 1e-12 {
            return;
        }
        let target_ts = ts + (self.prune_interval as i64);
        self.o_clusters.retain(|c| {
            let cf = c.creation_fading_factor(target_ts);
            let xi = (cf - 1.0) / denom;
            c.calc_weight(ts) >= xi
        });
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_f64(self.decaying_factor);
        w.write_f64(self.epsilon);
        w.write_f64(self.beta);
        w.write_f64(self.mu);
        w.write_usize(self.init_samples);
        w.write_usize(self.stream_speed);
        w.write_usize(self.prune_interval);
        w.write_i64(self.timestamp);
        w.write_bool(self.initialized);
        w.write_usize(self.num_features);
        w.write_usize(self.n_samples_seen);
        w.write_vec_f64(&self.init_buffer);
        w.write_usize(self.p_clusters.len());
        for c in &self.p_clusters {
            c.write_snapshot(&mut w);
        }
        w.write_usize(self.o_clusters.len());
        for c in &self.o_clusters {
            c.write_snapshot(&mut w);
        }
        w.finish(ModelTag::DenStream)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::DenStream)?;
        let decaying_factor = r.read_f64()?;
        let epsilon = r.read_f64()?;
        let beta = r.read_f64()?;
        let mu = r.read_f64()?;
        let init_samples = r.read_usize()?;
        let stream_speed = r.read_usize()?;
        let prune_interval = r.read_usize()?;
        let timestamp = r.read_i64()?;
        let initialized = r.read_bool()?;
        let num_features = r.read_usize()?;
        let n_samples_seen = r.read_usize()?;
        let init_buffer = r.read_vec_f64(50_000_000)?;
        let np = r.read_usize()?;
        if np > 1_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many p_clusters".into()));
        }
        let mut p_clusters = Vec::with_capacity(np);
        for _ in 0..np {
            p_clusters.push(MicroCluster::read_snapshot(&mut r)?);
        }
        let no = r.read_usize()?;
        if no > 1_000_000 {
            return Err(KernelError::CorruptSnapshot("Too many o_clusters".into()));
        }
        let mut o_clusters = Vec::with_capacity(no);
        for _ in 0..no {
            o_clusters.push(MicroCluster::read_snapshot(&mut r)?);
        }
        r.finish()?;
        let mut eng = Self::new(
            decaying_factor,
            epsilon,
            beta,
            mu,
            init_samples,
            stream_speed,
            Some(prune_interval),
        )?;
        eng.timestamp = timestamp;
        eng.initialized = initialized;
        eng.num_features = num_features;
        eng.n_samples_seen = n_samples_seen;
        eng.init_buffer = init_buffer;
        eng.p_clusters = p_clusters;
        eng.o_clusters = o_clusters;
        Ok(eng)
    }
}

impl StreamingDetector for DenStreamEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        let d = x.len();
        if self.num_features == 0 {
            self.num_features = d;
        } else if d != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {d}",
                self.num_features
            )));
        }
        self.n_samples_seen += 1;
        if self.n_samples_seen % self.stream_speed == 0 {
            self.timestamp += 1;
        }
        if !self.initialized {
            self.init_buffer.extend_from_slice(x);
            if self.init_buffer.len() / d >= self.init_samples {
                self.initialize_clusters();
                self.initialized = true;
                self.init_buffer.clear();
            }
            return Ok(());
        }
        self.insert_online(x);
        if self.timestamp > 0 && (self.timestamp as usize) % self.prune_interval == 0 {
            self.prune_clusters();
        }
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
        if let Some((_, min_p)) = Self::nearest_cluster(x, &self.p_clusters) {
            if min_p <= self.epsilon {
                return Ok(min_p / self.epsilon);
            }
        }
        if let Some((_, min_o)) = Self::nearest_cluster(x, &self.o_clusters) {
            if min_o <= self.epsilon {
                return Ok(0.5 + 0.5 * (min_o / self.epsilon));
            }
        }
        Ok(1.0)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "DenStreamEngine", module = "pysad_kernels")]
pub struct PyDenStreamEngine {
    pub inner: DenStreamEngine,
}

#[cfg(feature = "python")]
type ClusterTuple = (Vec<f64>, Vec<f64>, f64, i64, i64);

#[cfg(feature = "python")]
#[pymethods]
impl PyDenStreamEngine {
    #[new]
    #[pyo3(signature = (decaying_factor=0.05, epsilon=1.5, beta=0.5, mu=3.0, init_samples=50, stream_speed=1, prune_interval=None))]
    fn new(
        decaying_factor: f64,
        epsilon: f64,
        beta: f64,
        mu: f64,
        init_samples: usize,
        stream_speed: usize,
        prune_interval: Option<usize>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: DenStreamEngine::new(
                decaying_factor,
                epsilon,
                beta,
                mu,
                init_samples,
                stream_speed,
                prune_interval,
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

    #[getter]
    fn timestamp(&self) -> i64 {
        self.inner.timestamp
    }
    #[getter]
    fn initialized(&self) -> bool {
        self.inner.initialized
    }
    #[getter]
    fn num_p_clusters(&self) -> usize {
        self.inner.p_clusters.len()
    }
    #[getter]
    fn num_o_clusters(&self) -> usize {
        self.inner.o_clusters.len()
    }

    fn export_clusters(&self) -> (Vec<ClusterTuple>, Vec<ClusterTuple>) {
        let map_c = |c: &MicroCluster| {
            (
                c.linear_sum.clone(),
                c.squared_sum.clone(),
                c.weight,
                c.last_edit_time,
                c.creation_time,
            )
        };
        (
            self.inner.p_clusters.iter().map(map_c).collect(),
            self.inner.o_clusters.iter().map(map_c).collect(),
        )
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[classmethod]
    fn from_bytes(_cls: &Bound<'_, PyType>, data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: DenStreamEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = DenStreamEngine::from_bytes(state)?;
        Ok(())
    }
}
