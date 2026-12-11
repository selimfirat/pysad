use crate::core::error::{KernelError, KernelResult};
use crate::core::rng::Mt19937;
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
struct Autoencoder {
    n_visible: usize,
    n_hidden: usize,
    lr: f64,
    norm_max: Vec<f64>,
    norm_min: Vec<f64>,
    w: Vec<f64>, // row-major (n_visible, n_hidden)
    hbias: Vec<f64>,
    vbias: Vec<f64>,
    // reusable scratch buffers
    x_norm: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    err_v: Vec<f64>,
    err_h: Vec<f64>,
}

impl Autoencoder {
    fn new(n_visible: usize, lr: f64, hidden_ratio: f64, rng: &mut Mt19937) -> Self {
        let n_hidden = ((n_visible as f64) * hidden_ratio).ceil() as usize;
        let bound = 1.0 / (n_visible as f64);
        let mut w = Vec::with_capacity(n_visible * n_hidden);
        for _ in 0..(n_visible * n_hidden) {
            w.push(rng.uniform(-bound, bound));
        }
        Self {
            n_visible,
            n_hidden,
            lr,
            norm_max: vec![f64::NEG_INFINITY; n_visible],
            norm_min: vec![f64::INFINITY; n_visible],
            w,
            hbias: vec![0.0f64; n_hidden],
            vbias: vec![0.0f64; n_visible],
            x_norm: vec![0.0f64; n_visible],
            y: vec![0.0f64; n_hidden],
            z: vec![0.0f64; n_visible],
            err_v: vec![0.0f64; n_visible],
            err_h: vec![0.0f64; n_hidden],
        }
    }

    #[inline]
    fn expit(v: f64) -> f64 {
        if v >= 0.0 {
            1.0 / (1.0 + (-v).exp())
        } else {
            let e = v.exp();
            e / (1.0 + e)
        }
    }

    fn normalize_into(&self, x: &[f64], out: &mut [f64]) {
        for j in 0..self.n_visible {
            let mx = self.norm_max[j];
            let mn = self.norm_min[j];
            let scale = if mx == mn { 1.0 } else { mx - mn + 1e-16 };
            out[j] = (x[j] - mn) / scale;
        }
    }

    fn train(&mut self, x: &[f64]) -> f64 {
        let nv = self.n_visible;
        let nh = self.n_hidden;
        for j in 0..nv {
            if x[j] > self.norm_max[j] {
                self.norm_max[j] = x[j];
            }
            if x[j] < self.norm_min[j] {
                self.norm_min[j] = x[j];
            }
        }
        for j in 0..nv {
            let mx = self.norm_max[j];
            let mn = self.norm_min[j];
            let scale = if mx == mn { 1.0 } else { mx - mn + 1e-16 };
            self.x_norm[j] = (x[j] - mn) / scale;
        }

        // y = expit(x_norm @ W + hbias)
        for h in 0..nh {
            let mut sum = self.hbias[h];
            for v in 0..nv {
                sum += self.x_norm[v] * self.w[v * nh + h];
            }
            self.y[h] = Self::expit(sum);
        }

        // z = expit(y @ W^T + vbias)
        for v in 0..nv {
            let mut sum = self.vbias[v];
            let w_row = &self.w[v * nh..(v + 1) * nh];
            for h in 0..nh {
                sum += self.y[h] * w_row[h];
            }
            self.z[v] = Self::expit(sum);
            self.err_v[v] = self.x_norm[v] - self.z[v];
        }

        // err_h = (err_v @ W) * y * (1 - y)
        let mut sum_err_h = 0.0f64;
        for h in 0..nh {
            let mut dot = 0.0f64;
            for v in 0..nv {
                dot += self.err_v[v] * self.w[v * nh + h];
            }
            let yh = self.y[h];
            let eh = dot * yh * (1.0 - yh);
            self.err_h[h] = eh;
            sum_err_h += eh;
        }

        // Update W, hbias, vbias
        let lr = self.lr;
        let mut sq_err_v = 0.0f64;
        let mut sum_err_v = 0.0f64;
        for v in 0..nv {
            let xn_v = self.x_norm[v];
            let ev_v = self.err_v[v];
            sq_err_v += ev_v * ev_v;
            sum_err_v += ev_v;
            let w_row = &mut self.w[v * nh..(v + 1) * nh];
            for h in 0..nh {
                w_row[h] += lr * (xn_v * self.err_h[h] + ev_v * self.y[h]);
            }
        }
        let hb_delta = lr * (sum_err_h / (nh as f64));
        for v in &mut self.hbias {
            *v += hb_delta;
        }
        let vb_delta = lr * (sum_err_v / (nv as f64));
        for v in &mut self.vbias {
            *v += vb_delta;
        }
        (sq_err_v / (nv as f64)).sqrt()
    }

    fn execute_with_sq_errs(&self, x: &[f64], out_sq: &mut [f64]) -> f64 {
        let nv = self.n_visible;
        let nh = self.n_hidden;
        let mut x_norm = vec![0.0f64; nv];
        self.normalize_into(x, &mut x_norm);
        let mut y = vec![0.0f64; nh];
        for (h, yh) in y.iter_mut().enumerate() {
            let mut sum = self.hbias[h];
            for v in 0..nv {
                sum += x_norm[v] * self.w[v * nh + h];
            }
            *yh = Self::expit(sum);
        }
        let mut sq_sum = 0.0f64;
        for v in 0..nv {
            let mut sum = self.vbias[v];
            let w_row = &self.w[v * nh..(v + 1) * nh];
            for h in 0..nh {
                sum += y[h] * w_row[h];
            }
            let diff = x_norm[v] - Self::expit(sum);
            let sq = diff * diff;
            out_sq[v] = sq;
            sq_sum += sq;
        }
        (sq_sum / (nv as f64)).sqrt()
    }

    fn write_snapshot(&self, w: &mut SnapshotWriter) {
        w.write_usize(self.n_visible);
        w.write_usize(self.n_hidden);
        w.write_f64(self.lr);
        w.write_vec_f64(&self.norm_max);
        w.write_vec_f64(&self.norm_min);
        w.write_vec_f64(&self.w);
        w.write_vec_f64(&self.hbias);
        w.write_vec_f64(&self.vbias);
    }

    fn read_snapshot(r: &mut SnapshotReader) -> KernelResult<Self> {
        let n_visible = r.read_usize()?;
        let n_hidden = r.read_usize()?;
        let lr = r.read_f64()?;
        let norm_max = r.read_vec_f64(1_000_000)?;
        let norm_min = r.read_vec_f64(1_000_000)?;
        let w = r.read_vec_f64(50_000_000)?;
        let hbias = r.read_vec_f64(1_000_000)?;
        let vbias = r.read_vec_f64(1_000_000)?;
        Ok(Self {
            n_visible,
            n_hidden,
            lr,
            norm_max,
            norm_min,
            w,
            hbias,
            vbias,
            x_norm: vec![0.0f64; n_visible],
            y: vec![0.0f64; n_hidden],
            z: vec![0.0f64; n_visible],
            err_v: vec![0.0f64; n_visible],
            err_h: vec![0.0f64; n_hidden],
        })
    }
}

#[derive(Debug, Clone, Default)]
pub struct KitNetEngine {
    pub max_size_ae: usize,
    pub fm_grace_period: usize,
    pub ad_grace_period: usize,
    pub lr: f64,
    pub hidden_ratio: f64,
    pub num_features: usize,
    pub n_trained: usize,
    // _CorClust state
    c_sum: Vec<f64>,
    c_r: Vec<f64>,
    c_rs: Vec<f64>,
    corr_matrix: Vec<f64>,
    corr_updates: usize,
    // Active map & autoencoders
    pub active_map: Vec<Vec<usize>>,
    ensemble: Vec<Autoencoder>,
    output_layer: Option<Autoencoder>,
    pub rng: Mt19937,
    subset_scratch: Vec<f64>,
    scores_l1_scratch: Vec<f64>,
}

impl KitNetEngine {
    pub fn new(
        max_size_ae: usize,
        fm_grace_period: usize,
        ad_grace_period: usize,
        lr: f64,
        hidden_ratio: f64,
        seed: u32,
    ) -> Self {
        let m = if max_size_ae == 0 { 1 } else { max_size_ae };
        Self {
            max_size_ae: m,
            fm_grace_period,
            ad_grace_period,
            lr,
            hidden_ratio,
            num_features: 0,
            n_trained: 0,
            c_sum: Vec::new(),
            c_r: Vec::new(),
            c_rs: Vec::new(),
            corr_matrix: Vec::new(),
            corr_updates: 0,
            active_map: Vec::new(),
            ensemble: Vec::new(),
            output_layer: None,
            rng: Mt19937::from_seed(seed),
            subset_scratch: Vec::new(),
            scores_l1_scratch: Vec::new(),
        }
    }

    fn init_dim(&mut self, d: usize) {
        self.num_features = d;
        self.c_sum = vec![0.0f64; d];
        self.c_r = vec![0.0f64; d];
        self.c_rs = vec![0.0f64; d];
        self.corr_matrix = vec![0.0f64; d * d];
    }

    fn update_corr(&mut self, x: &[f64]) {
        let d = self.num_features;
        self.corr_updates += 1;
        let inv_n = 1.0 / (self.corr_updates as f64);
        let mut c_rt = vec![0.0f64; d];
        for j in 0..d {
            self.c_sum[j] += x[j];
            let cr = x[j] - self.c_sum[j] * inv_n;
            c_rt[j] = cr;
            self.c_r[j] += cr;
            self.c_rs[j] += cr * cr;
        }
        for i in 0..d {
            let row = &mut self.corr_matrix[i * d..(i + 1) * d];
            let ci = c_rt[i];
            for (dst, &cj) in row.iter_mut().zip(c_rt.iter()) {
                *dst += ci * cj;
            }
        }
    }

    pub fn corr_dist(&self) -> Vec<f64> {
        let d = self.num_features;
        let c_rs_sqrt: Vec<f64> = self.c_rs.iter().map(|&v| v.sqrt()).collect();
        let mut dist = vec![0.0f64; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut denom = c_rs_sqrt[i] * c_rs_sqrt[j];
                if denom == 0.0 {
                    denom = 1e-100;
                }
                let val = 1.0 - self.corr_matrix[i * d + j] / denom;
                dist[i * d + j] = if val < 0.0 { 0.0 } else { val };
            }
        }
        dist
    }

    pub fn set_feature_map(&mut self, feature_map: Vec<Vec<usize>>) -> KernelResult<()> {
        for cluster in &feature_map {
            if cluster.is_empty() || cluster.iter().any(|&idx| idx >= self.num_features) {
                return Err(KernelError::InvalidArgument(
                    "Invalid feature index in feature_map".into(),
                ));
            }
        }
        let mut ensemble = Vec::with_capacity(feature_map.len());
        for cluster in &feature_map {
            ensemble.push(Autoencoder::new(
                cluster.len(),
                self.lr,
                self.hidden_ratio,
                &mut self.rng,
            ));
        }
        self.output_layer = Some(Autoencoder::new(
            feature_map.len(),
            self.lr,
            self.hidden_ratio,
            &mut self.rng,
        ));
        self.scores_l1_scratch = vec![0.0f64; feature_map.len()];
        self.active_map = feature_map;
        self.ensemble = ensemble;
        Ok(())
    }

    #[inline]
    pub fn ready_for_feature_map(&self) -> bool {
        self.output_layer.is_none() && self.n_trained >= self.fm_grace_period
    }

    #[inline]
    pub fn in_grace(&self) -> bool {
        self.n_trained < self.fm_grace_period + self.ad_grace_period
    }

    pub fn explain_partial(&self, x: &[f64]) -> KernelResult<Vec<f64>> {
        if x.iter().any(|v| v.is_nan()) {
            return Err(KernelError::InvalidArgument(
                "KitNet does not accept NaN values.".into(),
            ));
        }
        let d = x.len();
        if self.output_layer.is_none()
            || self.ensemble.is_empty()
            || self.n_trained <= self.fm_grace_period
        {
            return Ok(vec![0.0f64; d]);
        }
        let mut attr = vec![0.0f64; d];
        for (ae, feat_idx) in self.ensemble.iter().zip(self.active_map.iter()) {
            let sub: Vec<f64> = feat_idx.iter().map(|&idx| x[idx]).collect();
            let mut sq = vec![0.0f64; feat_idx.len()];
            let _ = ae.execute_with_sq_errs(&sub, &mut sq);
            for (&f, &s) in feat_idx.iter().zip(sq.iter()) {
                attr[f] += s;
            }
        }
        let total: f64 = attr.iter().sum();
        if total > 0.0 {
            for v in &mut attr {
                *v /= total;
            }
        }
        Ok(attr)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_usize(self.max_size_ae);
        w.write_usize(self.fm_grace_period);
        w.write_usize(self.ad_grace_period);
        w.write_f64(self.lr);
        w.write_f64(self.hidden_ratio);
        w.write_usize(self.num_features);
        w.write_usize(self.n_trained);
        w.write_vec_f64(&self.c_sum);
        w.write_vec_f64(&self.c_r);
        w.write_vec_f64(&self.c_rs);
        w.write_vec_f64(&self.corr_matrix);
        w.write_usize(self.corr_updates);
        w.write_usize(self.active_map.len());
        for cl in &self.active_map {
            w.write_vec_usize(cl);
        }
        w.write_usize(self.ensemble.len());
        for ae in &self.ensemble {
            ae.write_snapshot(&mut w);
        }
        match &self.output_layer {
            Some(ol) => {
                w.write_bool(true);
                ol.write_snapshot(&mut w);
            }
            None => w.write_bool(false),
        }
        self.rng.write_snapshot(&mut w);
        w.finish(ModelTag::KitNet)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::KitNet)?;
        let max_size_ae = r.read_usize()?;
        let fm_grace_period = r.read_usize()?;
        let ad_grace_period = r.read_usize()?;
        let lr = r.read_f64()?;
        let hidden_ratio = r.read_f64()?;
        let num_features = r.read_usize()?;
        let n_trained = r.read_usize()?;
        let c_sum = r.read_vec_f64(1_000_000)?;
        let c_r = r.read_vec_f64(1_000_000)?;
        let c_rs = r.read_vec_f64(1_000_000)?;
        let corr_matrix = r.read_vec_f64(50_000_000)?;
        let corr_updates = r.read_usize()?;
        let n_map = r.read_usize()?;
        let mut active_map = Vec::with_capacity(n_map);
        for _ in 0..n_map {
            active_map.push(r.read_vec_usize(1_000_000)?);
        }
        let n_ens = r.read_usize()?;
        let mut ensemble = Vec::with_capacity(n_ens);
        for _ in 0..n_ens {
            ensemble.push(Autoencoder::read_snapshot(&mut r)?);
        }
        let output_layer = if r.read_bool()? {
            Some(Autoencoder::read_snapshot(&mut r)?)
        } else {
            None
        };
        let rng = Mt19937::read_snapshot(&mut r)?;
        r.finish()?;
        Ok(Self {
            max_size_ae,
            fm_grace_period,
            ad_grace_period,
            lr,
            hidden_ratio,
            num_features,
            n_trained,
            c_sum,
            c_r,
            c_rs,
            corr_matrix,
            corr_updates,
            scores_l1_scratch: vec![0.0f64; active_map.len()],
            active_map,
            ensemble,
            output_layer,
            rng,
            subset_scratch: Vec::new(),
        })
    }
}

impl StreamingDetector for KitNetEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        if x.is_empty() {
            return Err(KernelError::ShapeMismatch("Empty point".into()));
        }
        if self.num_features == 0 {
            self.init_dim(x.len());
        } else if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        if !self.in_grace() {
            return Ok(());
        }
        if self.n_trained < self.fm_grace_period && self.active_map.is_empty() {
            self.update_corr(x);
            self.n_trained += 1;
            return Ok(());
        }
        if self.output_layer.is_none() {
            if self.num_features == 1 {
                self.set_feature_map(vec![vec![0]])?;
            } else if !self.active_map.is_empty() {
                let am = self.active_map.clone();
                self.set_feature_map(am)?;
            } else {
                // Sequential greedy correlation grouping when invoked purely outside Python SciPy
                let d = self.num_features;
                let mut groups = Vec::new();
                let mut cur = Vec::with_capacity(self.max_size_ae);
                for j in 0..d {
                    cur.push(j);
                    if cur.len() == self.max_size_ae {
                        groups.push(std::mem::take(&mut cur));
                    }
                }
                if !cur.is_empty() {
                    groups.push(cur);
                }
                self.set_feature_map(groups)?;
            }
        }
        if let Some(ref mut out_ae) = self.output_layer {
            let mut sub = std::mem::take(&mut self.subset_scratch);
            let mut s1 = std::mem::take(&mut self.scores_l1_scratch);
            s1.resize(self.ensemble.len(), 0.0);
            for (idx, (ae, feat_idx)) in self
                .ensemble
                .iter_mut()
                .zip(self.active_map.iter())
                .enumerate()
            {
                sub.clear();
                for &f in feat_idx {
                    sub.push(x[f]);
                }
                s1[idx] = ae.train(&sub);
            }
            let _ = out_ae.train(&s1);
            self.subset_scratch = sub;
            self.scores_l1_scratch = s1;
        }
        self.n_trained += 1;
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        if self.output_layer.is_none() || self.n_trained <= self.fm_grace_period {
            return Ok(0.0);
        }
        let Some(ref out_ae) = self.output_layer else {
            return Ok(0.0);
        };
        if x.len() != self.num_features {
            return Err(KernelError::ShapeMismatch(format!(
                "Expected {} features, got {}",
                self.num_features,
                x.len()
            )));
        }
        let mut s1 = vec![0.0f64; self.ensemble.len()];
        let mut sub = Vec::new();
        let mut sq = Vec::new();
        for (idx, (ae, feat_idx)) in self.ensemble.iter().zip(self.active_map.iter()).enumerate() {
            sub.clear();
            for &f in feat_idx {
                sub.push(x[f]);
            }
            sq.resize(feat_idx.len(), 0.0);
            s1[idx] = ae.execute_with_sq_errs(&sub, &mut sq);
        }
        let mut out_sq = vec![0.0f64; self.ensemble.len()];
        Ok(out_ae.execute_with_sq_errs(&s1, &mut out_sq))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "KitNetEngine", module = "pysad_kernels")]
pub struct PyKitNetEngine {
    pub inner: KitNetEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKitNetEngine {
    #[new]
    #[pyo3(signature = (max_size_ae=10, fm_grace_period=100, ad_grace_period=1000, learning_rate=0.1, hidden_ratio=0.75, seed=0))]
    fn new(
        max_size_ae: usize,
        fm_grace_period: usize,
        ad_grace_period: usize,
        learning_rate: f64,
        hidden_ratio: f64,
        seed: u32,
    ) -> Self {
        Self {
            inner: KitNetEngine::new(
                max_size_ae,
                fm_grace_period,
                ad_grace_period,
                learning_rate,
                hidden_ratio,
                seed,
            ),
        }
    }

    #[getter]
    fn needs_feature_map(&self) -> bool {
        self.inner.num_features > 1
            && self.inner.n_trained >= self.inner.fm_grace_period
            && self.inner.output_layer.is_none()
            && self.inner.active_map.is_empty()
    }

    #[getter]
    fn n_trained(&self) -> usize {
        self.inner.n_trained
    }

    #[getter]
    fn feature_map(&self) -> Option<Vec<Vec<usize>>> {
        if self.inner.active_map.is_empty() {
            None
        } else {
            Some(self.inner.active_map.clone())
        }
    }

    fn ensemble_weights<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
        let mut out = Vec::with_capacity(self.inner.ensemble.len());
        for ae in &self.inner.ensemble {
            out.push(PyArray1::from_slice(py, &ae.w).reshape([ae.n_visible, ae.n_hidden])?);
        }
        Ok(out)
    }

    fn corr_dist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let d = self.inner.num_features;
        PyArray1::from_vec(py, self.inner.corr_dist()).reshape([d, d])
    }

    fn set_feature_map(&mut self, feature_map: Vec<Vec<usize>>) -> PyResult<()> {
        self.inner.set_feature_map(feature_map).map_err(Into::into)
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

    fn explain_partial<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arr = x.as_array();
        let out = if let Some(sl) = arr.as_slice() {
            self.inner.explain_partial(sl)?
        } else {
            let v: Vec<f64> = arr.iter().copied().collect();
            self.inner.explain_partial(&v)?
        };
        Ok(out.into_pyarray(py))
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
            inner: KitNetEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = KitNetEngine::from_bytes(state)?;
        Ok(())
    }
}
