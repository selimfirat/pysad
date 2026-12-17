use crate::core::error::{KernelError, KernelResult};
use crate::core::linalg::{dot_f64, thin_svd};
use crate::core::snapshot::{ModelTag, SnapshotReader, SnapshotWriter};
use crate::models::StreamingDetector;

#[cfg(feature = "python")]
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyType};

#[derive(Debug, Clone)]
pub struct AdemsEngine {
    pub num_components: Option<usize>,
    pub sketch_size: Option<usize>,
    pub threshold: Option<f64>,
    pub to_init: bool,
    pub dim: usize,
    pub sketch_size_resolved: usize,
    pub num_components_resolved: usize,
    /// Column-major sketch matrix of shape `(dim, sketch_cols)`.
    sketch: Vec<f64>,
    sketch_cols: usize,
    /// Column-major top singular vectors of shape `(dim, comp_cols)`.
    components: Vec<f64>,
    comp_cols: usize,
}

impl Default for AdemsEngine {
    fn default() -> Self {
        Self::new(None, None, None).expect("default ADeMS config is valid")
    }
}

impl AdemsEngine {
    pub fn new(
        num_components: Option<usize>,
        sketch_size: Option<usize>,
        threshold: Option<f64>,
    ) -> KernelResult<Self> {
        if let Some(t) = threshold {
            if !t.is_finite() {
                return Err(KernelError::InvalidArgument(
                    "threshold must be finite.".into(),
                ));
            }
        }
        Ok(Self {
            num_components,
            sketch_size,
            threshold,
            to_init: true,
            dim: 0,
            sketch_size_resolved: 0,
            num_components_resolved: 0,
            sketch: Vec::new(),
            sketch_cols: 0,
            components: Vec::new(),
            comp_cols: 0,
        })
    }

    fn init_model(&mut self, num_features: usize) -> KernelResult<()> {
        if num_features == 0 {
            return Err(KernelError::ShapeMismatch(
                "ADeMS requires at least 1 feature.".into(),
            ));
        }
        let raw_sketch = self
            .sketch_size
            .filter(|&s| s > 0)
            .unwrap_or_else(|| (num_features as f64).sqrt().ceil() as usize);
        let resolved_sketch = raw_sketch.min(num_features);
        if let Some(nc) = self.num_components {
            if nc > resolved_sketch {
                return Err(KernelError::InvalidArgument(format!(
                    "num_components must be at most the sketch size {resolved_sketch}, got {nc}."
                )));
            }
        }
        let default_components = (num_features / 5).max(1).min(resolved_sketch);
        let resolved_components = match self.num_components {
            Some(nc) if nc > 0 => nc,
            _ => default_components,
        };
        self.dim = num_features;
        self.sketch_size_resolved = resolved_sketch;
        self.num_components_resolved = resolved_components;
        self.sketch.clear();
        self.sketch_cols = 0;
        self.components.clear();
        self.comp_cols = 0;
        self.to_init = false;
        Ok(())
    }

    fn normalize(x: &[f64]) -> Option<Vec<f64>> {
        let mut scale = 0.0f64;
        for &v in x {
            let a = v.abs();
            if a > scale {
                scale = a;
            }
        }
        if scale == 0.0 {
            return None;
        }
        let mut y: Vec<f64> = x.iter().map(|&v| v / scale).collect();
        let nrm = y.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if nrm == 0.0 {
            return None;
        }
        let inv = 1.0 / nrm;
        for v in &mut y {
            *v *= inv;
        }
        Some(y)
    }

    fn residual(&self, y: &[f64]) -> f64 {
        let d = self.dim;
        let k = self.comp_cols;
        if k == 0 {
            return y.iter().map(|&v| v * v).sum::<f64>().sqrt();
        }
        let mut proj = vec![0.0f64; k];
        for (c, slot) in proj.iter_mut().enumerate() {
            *slot = dot_f64(&self.components[c * d..(c + 1) * d], y);
        }
        let mut sq = 0.0f64;
        for (i, &yi) in y.iter().enumerate() {
            let mut recon = 0.0;
            for (c, &pc) in proj.iter().enumerate() {
                recon += self.components[c * d + i] * pc;
            }
            let diff = yi - recon;
            sq += diff * diff;
        }
        sq.sqrt()
    }

    fn update_columns(&mut self, y_cols: &[f64], n_cols: usize) {
        let d = self.dim;
        let total_cols = self.sketch_cols + n_cols;
        let mut mat = vec![0.0f64; d * total_cols];
        for c in 0..self.sketch_cols {
            let col = &self.sketch[c * d..(c + 1) * d];
            for (r, &v) in col.iter().enumerate() {
                mat[r * total_cols + c] = v;
            }
        }
        for c in 0..n_cols {
            let col = &y_cols[c * d..(c + 1) * d];
            for (r, &v) in col.iter().enumerate() {
                mat[r * total_cols + self.sketch_cols + c] = v;
            }
        }

        let (u_col, s, _) = thin_svd(&mat, d, total_cols);
        let ell = self.sketch_size_resolved;
        let keep = ell.min(s.len());
        let s_ell = if s.len() >= ell { s[ell - 1] } else { 0.0 };

        let mut new_sketch = vec![0.0f64; d * keep];
        for j in 0..keep {
            let sj = s[j];
            let ratio = if s.len() >= ell && sj != 0.0 {
                s_ell / sj
            } else {
                0.0
            };
            let shrunk = sj * ((1.0 - ratio) * (1.0 + ratio)).max(0.0).sqrt();
            for r in 0..d {
                new_sketch[j * d + r] = u_col[j * d + r] * shrunk;
            }
        }
        self.sketch = new_sketch;
        self.sketch_cols = keep;

        let s0 = s.first().copied().unwrap_or(0.0);
        let tol = s0 * (d.max(total_cols) as f64) * f64::EPSILON;
        let nz = s.iter().filter(|&&sv| sv > tol).count();
        let k = self.num_components_resolved.min(nz);
        self.components = u_col[0..k * d].to_vec();
        self.comp_cols = k;
    }

    pub fn fit_initial_batch(&mut self, x_row_major: &[f64], n: usize, d: usize) -> KernelResult<()> {
        for &v in x_row_major {
            if v.is_nan() {
                return Err(KernelError::NanInput("ADeMS does not accept NaN inputs"));
            }
        }
        if self.to_init {
            self.init_model(d)?;
        } else if d != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "ADeMS expects {} features, got {d}",
                self.dim
            )));
        }
        let mut y_cols = Vec::new();
        let mut n_cols = 0usize;
        for i in 0..n {
            if let Some(normed) = Self::normalize(&x_row_major[i * d..(i + 1) * d]) {
                y_cols.extend_from_slice(&normed);
                n_cols += 1;
            }
        }
        if n_cols > 0 {
            self.update_columns(&y_cols, n_cols);
        }
        Ok(())
    }

    pub fn sketch_row_major(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.dim * self.sketch_cols];
        for r in 0..self.dim {
            for c in 0..self.sketch_cols {
                out[r * self.sketch_cols + c] = self.sketch[c * self.dim + r];
            }
        }
        out
    }

    pub fn components_row_major(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.dim * self.comp_cols];
        for r in 0..self.dim {
            for c in 0..self.comp_cols {
                out[r * self.comp_cols + c] = self.components[c * self.dim + r];
            }
        }
        out
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = SnapshotWriter::new();
        w.write_option_usize(self.num_components);
        w.write_option_usize(self.sketch_size);
        w.write_option_f64(self.threshold);
        w.write_bool(self.to_init);
        w.write_usize(self.dim);
        w.write_usize(self.sketch_size_resolved);
        w.write_usize(self.num_components_resolved);
        w.write_usize(self.sketch_cols);
        w.write_usize(self.comp_cols);
        w.write_vec_f64(&self.sketch);
        w.write_vec_f64(&self.components);
        w.finish(ModelTag::Adems)
    }

    pub fn from_bytes(bytes: &[u8]) -> KernelResult<Self> {
        let mut r = SnapshotReader::open(bytes, ModelTag::Adems)?;
        let num_components = r.read_option_usize()?;
        let sketch_size = r.read_option_usize()?;
        let threshold = r.read_option_f64()?;
        let to_init = r.read_bool()?;
        let dim = r.read_usize()?;
        let sketch_size_resolved = r.read_usize()?;
        let num_components_resolved = r.read_usize()?;
        let sketch_cols = r.read_usize()?;
        let comp_cols = r.read_usize()?;
        let sketch = r.read_vec_f64(10_000_000)?;
        let components = r.read_vec_f64(10_000_000)?;
        r.finish()?;

        let mut eng = Self::new(num_components, sketch_size, threshold)?;
        let expected_sketch = dim
            .checked_mul(sketch_cols)
            .ok_or_else(|| KernelError::CorruptSnapshot("ADeMS sketch overflow".into()))?;
        let expected_comp = dim
            .checked_mul(comp_cols)
            .ok_or_else(|| KernelError::CorruptSnapshot("ADeMS components overflow".into()))?;
        if sketch.len() != expected_sketch || components.len() != expected_comp {
            return Err(KernelError::CorruptSnapshot(
                "Invalid ADeMS snapshot state".into(),
            ));
        }
        eng.to_init = to_init;
        eng.dim = dim;
        eng.sketch_size_resolved = sketch_size_resolved;
        eng.num_components_resolved = num_components_resolved;
        eng.sketch_cols = sketch_cols;
        eng.comp_cols = comp_cols;
        eng.sketch = sketch;
        eng.components = components;
        Ok(eng)
    }
}

impl StreamingDetector for AdemsEngine {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput("ADeMS does not accept NaN inputs"));
            }
        }
        if self.to_init {
            self.init_model(x.len())?;
        } else if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "ADeMS expects {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        let Some(x_norm) = Self::normalize(x) else {
            return Ok(());
        };
        if let Some(t) = self.threshold {
            if self.residual(&x_norm) > t {
                return Ok(());
            }
        }
        self.update_columns(&x_norm, 1);
        Ok(())
    }

    fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        for &v in x {
            if v.is_nan() {
                return Err(KernelError::NanInput("ADeMS does not accept NaN inputs"));
            }
        }
        let Some(x_norm) = Self::normalize(x) else {
            return Ok(0.0);
        };
        if self.to_init {
            return Ok(1.0);
        }
        if x.len() != self.dim {
            return Err(KernelError::ShapeMismatch(format!(
                "ADeMS expects {} features, got {}",
                self.dim,
                x.len()
            )));
        }
        Ok(self.residual(&x_norm))
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "AdemsEngine", module = "pysad_kernels")]
#[derive(Clone)]
pub struct PyAdemsEngine {
    pub(crate) inner: AdemsEngine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyAdemsEngine {
    #[new]
    #[pyo3(signature = (num_components=None, sketch_size=None, threshold=None))]
    fn new(
        num_components: Option<usize>,
        sketch_size: Option<usize>,
        threshold: Option<f64>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: AdemsEngine::new(num_components, sketch_size, threshold)?,
        })
    }

    #[getter]
    fn to_init(&self) -> bool {
        self.inner.to_init
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim
    }

    #[getter]
    fn sketch_size_resolved(&self) -> usize {
        self.inner.sketch_size_resolved
    }

    #[getter]
    fn num_components_resolved(&self) -> usize {
        self.inner.num_components_resolved
    }

    #[getter]
    fn sketch_cols(&self) -> usize {
        self.inner.sketch_cols
    }

    #[getter]
    fn comp_cols(&self) -> usize {
        self.inner.comp_cols
    }

    fn sketch<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.sketch_row_major())
    }

    fn components<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.components_row_major())
    }

    fn fit_initial_batch(&mut self, py: Python<'_>, x: PyReadonlyArray2<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_batch_f64(py, x, |sl, n, d| self.inner.fit_initial_batch(sl, n, d))
    }

    fn fit_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        crate::models::py_fit_partial_checked(&mut self.inner, x, "ADeMS")
    }

    fn score_partial(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_score_partial_checked(&self.inner, x, "ADeMS")
    }

    fn fit_score_partial(&mut self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        crate::models::py_fit_score_partial_checked(&mut self.inner, x, "ADeMS")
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
            inner: AdemsEngine::from_bytes(data)?,
        })
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.to_bytes(py)
    }

    fn __setstate__(&mut self, state: &[u8]) -> PyResult<()> {
        self.inner = AdemsEngine::from_bytes(state)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adems_discrimination_and_snapshot() {
        let mut eng = AdemsEngine::new(Some(1), Some(2), None).unwrap();
        let base: Vec<f64> = (0..16).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        eng.fit_initial_batch(&base, 16, 4).unwrap();
        let s_norm = eng.score_partial(&[1.0, 0.0, 0.0, 0.0]).unwrap();
        let s_anom = eng.score_partial(&[0.0, 0.0, 0.0, 1.0]).unwrap();
        assert!(s_anom > s_norm);

        let snap = eng.to_bytes();
        let restored = AdemsEngine::from_bytes(&snap).unwrap();
        assert!(
            (eng.score_partial(&[0.3, 0.4, 0.0, 0.0]).unwrap()
                - restored.score_partial(&[0.3, 0.4, 0.0, 0.0]).unwrap())
            .abs()
                < 1e-12
        );
    }
}
