use crate::core::error::{KernelError, KernelResult};

#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;

pub mod absad;
pub mod adems;
pub mod anyout;
pub mod approx_storm;
pub mod change_finder;
pub mod cpod;
pub mod cost_sensitive_stream;
pub mod d3;
pub mod damp;
pub mod denstream;
pub mod dilof;
pub mod exact_storm;
pub mod expose;
pub mod feedback_hst;
pub mod fluxev;
pub mod frahst;
pub mod gng_a;
pub mod half_space_trees;
pub mod holt_winters;
pub mod htm;
pub mod idks;
pub mod incremental_lof;
pub mod inqmad;
pub mod kelos;
pub mod kitnet;
pub mod knn_cad;
pub mod local_polynomial;
pub mod loda;
pub mod loop_detector;
pub mod mad;
pub mod matrix_profile;
pub mod mcod;
pub mod memstream;
pub mod midas;
pub mod milof;
pub mod mstream;
pub mod nets;
pub mod oesnn_uad;
pub mod online_isolation_forest;
pub mod online_kmeans;
pub mod online_ocsvm;
pub mod pcb_isolation_forest;
pub mod pewma;
pub mod relative_entropy;
pub mod rrcf;
pub mod rs_forest;
pub mod rs_hash;
pub mod sad;
pub mod sand;
pub(crate) mod sdar;
pub mod sdostream;
pub mod seasonal_esd;
pub mod sedanspot;
pub mod smart_sifter;
pub mod spectral_residual;
pub mod stare;
pub mod stream_km_plusplus;
pub mod streaming_autoregressive;
pub mod streaming_rhf;
pub mod teda;
pub mod thresh_leap;
pub mod xstream;
pub mod zero_shot_embedding;

/// Common trait implemented by all stateful streaming anomaly detectors.
pub trait StreamingDetector: Send + Sync {
    fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()>;
    fn score_partial(&self, x: &[f64]) -> KernelResult<f64>;

    fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        let score = self.score_partial(x)?;
        self.fit_partial(x)?;
        Ok(score)
    }

    fn fit_batch(&mut self, x: &[f64], n: usize, d: usize) -> KernelResult<()> {
        for i in 0..n {
            self.fit_partial(&x[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    fn score_batch(&self, x: &[f64], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        for i in 0..n {
            out[i] = self.score_partial(&x[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        for i in 0..n {
            out[i] = self.fit_score_partial(&x[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    fn fit_score_batch_f32(
        &mut self,
        x: &[f32],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        const CHUNK: usize = 64;
        let mut buf = vec![0.0f64; CHUNK.min(n.max(1)) * d];
        let mut pos = 0usize;
        while pos < n {
            let take = (n - pos).min(CHUNK);
            let slice_f32 = &x[pos * d..(pos + take) * d];
            let slice_f64 = &mut buf[..take * d];
            for (dst, &src) in slice_f64.iter_mut().zip(slice_f32.iter()) {
                *dst = src as f64;
            }
            self.fit_score_batch(slice_f64, take, d, &mut out[pos..pos + take])?;
            pos += take;
        }
        Ok(())
    }

    fn score_batch_f32(&self, x: &[f32], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        const CHUNK: usize = 64;
        let mut buf = vec![0.0f64; CHUNK.min(n.max(1)) * d];
        let mut pos = 0usize;
        while pos < n {
            let take = (n - pos).min(CHUNK);
            let slice_f32 = &x[pos * d..(pos + take) * d];
            let slice_f64 = &mut buf[..take * d];
            for (dst, &src) in slice_f64.iter_mut().zip(slice_f32.iter()) {
                *dst = src as f64;
            }
            self.score_batch(slice_f64, take, d, &mut out[pos..pos + take])?;
            pos += take;
        }
        Ok(())
    }
}

/// Fast single-pass NaN guard preserving `{Model} does not accept NaN values.` errors.
#[inline]
pub fn ensure_no_nan(x: &[f64], model_name: &'static str) -> KernelResult<()> {
    let mut acc = 0.0f64;
    for &v in x {
        acc += v;
    }
    if acc.is_nan() && x.iter().any(|v| v.is_nan()) {
        return Err(KernelError::NanInput(model_name));
    }
    Ok(())
}

#[cfg(feature = "python")]
#[inline]
pub fn py_fit_partial_checked<D: StreamingDetector>(
    det: &mut D,
    x: PyReadonlyArray1<'_, f64>,
    model_name: &'static str,
) -> PyResult<()> {
    let arr = x.as_array();
    if let Some(sl) = arr.as_slice() {
        ensure_no_nan(sl, model_name)?;
        det.fit_partial(sl)?;
    } else {
        let v: Vec<f64> = arr.iter().copied().collect();
        ensure_no_nan(&v, model_name)?;
        det.fit_partial(&v)?;
    }
    Ok(())
}

#[cfg(feature = "python")]
#[inline]
pub fn py_score_partial_checked<D: StreamingDetector>(
    det: &D,
    x: PyReadonlyArray1<'_, f64>,
    model_name: &'static str,
) -> PyResult<f64> {
    let arr = x.as_array();
    let s = if let Some(sl) = arr.as_slice() {
        ensure_no_nan(sl, model_name)?;
        det.score_partial(sl)?
    } else {
        let v: Vec<f64> = arr.iter().copied().collect();
        ensure_no_nan(&v, model_name)?;
        det.score_partial(&v)?
    };
    Ok(s)
}

#[cfg(feature = "python")]
#[inline]
pub fn py_fit_score_partial_checked<D: StreamingDetector>(
    det: &mut D,
    x: PyReadonlyArray1<'_, f64>,
    model_name: &'static str,
) -> PyResult<f64> {
    let arr = x.as_array();
    let s = if let Some(sl) = arr.as_slice() {
        ensure_no_nan(sl, model_name)?;
        det.fit_score_partial(sl)?
    } else {
        let v: Vec<f64> = arr.iter().copied().collect();
        ensure_no_nan(&v, model_name)?;
        det.fit_score_partial(&v)?
    };
    Ok(s)
}

#[cfg(feature = "python")]
#[inline]
fn py_batch_f64<'py, F>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f64>,
    run: F,
) -> PyResult<Bound<'py, PyArray1<f64>>>
where
    F: FnOnce(&[f64], usize, usize, &mut [f64]) -> KernelResult<()> + Send,
{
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
    py.detach(|| run(slice, n, d, &mut out))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
pub fn py_fit_score_batch_f64<'py, D: StreamingDetector>(
    det: &mut D,
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    py_batch_f64(py, x, |sl, n, d, out| det.fit_score_batch(sl, n, d, out))
}

#[cfg(feature = "python")]
pub fn py_score_batch_f64<'py, D: StreamingDetector>(
    det: &D,
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    py_batch_f64(py, x, |sl, n, d, out| det.score_batch(sl, n, d, out))
}

#[cfg(feature = "python")]
pub fn py_fit_batch_f64<F>(py: Python<'_>, x: PyReadonlyArray2<'_, f64>, run: F) -> PyResult<()>
where
    F: FnOnce(&[f64], usize, usize) -> KernelResult<()> + Send,
{
    let arr = x.as_array();
    let (n, d) = arr.dim();
    let owned;
    let slice = if let Some(s) = arr.as_slice() {
        s
    } else {
        owned = arr.iter().copied().collect::<Vec<f64>>();
        &owned
    };
    py.detach(|| run(slice, n, d))?;
    Ok(())
}

#[cfg(feature = "python")]
#[inline]
fn py_batch_f32<'py, F>(
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
    run: F,
) -> PyResult<Bound<'py, PyArray1<f64>>>
where
    F: FnOnce(&[f32], usize, usize, &mut [f64]) -> KernelResult<()> + Send,
{
    let arr = x.as_array();
    let (n, d) = arr.dim();
    let owned;
    let slice = if let Some(s) = arr.as_slice() {
        s
    } else {
        owned = arr.iter().copied().collect::<Vec<f32>>();
        &owned
    };
    let mut out = vec![0.0f64; n];
    py.detach(|| run(slice, n, d, &mut out))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
pub fn py_fit_score_batch_f32<'py, D: StreamingDetector>(
    det: &mut D,
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    py_batch_f32(py, x, |sl, n, d, out| det.fit_score_batch_f32(sl, n, d, out))
}

#[cfg(feature = "python")]
pub fn py_score_batch_f32<'py, D: StreamingDetector>(
    det: &D,
    py: Python<'py>,
    x: PyReadonlyArray2<'_, f32>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    py_batch_f32(py, x, |sl, n, d, out| det.score_batch_f32(sl, n, d, out))
}
