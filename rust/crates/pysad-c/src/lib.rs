#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::ptr;

use pysad::core::error::{KernelError, KernelResult};
use pysad::models::{
    absad::AbsadEngine, adems::AdemsEngine, anyout::AnyOutEngine, approx_storm::ApproxStormEngine,
    change_finder::ChangeFinderEngine, cost_sensitive_stream::CostSensitiveStreamEngine,
    cpod::CpodEngine,
    d3::D3Engine, damp::DampEngine, denstream::DenStreamEngine, dilof::DilofEngine,
    exact_storm::ExactStormEngine, expose::ExposeEngine, feedback_hst::FeedbackHstEngine,
    fluxev::FluxEvEngine, frahst::FrahstEngine, gng_a::GngaEngine,
    half_space_trees::HalfSpaceTreesEngine, holt_winters::HoltWintersEngine, htm::HtmEngine,
    idks::IdksEngine, incremental_lof::IncrementalLofEngine, inqmad::InqmadEngine, kelos::KelosEngine, kitnet::KitNetEngine, knn_cad::KnnCadEngine,
    local_polynomial::LocalPolynomialEngine, loda::LodaEngine,
    loop_detector::LoopEngine, mad::MadEngine, matrix_profile::MatrixProfileEngine, mcod::McodEngine, midas::MidasEngine,
    milof::MilofEngine, mstream::MStreamEngine, nets::NetsEngine, oesnn_uad::OesnnUadEngine,
    online_isolation_forest::OnlineIsolationForestEngine, online_kmeans::OnlineKMeansEngine,
    online_ocsvm::OnlineOcsvmEngine, pcb_isolation_forest::PcbIsolationForestEngine, pewma::PewmaEngine,
    relative_entropy::RelativeEntropyEngine, rrcf::RrcfEngine,
    rs_forest::RsForestEngine, rs_hash::RsHashEngine, sad::SadEngine, sand::SandEngine,
    sdostream::SdoStreamEngine,
    seasonal_esd::{EsdDirection, SeasonalEsdEngine}, sedanspot::SedanSpotEngine,
    smart_sifter::SmartSifterEngine, spectral_residual::SpectralResidualEngine, stare::StareEngine,
    stream_km_plusplus::StreamKmPlusPlusEngine,
    streaming_autoregressive::StreamingAutoregressiveEngine,
    streaming_rhf::StreamingRhfEngine, teda::TedaEngine, thresh_leap::ThreshLeapEngine,
    xstream::XStreamEngine, zero_shot_embedding::ZeroShotEmbeddingEngine, StreamingDetector,
};
use pysad::pipeline::{DetectorSlot, EnsembleMember, PostprocessorSlot, PreprocessorSlot};
use pysad::statistics::{
    adwin::AdwinEngine,
    ddm::{DdmEngine, EddmEngine},
    metrics::{TimeDecayedAurocEngine, WindowedAurocEngine},
    page_hinkley::PageHinkleyEngine,
};
use pysad::transforms::{
    calibrators::{
        AnomalyLikelihoodCalibratorEngine, ConformalTsfmCalibratorEngine,
        GaussianTailCalibratorEngine, SpotCalibratorEngine,
    },
    conformal::ConformalEngine,
    one_shot_stl::OneShotStlEngine,
    postprocessors::{
        AveragePostprocessorEngine, MaxPostprocessorEngine, MedianPostprocessorEngine,
        NonparametricDynamicThresholdEngine, QuantileFilterEngine, ThresholdFilterEngine,
        ZScorePostprocessorEngine,
    },
    preprocessors::{
        InstanceStandardScalerEngine, InstanceUnitNormScalerEngine, MinMaxScalerEngine,
        SeasonalTrendDecomposerEngine, ShingleTransformerEngine, StreamhashProjectorEngine,
    },
    standard_scaler::StandardScalerEngine,
};

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(msg: impl Into<String>) {
    let s = msg.into().replace('\0', " ");
    let cs = CString::new(s).unwrap_or_else(|_| CString::new("error").unwrap());
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(cs));
}

fn set_kernel_error(err: KernelError) {
    set_error(err.to_string());
}

fn export_bytes(bytes: Vec<u8>, out_len: *mut usize) -> *mut u8 {
    if out_len.is_null() {
        set_error("out_len pointer is null");
        return ptr::null_mut();
    }
    let mut boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = boxed.as_mut_ptr();
    std::mem::forget(boxed);
    unsafe {
        *out_len = len;
    }
    ptr
}

#[no_mangle]
pub extern "C" fn pysad_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match *slot.borrow() {
        Some(ref cs) => cs.as_ptr(),
        None => ptr::null(),
    })
}

#[no_mangle]
pub extern "C" fn pysad_clear_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
}

#[no_mangle]
pub extern "C" fn pysad_free_bytes(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        unsafe {
            let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
            drop(Box::from_raw(slice_ptr));
        }
    }
}

// =========================================================================
// OneShotSTL
// =========================================================================

pub struct PySadOneShotStl(OneShotStlEngine);

#[no_mangle]
pub extern "C" fn pysad_one_shot_stl_create(
    period: usize,
    lam: f64,
    num_init_periods: usize,
    num_iterations: usize,
    shift_window: usize,
    shift_threshold: f64,
) -> *mut PySadOneShotStl {
    match OneShotStlEngine::new(
        period,
        lam,
        num_init_periods,
        num_iterations,
        shift_window,
        shift_threshold,
    ) {
        Ok(eng) => Box::into_raw(Box::new(PySadOneShotStl(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_one_shot_stl_free(ptr: *mut PySadOneShotStl) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_one_shot_stl_fit_transform(
    ptr: *mut PySadOneShotStl,
    value: f64,
    out_residual: *mut f64,
) -> i32 {
    if ptr.is_null() || out_residual.is_null() {
        set_error("Null pointer passed to pysad_one_shot_stl_fit_transform");
        return -1;
    }
    let eng = unsafe { &mut (*ptr).0 };
    let res = eng.step_scalar(value, true);
    unsafe {
        *out_residual = res;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_one_shot_stl_fit_transform_batch(
    ptr: *mut PySadOneShotStl,
    values: *const f64,
    n: usize,
    out_residuals: *mut f64,
) -> i32 {
    if ptr.is_null() || (n > 0 && (values.is_null() || out_residuals.is_null())) {
        set_error("Null pointer passed to pysad_one_shot_stl_fit_transform_batch");
        return -1;
    }
    let eng = unsafe { &mut (*ptr).0 };
    let xs = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(values, n) }
    };
    let out = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_residuals, n) }
    };
    eng.fit_transform_batch(xs, out);
    0
}

#[no_mangle]
pub extern "C" fn pysad_one_shot_stl_to_bytes(
    ptr: *const PySadOneShotStl,
    out_len: *mut usize,
) -> *mut u8 {
    if ptr.is_null() {
        set_error("Null pointer passed to pysad_one_shot_stl_to_bytes");
        return ptr::null_mut();
    }
    let bytes = unsafe { &(*ptr).0 }.to_bytes();
    export_bytes(bytes, out_len)
}

#[no_mangle]
pub extern "C" fn pysad_one_shot_stl_from_bytes(
    data: *const u8,
    len: usize,
) -> *mut PySadOneShotStl {
    if data.is_null() {
        set_error("Null data pointer");
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    match OneShotStlEngine::from_bytes(slice) {
        Ok(eng) => Box::into_raw(Box::new(PySadOneShotStl(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

// =========================================================================
// DAMP
// =========================================================================

pub struct PySadDamp(DampEngine);

#[no_mangle]
pub extern "C" fn pysad_damp_create(
    window_length: usize,
    history_size: usize,
    probationary_period: usize,
) -> *mut PySadDamp {
    let prob = if probationary_period == 0 {
        None
    } else {
        Some(probationary_period)
    };
    match DampEngine::new(window_length, history_size, prob) {
        Ok(eng) => Box::into_raw(Box::new(PySadDamp(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_damp_free(ptr: *mut PySadDamp) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_damp_fit_partial(ptr: *mut PySadDamp, value: f64) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).0 }.fit_scalar(value);
    0
}

#[no_mangle]
pub extern "C" fn pysad_damp_score_partial(
    ptr: *const PySadDamp,
    value: f64,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let s = unsafe { &(*ptr).0 }.score_scalar(value);
    unsafe {
        *out_score = s;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_damp_fit_score_partial(
    ptr: *mut PySadDamp,
    value: f64,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let s = unsafe { &mut (*ptr).0 }.fit_score_scalar(value);
    unsafe {
        *out_score = s;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_damp_fit_score_batch(
    ptr: *mut PySadDamp,
    values: *const f64,
    n: usize,
    out_scores: *mut f64,
) -> i32 {
    if ptr.is_null() || (n > 0 && (values.is_null() || out_scores.is_null())) {
        set_error("Null pointer");
        return -1;
    }
    let eng = unsafe { &mut (*ptr).0 };
    let xs = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(values, n) }
    };
    let out = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_scores, n) }
    };
    match eng.fit_score_batch(xs, n, 1, out) {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_damp_to_bytes(ptr: *const PySadDamp, out_len: *mut usize) -> *mut u8 {
    if ptr.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    export_bytes(unsafe { &(*ptr).0 }.to_bytes(), out_len)
}

#[no_mangle]
pub extern "C" fn pysad_damp_from_bytes(data: *const u8, len: usize) -> *mut PySadDamp {
    if data.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    match DampEngine::from_bytes(slice) {
        Ok(eng) => Box::into_raw(Box::new(PySadDamp(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

// =========================================================================
// ConformalProbabilityCalibrator
// =========================================================================

pub struct PySadConformal(ConformalEngine);

#[no_mangle]
pub extern "C" fn pysad_conformal_create(window_size: usize) -> *mut PySadConformal {
    match ConformalEngine::new(window_size) {
        Ok(eng) => Box::into_raw(Box::new(PySadConformal(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_conformal_free(ptr: *mut PySadConformal) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_conformal_fit_partial(ptr: *mut PySadConformal, score: f64) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).0 }.fit_scalar(score);
    0
}

#[no_mangle]
pub extern "C" fn pysad_conformal_transform_partial(
    ptr: *const PySadConformal,
    score: f64,
    out_prob: *mut f64,
) -> i32 {
    if ptr.is_null() || out_prob.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let p = unsafe { &(*ptr).0 }.transform_scalar(score);
    unsafe {
        *out_prob = p;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_conformal_fit_transform_partial(
    ptr: *mut PySadConformal,
    score: f64,
    out_prob: *mut f64,
) -> i32 {
    if ptr.is_null() || out_prob.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let p = unsafe { &mut (*ptr).0 }.fit_transform_scalar(score);
    unsafe {
        *out_prob = p;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_conformal_fit_transform_batch(
    ptr: *mut PySadConformal,
    scores: *const f64,
    n: usize,
    out_probs: *mut f64,
) -> i32 {
    if ptr.is_null() || (n > 0 && (scores.is_null() || out_probs.is_null())) {
        set_error("Null pointer");
        return -1;
    }
    let eng = unsafe { &mut (*ptr).0 };
    let sc = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(scores, n) }
    };
    let out = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_probs, n) }
    };
    eng.fit_transform_batch(sc, out);
    0
}

#[no_mangle]
pub extern "C" fn pysad_conformal_to_bytes(
    ptr: *const PySadConformal,
    out_len: *mut usize,
) -> *mut u8 {
    if ptr.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    export_bytes(unsafe { &(*ptr).0 }.to_bytes(), out_len)
}

#[no_mangle]
pub extern "C" fn pysad_conformal_from_bytes(
    data: *const u8,
    len: usize,
) -> *mut PySadConformal {
    if data.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    match ConformalEngine::from_bytes(slice) {
        Ok(eng) => Box::into_raw(Box::new(PySadConformal(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

// =========================================================================
// LODA
// =========================================================================

pub struct PySadLoda(LodaEngine);

#[no_mangle]
pub extern "C" fn pysad_loda_create(
    num_bins: usize,
    num_random_cuts: usize,
    window_size: usize,
    seed: u32,
) -> *mut PySadLoda {
    match LodaEngine::new(num_bins, num_random_cuts, window_size, seed, None) {
        Ok(eng) => Box::into_raw(Box::new(PySadLoda(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_loda_free(ptr: *mut PySadLoda) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_loda_fit_partial(
    ptr: *mut PySadLoda,
    x: *const f64,
    dim: usize,
) -> i32 {
    if ptr.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = unsafe { std::slice::from_raw_parts(x, dim) };
    match unsafe { &mut (*ptr).0 }.fit_partial(xs) {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_loda_score_partial(
    ptr: *const PySadLoda,
    x: *const f64,
    dim: usize,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = unsafe { std::slice::from_raw_parts(x, dim) };
    match unsafe { &(*ptr).0 }.score_partial(xs) {
        Ok(s) => {
            unsafe {
                *out_score = s;
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_loda_fit_score_partial(
    ptr: *mut PySadLoda,
    x: *const f64,
    dim: usize,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = unsafe { std::slice::from_raw_parts(x, dim) };
    match unsafe { &mut (*ptr).0 }.fit_score_partial(xs) {
        Ok(s) => {
            unsafe {
                *out_score = s;
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_loda_fit_score_batch(
    ptr: *mut PySadLoda,
    x: *const f64,
    n: usize,
    dim: usize,
    out_scores: *mut f64,
) -> i32 {
    if ptr.is_null() || (n * dim > 0 && (x.is_null() || out_scores.is_null())) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if n * dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, n * dim) }
    };
    let out = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_scores, n) }
    };
    match unsafe { &mut (*ptr).0 }.fit_score_batch(xs, n, dim, out) {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_loda_to_bytes(ptr: *const PySadLoda, out_len: *mut usize) -> *mut u8 {
    if ptr.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    export_bytes(unsafe { &(*ptr).0 }.to_bytes(), out_len)
}

#[no_mangle]
pub extern "C" fn pysad_loda_from_bytes(data: *const u8, len: usize) -> *mut PySadLoda {
    if data.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    match LodaEngine::from_bytes(slice) {
        Ok(eng) => Box::into_raw(Box::new(PySadLoda(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

// =========================================================================
// PEWMA
// =========================================================================

pub struct PySadPewma(PewmaEngine);

#[no_mangle]
pub extern "C" fn pysad_pewma_create(
    alpha: f64,
    beta: f64,
    training_period: usize,
) -> *mut PySadPewma {
    match PewmaEngine::new(alpha, beta, training_period) {
        Ok(eng) => Box::into_raw(Box::new(PySadPewma(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pewma_free(ptr: *mut PySadPewma) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pewma_fit_partial(ptr: *mut PySadPewma, value: f64) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).0 }.fit_scalar(value);
    0
}

#[no_mangle]
pub extern "C" fn pysad_pewma_score_partial(
    ptr: *const PySadPewma,
    value: f64,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let s = unsafe { &(*ptr).0 }.score_scalar(value);
    unsafe {
        *out_score = s;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_pewma_fit_score_partial(
    ptr: *mut PySadPewma,
    value: f64,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let s = unsafe { &mut (*ptr).0 }.fit_score_scalar(value);
    unsafe {
        *out_score = s;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_pewma_fit_score_batch(
    ptr: *mut PySadPewma,
    values: *const f64,
    n: usize,
    out_scores: *mut f64,
) -> i32 {
    if ptr.is_null() || (n > 0 && (values.is_null() || out_scores.is_null())) {
        set_error("Null pointer");
        return -1;
    }
    let eng = unsafe { &mut (*ptr).0 };
    let xs = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(values, n) }
    };
    let out = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_scores, n) }
    };
    match eng.fit_score_batch(xs, n, 1, out) {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pewma_to_bytes(ptr: *const PySadPewma, out_len: *mut usize) -> *mut u8 {
    if ptr.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    export_bytes(unsafe { &(*ptr).0 }.to_bytes(), out_len)
}

#[no_mangle]
pub extern "C" fn pysad_pewma_from_bytes(data: *const u8, len: usize) -> *mut PySadPewma {
    if data.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    match PewmaEngine::from_bytes(slice) {
        Ok(eng) => Box::into_raw(Box::new(PySadPewma(eng))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

// =========================================================================
// Unified Detector C ABI (All Accelerated Detectors + Fused Pipelines)
// =========================================================================

pub struct PySadDetector(pub(crate) DetectorSlot);

fn box_detector<T>(res: KernelResult<T>, wrap: fn(T) -> DetectorSlot) -> *mut PySadDetector {
    match res {
        Ok(eng) => Box::into_raw(Box::new(PySadDetector(wrap(eng)))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_free(ptr: *mut PySadDetector) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_fit_partial(
    ptr: *mut PySadDetector,
    x: *const f64,
    dim: usize,
) -> i32 {
    if ptr.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, dim) }
    };
    match unsafe { &mut (*ptr).0 }.fit_partial(xs) {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_score_partial(
    ptr: *const PySadDetector,
    x: *const f64,
    dim: usize,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, dim) }
    };
    match unsafe { &(*ptr).0 }.score_partial(xs) {
        Ok(s) => {
            unsafe {
                *out_score = s;
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_fit_score_partial(
    ptr: *mut PySadDetector,
    x: *const f64,
    dim: usize,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, dim) }
    };
    match unsafe { &mut (*ptr).0 }.fit_score_partial(xs) {
        Ok(s) => {
            unsafe {
                *out_score = s;
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_fit_score_batch(
    ptr: *mut PySadDetector,
    x: *const f64,
    n: usize,
    dim: usize,
    out_scores: *mut f64,
) -> i32 {
    if ptr.is_null() || (n * dim > 0 && x.is_null()) || (n > 0 && out_scores.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if n * dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, n * dim) }
    };
    let out = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_scores, n) }
    };
    match unsafe { &mut (*ptr).0 }.fit_score_batch(xs, n, dim, out) {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_fit_score_batch_f32(
    ptr: *mut PySadDetector,
    x: *const f32,
    n: usize,
    dim: usize,
    out_scores: *mut f64,
) -> i32 {
    if ptr.is_null() || (n * dim > 0 && x.is_null()) || (n > 0 && out_scores.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if n * dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, n * dim) }
    };
    let out = if n == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_scores, n) }
    };
    match unsafe { &mut (*ptr).0 }.fit_score_batch_f32(xs, n, dim, out) {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_to_bytes(ptr: *const PySadDetector, out_len: *mut usize) -> *mut u8 {
    if ptr.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    export_bytes(unsafe { &(*ptr).0 }.to_bytes(), out_len)
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_loda(
    num_bins: usize,
    num_random_cuts: usize,
    window_size: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        LodaEngine::new(num_bins, num_random_cuts, window_size, seed, None),
        DetectorSlot::Loda,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_hst(
    feature_mins: *const f64,
    feature_maxes: *const f64,
    dim: usize,
    num_trees: usize,
    max_depth: usize,
    window_size: usize,
    seed: u32,
) -> *mut PySadDetector {
    if dim == 0 || feature_mins.is_null() || feature_maxes.is_null() {
        set_error("Null feature bounds pointer");
        return ptr::null_mut();
    }
    let mins = unsafe { std::slice::from_raw_parts(feature_mins, dim) };
    let maxes = unsafe { std::slice::from_raw_parts(feature_maxes, dim) };
    box_detector(
        HalfSpaceTreesEngine::new(mins, maxes, num_trees, max_depth, window_size, seed, None),
        DetectorSlot::HalfSpaceTrees,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_rrcf(
    num_trees: usize,
    shingle_size: usize,
    tree_size: usize,
    time_decay: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        RrcfEngine::new(num_trees, shingle_size, tree_size, time_decay, seed),
        DetectorSlot::Rrcf,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_stream_km(
    num_clusters: usize,
    coreset_size: usize,
    num_iterations: usize,
    n_max: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        StreamKmPlusPlusEngine::new(num_clusters, coreset_size, num_iterations, n_max, seed),
        DetectorSlot::StreamKmPlusPlus,
    )
}

#[inline]
fn opt_max_radius(max_radius: f64) -> Option<f64> {
    if max_radius < 0.0 || max_radius.is_nan() {
        None
    } else {
        Some(max_radius)
    }
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_exact_storm(
    window_size: usize,
    max_radius: f64,
    calibration_size: usize,
    outlier_fraction: f64,
) -> *mut PySadDetector {
    box_detector(
        ExactStormEngine::new(
            window_size,
            opt_max_radius(max_radius),
            calibration_size,
            outlier_fraction,
        ),
        DetectorSlot::ExactStorm,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_pewma(
    alpha: f64,
    beta: f64,
    training_period: usize,
) -> *mut PySadDetector {
    box_detector(
        PewmaEngine::new(alpha, beta, training_period),
        DetectorSlot::Pewma,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_mad(
    window_size: usize,
    b: f64,
    absolute: bool,
) -> *mut PySadDetector {
    box_detector(MadEngine::new(window_size, b, absolute), DetectorSlot::Mad)
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_sad(
    window_size: usize,
    use_median: bool,
    absolute: bool,
) -> *mut PySadDetector {
    box_detector(
        SadEngine::new(window_size, use_median, absolute),
        DetectorSlot::Sad,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_knn_cad(probationary_period: usize) -> *mut PySadDetector {
    box_detector(KnnCadEngine::new(probationary_period), DetectorSlot::KnnCad)
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_rs_hash(
    feature_mins: *const f64,
    feature_maxes: *const f64,
    dim: usize,
    decay: f64,
    num_components: usize,
    num_hash: usize,
    hash_range: usize,
    seed: u32,
) -> *mut PySadDetector {
    if dim == 0 || feature_mins.is_null() || feature_maxes.is_null() {
        set_error("Null feature bounds pointer");
        return ptr::null_mut();
    }
    let mins = unsafe { std::slice::from_raw_parts(feature_mins, dim) };
    let maxes = unsafe { std::slice::from_raw_parts(feature_maxes, dim) };
    box_detector(
        RsHashEngine::new(
            mins,
            maxes,
            decay,
            num_components,
            num_hash,
            hash_range,
            seed,
        ),
        DetectorSlot::RsHash,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_xstream(
    num_components: usize,
    n_chains: usize,
    depth: usize,
    window_size: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        XStreamEngine::new(num_components, n_chains, depth, window_size, seed, None),
        DetectorSlot::XStream,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_oif(
    num_trees: usize,
    max_leaf_samples: usize,
    window_size: usize,
    adaptive: bool,
    subsample: f64,
    branching_factor: usize,
    seed: u32,
) -> *mut PySadDetector {
    let crit = if adaptive { "adaptive" } else { "fixed" };
    box_detector(
        OnlineIsolationForestEngine::new(
            num_trees,
            max_leaf_samples,
            window_size,
            crit,
            subsample,
            branching_factor,
            seed,
        ),
        DetectorSlot::OnlineIsolationForest,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_damp(
    window_length: usize,
    history_size: usize,
    probationary_period: usize,
) -> *mut PySadDetector {
    let prob = if probationary_period == 0 {
        None
    } else {
        Some(probationary_period)
    };
    box_detector(
        DampEngine::new(window_length, history_size, prob),
        DetectorSlot::Damp,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_sand(
    subsequence_length: usize,
    centroid_length: usize,
    num_clusters: usize,
    batch_size: usize,
    alpha: f64,
    min_weight: f64,
    seed: u32,
) -> *mut PySadDetector {
    let clen = if centroid_length == 0 {
        None
    } else {
        Some(centroid_length)
    };
    let mw = if min_weight < 0.0 || min_weight.is_nan() {
        None
    } else {
        Some(min_weight)
    };
    box_detector(
        SandEngine::new(
            subsequence_length,
            clen,
            num_clusters,
            batch_size,
            alpha,
            mw,
            seed,
        ),
        DetectorSlot::Sand,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_expose(
    num_random_features: usize,
    gamma: f64,
    decay: f64,
    seed: u32,
) -> *mut PySadDetector {
    let dec = if decay < 0.0 || decay.is_nan() {
        None
    } else {
        Some(decay)
    };
    box_detector(
        ExposeEngine::new(num_random_features, gamma, dec, seed, None),
        DetectorSlot::Expose,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_sdostream(
    num_observers: usize,
    num_neighbors: usize,
    idle_fraction: f64,
    time_param: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        SdoStreamEngine::new(num_observers, num_neighbors, idle_fraction, time_param, seed),
        DetectorSlot::SdoStream,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_loop(
    initial_x: *const f64,
    n_initial: usize,
    num_features: usize,
    num_neighbors: usize,
    extent: f64,
) -> *mut PySadDetector {
    if n_initial == 0 || num_features == 0 || initial_x.is_null() {
        set_error("Null or empty initial_X");
        return ptr::null_mut();
    }
    let xs = unsafe { std::slice::from_raw_parts(initial_x, n_initial * num_features) };
    box_detector(
        LoopEngine::new(xs, n_initial, num_features, num_neighbors, extent),
        DetectorSlot::Loop,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_teda() -> *mut PySadDetector {
    Box::into_raw(Box::new(PySadDetector(DetectorSlot::Teda(TedaEngine::new()))))
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_mstream(
    num_hash_fns: usize,
    num_buckets: usize,
    alpha: f64,
    tick_size: usize,
    log_transform: bool,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        MStreamEngine::new(num_hash_fns, num_buckets, alpha, tick_size, log_transform, seed, None),
        DetectorSlot::MStream,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_incremental_lof(
    num_neighbors: usize,
    window_size: usize,
) -> *mut PySadDetector {
    box_detector(
        IncrementalLofEngine::new(num_neighbors, window_size),
        DetectorSlot::IncrementalLof,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_online_ocsvm(
    nu: f64,
    learning_rate: f64,
    gamma: f64,
    window_size: usize,
) -> *mut PySadDetector {
    let g = if gamma <= 0.0 || gamma.is_nan() {
        None
    } else {
        Some(gamma)
    };
    box_detector(
        OnlineOcsvmEngine::new(nu, learning_rate, g, window_size),
        DetectorSlot::OnlineOcsvm,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_midas(
    num_hash_fns: usize,
    num_buckets: usize,
    tick_size: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        MidasEngine::new(num_hash_fns, num_buckets, tick_size, seed, None),
        DetectorSlot::Midas,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_fluxev(
    window_size: usize,
    period: usize,
    num_periods: usize,
    drift: usize,
    calibration_size: usize,
    alpha: f64,
    risk: f64,
) -> *mut PySadDetector {
    let p = if period == 0 { None } else { Some(period) };
    box_detector(
        FluxEvEngine::new(
            window_size,
            p,
            num_periods,
            drift,
            calibration_size,
            alpha,
            risk,
        ),
        DetectorSlot::FluxEv,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_denstream(
    decaying_factor: f64,
    epsilon: f64,
    beta: f64,
    mu: f64,
    init_samples: usize,
    stream_speed: usize,
    prune_interval: usize,
) -> *mut PySadDetector {
    let pi = if prune_interval == 0 {
        None
    } else {
        Some(prune_interval)
    };
    box_detector(
        DenStreamEngine::new(
            decaying_factor,
            epsilon,
            beta,
            mu,
            init_samples,
            stream_speed,
            pi,
        ),
        DetectorSlot::DenStream,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_kitnet(
    max_size_ae: usize,
    fm_grace_period: usize,
    ad_grace_period: usize,
    lr: f64,
    hidden_ratio: f64,
    seed: u32,
) -> *mut PySadDetector {
    Box::into_raw(Box::new(PySadDetector(DetectorSlot::KitNet(
        KitNetEngine::new(
            max_size_ae,
            fm_grace_period,
            ad_grace_period,
            lr,
            hidden_ratio,
            seed,
        ),
    ))))
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_absad(
    window_size: usize,
    num_neighbors: usize,
    num_references: usize,
    theta: f64,
    confidence: f64,
) -> *mut PySadDetector {
    box_detector(
        AbsadEngine::new(window_size, num_neighbors, num_references, theta, confidence),
        DetectorSlot::Absad,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_dilof(
    num_neighbors: usize,
    window_size: usize,
    threshold: f64,
) -> *mut PySadDetector {
    let th = if threshold.is_nan() {
        None
    } else {
        Some(threshold)
    };
    box_detector(
        DilofEngine::new(num_neighbors, window_size, th),
        DetectorSlot::Dilof,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_milof(
    num_neighbors: usize,
    window_size: usize,
    num_summaries: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        MilofEngine::new(num_neighbors, window_size, num_summaries, seed),
        DetectorSlot::Milof,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_thresh_leap(
    window_size: usize,
    max_radius: f64,
    num_neighbors: usize,
    calibration_size: usize,
    outlier_fraction: f64,
) -> *mut PySadDetector {
    box_detector(
        ThreshLeapEngine::new(
            window_size,
            opt_max_radius(max_radius),
            num_neighbors,
            calibration_size,
            outlier_fraction,
        ),
        DetectorSlot::ThreshLeap,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_nets(
    window_size: usize,
    max_radius: f64,
    calibration_size: usize,
    outlier_fraction: f64,
) -> *mut PySadDetector {
    box_detector(
        NetsEngine::new(
            window_size,
            opt_max_radius(max_radius),
            calibration_size,
            outlier_fraction,
        ),
        DetectorSlot::Nets,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_mcod(
    window_size: usize,
    max_radius: f64,
    num_neighbors: usize,
    calibration_size: usize,
    outlier_fraction: f64,
) -> *mut PySadDetector {
    box_detector(
        McodEngine::new(
            window_size,
            opt_max_radius(max_radius),
            num_neighbors,
            calibration_size,
            outlier_fraction,
        ),
        DetectorSlot::Mcod,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_cpod(
    window_size: usize,
    max_radius: f64,
    calibration_size: usize,
    outlier_fraction: f64,
) -> *mut PySadDetector {
    box_detector(
        CpodEngine::new(
            window_size,
            opt_max_radius(max_radius),
            calibration_size,
            outlier_fraction,
        ),
        DetectorSlot::Cpod,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_kelos(
    window_size: usize,
    radius: f64,
    num_neighbors: usize,
) -> *mut PySadDetector {
    box_detector(
        KelosEngine::new(window_size, radius, num_neighbors),
        DetectorSlot::Kelos,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_stare(
    window_size: usize,
    slide_size: usize,
    num_neighbors: usize,
    cell_size: f64,
    skip_threshold: f64,
) -> *mut PySadDetector {
    box_detector(
        StareEngine::new(
            window_size,
            slide_size,
            num_neighbors,
            cell_size,
            skip_threshold,
        ),
        DetectorSlot::Stare,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_anyout(
    depth: usize,
    use_density: bool,
    max_height: usize,
    decay: f64,
    snapshot_interval: usize,
) -> *mut PySadDetector {
    let opt_depth = if depth == 0 { None } else { Some(depth) };
    let score_mode = if use_density { "density" } else { "mean" };
    box_detector(
        AnyOutEngine::new(opt_depth, score_mode, max_height, decay, snapshot_interval),
        DetectorSlot::AnyOut,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_approx_storm(
    window_size: usize,
    max_radius: f64,
    num_neighbors: usize,
    sample_fraction: f64,
    calibration_size: usize,
    outlier_fraction: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        ApproxStormEngine::new(
            window_size,
            opt_max_radius(max_radius),
            num_neighbors,
            sample_fraction,
            calibration_size,
            outlier_fraction,
            seed,
        ),
        DetectorSlot::ApproxStorm,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_d3(
    window_size: usize,
    sample_fraction: f64,
    max_radius: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        D3Engine::new(window_size, sample_fraction, max_radius, seed),
        DetectorSlot::D3,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_online_kmeans(
    num_clusters: usize,
    max_centers: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        OnlineKMeansEngine::new(num_clusters, max_centers, seed),
        DetectorSlot::OnlineKMeans,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_streaming_rhf(
    window_size: usize,
    num_trees: usize,
    height: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        StreamingRhfEngine::new(window_size, num_trees, height, seed),
        DetectorSlot::StreamingRhf,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_rs_forest(
    window_size: usize,
    num_trees: usize,
    max_depth: usize,
    node_size_limit: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        RsForestEngine::new(window_size, num_trees, max_depth, node_size_limit, seed),
        DetectorSlot::RsForest,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_memstream(
    window_size: usize,
    beta: f64,
    num_neighbors: usize,
    gamma: f64,
    learning_rate: f64,
    num_epochs: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        pysad::models::memstream::MemStreamEngine::new(
            window_size,
            beta,
            num_neighbors,
            gamma,
            learning_rate,
            num_epochs,
            seed,
        ),
        DetectorSlot::MemStream,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_smart_sifter(
    num_components: usize,
    discount: f64,
    alpha: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        SmartSifterEngine::new(num_components, discount, alpha, seed),
        DetectorSlot::SmartSifter,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_seasonal_esd(
    period: usize,
    window_size: usize,
    max_anomalies: f64,
    alpha: f64,
    direction: u8,
    robust: bool,
    use_median: bool,
) -> *mut PySadDetector {
    let engine = EsdDirection::from_u8(direction).and_then(|dir| {
        SeasonalEsdEngine::new(
            period,
            window_size,
            max_anomalies,
            alpha,
            dir,
            robust,
            use_median,
        )
    });
    box_detector(engine, DetectorSlot::SeasonalEsd)
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_htm(
    min_val: f64,
    max_val: f64,
    probationary_period: usize,
    likelihood: bool,
    num_columns: usize,
    num_cells_per_column: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        HtmEngine::new(
            min_val,
            max_val,
            probationary_period,
            likelihood,
            num_columns,
            num_cells_per_column,
            seed,
        ),
        DetectorSlot::Htm,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_inqmad(
    input_shape: usize,
    dim_x: usize,
    sigma: f64,
    initial_size: usize,
    alpha: f64,
    beta: f64,
    learning_rate: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        InqmadEngine::new(
            input_shape,
            dim_x,
            sigma,
            initial_size,
            alpha,
            beta,
            learning_rate,
            seed,
        ),
        DetectorSlot::Inqmad,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_feedback_hst(
    feature_mins: *const f64,
    feature_maxes: *const f64,
    dim: usize,
    window_size: usize,
    num_trees: usize,
    max_depth: usize,
    feedback_budget: usize,
    tau: f64,
    random_work_space: bool,
    check_kl_divergence: bool,
    kl_alpha: f64,
    replace_frac: f64,
    seed: u32,
) -> *mut PySadDetector {
    if dim == 0 || feature_mins.is_null() || feature_maxes.is_null() {
        set_error("feature_mins and feature_maxes must be non-null with dim >= 1");
        return ptr::null_mut();
    }
    let mins = unsafe { std::slice::from_raw_parts(feature_mins, dim) };
    let maxes = unsafe { std::slice::from_raw_parts(feature_maxes, dim) };
    box_detector(
        FeedbackHstEngine::new(
            mins,
            maxes,
            window_size,
            num_trees,
            max_depth,
            feedback_budget,
            tau,
            random_work_space,
            check_kl_divergence,
            kl_alpha,
            replace_frac,
            0.001,
            1000,
            0.9,
            1e-8,
            1.0,
            50,
            seed,
            None,
        ),
        DetectorSlot::FeedbackHst,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_gnga(
    k: usize,
    max_age: i64,
    max_neurons: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(GngaEngine::new(k, max_age, max_neurons, seed), DetectorSlot::Gnga)
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_idks(
    input_shape: usize,
    window_size: usize,
    num_partitions: usize,
    num_samples: usize,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        IdksEngine::new(input_shape, window_size, num_partitions, num_samples, seed),
        DetectorSlot::Idks,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_matrix_profile(
    window_length: usize,
    history_size: usize,
) -> *mut PySadDetector {
    box_detector(
        MatrixProfileEngine::new(window_length, history_size),
        DetectorSlot::MatrixProfile,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_pcb_isolation_forest(
    num_trees: usize,
    window_size: usize,
    stat_size: usize,
    alpha: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        PcbIsolationForestEngine::new(num_trees, window_size, stat_size, alpha, seed),
        DetectorSlot::PcbIsolationForest,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn pysad_detector_new_oesnn_uad(
    window_size: usize,
    num_input_neurons: usize,
    num_output_neurons: usize,
    sim: f64,
    mod_factor: f64,
    c: f64,
    xi: f64,
    epsilon: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        OesnnUadEngine::new(
            window_size,
            num_input_neurons,
            num_output_neurons,
            sim,
            mod_factor,
            c,
            xi,
            epsilon,
            seed,
        ),
        DetectorSlot::OesnnUad,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_sedanspot(
    sample_size: usize,
    tick_size: usize,
    num_walks: usize,
    restart_prob: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        SedanSpotEngine::new(sample_size, tick_size, num_walks, restart_prob, seed),
        DetectorSlot::SedanSpot,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_change_finder(
    order: usize,
    discount: f64,
    window_size: usize,
    change_point: bool,
) -> *mut PySadDetector {
    box_detector(
        ChangeFinderEngine::new(order, discount, window_size, change_point),
        DetectorSlot::ChangeFinder,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_streaming_autoregressive(
    order: usize,
    discount: f64,
) -> *mut PySadDetector {
    box_detector(
        StreamingAutoregressiveEngine::new(order, discount),
        DetectorSlot::StreamingAutoregressive,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_spectral_residual(
    window_size: usize,
    filter_size: usize,
    num_average_points: usize,
    num_estimated_points: usize,
    num_gradient_points: usize,
) -> *mut PySadDetector {
    box_detector(
        SpectralResidualEngine::new(
            window_size,
            filter_size,
            num_average_points,
            num_estimated_points,
            num_gradient_points,
        ),
        DetectorSlot::SpectralResidual,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_local_polynomial(
    window_size: usize,
    degree: usize,
) -> *mut PySadDetector {
    box_detector(
        LocalPolynomialEngine::new(window_size, degree),
        DetectorSlot::LocalPolynomial,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_adems(
    num_components: i64,
    sketch_size: i64,
    has_threshold: bool,
    threshold: f64,
) -> *mut PySadDetector {
    let nc = if num_components < 0 {
        None
    } else {
        Some(num_components as usize)
    };
    let ss = if sketch_size < 0 {
        None
    } else {
        Some(sketch_size as usize)
    };
    let th = if has_threshold { Some(threshold) } else { None };
    box_detector(AdemsEngine::new(nc, ss, th), DetectorSlot::Adems)
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_frahst(
    alpha: f64,
    energy_low: f64,
    energy_high: f64,
    seed: u32,
) -> *mut PySadDetector {
    box_detector(
        FrahstEngine::new(alpha, energy_low, energy_high, seed),
        DetectorSlot::Frahst,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_relative_entropy(
    min_val: f64,
    max_val: f64,
    num_bins: usize,
    window_size: usize,
    step: usize,
    c_th: usize,
    alpha: f64,
) -> *mut PySadDetector {
    box_detector(
        RelativeEntropyEngine::new(min_val, max_val, num_bins, window_size, step, c_th, alpha),
        DetectorSlot::RelativeEntropy,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_holt_winters(
    period: usize,
    alpha: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
    window_size: usize,
    threshold: usize,
) -> *mut PySadDetector {
    box_detector(
        HoltWintersEngine::new(period, alpha, beta, gamma, delta, window_size, threshold),
        DetectorSlot::HoltWinters,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_cost_sensitive_stream(
    cost_ratio: f64,
    learning_rate: f64,
) -> *mut PySadDetector {
    box_detector(
        CostSensitiveStreamEngine::new(cost_ratio, learning_rate),
        DetectorSlot::CostSensitiveStream,
    )
}

#[no_mangle]
pub extern "C" fn pysad_detector_new_zero_shot_embedding(
    anchors: *const f64,
    num_anchors: usize,
    embedding_dim: usize,
    temperature: f64,
    normalize: bool,
) -> *mut PySadDetector {
    if anchors.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    let count = match num_anchors.checked_mul(embedding_dim) {
        Some(n) => n,
        None => {
            set_error("Anchor size overflow");
            return ptr::null_mut();
        }
    };
    let sl = if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(anchors, count) }
    };
    box_detector(
        ZeroShotEmbeddingEngine::new(sl, num_anchors, embedding_dim, temperature, normalize),
        DetectorSlot::ZeroShotEmbedding,
    )
}

// =========================================================================
// Unified Fused Pipeline Builder & Execution C ABI
// =========================================================================

pub struct PySadPipelineBuilder {
    pre: Vec<PreprocessorSlot>,
    det: Option<DetectorSlot>,
    post: Vec<PostprocessorSlot>,
}

pub struct PySadPipeline(EnsembleMember);

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_new() -> *mut PySadPipelineBuilder {
    Box::into_raw(Box::new(PySadPipelineBuilder {
        pre: Vec::new(),
        det: None,
        post: Vec::new(),
    }))
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_free(ptr: *mut PySadPipelineBuilder) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_standard_scaler(
    ptr: *mut PySadPipelineBuilder,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::StandardScaler(StandardScalerEngine::new()));
    0
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_min_max_scaler(
    ptr: *mut PySadPipelineBuilder,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::MinMaxScaler(MinMaxScalerEngine::new()));
    0
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_instance_standard_scaler(
    ptr: *mut PySadPipelineBuilder,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::InstanceStandardScaler(
        InstanceStandardScalerEngine::new(),
    ));
    0
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_instance_unit_norm_scaler(
    ptr: *mut PySadPipelineBuilder,
    pow: f64,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::InstanceUnitNormScaler(
        InstanceUnitNormScalerEngine::new(pow),
    ));
    0
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_shingle(
    ptr: *mut PySadPipelineBuilder,
    shingle_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match ShingleTransformerEngine::new(shingle_size) {
        Ok(eng) => {
            unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::ShingleTransformer(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_seasonal_trend_decomposer(
    ptr: *mut PySadPipelineBuilder,
    season_length: usize,
    trend_window: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let tw = if trend_window == 0 {
        None
    } else {
        Some(trend_window)
    };
    match SeasonalTrendDecomposerEngine::new(season_length, tw) {
        Ok(eng) => {
            unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::SeasonalTrendDecomposer(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_streamhash(
    ptr: *mut PySadPipelineBuilder,
    num_components: usize,
    density: f64,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match StreamhashProjectorEngine::new(num_components, density) {
        Ok(eng) => {
            unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::StreamhashProjector(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_one_shot_stl(
    ptr: *mut PySadPipelineBuilder,
    period: usize,
    lam: f64,
    num_init_periods: usize,
    num_iterations: usize,
    shift_window: usize,
    shift_threshold: f64,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match OneShotStlEngine::new(
        period,
        lam,
        num_init_periods,
        num_iterations,
        shift_window,
        shift_threshold,
    ) {
        Ok(eng) => {
            unsafe { &mut (*ptr).pre }.push(PreprocessorSlot::OneShotStl(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_set_detector(
    ptr: *mut PySadPipelineBuilder,
    det: *mut PySadDetector,
) -> i32 {
    if ptr.is_null() || det.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let boxed = unsafe { Box::from_raw(det) };
    unsafe { &mut *ptr }.det = Some(boxed.0);
    0
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_conformal(
    ptr: *mut PySadPipelineBuilder,
    window_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match ConformalEngine::new(window_size) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::Conformal(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_average_post(
    ptr: *mut PySadPipelineBuilder,
    window_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let w = if window_size == 0 { None } else { Some(window_size) };
    match AveragePostprocessorEngine::new(w) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::Average(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_max_post(
    ptr: *mut PySadPipelineBuilder,
    window_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let w = if window_size == 0 { None } else { Some(window_size) };
    match MaxPostprocessorEngine::new(w) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::Max(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_zscore_post(
    ptr: *mut PySadPipelineBuilder,
    window_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let w = if window_size == 0 { None } else { Some(window_size) };
    match ZScorePostprocessorEngine::new(w) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::ZScore(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

fn c_str_or_default<'a>(ptr: *const c_char, default: &'a str) -> KernelResult<&'a str> {
    if ptr.is_null() {
        return Ok(default);
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| KernelError::InvalidArgument("method must be valid UTF-8.".into()))
}

fn opt_f64_slice(ptr: *const f64, len: usize) -> Option<Vec<f64>> {
    if ptr.is_null() || len == 0 {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_median_post(
    ptr: *mut PySadPipelineBuilder,
    window_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let w = if window_size == 0 { None } else { Some(window_size) };
    match MedianPostprocessorEngine::new(w) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::Median(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_threshold_filter(
    ptr: *mut PySadPipelineBuilder,
    threshold: f64,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    unsafe { &mut (*ptr).post }.push(PostprocessorSlot::ThresholdFilter(
        ThresholdFilterEngine::new(threshold),
    ));
    0
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_quantile_filter(
    ptr: *mut PySadPipelineBuilder,
    q: f64,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match QuantileFilterEngine::new(q) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::QuantileFilter(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_nonparametric_dynamic_threshold(
    ptr: *mut PySadPipelineBuilder,
    window_size: usize,
    span: f64,
    p: f64,
    z_values: *const f64,
    z_len: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match NonparametricDynamicThresholdEngine::new(window_size, span, p, opt_f64_slice(z_values, z_len)) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::NonparametricDynamicThreshold(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_gaussian_tail(
    ptr: *mut PySadPipelineBuilder,
    window_size: usize,
    short_window_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let w = if window_size == 0 { None } else { Some(window_size) };
    match GaussianTailCalibratorEngine::new(w, short_window_size) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::GaussianTail(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_anomaly_likelihood(
    ptr: *mut PySadPipelineBuilder,
    learning_period: usize,
    num_estimation_samples: usize,
    window_size: usize,
    reestimation_period: usize,
    short_window_size: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match AnomalyLikelihoodCalibratorEngine::new(
        learning_period,
        num_estimation_samples,
        window_size,
        reestimation_period,
        short_window_size,
    ) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::AnomalyLikelihood(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_spot(
    ptr: *mut PySadPipelineBuilder,
    q: f64,
    num_init: usize,
    level: f64,
    depth: usize,
    max_peaks: usize,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match SpotCalibratorEngine::new(q, num_init, level, depth, max_peaks) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::Spot(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_push_conformal_tsfm(
    ptr: *mut PySadPipelineBuilder,
    alpha: f64,
    gamma: f64,
    window_size: usize,
    method: *const c_char,
    momentum_bw: f64,
    clip_alpha: bool,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let method_str = match c_str_or_default(method, "simple") {
        Ok(s) => s,
        Err(e) => {
            set_kernel_error(e);
            return -1;
        }
    };
    match ConformalTsfmCalibratorEngine::new(alpha, gamma, window_size, method_str, momentum_bw, clip_alpha) {
        Ok(eng) => {
            unsafe { &mut (*ptr).post }.push(PostprocessorSlot::ConformalTsfm(eng));
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_builder_build(ptr: *mut PySadPipelineBuilder) -> *mut PySadPipeline {
    if ptr.is_null() {
        set_error("Null pointer");
        return ptr::null_mut();
    }
    let builder = unsafe { Box::from_raw(ptr) };
    let Some(det) = builder.det else {
        set_error("Pipeline detector was not set");
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(PySadPipeline(EnsembleMember {
        pre: builder.pre,
        det,
        post: builder.post,
    })))
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_free(ptr: *mut PySadPipeline) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_fit_score_batch(
    ptr: *mut PySadPipeline,
    x: *const f64,
    n: usize,
    dim: usize,
    out_scores: *mut f64,
) -> i32 {
    if ptr.is_null() || (n * dim > 0 && x.is_null()) || (n > 0 && out_scores.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if n * dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, n * dim) }
    };
    match unsafe { &mut (*ptr).0 }.fit_score_batch(xs, n, dim) {
        Ok(scores) => {
            if n > 0 {
                let dst = unsafe { std::slice::from_raw_parts_mut(out_scores, n) };
                dst.copy_from_slice(&scores);
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_pipeline_score_batch(
    ptr: *mut PySadPipeline,
    x: *const f64,
    n: usize,
    dim: usize,
    out_scores: *mut f64,
) -> i32 {
    if ptr.is_null() || (n * dim > 0 && x.is_null()) || (n > 0 && out_scores.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let xs = if n * dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, n * dim) }
    };
    match unsafe { &mut (*ptr).0 }.score_batch(xs, n, dim) {
        Ok(scores) => {
            if n > 0 {
                let dst = unsafe { std::slice::from_raw_parts_mut(out_scores, n) };
                dst.copy_from_slice(&scores);
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

// =========================================================================
// Drift Meters, Postprocessors, and Streaming Metrics C ABI
// =========================================================================

enum DriftMeterSlot {
    Adwin(AdwinEngine),
    Ddm(DdmEngine),
    Eddm(EddmEngine),
    PageHinkley(PageHinkleyEngine),
}

impl DriftMeterSlot {
    #[inline]
    fn update(&mut self, value: f64) -> bool {
        match self {
            DriftMeterSlot::Adwin(e) => {
                e.update_scalar(value);
                e.drift_detected
            }
            DriftMeterSlot::Ddm(e) => {
                e.update_scalar(value);
                e.drift_detected
            }
            DriftMeterSlot::Eddm(e) => {
                e.update_scalar(value);
                e.drift_detected
            }
            DriftMeterSlot::PageHinkley(e) => {
                e.update_scalar(value);
                e.drift_detected
            }
        }
    }

    #[inline]
    fn get(&self) -> f64 {
        match self {
            DriftMeterSlot::Adwin(e) => e.get(),
            DriftMeterSlot::Ddm(e) => e.get(),
            DriftMeterSlot::Eddm(e) => e.get(),
            DriftMeterSlot::PageHinkley(e) => e.get(),
        }
    }

    #[inline]
    fn drift_detected(&self) -> bool {
        match self {
            DriftMeterSlot::Adwin(e) => e.drift_detected,
            DriftMeterSlot::Ddm(e) => e.drift_detected,
            DriftMeterSlot::Eddm(e) => e.drift_detected,
            DriftMeterSlot::PageHinkley(e) => e.drift_detected,
        }
    }
}

pub struct PySadDriftMeter(DriftMeterSlot);

fn box_drift_meter<T>(
    res: KernelResult<T>,
    wrap: fn(T) -> DriftMeterSlot,
) -> *mut PySadDriftMeter {
    match res {
        Ok(eng) => Box::into_raw(Box::new(PySadDriftMeter(wrap(eng)))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_new_adwin(
    delta: f64,
    max_buckets: usize,
) -> *mut PySadDriftMeter {
    box_drift_meter(AdwinEngine::new(delta, max_buckets), DriftMeterSlot::Adwin)
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_new_ddm(
    warning_level: f64,
    drift_level: f64,
    min_num_items: usize,
) -> *mut PySadDriftMeter {
    box_drift_meter(
        DdmEngine::new(warning_level, drift_level, min_num_items),
        DriftMeterSlot::Ddm,
    )
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_new_eddm(
    warning_threshold: f64,
    drift_threshold: f64,
    min_num_errors: usize,
) -> *mut PySadDriftMeter {
    box_drift_meter(
        EddmEngine::new(warning_threshold, drift_threshold, min_num_errors),
        DriftMeterSlot::Eddm,
    )
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_new_page_hinkley(
    delta: f64,
    threshold: f64,
    min_instances: usize,
) -> *mut PySadDriftMeter {
    box_drift_meter(
        PageHinkleyEngine::new(delta, threshold, min_instances),
        DriftMeterSlot::PageHinkley,
    )
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_free(ptr: *mut PySadDriftMeter) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_update(
    ptr: *mut PySadDriftMeter,
    value: f64,
    out_drift_detected: *mut bool,
) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let drift = unsafe { &mut (*ptr).0 }.update(value);
    if !out_drift_detected.is_null() {
        unsafe {
            *out_drift_detected = drift;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_get(ptr: *const PySadDriftMeter, out_val: *mut f64) -> i32 {
    if ptr.is_null() || out_val.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let val = unsafe { &(*ptr).0 }.get();
    unsafe {
        *out_val = val;
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_drift_meter_drift_detected(ptr: *const PySadDriftMeter) -> bool {
    if ptr.is_null() {
        set_error("Null pointer");
        return false;
    }
    unsafe { &(*ptr).0 }.drift_detected()
}

pub struct PySadPreprocessor(PreprocessorSlot);

fn box_preprocessor<T>(
    res: KernelResult<T>,
    wrap: fn(T) -> PreprocessorSlot,
) -> *mut PySadPreprocessor {
    match res {
        Ok(eng) => Box::into_raw(Box::new(PySadPreprocessor(wrap(eng)))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_new_standard_scaler() -> *mut PySadPreprocessor {
    Box::into_raw(Box::new(PySadPreprocessor(
        PreprocessorSlot::StandardScaler(StandardScalerEngine::new()),
    )))
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_new_min_max_scaler() -> *mut PySadPreprocessor {
    Box::into_raw(Box::new(PySadPreprocessor(
        PreprocessorSlot::MinMaxScaler(MinMaxScalerEngine::new()),
    )))
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_new_instance_standard_scaler() -> *mut PySadPreprocessor {
    Box::into_raw(Box::new(PySadPreprocessor(
        PreprocessorSlot::InstanceStandardScaler(InstanceStandardScalerEngine::new()),
    )))
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_new_instance_unit_norm_scaler(
    pow: f64,
) -> *mut PySadPreprocessor {
    Box::into_raw(Box::new(PySadPreprocessor(
        PreprocessorSlot::InstanceUnitNormScaler(InstanceUnitNormScalerEngine::new(pow)),
    )))
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_new_shingle(shingle_size: usize) -> *mut PySadPreprocessor {
    box_preprocessor(
        ShingleTransformerEngine::new(shingle_size),
        PreprocessorSlot::ShingleTransformer,
    )
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_new_seasonal_trend_decomposer(
    season_length: usize,
    trend_window: usize,
) -> *mut PySadPreprocessor {
    let tw = if trend_window == 0 {
        None
    } else {
        Some(trend_window)
    };
    box_preprocessor(
        SeasonalTrendDecomposerEngine::new(season_length, tw),
        PreprocessorSlot::SeasonalTrendDecomposer,
    )
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_new_streamhash(
    num_components: usize,
    density: f64,
) -> *mut PySadPreprocessor {
    box_preprocessor(
        StreamhashProjectorEngine::new(num_components, density),
        PreprocessorSlot::StreamhashProjector,
    )
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_free(ptr: *mut PySadPreprocessor) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_fit_transform_partial(
    ptr: *mut PySadPreprocessor,
    x: *const f64,
    dim: usize,
    out: *mut f64,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if ptr.is_null() || out_len.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let slice = if dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, dim) }
    };
    let mut buf = Vec::with_capacity(dim);
    if let Err(e) = unsafe { &mut (*ptr).0 }.fit_transform_partial(slice, &mut buf) {
        set_kernel_error(e);
        return -1;
    }
    if buf.len() > out_cap {
        set_error("Output buffer too small");
        return -1;
    }
    if !buf.is_empty() {
        if out.is_null() {
            set_error("Null pointer");
            return -1;
        }
        unsafe {
            ptr::copy_nonoverlapping(buf.as_ptr(), out, buf.len());
        }
    }
    unsafe {
        *out_len = buf.len();
    }
    0
}

#[no_mangle]
pub extern "C" fn pysad_preprocessor_transform_partial(
    ptr: *mut PySadPreprocessor,
    x: *const f64,
    dim: usize,
    out: *mut f64,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if ptr.is_null() || out_len.is_null() || (dim > 0 && x.is_null()) {
        set_error("Null pointer");
        return -1;
    }
    let slice = if dim == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(x, dim) }
    };
    let mut buf = Vec::with_capacity(dim);
    if let Err(e) = unsafe { &mut (*ptr).0 }.transform_partial(slice, &mut buf) {
        set_kernel_error(e);
        return -1;
    }
    if buf.len() > out_cap {
        set_error("Output buffer too small");
        return -1;
    }
    if !buf.is_empty() {
        if out.is_null() {
            set_error("Null pointer");
            return -1;
        }
        unsafe {
            ptr::copy_nonoverlapping(buf.as_ptr(), out, buf.len());
        }
    }
    unsafe {
        *out_len = buf.len();
    }
    0
}

pub struct PySadPostprocessor(PostprocessorSlot);

fn box_postprocessor<T>(
    res: KernelResult<T>,
    wrap: fn(T) -> PostprocessorSlot,
) -> *mut PySadPostprocessor {
    match res {
        Ok(eng) => Box::into_raw(Box::new(PySadPostprocessor(wrap(eng)))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_average(window_size: usize) -> *mut PySadPostprocessor {
    let w = if window_size == 0 {
        None
    } else {
        Some(window_size)
    };
    box_postprocessor(
        AveragePostprocessorEngine::new(w),
        PostprocessorSlot::Average,
    )
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_max(window_size: usize) -> *mut PySadPostprocessor {
    let w = if window_size == 0 {
        None
    } else {
        Some(window_size)
    };
    box_postprocessor(MaxPostprocessorEngine::new(w), PostprocessorSlot::Max)
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_zscore(window_size: usize) -> *mut PySadPostprocessor {
    let w = if window_size == 0 {
        None
    } else {
        Some(window_size)
    };
    box_postprocessor(ZScorePostprocessorEngine::new(w), PostprocessorSlot::ZScore)
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_median(window_size: usize) -> *mut PySadPostprocessor {
    let w = if window_size == 0 {
        None
    } else {
        Some(window_size)
    };
    box_postprocessor(MedianPostprocessorEngine::new(w), PostprocessorSlot::Median)
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_threshold_filter(
    threshold: f64,
) -> *mut PySadPostprocessor {
    Box::into_raw(Box::new(PySadPostprocessor(
        PostprocessorSlot::ThresholdFilter(ThresholdFilterEngine::new(threshold)),
    )))
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_quantile_filter(q: f64) -> *mut PySadPostprocessor {
    box_postprocessor(
        QuantileFilterEngine::new(q),
        PostprocessorSlot::QuantileFilter,
    )
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_nonparametric_dynamic_threshold(
    window_size: usize,
    span: f64,
    p: f64,
    z_values: *const f64,
    z_len: usize,
) -> *mut PySadPostprocessor {
    box_postprocessor(
        NonparametricDynamicThresholdEngine::new(window_size, span, p, opt_f64_slice(z_values, z_len)),
        PostprocessorSlot::NonparametricDynamicThreshold,
    )
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_gaussian_tail(
    window_size: usize,
    short_window_size: usize,
) -> *mut PySadPostprocessor {
    let w = if window_size == 0 {
        None
    } else {
        Some(window_size)
    };
    box_postprocessor(
        GaussianTailCalibratorEngine::new(w, short_window_size),
        PostprocessorSlot::GaussianTail,
    )
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_anomaly_likelihood(
    learning_period: usize,
    num_estimation_samples: usize,
    window_size: usize,
    reestimation_period: usize,
    short_window_size: usize,
) -> *mut PySadPostprocessor {
    box_postprocessor(
        AnomalyLikelihoodCalibratorEngine::new(
            learning_period,
            num_estimation_samples,
            window_size,
            reestimation_period,
            short_window_size,
        ),
        PostprocessorSlot::AnomalyLikelihood,
    )
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_spot(
    q: f64,
    num_init: usize,
    level: f64,
    depth: usize,
    max_peaks: usize,
) -> *mut PySadPostprocessor {
    box_postprocessor(
        SpotCalibratorEngine::new(q, num_init, level, depth, max_peaks),
        PostprocessorSlot::Spot,
    )
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_new_conformal_tsfm(
    alpha: f64,
    gamma: f64,
    window_size: usize,
    method: *const c_char,
    momentum_bw: f64,
    clip_alpha: bool,
) -> *mut PySadPostprocessor {
    let method_str = match c_str_or_default(method, "simple") {
        Ok(s) => s,
        Err(e) => {
            set_kernel_error(e);
            return ptr::null_mut();
        }
    };
    box_postprocessor(
        ConformalTsfmCalibratorEngine::new(
            alpha,
            gamma,
            window_size,
            method_str,
            momentum_bw,
            clip_alpha,
        ),
        PostprocessorSlot::ConformalTsfm,
    )
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_free(ptr: *mut PySadPostprocessor) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_fit_transform_scalar(
    ptr: *mut PySadPostprocessor,
    score: f64,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() {
        set_error("Null pointer");
        return -1;
    }
    match unsafe { &mut (*ptr).0 }.fit_transform_partial(score) {
        Ok(val) => {
            unsafe {
                *out_score = val;
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_postprocessor_transform_scalar(
    ptr: *const PySadPostprocessor,
    score: f64,
    out_score: *mut f64,
) -> i32 {
    if ptr.is_null() || out_score.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let val = unsafe { &(*ptr).0 }.transform_partial(score);
    unsafe {
        *out_score = val;
    }
    0
}

enum MetricSlot {
    TimeDecayedAuroc(TimeDecayedAurocEngine),
    WindowedAuroc(WindowedAurocEngine),
}

pub struct PySadMetric(MetricSlot);

fn box_metric<T>(res: KernelResult<T>, wrap: fn(T) -> MetricSlot) -> *mut PySadMetric {
    match res {
        Ok(eng) => Box::into_raw(Box::new(PySadMetric(wrap(eng)))),
        Err(e) => {
            set_kernel_error(e);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_metric_new_time_decayed_auroc(decay_factor: f64) -> *mut PySadMetric {
    box_metric(
        TimeDecayedAurocEngine::new(decay_factor),
        MetricSlot::TimeDecayedAuroc,
    )
}

#[no_mangle]
pub extern "C" fn pysad_metric_new_windowed_auroc(
    window_size: usize,
    ignore_nonempty_last: bool,
) -> *mut PySadMetric {
    box_metric(
        WindowedAurocEngine::new(window_size, ignore_nonempty_last),
        MetricSlot::WindowedAuroc,
    )
}

#[no_mangle]
pub extern "C" fn pysad_metric_free(ptr: *mut PySadMetric) {
    if !ptr.is_null() {
        unsafe {
            drop(Box::from_raw(ptr));
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_metric_update(ptr: *mut PySadMetric, y_true: i64, y_pred: f64) -> i32 {
    if ptr.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let res = match unsafe { &mut (*ptr).0 } {
        MetricSlot::TimeDecayedAuroc(e) => e.update(y_true, y_pred),
        MetricSlot::WindowedAuroc(e) => e.update(y_true, y_pred),
    };
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_metric_update_batch(
    ptr: *mut PySadMetric,
    y_true: *const i64,
    y_pred: *const f64,
    n: usize,
) -> i32 {
    if ptr.is_null() || (n > 0 && (y_true.is_null() || y_pred.is_null())) {
        set_error("Null pointer");
        return -1;
    }
    let yt = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(y_true, n) }
    };
    let yp = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(y_pred, n) }
    };
    let res = match unsafe { &mut (*ptr).0 } {
        MetricSlot::TimeDecayedAuroc(e) => e.update_batch(yt, yp),
        MetricSlot::WindowedAuroc(e) => e.update_batch(yt, yp),
    };
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn pysad_metric_get(ptr: *const PySadMetric, out_value: *mut f64) -> i32 {
    if ptr.is_null() || out_value.is_null() {
        set_error("Null pointer");
        return -1;
    }
    let res = match unsafe { &(*ptr).0 } {
        MetricSlot::TimeDecayedAuroc(e) => e.get(),
        MetricSlot::WindowedAuroc(e) => match e.get() {
            Ok(Some(v)) => Ok(v),
            Ok(None) => {
                set_error("No valid window available");
                return -1;
            }
            Err(err) => Err(err),
        },
    };
    match res {
        Ok(val) => {
            unsafe {
                *out_value = val;
            }
            0
        }
        Err(e) => {
            set_kernel_error(e);
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify_detector_lifecycle(det: *mut PySadDetector) {
        assert!(!det.is_null());
        let data: [f64; 12] = [
            0.0, 0.1, 0.2, 0.0, -0.1, 0.1, 0.1, -0.2, 0.0, 5.0, 5.0, 5.0,
        ];
        let mut partial = 0.0;
        assert_eq!(
            pysad_detector_fit_score_partial(det, data.as_ptr(), 3, &mut partial),
            0
        );
        assert!(partial.is_finite());

        let mut out = [0.0f64; 4];
        assert_eq!(
            pysad_detector_fit_score_batch(det, data.as_ptr(), 4, 3, out.as_mut_ptr()),
            0
        );
        assert!(out.iter().all(|v| v.is_finite()));

        let mut snap_len = 0usize;
        let snap = pysad_detector_to_bytes(det, &mut snap_len);
        assert!(!snap.is_null() && snap_len > 4);
        let header = unsafe { std::slice::from_raw_parts(snap, 4) };
        assert_eq!(header, b"PSAD");
        pysad_free_bytes(snap, snap_len);
        pysad_detector_free(det);
    }

    #[test]
    fn tier1_c_api_detectors_construct_score_and_snapshot() {
        verify_detector_lifecycle(pysad_detector_new_thresh_leap(32, -1.0, 4, 16, 0.05));
        verify_detector_lifecycle(pysad_detector_new_nets(32, -1.0, 16, 0.05));
        verify_detector_lifecycle(pysad_detector_new_mcod(32, -1.0, 4, 16, 0.05));
        verify_detector_lifecycle(pysad_detector_new_cpod(32, -1.0, 16, 0.05));
        verify_detector_lifecycle(pysad_detector_new_kelos(32, 0.5, 4));
        verify_detector_lifecycle(pysad_detector_new_stare(20, 4, 2, 0.5, 0.1));
        verify_detector_lifecycle(pysad_detector_new_anyout(0, false, 8, 0.001, 100));
        verify_detector_lifecycle(pysad_detector_new_approx_storm(
            40, -1.0, 4, 0.1, 16, 0.05, 42,
        ));
        verify_detector_lifecycle(pysad_detector_new_d3(32, 0.1, 0.5, 42));
        verify_detector_lifecycle(pysad_detector_new_online_kmeans(2, 8, 42));
        verify_detector_lifecycle(pysad_detector_new_memstream(4, 0.1, 1, 0.0, 0.01, 5, 42));
        verify_detector_lifecycle(pysad_detector_new_smart_sifter(2, 0.05, 2.0, 42));
        let se = pysad_detector_new_seasonal_esd(3, 7, 0.1, 0.05, 0, true, false);
        assert!(!se.is_null());
        let mut s = 0.0;
        assert_eq!(pysad_detector_fit_score_partial(se, [1.0].as_ptr(), 1, &mut s), 0);
        assert!(s.is_finite());
        pysad_detector_free(se);

        let htm = pysad_detector_new_htm(0.0, 1.0, 10, true, 16, 4, 42);
        assert!(!htm.is_null());
        assert_eq!(
            pysad_detector_fit_score_partial(htm, [3600.0, 0.5].as_ptr(), 2, &mut s),
            0
        );
        assert!(s.is_finite());
        pysad_detector_free(htm);

        verify_detector_lifecycle(pysad_detector_new_inqmad(3, 8, 1.0, 6, 0.05, 0.1, 1e-3, 42));
        let mins = [0.0, 0.0, 0.0];
        let maxes = [1.0, 1.0, 1.0];
        verify_detector_lifecycle(pysad_detector_new_feedback_hst(
            mins.as_ptr(),
            maxes.as_ptr(),
            3,
            8,
            4,
            3,
            5,
            0.05,
            true,
            true,
            0.05,
            0.2,
            42,
        ));
        verify_detector_lifecycle(pysad_detector_new_gnga(5, 10, 20, 42));
        verify_detector_lifecycle(pysad_detector_new_idks(3, 12, 8, 4, 42));
        let mp = pysad_detector_new_matrix_profile(4, 24);
        assert!(!mp.is_null());
        assert_eq!(pysad_detector_fit_score_partial(mp, [1.0].as_ptr(), 1, &mut s), 0);
        assert!(s.is_finite());
        pysad_detector_free(mp);
        verify_detector_lifecycle(pysad_detector_new_pcb_isolation_forest(8, 12, 4, 0.05, 42));

        for det in [
            pysad_detector_new_oesnn_uad(12, 5, 8, 0.17, 0.6, 0.6, 0.9, 4.0, 42),
            pysad_detector_new_change_finder(2, 0.1, 3, true),
            pysad_detector_new_streaming_autoregressive(2, 0.05),
            pysad_detector_new_spectral_residual(16, 3, 4, 3, 3),
        ] {
            assert!(!det.is_null());
            assert_eq!(pysad_detector_fit_score_partial(det, [1.0].as_ptr(), 1, &mut s), 0);
            assert!(s.is_finite());
            pysad_detector_free(det);
        }

        let ss = pysad_detector_new_sedanspot(12, 1, 5, 0.15, 42);
        assert!(!ss.is_null());
        assert_eq!(pysad_detector_fit_score_partial(ss, [0.0, 1.0].as_ptr(), 2, &mut s), 0);
        assert!(s.is_finite());
        pysad_detector_free(ss);

        for det in [
            pysad_detector_new_local_polynomial(12, 1),
            pysad_detector_new_relative_entropy(0.0, 1.0, 5, 5, 1, 1, 0.01),
            pysad_detector_new_holt_winters(8, 0.1, 0.0035, 0.1, 2.0, 3, 1),
        ] {
            assert!(!det.is_null());
            assert_eq!(pysad_detector_fit_score_partial(det, [0.5].as_ptr(), 1, &mut s), 0);
            assert!(s.is_finite());
            pysad_detector_free(det);
        }

        verify_detector_lifecycle(pysad_detector_new_adems(1, 2, false, 0.0));
        verify_detector_lifecycle(pysad_detector_new_frahst(0.96, 0.96, 0.98, 42));
        verify_detector_lifecycle(pysad_detector_new_cost_sensitive_stream(1000.0, 0.01));
        let anchors = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        verify_detector_lifecycle(pysad_detector_new_zero_shot_embedding(
            anchors.as_ptr(),
            2,
            3,
            1.0,
            true,
        ));

        pysad_clear_error();
        assert!(pysad_detector_new_online_kmeans(10, 5, 42).is_null());
        assert!(!pysad_last_error().is_null());
        pysad_clear_error();
    }

    #[test]
    fn wave_f_c_api_preprocessors_postprocessors_and_pipeline() {
        let x: [f64; 3] = [0.2, 0.5, 0.8];
        let mut buf = [0.0f64; 16];
        let mut out_len = 0usize;

        let pres = [
            pysad_preprocessor_new_standard_scaler(),
            pysad_preprocessor_new_min_max_scaler(),
            pysad_preprocessor_new_instance_standard_scaler(),
            pysad_preprocessor_new_instance_unit_norm_scaler(2.0),
            pysad_preprocessor_new_shingle(3),
            pysad_preprocessor_new_seasonal_trend_decomposer(4, 0),
            pysad_preprocessor_new_streamhash(4, 1.0 / 3.0),
        ];
        for pre in pres {
            assert!(!pre.is_null());
            assert_eq!(
                pysad_preprocessor_fit_transform_partial(
                    pre,
                    x.as_ptr(),
                    3,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut out_len,
                ),
                0
            );
            assert!(out_len > 0 && buf[..out_len].iter().all(|v| v.is_finite()));
            assert_eq!(
                pysad_preprocessor_transform_partial(
                    pre,
                    x.as_ptr(),
                    3,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut out_len,
                ),
                0
            );
            assert!(out_len > 0 && buf[..out_len].iter().all(|v| v.is_finite()));
            pysad_preprocessor_free(pre);
        }

        // Buffer too small error path
        let sh = pysad_preprocessor_new_shingle(3);
        assert_eq!(
            pysad_preprocessor_fit_transform_partial(sh, x.as_ptr(), 3, buf.as_mut_ptr(), 2, &mut out_len),
            -1
        );
        assert!(!pysad_last_error().is_null());
        pysad_clear_error();
        pysad_preprocessor_free(sh);

        let method = CString::new("simple").unwrap();
        let posts = [
            pysad_postprocessor_new_median(8),
            pysad_postprocessor_new_threshold_filter(0.5),
            pysad_postprocessor_new_quantile_filter(0.9),
            pysad_postprocessor_new_nonparametric_dynamic_threshold(16, 4.0, 0.13, ptr::null(), 0),
            pysad_postprocessor_new_gaussian_tail(16, 3),
            pysad_postprocessor_new_anomaly_likelihood(4, 4, 12, 4, 3),
            pysad_postprocessor_new_spot(0.01, 10, 0.95, 0, 20),
            pysad_postprocessor_new_conformal_tsfm(0.1, 0.05, 16, method.as_ptr(), 0.95, true),
        ];
        for post in posts {
            assert!(!post.is_null());
            let mut val = 0.0;
            assert_eq!(pysad_postprocessor_fit_transform_scalar(post, 0.6, &mut val), 0);
            assert!(val.is_finite());
            assert_eq!(pysad_postprocessor_transform_scalar(post, 0.7, &mut val), 0);
            assert!(val.is_finite());
            pysad_postprocessor_free(post);
        }

        // Fused pipeline with Wave F preprocessors & postprocessors
        let builder = pysad_pipeline_builder_new();
        assert_eq!(pysad_pipeline_builder_push_min_max_scaler(builder), 0);
        assert_eq!(pysad_pipeline_builder_push_instance_standard_scaler(builder), 0);
        assert_eq!(pysad_pipeline_builder_push_instance_unit_norm_scaler(builder, 2.0), 0);
        assert_eq!(pysad_pipeline_builder_push_shingle(builder, 2), 0);
        assert_eq!(pysad_pipeline_builder_push_seasonal_trend_decomposer(builder, 3, 0), 0);
        assert_eq!(pysad_pipeline_builder_push_streamhash(builder, 3, 1.0 / 3.0), 0);
        assert_eq!(
            pysad_pipeline_builder_set_detector(
                builder,
                pysad_detector_new_exact_storm(16, 2.0, 8, 0.1),
            ),
            0
        );
        assert_eq!(pysad_pipeline_builder_push_median_post(builder, 4), 0);
        assert_eq!(pysad_pipeline_builder_push_threshold_filter(builder, 0.0), 0);
        assert_eq!(pysad_pipeline_builder_push_quantile_filter(builder, 0.9), 0);
        assert_eq!(
            pysad_pipeline_builder_push_nonparametric_dynamic_threshold(
                builder,
                16,
                4.0,
                0.13,
                ptr::null(),
                0,
            ),
            0
        );
        assert_eq!(pysad_pipeline_builder_push_gaussian_tail(builder, 16, 2), 0);
        assert_eq!(
            pysad_pipeline_builder_push_anomaly_likelihood(builder, 4, 4, 12, 4, 2),
            0
        );
        assert_eq!(pysad_pipeline_builder_push_spot(builder, 0.01, 10, 0.95, 0, 20), 0);
        assert_eq!(
            pysad_pipeline_builder_push_conformal_tsfm(
                builder,
                0.1,
                0.05,
                16,
                method.as_ptr(),
                0.95,
                true,
            ),
            0
        );
        let pipe = pysad_pipeline_builder_build(builder);
        assert!(!pipe.is_null());
        let data = [0.0, 0.1, 0.2, 0.1, 0.2, 0.3, 0.2, 0.3, 0.4, 5.0, 5.0, 5.0];
        let mut out = [0.0f64; 4];
        assert_eq!(pysad_pipeline_fit_score_batch(pipe, data.as_ptr(), 4, 3, out.as_mut_ptr()), 0);
        assert!(out.iter().all(|v| v.is_finite()));
        pysad_pipeline_free(pipe);
    }
}
