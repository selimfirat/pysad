#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray2};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(all(feature = "python", feature = "parallel"))]
use rayon::prelude::*;

use crate::core::error::{KernelError, KernelResult};
#[cfg(feature = "python")]
use crate::statistics::page_hinkley::PyPageHinkleyEngine;
use crate::models::absad::AbsadEngine;
use crate::models::adems::AdemsEngine;
use crate::models::anyout::AnyOutEngine;
use crate::models::approx_storm::ApproxStormEngine;
use crate::models::change_finder::ChangeFinderEngine;
use crate::models::cost_sensitive_stream::CostSensitiveStreamEngine;
use crate::models::cpod::CpodEngine;
use crate::models::d3::D3Engine;
use crate::models::damp::DampEngine;
use crate::models::denstream::DenStreamEngine;
use crate::models::dilof::DilofEngine;
use crate::models::exact_storm::ExactStormEngine;
use crate::models::expose::ExposeEngine;
use crate::models::feedback_hst::FeedbackHstEngine;
use crate::models::fluxev::FluxEvEngine;
use crate::models::frahst::FrahstEngine;
use crate::models::gng_a::GngaEngine;
use crate::models::half_space_trees::HalfSpaceTreesEngine;
use crate::models::holt_winters::HoltWintersEngine;
use crate::models::htm::HtmEngine;
use crate::models::idks::IdksEngine;
use crate::models::incremental_lof::IncrementalLofEngine;
use crate::models::inqmad::InqmadEngine;
use crate::models::kelos::KelosEngine;
use crate::models::kitnet::KitNetEngine;
use crate::models::knn_cad::KnnCadEngine;
use crate::models::local_polynomial::LocalPolynomialEngine;
use crate::models::loda::LodaEngine;
use crate::models::loop_detector::LoopEngine;
use crate::models::mad::MadEngine;
use crate::models::matrix_profile::MatrixProfileEngine;
use crate::models::mcod::McodEngine;
use crate::models::memstream::MemStreamEngine;
use crate::models::midas::MidasEngine;
use crate::models::milof::MilofEngine;
use crate::models::mstream::MStreamEngine;
use crate::models::nets::NetsEngine;
use crate::models::oesnn_uad::OesnnUadEngine;
use crate::models::online_isolation_forest::OnlineIsolationForestEngine;
use crate::models::online_kmeans::OnlineKMeansEngine;
use crate::models::online_ocsvm::OnlineOcsvmEngine;
use crate::models::pcb_isolation_forest::PcbIsolationForestEngine;
use crate::models::pewma::PewmaEngine;
use crate::models::relative_entropy::RelativeEntropyEngine;
use crate::models::rrcf::RrcfEngine;
use crate::models::rs_forest::RsForestEngine;
use crate::models::rs_hash::RsHashEngine;
use crate::models::sad::SadEngine;
use crate::models::sand::SandEngine;
use crate::models::sdostream::SdoStreamEngine;
use crate::models::seasonal_esd::SeasonalEsdEngine;
use crate::models::sedanspot::SedanSpotEngine;
use crate::models::smart_sifter::SmartSifterEngine;
use crate::models::spectral_residual::SpectralResidualEngine;
use crate::models::stare::StareEngine;
use crate::models::stream_km_plusplus::StreamKmPlusPlusEngine;
use crate::models::streaming_autoregressive::StreamingAutoregressiveEngine;
use crate::models::streaming_rhf::StreamingRhfEngine;
use crate::models::teda::TedaEngine;
use crate::models::thresh_leap::ThreshLeapEngine;
use crate::models::xstream::XStreamEngine;
use crate::models::zero_shot_embedding::ZeroShotEmbeddingEngine;
use crate::models::StreamingDetector;
use crate::transforms::calibrators::{
    AnomalyLikelihoodCalibratorEngine, ConformalTsfmCalibratorEngine, GaussianTailCalibratorEngine,
    SpotCalibratorEngine,
};
use crate::transforms::conformal::ConformalEngine;
use crate::transforms::one_shot_stl::OneShotStlEngine;
use crate::transforms::postprocessors::{
    AveragePostprocessorEngine, MaxPostprocessorEngine, MedianPostprocessorEngine,
    NonparametricDynamicThresholdEngine, QuantileFilterEngine, ThresholdFilterEngine,
    ZScorePostprocessorEngine,
};
use crate::transforms::preprocessors::{
    InstanceStandardScalerEngine, InstanceUnitNormScalerEngine, MinMaxScalerEngine,
    SeasonalTrendDecomposerEngine, ShingleTransformerEngine, StreamhashProjectorEngine,
};
use crate::transforms::standard_scaler::StandardScalerEngine;

#[cfg(feature = "python")]
use crate::models::{
    absad::PyAbsadEngine, adems::PyAdemsEngine, anyout::PyAnyOutEngine,
    approx_storm::PyApproxStormEngine, change_finder::PyChangeFinderEngine,
    cost_sensitive_stream::PyCostSensitiveStreamEngine, cpod::PyCpodEngine, d3::PyD3Engine,
    damp::PyDampEngine, denstream::PyDenStreamEngine, dilof::PyDilofEngine,
    exact_storm::PyExactStormEngine, expose::PyExposeEngine, feedback_hst::PyFeedbackHstEngine,
    fluxev::PyFluxEvEngine, frahst::PyFrahstEngine, gng_a::PyGngaEngine,
    half_space_trees::PyHalfSpaceTreesEngine, holt_winters::PyHoltWintersEngine, htm::PyHtmEngine,
    idks::PyIdksEngine, incremental_lof::PyIncrementalLofEngine, inqmad::PyInqmadEngine,
    kelos::PyKelosEngine, kitnet::PyKitNetEngine, knn_cad::PyKnnCadEngine,
    local_polynomial::PyLocalPolynomialEngine, loda::PyLodaEngine, loop_detector::PyLoopEngine,
    mad::PyMadEngine, matrix_profile::PyMatrixProfileEngine, mcod::PyMcodEngine,
    memstream::PyMemStreamEngine, midas::PyMidasEngine, milof::PyMilofEngine,
    mstream::PyMStreamEngine, nets::PyNetsEngine, oesnn_uad::PyOesnnUadEngine,
    online_isolation_forest::PyOnlineIsolationForestEngine, online_kmeans::PyOnlineKMeansEngine,
    online_ocsvm::PyOnlineOcsvmEngine, pcb_isolation_forest::PyPcbIsolationForestEngine,
    pewma::PyPewmaEngine, relative_entropy::PyRelativeEntropyEngine, rrcf::PyRrcfEngine,
    rs_forest::PyRsForestEngine, rs_hash::PyRsHashEngine, sad::PySadEngine, sand::PySandEngine,
    sdostream::PySdoStreamEngine, seasonal_esd::PySeasonalEsdEngine, sedanspot::PySedanSpotEngine,
    smart_sifter::PySmartSifterEngine, spectral_residual::PySpectralResidualEngine,
    stare::PyStareEngine, stream_km_plusplus::PyStreamKmPlusPlusEngine,
    streaming_autoregressive::PyStreamingAutoregressiveEngine, streaming_rhf::PyStreamingRhfEngine,
    teda::PyTedaEngine, thresh_leap::PyThreshLeapEngine, xstream::PyXStreamEngine,
    zero_shot_embedding::PyZeroShotEmbeddingEngine,
};
#[cfg(feature = "python")]
use crate::transforms::{
    calibrators::{
        PyAnomalyLikelihoodCalibratorEngine, PyConformalTsfmCalibratorEngine,
        PyGaussianTailCalibratorEngine, PySpotCalibratorEngine,
    },
    conformal::PyConformalEngine,
    one_shot_stl::PyOneShotStlEngine,
    postprocessors::{
        PyAveragePostprocessorEngine, PyMaxPostprocessorEngine, PyMedianPostprocessorEngine,
        PyNonparametricDynamicThresholdEngine, PyQuantileFilterEngine, PyThresholdFilterEngine,
        PyZScorePostprocessorEngine,
    },
    preprocessors::{
        PyInstanceStandardScalerEngine, PyInstanceUnitNormScalerEngine, PyMinMaxScalerEngine,
        PySeasonalTrendDecomposerEngine, PyShingleTransformerEngine, PyStreamhashProjectorEngine,
    },
    standard_scaler::PyStandardScalerEngine,
};

pub enum PreprocessorSlot {
    StandardScaler(StandardScalerEngine),
    OneShotStl(OneShotStlEngine),
    MinMaxScaler(MinMaxScalerEngine),
    InstanceStandardScaler(InstanceStandardScalerEngine),
    InstanceUnitNormScaler(InstanceUnitNormScalerEngine),
    ShingleTransformer(ShingleTransformerEngine),
    SeasonalTrendDecomposer(SeasonalTrendDecomposerEngine),
    StreamhashProjector(StreamhashProjectorEngine),
}

impl PreprocessorSlot {
    #[inline]
    pub fn fit_transform_partial(&mut self, x: &[f64], out: &mut Vec<f64>) -> KernelResult<()> {
        match self {
            PreprocessorSlot::StandardScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.fit_transform_partial_into(x, out)
            }
            PreprocessorSlot::OneShotStl(eng) => {
                if x.len() != 1 {
                    return Err(KernelError::ShapeMismatch(format!(
                        "OneShotSTL expects 1 feature, got {}",
                        x.len()
                    )));
                }
                out.resize(1, 0.0);
                out[0] = eng.step_scalar(x[0], true);
                Ok(())
            }
            PreprocessorSlot::MinMaxScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.fit_transform_partial_into(x, out)
            }
            PreprocessorSlot::InstanceStandardScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.fit_transform_partial_into(x, out)
            }
            PreprocessorSlot::InstanceUnitNormScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.fit_transform_partial_into(x, out)
            }
            PreprocessorSlot::ShingleTransformer(eng) => eng.fit_transform_partial_into(x, out),
            PreprocessorSlot::SeasonalTrendDecomposer(eng) => {
                out.resize(x.len(), 0.0);
                eng.fit_transform_partial_into(x, out)
            }
            PreprocessorSlot::StreamhashProjector(eng) => eng.fit_transform_partial_into(x, out),
        }
    }

    #[inline]
    pub fn transform_partial(&mut self, x: &[f64], out: &mut Vec<f64>) -> KernelResult<()> {
        match self {
            PreprocessorSlot::StandardScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.transform_into(x, out)
            }
            PreprocessorSlot::OneShotStl(eng) => {
                if x.len() != 1 {
                    return Err(KernelError::ShapeMismatch(format!(
                        "OneShotSTL expects 1 feature, got {}",
                        x.len()
                    )));
                }
                out.resize(1, 0.0);
                out[0] = eng.step_scalar(x[0], false);
                Ok(())
            }
            PreprocessorSlot::MinMaxScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.transform_into(x, out)
            }
            PreprocessorSlot::InstanceStandardScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.transform_into(x, out)
            }
            PreprocessorSlot::InstanceUnitNormScaler(eng) => {
                out.resize(x.len(), 0.0);
                eng.transform_into(x, out)
            }
            PreprocessorSlot::ShingleTransformer(eng) => eng.transform_into(x, out),
            PreprocessorSlot::SeasonalTrendDecomposer(eng) => {
                out.resize(x.len(), 0.0);
                eng.transform_into(x, out)
            }
            PreprocessorSlot::StreamhashProjector(eng) => eng.transform_into(x, out),
        }
    }
}

pub enum PostprocessorSlot {
    Conformal(ConformalEngine),
    Average(AveragePostprocessorEngine),
    Max(MaxPostprocessorEngine),
    ZScore(ZScorePostprocessorEngine),
    Median(MedianPostprocessorEngine),
    ThresholdFilter(ThresholdFilterEngine),
    QuantileFilter(QuantileFilterEngine),
    NonparametricDynamicThreshold(NonparametricDynamicThresholdEngine),
    GaussianTail(GaussianTailCalibratorEngine),
    AnomalyLikelihood(AnomalyLikelihoodCalibratorEngine),
    Spot(SpotCalibratorEngine),
    ConformalTsfm(ConformalTsfmCalibratorEngine),
}

impl PostprocessorSlot {
    #[inline]
    pub fn fit_transform_partial(&mut self, score: f64) -> KernelResult<f64> {
        match self {
            PostprocessorSlot::Conformal(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::Average(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::Max(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::ZScore(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::Median(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::ThresholdFilter(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::QuantileFilter(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::NonparametricDynamicThreshold(eng) => eng.fit_transform_scalar(score),
            PostprocessorSlot::GaussianTail(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::AnomalyLikelihood(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::Spot(eng) => Ok(eng.fit_transform_scalar(score)),
            PostprocessorSlot::ConformalTsfm(eng) => Ok(eng.fit_transform_scalar(score)),
        }
    }

    #[inline]
    pub fn transform_partial(&self, score: f64) -> f64 {
        match self {
            PostprocessorSlot::Conformal(eng) => eng.transform_scalar(score),
            PostprocessorSlot::Average(eng) => eng.transform_scalar(),
            PostprocessorSlot::Max(eng) => eng.transform_scalar(),
            PostprocessorSlot::ZScore(eng) => eng.transform_scalar(score),
            PostprocessorSlot::Median(eng) => eng.transform_scalar(),
            PostprocessorSlot::ThresholdFilter(eng) => eng.transform_scalar(score),
            PostprocessorSlot::QuantileFilter(eng) => eng.transform_scalar(score),
            PostprocessorSlot::NonparametricDynamicThreshold(eng) => eng.transform_scalar(),
            PostprocessorSlot::GaussianTail(eng) => eng.transform_scalar(score),
            PostprocessorSlot::AnomalyLikelihood(eng) => eng.transform_scalar(score),
            PostprocessorSlot::Spot(eng) => eng.transform_scalar(score),
            PostprocessorSlot::ConformalTsfm(eng) => eng.transform_scalar(score),
        }
    }
}

#[allow(clippy::large_enum_variant)]
pub enum DetectorSlot {
    Loda(LodaEngine),
    HalfSpaceTrees(HalfSpaceTreesEngine),
    Rrcf(RrcfEngine),
    StreamKmPlusPlus(StreamKmPlusPlusEngine),
    ExactStorm(ExactStormEngine),
    Pewma(PewmaEngine),
    Mad(MadEngine),
    Sad(SadEngine),
    KnnCad(KnnCadEngine),
    RsHash(RsHashEngine),
    XStream(XStreamEngine),
    OnlineIsolationForest(OnlineIsolationForestEngine),
    Damp(DampEngine),
    Sand(SandEngine),
    Expose(ExposeEngine),
    SdoStream(SdoStreamEngine),
    Loop(LoopEngine),
    Teda(TedaEngine),
    MStream(MStreamEngine),
    IncrementalLof(IncrementalLofEngine),
    OnlineOcsvm(OnlineOcsvmEngine),
    Midas(MidasEngine),
    FluxEv(FluxEvEngine),
    DenStream(DenStreamEngine),
    KitNet(KitNetEngine),
    Absad(AbsadEngine),
    Dilof(DilofEngine),
    Milof(MilofEngine),
    ThreshLeap(ThreshLeapEngine),
    Nets(NetsEngine),
    Mcod(McodEngine),
    Cpod(CpodEngine),
    Kelos(KelosEngine),
    Stare(StareEngine),
    AnyOut(AnyOutEngine),
    ApproxStorm(ApproxStormEngine),
    D3(D3Engine),
    OnlineKMeans(OnlineKMeansEngine),
    StreamingRhf(StreamingRhfEngine),
    RsForest(RsForestEngine),
    MemStream(MemStreamEngine),
    SmartSifter(SmartSifterEngine),
    SeasonalEsd(SeasonalEsdEngine),
    Htm(HtmEngine),
    Inqmad(InqmadEngine),
    FeedbackHst(FeedbackHstEngine),
    Gnga(GngaEngine),
    Idks(IdksEngine),
    MatrixProfile(MatrixProfileEngine),
    PcbIsolationForest(PcbIsolationForestEngine),
    OesnnUad(OesnnUadEngine),
    SedanSpot(SedanSpotEngine),
    ChangeFinder(ChangeFinderEngine),
    StreamingAutoregressive(StreamingAutoregressiveEngine),
    SpectralResidual(SpectralResidualEngine),
    LocalPolynomial(LocalPolynomialEngine),
    Adems(AdemsEngine),
    Frahst(FrahstEngine),
    RelativeEntropy(RelativeEntropyEngine),
    HoltWinters(HoltWintersEngine),
    CostSensitiveStream(CostSensitiveStreamEngine),
    ZeroShotEmbedding(ZeroShotEmbeddingEngine),
}

macro_rules! dispatch_detector {
    ($self:expr, |$e:ident| $body:expr) => {
        match $self {
            DetectorSlot::Loda($e) => $body,
            DetectorSlot::HalfSpaceTrees($e) => $body,
            DetectorSlot::Rrcf($e) => $body,
            DetectorSlot::StreamKmPlusPlus($e) => $body,
            DetectorSlot::ExactStorm($e) => $body,
            DetectorSlot::Pewma($e) => $body,
            DetectorSlot::Mad($e) => $body,
            DetectorSlot::Sad($e) => $body,
            DetectorSlot::KnnCad($e) => $body,
            DetectorSlot::RsHash($e) => $body,
            DetectorSlot::XStream($e) => $body,
            DetectorSlot::OnlineIsolationForest($e) => $body,
            DetectorSlot::Damp($e) => $body,
            DetectorSlot::Sand($e) => $body,
            DetectorSlot::Expose($e) => $body,
            DetectorSlot::SdoStream($e) => $body,
            DetectorSlot::Loop($e) => $body,
            DetectorSlot::Teda($e) => $body,
            DetectorSlot::MStream($e) => $body,
            DetectorSlot::IncrementalLof($e) => $body,
            DetectorSlot::OnlineOcsvm($e) => $body,
            DetectorSlot::Midas($e) => $body,
            DetectorSlot::FluxEv($e) => $body,
            DetectorSlot::DenStream($e) => $body,
            DetectorSlot::KitNet($e) => $body,
            DetectorSlot::Absad($e) => $body,
            DetectorSlot::Dilof($e) => $body,
            DetectorSlot::Milof($e) => $body,
            DetectorSlot::ThreshLeap($e) => $body,
            DetectorSlot::Nets($e) => $body,
            DetectorSlot::Mcod($e) => $body,
            DetectorSlot::Cpod($e) => $body,
            DetectorSlot::Kelos($e) => $body,
            DetectorSlot::Stare($e) => $body,
            DetectorSlot::AnyOut($e) => $body,
            DetectorSlot::ApproxStorm($e) => $body,
            DetectorSlot::D3($e) => $body,
            DetectorSlot::OnlineKMeans($e) => $body,
            DetectorSlot::StreamingRhf($e) => $body,
            DetectorSlot::RsForest($e) => $body,
            DetectorSlot::MemStream($e) => $body,
            DetectorSlot::SmartSifter($e) => $body,
            DetectorSlot::SeasonalEsd($e) => $body,
            DetectorSlot::Htm($e) => $body,
            DetectorSlot::Inqmad($e) => $body,
            DetectorSlot::FeedbackHst($e) => $body,
            DetectorSlot::Gnga($e) => $body,
            DetectorSlot::Idks($e) => $body,
            DetectorSlot::MatrixProfile($e) => $body,
            DetectorSlot::PcbIsolationForest($e) => $body,
            DetectorSlot::OesnnUad($e) => $body,
            DetectorSlot::SedanSpot($e) => $body,
            DetectorSlot::ChangeFinder($e) => $body,
            DetectorSlot::StreamingAutoregressive($e) => $body,
            DetectorSlot::SpectralResidual($e) => $body,
            DetectorSlot::LocalPolynomial($e) => $body,
            DetectorSlot::Adems($e) => $body,
            DetectorSlot::Frahst($e) => $body,
            DetectorSlot::RelativeEntropy($e) => $body,
            DetectorSlot::HoltWinters($e) => $body,
            DetectorSlot::CostSensitiveStream($e) => $body,
            DetectorSlot::ZeroShotEmbedding($e) => $body,
        }
    };
}

impl DetectorSlot {
    #[inline]
    pub fn fit_partial(&mut self, x: &[f64]) -> KernelResult<()> {
        dispatch_detector!(self, |e| e.fit_partial(x))
    }

    #[inline]
    pub fn fit_score_partial(&mut self, x: &[f64]) -> KernelResult<f64> {
        dispatch_detector!(self, |e| e.fit_score_partial(x))
    }

    #[inline]
    pub fn score_partial(&self, x: &[f64]) -> KernelResult<f64> {
        dispatch_detector!(self, |e| e.score_partial(x))
    }

    #[inline]
    pub fn fit_score_batch(
        &mut self,
        x: &[f64],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        dispatch_detector!(self, |e| e.fit_score_batch(x, n, d, out))
    }

    #[inline]
    pub fn score_batch(&self, x: &[f64], n: usize, d: usize, out: &mut [f64]) -> KernelResult<()> {
        dispatch_detector!(self, |e| e.score_batch(x, n, d, out))
    }

    #[inline]
    pub fn fit_score_batch_f32(
        &mut self,
        x: &[f32],
        n: usize,
        d: usize,
        out: &mut [f64],
    ) -> KernelResult<()> {
        dispatch_detector!(self, |e| e.fit_score_batch_f32(x, n, d, out))
    }

    #[inline]
    pub fn to_bytes(&self) -> Vec<u8> {
        dispatch_detector!(self, |e| e.to_bytes())
    }
}

#[cfg(feature = "python")]
fn take_preprocessor(obj: &Bound<'_, PyAny>) -> PyResult<PreprocessorSlot> {
    macro_rules! try_take_pre {
        ($py_ty:ty, $variant:ident) => {
            if let Ok(b) = obj.cast::<$py_ty>() {
                return Ok(PreprocessorSlot::$variant(std::mem::take(
                    &mut b.borrow_mut().inner,
                )));
            }
        };
    }
    try_take_pre!(PyStandardScalerEngine, StandardScaler);
    try_take_pre!(PyOneShotStlEngine, OneShotStl);
    try_take_pre!(PyMinMaxScalerEngine, MinMaxScaler);
    try_take_pre!(PyInstanceStandardScalerEngine, InstanceStandardScaler);
    try_take_pre!(PyInstanceUnitNormScalerEngine, InstanceUnitNormScaler);
    try_take_pre!(PyShingleTransformerEngine, ShingleTransformer);
    try_take_pre!(PySeasonalTrendDecomposerEngine, SeasonalTrendDecomposer);
    try_take_pre!(PyStreamhashProjectorEngine, StreamhashProjector);
    Err(KernelError::InvalidArgument("Unsupported preprocessor engine for pipeline fusion".into()).into())
}

#[cfg(feature = "python")]
fn put_preprocessor(obj: &Bound<'_, PyAny>, slot: PreprocessorSlot) -> PyResult<()> {
    match slot {
        PreprocessorSlot::StandardScaler(eng) => {
            obj.cast::<PyStandardScalerEngine>()?.borrow_mut().inner = eng;
        }
        PreprocessorSlot::OneShotStl(eng) => {
            obj.cast::<PyOneShotStlEngine>()?.borrow_mut().inner = eng;
        }
        PreprocessorSlot::MinMaxScaler(eng) => {
            obj.cast::<PyMinMaxScalerEngine>()?.borrow_mut().inner = eng;
        }
        PreprocessorSlot::InstanceStandardScaler(eng) => {
            obj.cast::<PyInstanceStandardScalerEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PreprocessorSlot::InstanceUnitNormScaler(eng) => {
            obj.cast::<PyInstanceUnitNormScalerEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PreprocessorSlot::ShingleTransformer(eng) => {
            obj.cast::<PyShingleTransformerEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PreprocessorSlot::SeasonalTrendDecomposer(eng) => {
            obj.cast::<PySeasonalTrendDecomposerEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PreprocessorSlot::StreamhashProjector(eng) => {
            obj.cast::<PyStreamhashProjectorEngine>()?
                .borrow_mut()
                .inner = eng;
        }
    }
    Ok(())
}

#[cfg(feature = "python")]
fn take_postprocessor(obj: &Bound<'_, PyAny>) -> PyResult<PostprocessorSlot> {
    macro_rules! try_take_post {
        ($py_ty:ty, $variant:ident) => {
            if let Ok(b) = obj.cast::<$py_ty>() {
                return Ok(PostprocessorSlot::$variant(std::mem::take(
                    &mut b.borrow_mut().inner,
                )));
            }
        };
    }
    try_take_post!(PyConformalEngine, Conformal);
    try_take_post!(PyAveragePostprocessorEngine, Average);
    try_take_post!(PyMaxPostprocessorEngine, Max);
    try_take_post!(PyZScorePostprocessorEngine, ZScore);
    try_take_post!(PyMedianPostprocessorEngine, Median);
    try_take_post!(PyThresholdFilterEngine, ThresholdFilter);
    try_take_post!(PyQuantileFilterEngine, QuantileFilter);
    try_take_post!(
        PyNonparametricDynamicThresholdEngine,
        NonparametricDynamicThreshold
    );
    try_take_post!(PyGaussianTailCalibratorEngine, GaussianTail);
    try_take_post!(PyAnomalyLikelihoodCalibratorEngine, AnomalyLikelihood);
    try_take_post!(PySpotCalibratorEngine, Spot);
    try_take_post!(PyConformalTsfmCalibratorEngine, ConformalTsfm);
    Err(KernelError::InvalidArgument("Unsupported postprocessor engine for pipeline fusion".into()).into())
}

#[cfg(feature = "python")]
fn put_postprocessor(obj: &Bound<'_, PyAny>, slot: PostprocessorSlot) -> PyResult<()> {
    match slot {
        PostprocessorSlot::Conformal(eng) => {
            obj.cast::<PyConformalEngine>()?.borrow_mut().inner = eng;
        }
        PostprocessorSlot::Average(eng) => {
            obj.cast::<PyAveragePostprocessorEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PostprocessorSlot::Max(eng) => {
            obj.cast::<PyMaxPostprocessorEngine>()?.borrow_mut().inner = eng;
        }
        PostprocessorSlot::ZScore(eng) => {
            obj.cast::<PyZScorePostprocessorEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PostprocessorSlot::Median(eng) => {
            obj.cast::<PyMedianPostprocessorEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PostprocessorSlot::ThresholdFilter(eng) => {
            obj.cast::<PyThresholdFilterEngine>()?.borrow_mut().inner = eng;
        }
        PostprocessorSlot::QuantileFilter(eng) => {
            obj.cast::<PyQuantileFilterEngine>()?.borrow_mut().inner = eng;
        }
        PostprocessorSlot::NonparametricDynamicThreshold(eng) => {
            obj.cast::<PyNonparametricDynamicThresholdEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PostprocessorSlot::GaussianTail(eng) => {
            obj.cast::<PyGaussianTailCalibratorEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PostprocessorSlot::AnomalyLikelihood(eng) => {
            obj.cast::<PyAnomalyLikelihoodCalibratorEngine>()?
                .borrow_mut()
                .inner = eng;
        }
        PostprocessorSlot::Spot(eng) => {
            obj.cast::<PySpotCalibratorEngine>()?.borrow_mut().inner = eng;
        }
        PostprocessorSlot::ConformalTsfm(eng) => {
            obj.cast::<PyConformalTsfmCalibratorEngine>()?
                .borrow_mut()
                .inner = eng;
        }
    }
    Ok(())
}

#[cfg(feature = "python")]
fn take_detector(obj: &Bound<'_, PyAny>) -> PyResult<DetectorSlot> {
    macro_rules! try_take {
        ($py_ty:ty, $variant:ident) => {
            if let Ok(b) = obj.cast::<$py_ty>() {
                return Ok(DetectorSlot::$variant(std::mem::take(
                    &mut b.borrow_mut().inner,
                )));
            }
        };
    }
    try_take!(PyLodaEngine, Loda);
    try_take!(PyHalfSpaceTreesEngine, HalfSpaceTrees);
    try_take!(PyRrcfEngine, Rrcf);
    try_take!(PyStreamKmPlusPlusEngine, StreamKmPlusPlus);
    try_take!(PyExactStormEngine, ExactStorm);
    try_take!(PyPewmaEngine, Pewma);
    try_take!(PyMadEngine, Mad);
    try_take!(PySadEngine, Sad);
    try_take!(PyKnnCadEngine, KnnCad);
    try_take!(PyRsHashEngine, RsHash);
    try_take!(PyXStreamEngine, XStream);
    try_take!(PyOnlineIsolationForestEngine, OnlineIsolationForest);
    try_take!(PyDampEngine, Damp);
    try_take!(PySandEngine, Sand);
    try_take!(PyExposeEngine, Expose);
    try_take!(PySdoStreamEngine, SdoStream);
    try_take!(PyLoopEngine, Loop);
    try_take!(PyTedaEngine, Teda);
    try_take!(PyMStreamEngine, MStream);
    try_take!(PyIncrementalLofEngine, IncrementalLof);
    try_take!(PyOnlineOcsvmEngine, OnlineOcsvm);
    try_take!(PyMidasEngine, Midas);
    try_take!(PyFluxEvEngine, FluxEv);
    try_take!(PyDenStreamEngine, DenStream);
    try_take!(PyKitNetEngine, KitNet);
    try_take!(PyAbsadEngine, Absad);
    try_take!(PyDilofEngine, Dilof);
    try_take!(PyMilofEngine, Milof);
    try_take!(PyThreshLeapEngine, ThreshLeap);
    try_take!(PyNetsEngine, Nets);
    try_take!(PyMcodEngine, Mcod);
    try_take!(PyCpodEngine, Cpod);
    try_take!(PyKelosEngine, Kelos);
    try_take!(PyStareEngine, Stare);
    try_take!(PyAnyOutEngine, AnyOut);
    try_take!(PyApproxStormEngine, ApproxStorm);
    try_take!(PyD3Engine, D3);
    try_take!(PyOnlineKMeansEngine, OnlineKMeans);
    try_take!(PyStreamingRhfEngine, StreamingRhf);
    try_take!(PyRsForestEngine, RsForest);
    try_take!(PyMemStreamEngine, MemStream);
    try_take!(PySmartSifterEngine, SmartSifter);
    try_take!(PySeasonalEsdEngine, SeasonalEsd);
    try_take!(PyHtmEngine, Htm);
    try_take!(PyInqmadEngine, Inqmad);
    try_take!(PyFeedbackHstEngine, FeedbackHst);
    try_take!(PyGngaEngine, Gnga);
    try_take!(PyIdksEngine, Idks);
    try_take!(PyMatrixProfileEngine, MatrixProfile);
    try_take!(PyPcbIsolationForestEngine, PcbIsolationForest);
    try_take!(PyOesnnUadEngine, OesnnUad);
    try_take!(PySedanSpotEngine, SedanSpot);
    try_take!(PyChangeFinderEngine, ChangeFinder);
    try_take!(PyStreamingAutoregressiveEngine, StreamingAutoregressive);
    try_take!(PySpectralResidualEngine, SpectralResidual);
    try_take!(PyLocalPolynomialEngine, LocalPolynomial);
    try_take!(PyAdemsEngine, Adems);
    try_take!(PyFrahstEngine, Frahst);
    try_take!(PyRelativeEntropyEngine, RelativeEntropy);
    try_take!(PyHoltWintersEngine, HoltWinters);
    try_take!(PyCostSensitiveStreamEngine, CostSensitiveStream);
    try_take!(PyZeroShotEmbeddingEngine, ZeroShotEmbedding);
    Err(KernelError::InvalidArgument("Unsupported detector engine".into()).into())
}

#[cfg(feature = "python")]
fn put_detector(obj: &Bound<'_, PyAny>, slot: DetectorSlot) -> PyResult<()> {
    macro_rules! try_put {
        ($py_ty:ty, $val:expr) => {{
            obj.cast::<$py_ty>()?.borrow_mut().inner = $val;
        }};
    }
    match slot {
        DetectorSlot::Loda(e) => try_put!(PyLodaEngine, e),
        DetectorSlot::HalfSpaceTrees(e) => try_put!(PyHalfSpaceTreesEngine, e),
        DetectorSlot::Rrcf(e) => try_put!(PyRrcfEngine, e),
        DetectorSlot::StreamKmPlusPlus(e) => try_put!(PyStreamKmPlusPlusEngine, e),
        DetectorSlot::ExactStorm(e) => try_put!(PyExactStormEngine, e),
        DetectorSlot::Pewma(e) => try_put!(PyPewmaEngine, e),
        DetectorSlot::Mad(e) => try_put!(PyMadEngine, e),
        DetectorSlot::Sad(e) => try_put!(PySadEngine, e),
        DetectorSlot::KnnCad(e) => try_put!(PyKnnCadEngine, e),
        DetectorSlot::RsHash(e) => try_put!(PyRsHashEngine, e),
        DetectorSlot::XStream(e) => try_put!(PyXStreamEngine, e),
        DetectorSlot::OnlineIsolationForest(e) => try_put!(PyOnlineIsolationForestEngine, e),
        DetectorSlot::Damp(e) => try_put!(PyDampEngine, e),
        DetectorSlot::Sand(e) => try_put!(PySandEngine, e),
        DetectorSlot::Expose(e) => try_put!(PyExposeEngine, e),
        DetectorSlot::SdoStream(e) => try_put!(PySdoStreamEngine, e),
        DetectorSlot::Loop(e) => try_put!(PyLoopEngine, e),
        DetectorSlot::Teda(e) => try_put!(PyTedaEngine, e),
        DetectorSlot::MStream(e) => try_put!(PyMStreamEngine, e),
        DetectorSlot::IncrementalLof(e) => try_put!(PyIncrementalLofEngine, e),
        DetectorSlot::OnlineOcsvm(e) => try_put!(PyOnlineOcsvmEngine, e),
        DetectorSlot::Midas(e) => try_put!(PyMidasEngine, e),
        DetectorSlot::FluxEv(e) => try_put!(PyFluxEvEngine, e),
        DetectorSlot::DenStream(e) => try_put!(PyDenStreamEngine, e),
        DetectorSlot::KitNet(e) => try_put!(PyKitNetEngine, e),
        DetectorSlot::Absad(e) => try_put!(PyAbsadEngine, e),
        DetectorSlot::Dilof(e) => try_put!(PyDilofEngine, e),
        DetectorSlot::Milof(e) => try_put!(PyMilofEngine, e),
        DetectorSlot::ThreshLeap(e) => try_put!(PyThreshLeapEngine, e),
        DetectorSlot::Nets(e) => try_put!(PyNetsEngine, e),
        DetectorSlot::Mcod(e) => try_put!(PyMcodEngine, e),
        DetectorSlot::Cpod(e) => try_put!(PyCpodEngine, e),
        DetectorSlot::Kelos(e) => try_put!(PyKelosEngine, e),
        DetectorSlot::Stare(e) => try_put!(PyStareEngine, e),
        DetectorSlot::AnyOut(e) => try_put!(PyAnyOutEngine, e),
        DetectorSlot::ApproxStorm(e) => try_put!(PyApproxStormEngine, e),
        DetectorSlot::D3(e) => try_put!(PyD3Engine, e),
        DetectorSlot::OnlineKMeans(e) => try_put!(PyOnlineKMeansEngine, e),
        DetectorSlot::StreamingRhf(e) => try_put!(PyStreamingRhfEngine, e),
        DetectorSlot::RsForest(e) => try_put!(PyRsForestEngine, e),
        DetectorSlot::MemStream(e) => try_put!(PyMemStreamEngine, e),
        DetectorSlot::SmartSifter(e) => try_put!(PySmartSifterEngine, e),
        DetectorSlot::SeasonalEsd(e) => try_put!(PySeasonalEsdEngine, e),
        DetectorSlot::Htm(e) => try_put!(PyHtmEngine, e),
        DetectorSlot::Inqmad(e) => try_put!(PyInqmadEngine, e),
        DetectorSlot::FeedbackHst(e) => try_put!(PyFeedbackHstEngine, e),
        DetectorSlot::Gnga(e) => try_put!(PyGngaEngine, e),
        DetectorSlot::Idks(e) => try_put!(PyIdksEngine, e),
        DetectorSlot::MatrixProfile(e) => try_put!(PyMatrixProfileEngine, e),
        DetectorSlot::PcbIsolationForest(e) => try_put!(PyPcbIsolationForestEngine, e),
        DetectorSlot::OesnnUad(e) => try_put!(PyOesnnUadEngine, e),
        DetectorSlot::SedanSpot(e) => try_put!(PySedanSpotEngine, e),
        DetectorSlot::ChangeFinder(e) => try_put!(PyChangeFinderEngine, e),
        DetectorSlot::StreamingAutoregressive(e) => try_put!(PyStreamingAutoregressiveEngine, e),
        DetectorSlot::SpectralResidual(e) => try_put!(PySpectralResidualEngine, e),
        DetectorSlot::LocalPolynomial(e) => try_put!(PyLocalPolynomialEngine, e),
        DetectorSlot::Adems(e) => try_put!(PyAdemsEngine, e),
        DetectorSlot::Frahst(e) => try_put!(PyFrahstEngine, e),
        DetectorSlot::RelativeEntropy(e) => try_put!(PyRelativeEntropyEngine, e),
        DetectorSlot::HoltWinters(e) => try_put!(PyHoltWintersEngine, e),
        DetectorSlot::CostSensitiveStream(e) => try_put!(PyCostSensitiveStreamEngine, e),
        DetectorSlot::ZeroShotEmbedding(e) => try_put!(PyZeroShotEmbeddingEngine, e),
    }
    Ok(())
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn fused_pipeline_fit_score<'py>(
    py: Python<'py>,
    preprocessors: Vec<Bound<'py, PyAny>>,
    detector: Bound<'py, PyAny>,
    postprocessors: Vec<Bound<'py, PyAny>>,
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

    let mut pre_slots = Vec::with_capacity(preprocessors.len());
    for p in &preprocessors {
        pre_slots.push(take_preprocessor(p)?);
    }
    let mut det_slot = take_detector(&detector)?;
    let mut post_slots = Vec::with_capacity(postprocessors.len());
    for p in &postprocessors {
        post_slots.push(take_postprocessor(p)?);
    }

    let mut out = vec![0.0f64; n];
    let res: KernelResult<()> = py.detach(|| {
        let mut buf_in = Vec::with_capacity(d);
        let mut buf_out = Vec::with_capacity(d);
        for i in 0..n {
            let row = &slice[i * d..(i + 1) * d];
            let mut sc = if pre_slots.is_empty() {
                det_slot.fit_score_partial(row)?
            } else {
                buf_in.clear();
                buf_in.extend_from_slice(row);
                for pre in &mut pre_slots {
                    pre.fit_transform_partial(&buf_in, &mut buf_out)?;
                    std::mem::swap(&mut buf_in, &mut buf_out);
                }
                det_slot.fit_score_partial(&buf_in)?
            };
            for post in &mut post_slots {
                sc = post.fit_transform_partial(sc)?;
            }
            out[i] = sc;
        }
        Ok(())
    });

    // Always restore engines regardless of Ok/Err
    for (p, s) in preprocessors.iter().zip(pre_slots) {
        let _ = put_preprocessor(p, s);
    }
    let _ = put_detector(&detector, det_slot);
    for (p, s) in postprocessors.iter().zip(post_slots) {
        let _ = put_postprocessor(p, s);
    }
    res?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn fused_pipeline_score<'py>(
    py: Python<'py>,
    preprocessors: Vec<Bound<'py, PyAny>>,
    detector: Bound<'py, PyAny>,
    postprocessors: Vec<Bound<'py, PyAny>>,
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

    let mut pre_slots = Vec::with_capacity(preprocessors.len());
    for p in &preprocessors {
        pre_slots.push(take_preprocessor(p)?);
    }
    let det_slot = take_detector(&detector)?;
    let mut post_slots = Vec::with_capacity(postprocessors.len());
    for p in &postprocessors {
        post_slots.push(take_postprocessor(p)?);
    }

    let mut out = vec![0.0f64; n];
    let res: KernelResult<()> = py.detach(|| {
        let mut buf_in = Vec::with_capacity(d);
        let mut buf_out = Vec::with_capacity(d);
        for i in 0..n {
            let row = &slice[i * d..(i + 1) * d];
            let mut sc = if pre_slots.is_empty() {
                det_slot.score_partial(row)?
            } else {
                buf_in.clear();
                buf_in.extend_from_slice(row);
                for pre in &mut pre_slots {
                    pre.transform_partial(&buf_in, &mut buf_out)?;
                    std::mem::swap(&mut buf_in, &mut buf_out);
                }
                det_slot.score_partial(&buf_in)?
            };
            for post in &post_slots {
                sc = post.transform_partial(sc);
            }
            out[i] = sc;
        }
        Ok(())
    });

    for (p, s) in preprocessors.iter().zip(pre_slots) {
        let _ = put_preprocessor(p, s);
    }
    let _ = put_detector(&detector, det_slot);
    for (p, s) in postprocessors.iter().zip(post_slots) {
        let _ = put_postprocessor(p, s);
    }
    res?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn run_multi_stream_fit_score<'py>(
    py: Python<'py>,
    detectors: Vec<Bound<'py, PyAny>>,
    streams: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
    if detectors.len() != streams.len() {
        return Err(KernelError::ShapeMismatch(format!(
            "detectors length {} does not match streams length {}",
            detectors.len(),
            streams.len()
        ))
        .into());
    }
    let k = detectors.len();
    let mut slots = Vec::with_capacity(k);
    for d in &detectors {
        slots.push(take_detector(d)?);
    }
    let mut data: Vec<(Vec<f64>, usize, usize)> = Vec::with_capacity(k);
    for s in &streams {
        let a = s.as_array();
        let (n, d) = a.dim();
        let vec_x: Vec<f64> = a.iter().copied().collect();
        data.push((vec_x, n, d));
    }

    let results: Vec<KernelResult<Vec<f64>>> = py.detach(|| {
        #[cfg(feature = "parallel")]
        {
            slots
                .par_iter_mut()
                .zip(data.par_iter())
                .map(|(det, (xs, n, d))| {
                    let mut out = vec![0.0f64; *n];
                    det.fit_score_batch(xs, *n, *d, &mut out)?;
                    Ok(out)
                })
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            slots
                .iter_mut()
                .zip(data.iter())
                .map(|(det, (xs, n, d))| {
                    let mut out = vec![0.0f64; *n];
                    det.fit_score_batch(xs, *n, *d, &mut out)?;
                    Ok(out)
                })
                .collect()
        }
    });

    for (d_obj, slot) in detectors.iter().zip(slots) {
        let _ = put_detector(d_obj, slot);
    }

    let mut py_outs = Vec::with_capacity(k);
    for r in results {
        let v = r?;
        py_outs.push(v.into_pyarray(py));
    }
    Ok(py_outs)
}

pub struct EnsembleMember {
    pub pre: Vec<PreprocessorSlot>,
    pub det: DetectorSlot,
    pub post: Vec<PostprocessorSlot>,
}

impl EnsembleMember {
    pub fn fit_score_batch(&mut self, slice: &[f64], n: usize, d: usize) -> KernelResult<Vec<f64>> {
        let mut out = vec![0.0f64; n];
        if self.pre.is_empty() && self.post.is_empty() {
            self.det.fit_score_batch(slice, n, d, &mut out)?;
            return Ok(out);
        }
        let mut buf_in = Vec::with_capacity(d);
        let mut buf_out = Vec::with_capacity(d);
        for i in 0..n {
            let row = &slice[i * d..(i + 1) * d];
            let mut sc = if self.pre.is_empty() {
                self.det.fit_score_partial(row)?
            } else {
                buf_in.clear();
                buf_in.extend_from_slice(row);
                for pre in &mut self.pre {
                    pre.fit_transform_partial(&buf_in, &mut buf_out)?;
                    std::mem::swap(&mut buf_in, &mut buf_out);
                }
                self.det.fit_score_partial(&buf_in)?
            };
            for post in &mut self.post {
                sc = post.fit_transform_partial(sc)?;
            }
            out[i] = sc;
        }
        Ok(out)
    }

    pub fn score_batch(&mut self, slice: &[f64], n: usize, d: usize) -> KernelResult<Vec<f64>> {
        let mut out = vec![0.0f64; n];
        if self.pre.is_empty() && self.post.is_empty() {
            self.det.score_batch(slice, n, d, &mut out)?;
            return Ok(out);
        }
        let mut buf_in = Vec::with_capacity(d);
        let mut buf_out = Vec::with_capacity(d);
        for i in 0..n {
            let row = &slice[i * d..(i + 1) * d];
            let mut sc = if self.pre.is_empty() {
                self.det.score_partial(row)?
            } else {
                buf_in.clear();
                buf_in.extend_from_slice(row);
                for pre in &mut self.pre {
                    pre.transform_partial(&buf_in, &mut buf_out)?;
                    std::mem::swap(&mut buf_in, &mut buf_out);
                }
                self.det.score_partial(&buf_in)?
            };
            for post in &self.post {
                sc = post.transform_partial(sc);
            }
            out[i] = sc;
        }
        Ok(out)
    }
}

#[cfg(feature = "python")]
type EnsembleHandles<'py> = Vec<(
    Vec<Bound<'py, PyAny>>,
    Bound<'py, PyAny>,
    Vec<Bound<'py, PyAny>>,
)>;

#[cfg(feature = "python")]
fn take_ensemble_members<'py>(
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Vec<EnsembleMember>, EnsembleHandles<'py>)> {
    let items: Vec<Bound<'py, PyAny>> = spec.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let mut members = Vec::with_capacity(items.len());
    let mut handles = Vec::with_capacity(items.len());
    for item in items {
        if let Ok((pre_objs, det_obj, post_objs)) =
            item.extract::<(Vec<Bound<'py, PyAny>>, Bound<'py, PyAny>, Vec<Bound<'py, PyAny>>)>()
        {
            let mut pre = Vec::with_capacity(pre_objs.len());
            for p in &pre_objs {
                pre.push(take_preprocessor(p)?);
            }
            let det = take_detector(&det_obj)?;
            let mut post = Vec::with_capacity(post_objs.len());
            for p in &post_objs {
                post.push(take_postprocessor(p)?);
            }
            members.push(EnsembleMember { pre, det, post });
            handles.push((pre_objs, det_obj, post_objs));
        } else {
            let det = take_detector(&item)?;
            members.push(EnsembleMember {
                pre: Vec::new(),
                det,
                post: Vec::new(),
            });
            handles.push((Vec::new(), item, Vec::new()));
        }
    }
    Ok((members, handles))
}

#[cfg(feature = "python")]
fn restore_ensemble_members<'py>(
    members: Vec<EnsembleMember>,
    handles: &EnsembleHandles<'py>,
) {
    for (mem, (pre_objs, det_obj, post_objs)) in members.into_iter().zip(handles.iter()) {
        for (o, s) in pre_objs.iter().zip(mem.pre) {
            let _ = put_preprocessor(o, s);
        }
        let _ = put_detector(det_obj, mem.det);
        for (o, s) in post_objs.iter().zip(mem.post) {
            let _ = put_postprocessor(o, s);
        }
    }
}

#[cfg(feature = "python")]
fn combine_ensemble_cols(
    cols: &[Vec<f64>],
    n: usize,
    combine_mode: &str,
    weights: Option<&[f64]>,
) -> KernelResult<Vec<f64>> {
    let m = cols.len();
    if m == 0 {
        return Err(KernelError::InvalidArgument("Empty ensemble".into()));
    }
    let mut out = vec![0.0f64; n];
    match combine_mode {
        "average" => {
            if let Some(w) = weights {
                if w.len() != m {
                    return Err(KernelError::ShapeMismatch(
                        "estimator_weights length mismatch".into(),
                    ));
                }
                let mut wsum = 0.0f64;
                for &wv in w {
                    if !wv.is_finite() {
                        return Err(KernelError::NonFiniteInput);
                    }
                    wsum += wv;
                }
                if wsum == 0.0 {
                    return Err(KernelError::InvalidArgument(
                        "estimator_weights sum to zero".into(),
                    ));
                }
                for (i, dst) in out.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for j in 0..m {
                        acc += cols[j][i] * w[j];
                    }
                    *dst = acc / wsum;
                }
            } else {
                let m_f = m as f64;
                for (i, dst) in out.iter_mut().enumerate() {
                    let mut acc = 0.0f64;
                    for col in cols {
                        acc += col[i];
                    }
                    *dst = acc / m_f;
                }
            }
        }
        "max" => {
            for (i, dst) in out.iter_mut().enumerate() {
                let mut mx = f64::NEG_INFINITY;
                for col in cols {
                    let v = col[i];
                    if v > mx {
                        mx = v;
                    }
                }
                *dst = mx;
            }
        }
        "median" => {
            let mut buf = vec![0.0f64; m];
            let mid = m / 2;
            for (i, dst) in out.iter_mut().enumerate() {
                for j in 0..m {
                    buf[j] = cols[j][i];
                }
                buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                let hi = buf[mid];
                *dst = if m % 2 == 1 {
                    hi
                } else {
                    let lo = buf[..mid]
                        .iter()
                        .copied()
                        .max_by(|a, b| a.total_cmp(b))
                        .unwrap_or(hi);
                    0.5 * (lo + hi)
                };
            }
        }
        _ => {
            return Err(KernelError::InvalidArgument(format!(
                "Unknown combine_mode: {combine_mode}"
            )));
        }
    }
    Ok(out)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (members_spec, x, combine_mode="average", weights=None))]
pub fn fused_ensemble_fit_score_batch<'py>(
    py: Python<'py>,
    members_spec: &Bound<'py, PyAny>,
    x: PyReadonlyArray2<'_, f64>,
    combine_mode: &str,
    weights: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = x.as_array();
    let (n, d) = arr.dim();
    let owned;
    let slice = if let Some(s) = arr.as_slice() {
        s
    } else {
        owned = arr.iter().copied().collect::<Vec<f64>>();
        &owned
    };
    let (mut members, handles) = take_ensemble_members(members_spec)?;
    let res: KernelResult<Vec<Vec<f64>>> = py.detach(|| {
        #[cfg(feature = "parallel")]
        {
            members
                .par_iter_mut()
                .map(|mem| mem.fit_score_batch(slice, n, d))
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            members
                .iter_mut()
                .map(|mem| mem.fit_score_batch(slice, n, d))
                .collect()
        }
    });
    restore_ensemble_members(members, &handles);
    let cols = res?;
    if combine_mode == "matrix" {
        let m = cols.len();
        let mut mat = vec![0.0f64; n * m];
        for i in 0..n {
            for j in 0..m {
                mat[i * m + j] = cols[j][i];
            }
        }
        return Ok(PyArray1::from_vec(py, mat).reshape([n, m])?.into_any());
    }
    let combined = combine_ensemble_cols(&cols, n, combine_mode, weights.as_deref())?;
    Ok(combined.into_pyarray(py).into_any())
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (members_spec, x, combine_mode="average", weights=None))]
pub fn fused_ensemble_score_batch<'py>(
    py: Python<'py>,
    members_spec: &Bound<'py, PyAny>,
    x: PyReadonlyArray2<'_, f64>,
    combine_mode: &str,
    weights: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = x.as_array();
    let (n, d) = arr.dim();
    let owned;
    let slice = if let Some(s) = arr.as_slice() {
        s
    } else {
        owned = arr.iter().copied().collect::<Vec<f64>>();
        &owned
    };
    let (mut members, handles) = take_ensemble_members(members_spec)?;
    let res: KernelResult<Vec<Vec<f64>>> = py.detach(|| {
        #[cfg(feature = "parallel")]
        {
            members
                .par_iter_mut()
                .map(|mem| mem.score_batch(slice, n, d))
                .collect()
        }
        #[cfg(not(feature = "parallel"))]
        {
            members
                .iter_mut()
                .map(|mem| mem.score_batch(slice, n, d))
                .collect()
        }
    });
    restore_ensemble_members(members, &handles);
    let cols = res?;
    if combine_mode == "matrix" {
        let m = cols.len();
        let mut mat = vec![0.0f64; n * m];
        for i in 0..n {
            for j in 0..m {
                mat[i * m + j] = cols[j][i];
            }
        }
        return Ok(PyArray1::from_vec(py, mat).reshape([n, m])?.into_any());
    }
    let combined = combine_ensemble_cols(&cols, n, combine_mode, weights.as_deref())?;
    Ok(combined.into_pyarray(py).into_any())
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn fused_drift_adaptive_run_segment<'py>(
    py: Python<'py>,
    detector: Bound<'py, PyAny>,
    ph_engine: Bound<'py, PyPageHinkleyEngine>,
    x: PyReadonlyArray2<'_, f64>,
    start_idx: usize,
    threshold: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, bool)> {
    let arr = x.as_array();
    let (n, d) = arr.dim();
    let owned;
    let slice = if let Some(s) = arr.as_slice() {
        s
    } else {
        owned = arr.iter().copied().collect::<Vec<f64>>();
        &owned
    };
    let mut det_slot = take_detector(&detector)?;
    let mut ph_inner = std::mem::take(&mut ph_engine.borrow_mut().inner);
    let res: KernelResult<(Vec<f64>, usize, bool)> = py.detach(|| {
        let mut seg_scores = Vec::with_capacity(n.saturating_sub(start_idx));
        let mut stop_idx = n;
        let mut drifted = false;
        for i in start_idx..n {
            let row = &slice[i * d..(i + 1) * d];
            let score = det_slot.score_partial(row)?;
            seg_scores.push(score);
            if score.is_finite() {
                ph_inner.update_scalar(score);
                if ph_inner.get() > threshold {
                    stop_idx = i;
                    drifted = true;
                    break;
                }
            }
            det_slot.fit_partial(row)?;
        }
        Ok((seg_scores, stop_idx, drifted))
    });
    let _ = put_detector(&detector, det_slot);
    ph_engine.borrow_mut().inner = ph_inner;
    let (scores, stop_idx, drifted) = res?;
    Ok((scores.into_pyarray(py), stop_idx, drifted))
}
