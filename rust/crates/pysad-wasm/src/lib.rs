//! WebAssembly bindings for PySAD streaming anomaly detection (Node.js, browsers, and edge runtimes).

#![allow(clippy::too_many_arguments)]
#![allow(clippy::new_without_default)]

use pysad::core::error::{KernelError, KernelResult};
use pysad::models::memstream::MemStreamEngine;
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
    drain::DrainEngine,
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
use wasm_bindgen::prelude::*;

#[inline]
fn to_js_err(err: KernelError) -> JsError {
    JsError::new(&err.to_string())
}

#[inline]
fn check_batch_shape(x_len: usize, num_instances: usize, num_features: usize) -> KernelResult<()> {
    let expected = num_instances.checked_mul(num_features).ok_or_else(|| {
        KernelError::ShapeMismatch("Batch dimensions overflow address space.".into())
    })?;
    if x_len != expected {
        return Err(KernelError::ShapeMismatch(format!(
            "Expected {expected} elements ({num_instances} x {num_features}), got {x_len}."
        )));
    }
    Ok(())
}

macro_rules! wasm_detector {
    ($name:ident, $engine:ty) => {
        #[wasm_bindgen]
        pub struct $name {
            inner: $engine,
        }

        #[wasm_bindgen]
        impl $name {
            #[wasm_bindgen(js_name = fitPartial)]
            pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
                pysad::models::ensure_no_nan(x, stringify!($name)).map_err(to_js_err)?;
                self.inner.fit_partial(x).map_err(to_js_err)
            }

            #[wasm_bindgen(js_name = scorePartial)]
            pub fn score_partial(&self, x: &[f64]) -> Result<f64, JsError> {
                pysad::models::ensure_no_nan(x, stringify!($name)).map_err(to_js_err)?;
                self.inner.score_partial(x).map_err(to_js_err)
            }

            #[wasm_bindgen(js_name = fitScorePartial)]
            pub fn fit_score_partial(&mut self, x: &[f64]) -> Result<f64, JsError> {
                pysad::models::ensure_no_nan(x, stringify!($name)).map_err(to_js_err)?;
                self.inner.fit_score_partial(x).map_err(to_js_err)
            }

            #[wasm_bindgen(js_name = fitBatch)]
            pub fn fit_batch(
                &mut self,
                x: &[f64],
                num_instances: usize,
                num_features: usize,
            ) -> Result<(), JsError> {
                check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
                pysad::models::ensure_no_nan(x, stringify!($name)).map_err(to_js_err)?;
                self.inner
                    .fit_batch(x, num_instances, num_features)
                    .map_err(to_js_err)
            }

            #[wasm_bindgen(js_name = scoreBatch)]
            pub fn score_batch(
                &self,
                x: &[f64],
                num_instances: usize,
                num_features: usize,
            ) -> Result<Vec<f64>, JsError> {
                check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
                pysad::models::ensure_no_nan(x, stringify!($name)).map_err(to_js_err)?;
                let mut out = vec![0.0f64; num_instances];
                self.inner
                    .score_batch(x, num_instances, num_features, &mut out)
                    .map_err(to_js_err)?;
                Ok(out)
            }

            #[wasm_bindgen(js_name = fitScoreBatch)]
            pub fn fit_score_batch(
                &mut self,
                x: &[f64],
                num_instances: usize,
                num_features: usize,
            ) -> Result<Vec<f64>, JsError> {
                check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
                pysad::models::ensure_no_nan(x, stringify!($name)).map_err(to_js_err)?;
                let mut out = vec![0.0f64; num_instances];
                self.inner
                    .fit_score_batch(x, num_instances, num_features, &mut out)
                    .map_err(to_js_err)?;
                Ok(out)
            }

            #[wasm_bindgen(js_name = toBytes)]
            pub fn to_bytes(&self) -> Vec<u8> {
                self.inner.to_bytes()
            }

            #[wasm_bindgen(js_name = fromBytes)]
            pub fn from_bytes(bytes: &[u8]) -> Result<$name, JsError> {
                Ok(Self {
                    inner: <$engine>::from_bytes(bytes).map_err(to_js_err)?,
                })
            }
        }
    };
}

// =========================================================================
// 38 Streaming Anomaly Detectors
// =========================================================================

wasm_detector!(HalfSpaceTrees, HalfSpaceTreesEngine);
#[wasm_bindgen]
impl HalfSpaceTrees {
    #[wasm_bindgen(constructor)]
    pub fn new(
        feature_mins: &[f64],
        feature_maxes: &[f64],
        num_trees: usize,
        max_depth: usize,
        window_size: usize,
        seed: u32,
    ) -> Result<HalfSpaceTrees, JsError> {
        Ok(Self {
            inner: HalfSpaceTreesEngine::new(
                feature_mins,
                feature_maxes,
                num_trees,
                max_depth,
                window_size,
                seed,
                None,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Loda, LodaEngine);
#[wasm_bindgen]
impl Loda {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_bins: usize,
        num_random_cuts: usize,
        window_size: usize,
        seed: u32,
    ) -> Result<Loda, JsError> {
        Ok(Self {
            inner: LodaEngine::new(num_bins, num_random_cuts, window_size, seed, None)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Rrcf, RrcfEngine);
#[wasm_bindgen]
impl Rrcf {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_trees: usize,
        shingle_size: usize,
        tree_size: usize,
        time_decay: f64,
        seed: u32,
    ) -> Result<Rrcf, JsError> {
        Ok(Self {
            inner: RrcfEngine::new(num_trees, shingle_size, tree_size, time_decay, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(ExactStorm, ExactStormEngine);
#[wasm_bindgen]
impl ExactStorm {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> Result<ExactStorm, JsError> {
        Ok(Self {
            inner: ExactStormEngine::new(
                window_size,
                max_radius,
                calibration_size,
                outlier_fraction,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Pewma, PewmaEngine);
#[wasm_bindgen]
impl Pewma {
    #[wasm_bindgen(constructor)]
    pub fn new(alpha: f64, beta: f64, training_period: usize) -> Result<Pewma, JsError> {
        Ok(Self {
            inner: PewmaEngine::new(alpha, beta, training_period).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Mad, MadEngine);
#[wasm_bindgen]
impl Mad {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: usize, b: f64, absolute: bool) -> Result<Mad, JsError> {
        Ok(Self {
            inner: MadEngine::new(window_size, b, absolute).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Sad, SadEngine);
#[wasm_bindgen]
impl Sad {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: usize, use_median: bool, absolute: bool) -> Result<Sad, JsError> {
        Ok(Self {
            inner: SadEngine::new(window_size, use_median, absolute).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(KnnCad, KnnCadEngine);
#[wasm_bindgen]
impl KnnCad {
    #[wasm_bindgen(constructor)]
    pub fn new(probationary_period: usize) -> Result<KnnCad, JsError> {
        Ok(Self {
            inner: KnnCadEngine::new(probationary_period).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(RsHash, RsHashEngine);
#[wasm_bindgen]
impl RsHash {
    #[wasm_bindgen(constructor)]
    pub fn new(
        minimum: &[f64],
        maximum: &[f64],
        decay: f64,
        num_components: usize,
        num_hash: usize,
        hash_range: usize,
        seed: u32,
    ) -> Result<RsHash, JsError> {
        Ok(Self {
            inner: RsHashEngine::new(
                minimum,
                maximum,
                decay,
                num_components,
                num_hash,
                hash_range,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(XStream, XStreamEngine);
#[wasm_bindgen]
impl XStream {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_components: usize,
        n_chains: usize,
        depth: usize,
        window_size: usize,
        seed: u32,
    ) -> Result<XStream, JsError> {
        Ok(Self {
            inner: XStreamEngine::new(num_components, n_chains, depth, window_size, seed, None)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(OnlineIsolationForest, OnlineIsolationForestEngine);
#[wasm_bindgen]
impl OnlineIsolationForest {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_trees: usize,
        max_leaf_samples: usize,
        window_size: usize,
        growth_criterion: &str,
        subsample: f64,
        branching_factor: usize,
        seed: u32,
    ) -> Result<OnlineIsolationForest, JsError> {
        Ok(Self {
            inner: OnlineIsolationForestEngine::new(
                num_trees,
                max_leaf_samples,
                window_size,
                growth_criterion,
                subsample,
                branching_factor,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Damp, DampEngine);
#[wasm_bindgen]
impl Damp {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_length: usize,
        history_size: usize,
        probationary_period: Option<usize>,
    ) -> Result<Damp, JsError> {
        Ok(Self {
            inner: DampEngine::new(window_length, history_size, probationary_period)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Sand, SandEngine);
#[wasm_bindgen]
impl Sand {
    #[wasm_bindgen(constructor)]
    pub fn new(
        subsequence_length: usize,
        centroid_length: Option<usize>,
        num_clusters: usize,
        batch_size: usize,
        alpha: f64,
        min_weight: Option<f64>,
        seed: u32,
    ) -> Result<Sand, JsError> {
        Ok(Self {
            inner: SandEngine::new(
                subsequence_length,
                centroid_length,
                num_clusters,
                batch_size,
                alpha,
                min_weight,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Expose, ExposeEngine);
#[wasm_bindgen]
impl Expose {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_random_features: usize,
        gamma: f64,
        decay: Option<f64>,
        seed: u32,
    ) -> Result<Expose, JsError> {
        Ok(Self {
            inner: ExposeEngine::new(num_random_features, gamma, decay, seed, None)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(SdoStream, SdoStreamEngine);
#[wasm_bindgen]
impl SdoStream {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_observers: usize,
        num_neighbors: usize,
        idle_fraction: f64,
        time_param: f64,
        seed: u32,
    ) -> Result<SdoStream, JsError> {
        Ok(Self {
            inner: SdoStreamEngine::new(num_observers, num_neighbors, idle_fraction, time_param, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Loop, LoopEngine);
#[wasm_bindgen]
impl Loop {
    #[wasm_bindgen(constructor)]
    pub fn new(
        initial_x: &[f64],
        num_initial: usize,
        num_features: usize,
        num_neighbors: usize,
        extent: f64,
    ) -> Result<Loop, JsError> {
        check_batch_shape(initial_x.len(), num_initial, num_features).map_err(to_js_err)?;
        Ok(Self {
            inner: LoopEngine::new(initial_x, num_initial, num_features, num_neighbors, extent)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Teda, TedaEngine);
#[wasm_bindgen]
impl Teda {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Teda {
        Self {
            inner: TedaEngine::new(),
        }
    }
}

wasm_detector!(MStream, MStreamEngine);
#[wasm_bindgen]
impl MStream {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_hash_fns: usize,
        num_buckets: usize,
        alpha: f64,
        tick_size: usize,
        log_transform: bool,
        seed: u32,
    ) -> Result<MStream, JsError> {
        Ok(Self {
            inner: MStreamEngine::new(
                num_hash_fns,
                num_buckets,
                alpha,
                tick_size,
                log_transform,
                seed,
                None,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(IncrementalLof, IncrementalLofEngine);
#[wasm_bindgen]
impl IncrementalLof {
    #[wasm_bindgen(constructor)]
    pub fn new(num_neighbors: usize, window_size: usize) -> Result<IncrementalLof, JsError> {
        Ok(Self {
            inner: IncrementalLofEngine::new(num_neighbors, window_size).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(OnlineOcsvm, OnlineOcsvmEngine);
#[wasm_bindgen]
impl OnlineOcsvm {
    #[wasm_bindgen(constructor)]
    pub fn new(
        nu: f64,
        learning_rate: f64,
        gamma: Option<f64>,
        window_size: usize,
    ) -> Result<OnlineOcsvm, JsError> {
        Ok(Self {
            inner: OnlineOcsvmEngine::new(nu, learning_rate, gamma, window_size)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Midas, MidasEngine);
#[wasm_bindgen]
impl Midas {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_hash_fns: usize,
        num_buckets: usize,
        tick_size: usize,
        seed: u32,
    ) -> Result<Midas, JsError> {
        Ok(Self {
            inner: MidasEngine::new(num_hash_fns, num_buckets, tick_size, seed, None)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(StreamKmPlusPlus, StreamKmPlusPlusEngine);
#[wasm_bindgen]
impl StreamKmPlusPlus {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_clusters: usize,
        coreset_size: usize,
        num_iterations: usize,
        n_max: usize,
        seed: u32,
    ) -> Result<StreamKmPlusPlus, JsError> {
        Ok(Self {
            inner: StreamKmPlusPlusEngine::new(
                num_clusters,
                coreset_size,
                num_iterations,
                n_max,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(FluxEv, FluxEvEngine);
#[wasm_bindgen]
impl FluxEv {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        period: Option<usize>,
        num_periods: usize,
        drift: usize,
        calibration_size: usize,
        alpha: f64,
        risk: f64,
    ) -> Result<FluxEv, JsError> {
        Ok(Self {
            inner: FluxEvEngine::new(
                window_size,
                period,
                num_periods,
                drift,
                calibration_size,
                alpha,
                risk,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(DenStream, DenStreamEngine);
#[wasm_bindgen]
impl DenStream {
    #[wasm_bindgen(constructor)]
    pub fn new(
        decaying_factor: f64,
        epsilon: f64,
        beta: f64,
        mu: f64,
        init_samples: usize,
        stream_speed: usize,
        prune_interval: Option<usize>,
    ) -> Result<DenStream, JsError> {
        Ok(Self {
            inner: DenStreamEngine::new(
                decaying_factor,
                epsilon,
                beta,
                mu,
                init_samples,
                stream_speed,
                prune_interval,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(KitNet, KitNetEngine);
#[wasm_bindgen]
impl KitNet {
    #[wasm_bindgen(constructor)]
    pub fn new(
        max_size_ae: usize,
        fm_grace_period: usize,
        ad_grace_period: usize,
        lr: f64,
        hidden_ratio: f64,
        seed: u32,
    ) -> KitNet {
        Self {
            inner: KitNetEngine::new(
                max_size_ae,
                fm_grace_period,
                ad_grace_period,
                lr,
                hidden_ratio,
                seed,
            ),
        }
    }
}

wasm_detector!(Absad, AbsadEngine);
#[wasm_bindgen]
impl Absad {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        num_neighbors: usize,
        num_references: usize,
        theta: f64,
        confidence: f64,
    ) -> Result<Absad, JsError> {
        Ok(Self {
            inner: AbsadEngine::new(window_size, num_neighbors, num_references, theta, confidence)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Dilof, DilofEngine);
#[wasm_bindgen]
impl Dilof {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_neighbors: usize,
        window_size: usize,
        threshold: Option<f64>,
    ) -> Result<Dilof, JsError> {
        Ok(Self {
            inner: DilofEngine::new(num_neighbors, window_size, threshold).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Milof, MilofEngine);
#[wasm_bindgen]
impl Milof {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_neighbors: usize,
        window_size: usize,
        num_summaries: usize,
        seed: u32,
    ) -> Result<Milof, JsError> {
        Ok(Self {
            inner: MilofEngine::new(num_neighbors, window_size, num_summaries, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(ThreshLeap, ThreshLeapEngine);
#[wasm_bindgen]
impl ThreshLeap {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> Result<ThreshLeap, JsError> {
        Ok(Self {
            inner: ThreshLeapEngine::new(
                window_size,
                max_radius,
                num_neighbors,
                calibration_size,
                outlier_fraction,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Nets, NetsEngine);
#[wasm_bindgen]
impl Nets {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> Result<Nets, JsError> {
        Ok(Self {
            inner: NetsEngine::new(window_size, max_radius, calibration_size, outlier_fraction)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Mcod, McodEngine);
#[wasm_bindgen]
impl Mcod {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> Result<Mcod, JsError> {
        Ok(Self {
            inner: McodEngine::new(
                window_size,
                max_radius,
                num_neighbors,
                calibration_size,
                outlier_fraction,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Cpod, CpodEngine);
#[wasm_bindgen]
impl Cpod {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        calibration_size: usize,
        outlier_fraction: f64,
    ) -> Result<Cpod, JsError> {
        Ok(Self {
            inner: CpodEngine::new(window_size, max_radius, calibration_size, outlier_fraction)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Kelos, KelosEngine);
#[wasm_bindgen]
impl Kelos {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: usize, radius: f64, num_neighbors: usize) -> Result<Kelos, JsError> {
        Ok(Self {
            inner: KelosEngine::new(window_size, radius, num_neighbors).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Stare, StareEngine);
#[wasm_bindgen]
impl Stare {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        slide_size: usize,
        num_neighbors: usize,
        cell_size: f64,
        skip_threshold: f64,
    ) -> Result<Stare, JsError> {
        Ok(Self {
            inner: StareEngine::new(window_size, slide_size, num_neighbors, cell_size, skip_threshold)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(AnyOut, AnyOutEngine);
#[wasm_bindgen]
impl AnyOut {
    #[wasm_bindgen(constructor)]
    pub fn new(
        depth: Option<usize>,
        outlier_score: &str,
        max_height: usize,
        decay: f64,
        snapshot_interval: usize,
    ) -> Result<AnyOut, JsError> {
        Ok(Self {
            inner: AnyOutEngine::new(depth, outlier_score, max_height, decay, snapshot_interval)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(ApproxStorm, ApproxStormEngine);
#[wasm_bindgen]
impl ApproxStorm {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        max_radius: Option<f64>,
        num_neighbors: usize,
        sample_fraction: f64,
        calibration_size: usize,
        outlier_fraction: f64,
        seed: u32,
    ) -> Result<ApproxStorm, JsError> {
        Ok(Self {
            inner: ApproxStormEngine::new(
                window_size,
                max_radius,
                num_neighbors,
                sample_fraction,
                calibration_size,
                outlier_fraction,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(D3, D3Engine);
#[wasm_bindgen]
impl D3 {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        sample_fraction: f64,
        max_radius: f64,
        seed: u32,
    ) -> Result<D3, JsError> {
        Ok(Self {
            inner: D3Engine::new(window_size, sample_fraction, max_radius, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(OnlineKMeans, OnlineKMeansEngine);
#[wasm_bindgen]
impl OnlineKMeans {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_clusters: usize,
        max_centers: usize,
        seed: u32,
    ) -> Result<OnlineKMeans, JsError> {
        Ok(Self {
            inner: OnlineKMeansEngine::new(num_clusters, max_centers, seed).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(StreamingRhf, StreamingRhfEngine);
#[wasm_bindgen]
impl StreamingRhf {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        num_trees: usize,
        height: usize,
        seed: u32,
    ) -> Result<StreamingRhf, JsError> {
        Ok(Self {
            inner: StreamingRhfEngine::new(window_size, num_trees, height, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(RsForest, RsForestEngine);
#[wasm_bindgen]
impl RsForest {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        num_trees: usize,
        max_depth: usize,
        node_size_limit: usize,
        seed: u32,
    ) -> Result<RsForest, JsError> {
        Ok(Self {
            inner: RsForestEngine::new(window_size, num_trees, max_depth, node_size_limit, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(MemStream, MemStreamEngine);
#[wasm_bindgen]
impl MemStream {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        beta: f64,
        num_neighbors: usize,
        gamma: f64,
        learning_rate: f64,
        num_epochs: usize,
        seed: u32,
    ) -> Result<MemStream, JsError> {
        Ok(Self {
            inner: MemStreamEngine::new(
                window_size,
                beta,
                num_neighbors,
                gamma,
                learning_rate,
                num_epochs,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(SmartSifter, SmartSifterEngine);
#[wasm_bindgen]
impl SmartSifter {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_components: usize,
        discount: f64,
        alpha: f64,
        seed: u32,
    ) -> Result<SmartSifter, JsError> {
        Ok(Self {
            inner: SmartSifterEngine::new(num_components, discount, alpha, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(SeasonalEsd, SeasonalEsdEngine);
#[wasm_bindgen]
impl SeasonalEsd {
    #[wasm_bindgen(constructor)]
    pub fn new(
        period: usize,
        window_size: usize,
        max_anomalies: f64,
        alpha: f64,
        direction: &str,
        robust: bool,
        use_median: bool,
    ) -> Result<SeasonalEsd, JsError> {
        let dir = EsdDirection::from_str_arg(direction).map_err(to_js_err)?;
        Ok(Self {
            inner: SeasonalEsdEngine::new(
                period,
                window_size,
                max_anomalies,
                alpha,
                dir,
                robust,
                use_median,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Htm, HtmEngine);
#[wasm_bindgen]
impl Htm {
    #[wasm_bindgen(constructor)]
    pub fn new(
        min_val: f64,
        max_val: f64,
        probationary_period: usize,
        likelihood: bool,
        num_columns: usize,
        num_cells_per_column: usize,
        seed: u32,
    ) -> Result<Htm, JsError> {
        Ok(Self {
            inner: HtmEngine::new(
                min_val,
                max_val,
                probationary_period,
                likelihood,
                num_columns,
                num_cells_per_column,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Inqmad, InqmadEngine);
#[wasm_bindgen]
impl Inqmad {
    #[wasm_bindgen(constructor)]
    pub fn new(
        input_shape: usize,
        dim_x: usize,
        sigma: f64,
        initial_size: usize,
        alpha: f64,
        beta: f64,
        learning_rate: f64,
        seed: u32,
    ) -> Result<Inqmad, JsError> {
        Ok(Self {
            inner: InqmadEngine::new(
                input_shape,
                dim_x,
                sigma,
                initial_size,
                alpha,
                beta,
                learning_rate,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(FeedbackHst, FeedbackHstEngine);
#[wasm_bindgen]
impl FeedbackHst {
    #[wasm_bindgen(constructor)]
    pub fn new(
        feature_mins: &[f64],
        feature_maxes: &[f64],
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
    ) -> Result<FeedbackHst, JsError> {
        Ok(Self {
            inner: FeedbackHstEngine::new(
                feature_mins,
                feature_maxes,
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
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Gnga, GngaEngine);
#[wasm_bindgen]
impl Gnga {
    #[wasm_bindgen(constructor)]
    pub fn new(
        k: usize,
        max_age: i64,
        max_neurons: usize,
        seed: u32,
    ) -> Result<Gnga, JsError> {
        Ok(Self {
            inner: GngaEngine::new(k, max_age, max_neurons, seed).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(Idks, IdksEngine);
#[wasm_bindgen]
impl Idks {
    #[wasm_bindgen(constructor)]
    pub fn new(
        input_shape: usize,
        window_size: usize,
        num_partitions: usize,
        num_samples: usize,
        seed: u32,
    ) -> Result<Idks, JsError> {
        Ok(Self {
            inner: IdksEngine::new(input_shape, window_size, num_partitions, num_samples, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(MatrixProfile, MatrixProfileEngine);
#[wasm_bindgen]
impl MatrixProfile {
    #[wasm_bindgen(constructor)]
    pub fn new(window_length: usize, history_size: usize) -> Result<MatrixProfile, JsError> {
        Ok(Self {
            inner: MatrixProfileEngine::new(window_length, history_size).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(PcbIsolationForest, PcbIsolationForestEngine);
#[wasm_bindgen]
impl PcbIsolationForest {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_trees: usize,
        window_size: usize,
        stat_size: usize,
        alpha: f64,
        seed: u32,
    ) -> Result<PcbIsolationForest, JsError> {
        Ok(Self {
            inner: PcbIsolationForestEngine::new(num_trees, window_size, stat_size, alpha, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(OeSNNUAD, OesnnUadEngine);
#[wasm_bindgen]
impl OeSNNUAD {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        num_input_neurons: usize,
        num_output_neurons: usize,
        sim: f64,
        mod_factor: f64,
        c: f64,
        xi: f64,
        epsilon: f64,
        seed: u32,
    ) -> Result<OeSNNUAD, JsError> {
        Ok(Self {
            inner: OesnnUadEngine::new(
                window_size,
                num_input_neurons,
                num_output_neurons,
                sim,
                mod_factor,
                c,
                xi,
                epsilon,
                seed,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(SedanSpot, SedanSpotEngine);
#[wasm_bindgen]
impl SedanSpot {
    #[wasm_bindgen(constructor)]
    pub fn new(
        sample_size: usize,
        tick_size: usize,
        num_walks: usize,
        restart_prob: f64,
        seed: u32,
    ) -> Result<SedanSpot, JsError> {
        Ok(Self {
            inner: SedanSpotEngine::new(sample_size, tick_size, num_walks, restart_prob, seed)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(ChangeFinder, ChangeFinderEngine);
#[wasm_bindgen]
impl ChangeFinder {
    #[wasm_bindgen(constructor)]
    pub fn new(
        order: usize,
        discount: f64,
        window_size: usize,
        change_point: bool,
    ) -> Result<ChangeFinder, JsError> {
        Ok(Self {
            inner: ChangeFinderEngine::new(order, discount, window_size, change_point)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(StreamingAutoregressiveDetector, StreamingAutoregressiveEngine);
#[wasm_bindgen]
impl StreamingAutoregressiveDetector {
    #[wasm_bindgen(constructor)]
    pub fn new(order: usize, discount: f64) -> Result<StreamingAutoregressiveDetector, JsError> {
        Ok(Self {
            inner: StreamingAutoregressiveEngine::new(order, discount).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(SpectralResidual, SpectralResidualEngine);
#[wasm_bindgen]
impl SpectralResidual {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        filter_size: usize,
        num_average_points: usize,
        num_estimated_points: usize,
        num_gradient_points: usize,
    ) -> Result<SpectralResidual, JsError> {
        Ok(Self {
            inner: SpectralResidualEngine::new(
                window_size,
                filter_size,
                num_average_points,
                num_estimated_points,
                num_gradient_points,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(LocalPolynomialDetector, LocalPolynomialEngine);
#[wasm_bindgen]
impl LocalPolynomialDetector {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: usize, degree: usize) -> Result<LocalPolynomialDetector, JsError> {
        Ok(Self {
            inner: LocalPolynomialEngine::new(window_size, degree).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(ADeMS, AdemsEngine);
#[wasm_bindgen]
impl ADeMS {
    #[wasm_bindgen(constructor)]
    pub fn new(
        num_components: Option<usize>,
        sketch_size: Option<usize>,
        threshold: Option<f64>,
    ) -> Result<ADeMS, JsError> {
        Ok(Self {
            inner: AdemsEngine::new(num_components, sketch_size, threshold).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(FRAHST, FrahstEngine);
#[wasm_bindgen]
impl FRAHST {
    #[wasm_bindgen(constructor)]
    pub fn new(
        alpha: f64,
        energy_low: f64,
        energy_high: f64,
        seed: u32,
    ) -> Result<FRAHST, JsError> {
        Ok(Self {
            inner: FrahstEngine::new(alpha, energy_low, energy_high, seed).map_err(to_js_err)?,
        })
    }
}

wasm_detector!(RelativeEntropy, RelativeEntropyEngine);
#[wasm_bindgen]
impl RelativeEntropy {
    #[wasm_bindgen(constructor)]
    pub fn new(
        min_val: f64,
        max_val: f64,
        num_bins: usize,
        window_size: usize,
        step: usize,
        c_th: usize,
        alpha: f64,
    ) -> Result<RelativeEntropy, JsError> {
        Ok(Self {
            inner: RelativeEntropyEngine::new(
                min_val,
                max_val,
                num_bins,
                window_size,
                step,
                c_th,
                alpha,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(HoltWinters, HoltWintersEngine);
#[wasm_bindgen]
impl HoltWinters {
    #[wasm_bindgen(constructor)]
    pub fn new(
        period: usize,
        alpha: f64,
        beta: f64,
        gamma: f64,
        delta: f64,
        window_size: usize,
        threshold: usize,
    ) -> Result<HoltWinters, JsError> {
        Ok(Self {
            inner: HoltWintersEngine::new(
                period,
                alpha,
                beta,
                gamma,
                delta,
                window_size,
                threshold,
            )
            .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(CostSensitiveStreamModel, CostSensitiveStreamEngine);
#[wasm_bindgen]
impl CostSensitiveStreamModel {
    #[wasm_bindgen(constructor)]
    pub fn new(cost_ratio: f64, learning_rate: f64) -> Result<CostSensitiveStreamModel, JsError> {
        Ok(Self {
            inner: CostSensitiveStreamEngine::new(cost_ratio, learning_rate)
                .map_err(to_js_err)?,
        })
    }
}

wasm_detector!(ZeroShotEmbeddingDetector, ZeroShotEmbeddingEngine);
#[wasm_bindgen]
impl ZeroShotEmbeddingDetector {
    #[wasm_bindgen(constructor)]
    pub fn new(
        anchors: &[f64],
        num_anchors: usize,
        embedding_dim: usize,
        temperature: f64,
        normalize: bool,
    ) -> Result<ZeroShotEmbeddingDetector, JsError> {
        Ok(Self {
            inner: ZeroShotEmbeddingEngine::new(
                anchors,
                num_anchors,
                embedding_dim,
                temperature,
                normalize,
            )
            .map_err(to_js_err)?,
        })
    }
}

// =========================================================================
// 4 Concept Drift Detectors
// =========================================================================

#[wasm_bindgen]
pub struct Adwin {
    inner: AdwinEngine,
}

#[wasm_bindgen]
impl Adwin {
    #[wasm_bindgen(constructor)]
    pub fn new(delta: f64, max_buckets: usize) -> Result<Adwin, JsError> {
        Ok(Self {
            inner: AdwinEngine::new(delta, max_buckets).map_err(to_js_err)?,
        })
    }

    pub fn update(&mut self, value: f64) {
        self.inner.update_scalar(value);
    }

    pub fn get(&self) -> f64 {
        self.inner.get()
    }

    #[wasm_bindgen(getter)]
    pub fn width(&self) -> usize {
        self.inner.width
    }

    #[wasm_bindgen(getter, js_name = driftDetected)]
    pub fn drift_detected(&self) -> bool {
        self.inner.drift_detected
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Adwin, JsError> {
        Ok(Self {
            inner: AdwinEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct Ddm {
    inner: DdmEngine,
}

#[wasm_bindgen]
impl Ddm {
    #[wasm_bindgen(constructor)]
    pub fn new(
        warning_level: f64,
        drift_level: f64,
        min_num_items: usize,
    ) -> Result<Ddm, JsError> {
        Ok(Self {
            inner: DdmEngine::new(warning_level, drift_level, min_num_items).map_err(to_js_err)?,
        })
    }

    pub fn update(&mut self, value: f64) {
        self.inner.update_scalar(value);
    }

    pub fn get(&self) -> f64 {
        self.inner.get()
    }

    #[wasm_bindgen(getter, js_name = numItems)]
    pub fn num_items(&self) -> usize {
        self.inner.num_items
    }

    #[wasm_bindgen(getter, js_name = driftDetected)]
    pub fn drift_detected(&self) -> bool {
        self.inner.drift_detected
    }

    #[wasm_bindgen(getter, js_name = warningDetected)]
    pub fn warning_detected(&self) -> bool {
        self.inner.warning_detected
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Ddm, JsError> {
        Ok(Self {
            inner: DdmEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct Eddm {
    inner: EddmEngine,
}

#[wasm_bindgen]
impl Eddm {
    #[wasm_bindgen(constructor)]
    pub fn new(
        warning_threshold: f64,
        drift_threshold: f64,
        min_num_errors: usize,
    ) -> Result<Eddm, JsError> {
        Ok(Self {
            inner: EddmEngine::new(warning_threshold, drift_threshold, min_num_errors)
                .map_err(to_js_err)?,
        })
    }

    pub fn update(&mut self, value: f64) {
        self.inner.update_scalar(value);
    }

    pub fn get(&self) -> f64 {
        self.inner.get()
    }

    #[wasm_bindgen(getter, js_name = numItems)]
    pub fn num_items(&self) -> usize {
        self.inner.num_items
    }

    #[wasm_bindgen(getter, js_name = numErrors)]
    pub fn num_errors(&self) -> usize {
        self.inner.num_errors
    }

    #[wasm_bindgen(getter, js_name = driftDetected)]
    pub fn drift_detected(&self) -> bool {
        self.inner.drift_detected
    }

    #[wasm_bindgen(getter, js_name = warningDetected)]
    pub fn warning_detected(&self) -> bool {
        self.inner.warning_detected
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Eddm, JsError> {
        Ok(Self {
            inner: EddmEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct PageHinkley {
    inner: PageHinkleyEngine,
}

#[wasm_bindgen]
impl PageHinkley {
    #[wasm_bindgen(constructor)]
    pub fn new(
        delta: f64,
        threshold: f64,
        min_instances: usize,
    ) -> Result<PageHinkley, JsError> {
        Ok(Self {
            inner: PageHinkleyEngine::new(delta, threshold, min_instances).map_err(to_js_err)?,
        })
    }

    pub fn update(&mut self, value: f64) {
        self.inner.update_scalar(value);
    }

    pub fn get(&self) -> f64 {
        self.inner.get()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    #[wasm_bindgen(getter, js_name = numItems)]
    pub fn num_items(&self) -> usize {
        self.inner.num_items
    }

    #[wasm_bindgen(getter)]
    pub fn mean(&self) -> f64 {
        self.inner.mean
    }

    #[wasm_bindgen(getter, js_name = gPlus)]
    pub fn g_plus(&self) -> f64 {
        self.inner.g_plus
    }

    #[wasm_bindgen(getter, js_name = gMinus)]
    pub fn g_minus(&self) -> f64 {
        self.inner.g_minus
    }

    #[wasm_bindgen(getter, js_name = driftDetected)]
    pub fn drift_detected(&self) -> bool {
        self.inner.drift_detected
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<PageHinkley, JsError> {
        Ok(Self {
            inner: PageHinkleyEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

// =========================================================================
// 3 Postprocessors
// =========================================================================

#[wasm_bindgen]
pub struct AveragePostprocessor {
    inner: AveragePostprocessorEngine,
}

#[wasm_bindgen]
impl AveragePostprocessor {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: Option<usize>) -> Result<AveragePostprocessor, JsError> {
        Ok(Self {
            inner: AveragePostprocessorEngine::new(window_size).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self) -> f64 {
        self.inner.transform_scalar()
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&s| self.inner.fit_transform_scalar(s))
            .collect()
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<AveragePostprocessor, JsError> {
        Ok(Self {
            inner: AveragePostprocessorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct MaxPostprocessor {
    inner: MaxPostprocessorEngine,
}

#[wasm_bindgen]
impl MaxPostprocessor {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: Option<usize>) -> Result<MaxPostprocessor, JsError> {
        Ok(Self {
            inner: MaxPostprocessorEngine::new(window_size).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self) -> f64 {
        self.inner.transform_scalar()
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&s| self.inner.fit_transform_scalar(s))
            .collect()
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<MaxPostprocessor, JsError> {
        Ok(Self {
            inner: MaxPostprocessorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct ZScorePostprocessor {
    inner: ZScorePostprocessorEngine,
}

#[wasm_bindgen]
impl ZScorePostprocessor {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: Option<usize>) -> Result<ZScorePostprocessor, JsError> {
        Ok(Self {
            inner: ZScorePostprocessorEngine::new(window_size).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&s| self.inner.fit_transform_scalar(s))
            .collect()
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<ZScorePostprocessor, JsError> {
        Ok(Self {
            inner: ZScorePostprocessorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

// =========================================================================
// 4 Preprocessors & Calibrators
// =========================================================================

#[wasm_bindgen]
pub struct StandardScaler {
    inner: StandardScalerEngine,
}

#[wasm_bindgen]
impl StandardScaler {
    #[wasm_bindgen(constructor)]
    pub fn new() -> StandardScaler {
        Self {
            inner: StandardScalerEngine::new(),
        }
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
        self.inner.fit_partial(x).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner.transform_into(x, &mut out).map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_partial_into(x, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(
        &self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<StandardScaler, JsError> {
        Ok(Self {
            inner: StandardScalerEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct ConformalCalibrator {
    inner: ConformalEngine,
}

#[wasm_bindgen]
impl ConformalCalibrator {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: usize) -> Result<ConformalCalibrator, JsError> {
        Ok(Self {
            inner: ConformalEngine::new(window_size).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitBatch)]
    pub fn fit_batch(&mut self, scores: &[f64]) {
        self.inner.fit_batch(scores);
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.fit_transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<ConformalCalibrator, JsError> {
        Ok(Self {
            inner: ConformalEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct OneShotStl {
    inner: OneShotStlEngine,
}

#[wasm_bindgen]
impl OneShotStl {
    #[wasm_bindgen(constructor)]
    pub fn new(
        period: usize,
        lam: f64,
        num_init_periods: usize,
        num_iterations: usize,
        shift_window: usize,
        shift_threshold: f64,
    ) -> Result<OneShotStl, JsError> {
        Ok(Self {
            inner: OneShotStlEngine::new(
                period,
                lam,
                num_init_periods,
                num_iterations,
                shift_window,
                shift_threshold,
            )
            .map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, value: f64) -> f64 {
        self.inner.step_scalar(value, true)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&mut self, value: f64) -> f64 {
        self.inner.step_scalar(value, false)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, values: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; values.len()];
        self.inner.fit_transform_batch(values, &mut out);
        out
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<OneShotStl, JsError> {
        Ok(Self {
            inner: OneShotStlEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct DrainLogParser {
    inner: DrainEngine,
}

#[wasm_bindgen]
impl DrainLogParser {
    #[wasm_bindgen(constructor)]
    pub fn new(depth: usize, st: f64, max_child: usize) -> Result<DrainLogParser, JsError> {
        Ok(Self {
            inner: DrainEngine::new(depth, st, max_child).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, line: &str) -> f64 {
        self.inner.fit_transform_line(line)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, line: &str) -> f64 {
        self.inner.transform_line(line)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<DrainLogParser, JsError> {
        Ok(Self {
            inner: DrainEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

// =========================================================================
// 6 Wave F Preprocessors & Projectors
// =========================================================================

#[wasm_bindgen]
pub struct MinMaxScaler {
    inner: MinMaxScalerEngine,
}

#[wasm_bindgen]
impl MinMaxScaler {
    #[wasm_bindgen(constructor)]
    pub fn new() -> MinMaxScaler {
        Self {
            inner: MinMaxScalerEngine::new(),
        }
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
        self.inner.fit_partial(x).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner.transform_into(x, &mut out).map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_partial_into(x, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(
        &self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<MinMaxScaler, JsError> {
        Ok(Self {
            inner: MinMaxScalerEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct InstanceStandardScaler {
    inner: InstanceStandardScalerEngine,
}

#[wasm_bindgen]
impl InstanceStandardScaler {
    #[wasm_bindgen(constructor)]
    pub fn new() -> InstanceStandardScaler {
        Self {
            inner: InstanceStandardScalerEngine::new(),
        }
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
        self.inner.fit_partial(x).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner.transform_into(x, &mut out).map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_partial_into(x, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(
        &self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        self.transform_batch(x, num_instances, num_features)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<InstanceStandardScaler, JsError> {
        Ok(Self {
            inner: InstanceStandardScalerEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct InstanceUnitNormScaler {
    inner: InstanceUnitNormScalerEngine,
}

#[wasm_bindgen]
impl InstanceUnitNormScaler {
    #[wasm_bindgen(constructor)]
    pub fn new(pow: f64) -> InstanceUnitNormScaler {
        Self {
            inner: InstanceUnitNormScalerEngine::new(pow),
        }
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
        self.inner.fit_partial(x).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner.transform_into(x, &mut out).map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_partial_into(x, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(
        &self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        self.transform_batch(x, num_instances, num_features)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<InstanceUnitNormScaler, JsError> {
        Ok(Self {
            inner: InstanceUnitNormScalerEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct ShingleTransformer {
    inner: ShingleTransformerEngine,
}

#[wasm_bindgen]
impl ShingleTransformer {
    #[wasm_bindgen(constructor)]
    pub fn new(shingle_size: usize) -> Result<ShingleTransformer, JsError> {
        Ok(Self {
            inner: ShingleTransformerEngine::new(shingle_size).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
        self.inner.fit_partial(x).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = Vec::new();
        self.inner.transform_into(x, &mut out).map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = Vec::new();
        self.inner
            .fit_transform_partial_into(x, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(
        &self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        self.inner
            .transform_batch(x, num_instances, num_features)
            .map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        self.inner
            .fit_transform_batch(x, num_instances, num_features)
            .map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<ShingleTransformer, JsError> {
        Ok(Self {
            inner: ShingleTransformerEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct SeasonalTrendDecomposer {
    inner: SeasonalTrendDecomposerEngine,
}

#[wasm_bindgen]
impl SeasonalTrendDecomposer {
    #[wasm_bindgen(constructor)]
    pub fn new(
        season_length: usize,
        trend_window: Option<usize>,
    ) -> Result<SeasonalTrendDecomposer, JsError> {
        Ok(Self {
            inner: SeasonalTrendDecomposerEngine::new(season_length, trend_window)
                .map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
        self.inner.fit_partial(x).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner.transform_into(x, &mut out).map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_partial_into(x, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(
        &self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        let mut out = vec![0.0f64; x.len()];
        self.inner
            .fit_transform_batch(x, num_instances, num_features, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<SeasonalTrendDecomposer, JsError> {
        Ok(Self {
            inner: SeasonalTrendDecomposerEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct StreamhashProjector {
    inner: StreamhashProjectorEngine,
}

#[wasm_bindgen]
impl StreamhashProjector {
    #[wasm_bindgen(constructor)]
    pub fn new(num_components: usize, density: f64) -> Result<StreamhashProjector, JsError> {
        Ok(Self {
            inner: StreamhashProjectorEngine::new(num_components, density).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, x: &[f64]) -> Result<(), JsError> {
        self.inner.fit_partial(x).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = Vec::new();
        self.inner.transform_into(x, &mut out).map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, x: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = Vec::new();
        self.inner
            .fit_transform_partial_into(x, &mut out)
            .map_err(to_js_err)?;
        Ok(out)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        check_batch_shape(x.len(), num_instances, num_features).map_err(to_js_err)?;
        Ok(self.inner.transform_batch(x, num_instances, num_features))
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(
        &mut self,
        x: &[f64],
        num_instances: usize,
        num_features: usize,
    ) -> Result<Vec<f64>, JsError> {
        self.transform_batch(x, num_instances, num_features)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<StreamhashProjector, JsError> {
        Ok(Self {
            inner: StreamhashProjectorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

// =========================================================================
// 4 Wave F Postprocessors
// =========================================================================

#[wasm_bindgen]
pub struct MedianPostprocessor {
    inner: MedianPostprocessorEngine,
}

#[wasm_bindgen]
impl MedianPostprocessor {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: Option<usize>) -> Result<MedianPostprocessor, JsError> {
        Ok(Self {
            inner: MedianPostprocessorEngine::new(window_size).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self) -> f64 {
        self.inner.transform_scalar()
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        let v = self.inner.transform_scalar();
        vec![v; scores.len()]
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&s| self.inner.fit_transform_scalar(s))
            .collect()
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<MedianPostprocessor, JsError> {
        Ok(Self {
            inner: MedianPostprocessorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct ThresholdFilter {
    inner: ThresholdFilterEngine,
}

#[wasm_bindgen]
impl ThresholdFilter {
    #[wasm_bindgen(constructor)]
    pub fn new(threshold: f64) -> ThresholdFilter {
        Self {
            inner: ThresholdFilterEngine::new(threshold),
        }
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        scores.iter().map(|&s| self.inner.transform_scalar(s)).collect()
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&s| self.inner.fit_transform_scalar(s))
            .collect()
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<ThresholdFilter, JsError> {
        Ok(Self {
            inner: ThresholdFilterEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct QuantileFilter {
    inner: QuantileFilterEngine,
}

#[wasm_bindgen]
impl QuantileFilter {
    #[wasm_bindgen(constructor)]
    pub fn new(q: f64) -> Result<QuantileFilter, JsError> {
        Ok(Self {
            inner: QuantileFilterEngine::new(q).map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        scores.iter().map(|&s| self.inner.transform_scalar(s)).collect()
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        scores
            .iter()
            .map(|&s| self.inner.fit_transform_scalar(s))
            .collect()
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<QuantileFilter, JsError> {
        Ok(Self {
            inner: QuantileFilterEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct NonparametricDynamicThresholdPostprocessor {
    inner: NonparametricDynamicThresholdEngine,
}

#[wasm_bindgen]
impl NonparametricDynamicThresholdPostprocessor {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: usize,
        span: f64,
        p: f64,
        z_values: Option<Vec<f64>>,
    ) -> Result<NonparametricDynamicThresholdPostprocessor, JsError> {
        Ok(Self {
            inner: NonparametricDynamicThresholdEngine::new(window_size, span, p, z_values)
                .map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) -> Result<(), JsError> {
        self.inner.fit_scalar(score).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self) -> f64 {
        self.inner.transform_scalar()
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> Result<f64, JsError> {
        self.inner.fit_transform_scalar(score).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        let v = self.inner.transform_scalar();
        vec![v; scores.len()]
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Result<Vec<f64>, JsError> {
        let mut out = Vec::with_capacity(scores.len());
        for &s in scores {
            out.push(self.inner.fit_transform_scalar(s).map_err(to_js_err)?);
        }
        Ok(out)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<NonparametricDynamicThresholdPostprocessor, JsError> {
        Ok(Self {
            inner: NonparametricDynamicThresholdEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

// =========================================================================
// 4 Wave F Probability Calibrators
// =========================================================================

#[wasm_bindgen]
pub struct GaussianTailProbabilityCalibrator {
    inner: GaussianTailCalibratorEngine,
}

#[wasm_bindgen]
impl GaussianTailProbabilityCalibrator {
    #[wasm_bindgen(constructor)]
    pub fn new(
        window_size: Option<usize>,
        short_window_size: usize,
    ) -> Result<GaussianTailProbabilityCalibrator, JsError> {
        Ok(Self {
            inner: GaussianTailCalibratorEngine::new(window_size, short_window_size)
                .map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.fit_transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<GaussianTailProbabilityCalibrator, JsError> {
        Ok(Self {
            inner: GaussianTailCalibratorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct AnomalyLikelihoodProbabilityCalibrator {
    inner: AnomalyLikelihoodCalibratorEngine,
}

#[wasm_bindgen]
impl AnomalyLikelihoodProbabilityCalibrator {
    #[wasm_bindgen(constructor)]
    pub fn new(
        learning_period: usize,
        num_estimation_samples: usize,
        window_size: usize,
        reestimation_period: usize,
        short_window_size: usize,
    ) -> Result<AnomalyLikelihoodProbabilityCalibrator, JsError> {
        Ok(Self {
            inner: AnomalyLikelihoodCalibratorEngine::new(
                learning_period,
                num_estimation_samples,
                window_size,
                reestimation_period,
                short_window_size,
            )
            .map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.fit_transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<AnomalyLikelihoodProbabilityCalibrator, JsError> {
        Ok(Self {
            inner: AnomalyLikelihoodCalibratorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct SPOTProbabilityCalibrator {
    inner: SpotCalibratorEngine,
}

#[wasm_bindgen]
impl SPOTProbabilityCalibrator {
    #[wasm_bindgen(constructor)]
    pub fn new(
        q: f64,
        num_init: usize,
        level: f64,
        depth: usize,
        max_peaks: usize,
    ) -> Result<SPOTProbabilityCalibrator, JsError> {
        Ok(Self {
            inner: SpotCalibratorEngine::new(q, num_init, level, depth, max_peaks)
                .map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.fit_transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<SPOTProbabilityCalibrator, JsError> {
        Ok(Self {
            inner: SpotCalibratorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct ConformalTSFMCalibrator {
    inner: ConformalTsfmCalibratorEngine,
}

#[wasm_bindgen]
impl ConformalTSFMCalibrator {
    #[wasm_bindgen(constructor)]
    pub fn new(
        alpha: f64,
        gamma: f64,
        window_size: usize,
        method: &str,
        momentum_bw: f64,
        clip_alpha: bool,
    ) -> Result<ConformalTSFMCalibrator, JsError> {
        Ok(Self {
            inner: ConformalTsfmCalibratorEngine::new(
                alpha,
                gamma,
                window_size,
                method,
                momentum_bw,
                clip_alpha,
            )
            .map_err(to_js_err)?,
        })
    }

    #[wasm_bindgen(js_name = fitPartial)]
    pub fn fit_partial(&mut self, score: f64) {
        self.inner.fit_scalar(score);
    }

    #[wasm_bindgen(js_name = transformPartial)]
    pub fn transform_partial(&self, score: f64) -> f64 {
        self.inner.transform_scalar(score)
    }

    #[wasm_bindgen(js_name = fitTransformPartial)]
    pub fn fit_transform_partial(&mut self, score: f64) -> f64 {
        self.inner.fit_transform_scalar(score)
    }

    #[wasm_bindgen(js_name = transformBatch)]
    pub fn transform_batch(&self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = fitTransformBatch)]
    pub fn fit_transform_batch(&mut self, scores: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; scores.len()];
        self.inner.fit_transform_batch(scores, &mut out);
        out
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<ConformalTSFMCalibrator, JsError> {
        Ok(Self {
            inner: ConformalTsfmCalibratorEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

// =========================================================================
// 2 Streaming Evaluation Metrics
// =========================================================================

#[wasm_bindgen]
pub struct TimeDecayedAuroc {
    inner: TimeDecayedAurocEngine,
}

#[wasm_bindgen]
impl TimeDecayedAuroc {
    #[wasm_bindgen(constructor)]
    pub fn new(decay_factor: f64) -> Result<TimeDecayedAuroc, JsError> {
        Ok(Self {
            inner: TimeDecayedAurocEngine::new(decay_factor).map_err(to_js_err)?,
        })
    }

    pub fn update(&mut self, y_true: i32, y_pred: f64) -> Result<(), JsError> {
        self.inner.update(y_true as i64, y_pred).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = updateBatch)]
    pub fn update_batch(&mut self, y_true: &[i32], y_pred: &[f64]) -> Result<(), JsError> {
        let labels: Vec<i64> = y_true.iter().map(|&v| v as i64).collect();
        self.inner.update_batch(&labels, y_pred).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = hasBothClasses)]
    pub fn has_both_classes(&self) -> bool {
        self.inner.has_both_classes()
    }

    pub fn get(&self) -> Result<f64, JsError> {
        self.inner.get().map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<TimeDecayedAuroc, JsError> {
        Ok(Self {
            inner: TimeDecayedAurocEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[wasm_bindgen]
pub struct WindowedAuroc {
    inner: WindowedAurocEngine,
}

#[wasm_bindgen]
impl WindowedAuroc {
    #[wasm_bindgen(constructor)]
    pub fn new(window_size: usize, ignore_nonempty_last: bool) -> Result<WindowedAuroc, JsError> {
        Ok(Self {
            inner: WindowedAurocEngine::new(window_size, ignore_nonempty_last)
                .map_err(to_js_err)?,
        })
    }

    pub fn update(&mut self, y_true: i32, y_pred: f64) -> Result<(), JsError> {
        self.inner.update(y_true as i64, y_pred).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = updateBatch)]
    pub fn update_batch(&mut self, y_true: &[i32], y_pred: &[f64]) -> Result<(), JsError> {
        let labels: Vec<i64> = y_true.iter().map(|&v| v as i64).collect();
        self.inner.update_batch(&labels, y_pred).map_err(to_js_err)
    }

    pub fn get(&self) -> Result<Option<f64>, JsError> {
        self.inner.get().map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = toBytes)]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes()
    }

    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<WindowedAuroc, JsError> {
        Ok(Self {
            inner: WindowedAurocEngine::from_bytes(bytes).map_err(to_js_err)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_batch_shape_validates_dimensions() {
        assert!(check_batch_shape(12, 4, 3).is_ok());
        assert!(check_batch_shape(10, 4, 3).is_err());
        assert!(check_batch_shape(0, usize::MAX, 2).is_err());
    }

    #[test]
    fn detector_and_transform_engines_construct_and_roundtrip() {
        let mut hst =
            HalfSpaceTreesEngine::new(&[-2.0, -2.0], &[2.0, 2.0], 8, 4, 16, 42, None).unwrap();
        let data = [0.0, 0.0, 0.2, -0.1, -0.2, 0.2, 5.0, 5.0];
        let mut out = [0.0f64; 4];
        hst.fit_score_batch(&data, 4, 2, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));

        let snap = hst.to_bytes();
        let restored = HalfSpaceTreesEngine::from_bytes(&snap).unwrap();
        assert!((restored.score_partial(&[5.0, 5.0]).unwrap() - hst.score_partial(&[5.0, 5.0]).unwrap()).abs() < 1e-12);

        let mut scaler = StandardScalerEngine::new();
        let mut scaled = [0.0f64; 8];
        scaler.fit_transform_batch(&data, 4, 2, &mut scaled).unwrap();
        assert!(scaled.iter().all(|v| v.is_finite()));

        let mut auroc = TimeDecayedAurocEngine::new(0.95).unwrap();
        auroc.update_batch(&[0, 0, 1, 1], &[0.1, 0.2, 0.8, 0.9]).unwrap();
        assert!(auroc.has_both_classes());
        assert!((auroc.get().unwrap() - 1.0).abs() < 1e-12);

        let mut drain = DrainEngine::new(4, 0.4, 50).unwrap();
        let id1 = drain.fit_transform_line("User admin logged in from 10.0.0.1");
        let id2 = drain.transform_line("User admin logged in from 10.0.0.2");
        assert_eq!(id1, id2);

        let mut stl = OneShotStlEngine::new(12, 1.0, 3, 4, 2, 5.0).unwrap();
        let stl_in: Vec<f64> = (0..48).map(|i| (i as f64).sin()).collect();
        let mut stl_out = vec![0.0; 48];
        stl.fit_transform_batch(&stl_in, &mut stl_out);
        assert!(stl_out.iter().all(|v| v.is_finite()));

        fn check_engine<E: StreamingDetector>(
            mut eng: E,
            num_features: usize,
            to_bytes: fn(&E) -> Vec<u8>,
            from_bytes: fn(&[u8]) -> KernelResult<E>,
        ) {
            let batch = [0.0, 0.1, 0.2, -0.1, 0.0, 0.1, 0.2, -0.1, 0.1, 5.0, 5.0, 5.0];
            let n = batch.len() / num_features;
            let mut out = vec![0.0f64; n];
            eng.fit_score_batch(&batch, n, num_features, &mut out).unwrap();
            assert!(out.iter().all(|v| v.is_finite()));
            let snap = to_bytes(&eng);
            let restored = from_bytes(&snap).unwrap();
            let probe = vec![3.0; num_features];
            let s1 = eng.score_partial(&probe).unwrap();
            let s2 = restored.score_partial(&probe).unwrap();
            assert!((s1 - s2).abs() < 1e-12);
        }

        check_engine(
            ThreshLeapEngine::new(32, None, 4, 16, 0.05).unwrap(),
            2,
            ThreshLeapEngine::to_bytes,
            ThreshLeapEngine::from_bytes,
        );
        check_engine(
            NetsEngine::new(32, None, 16, 0.05).unwrap(),
            2,
            NetsEngine::to_bytes,
            NetsEngine::from_bytes,
        );
        check_engine(
            McodEngine::new(32, None, 4, 16, 0.05).unwrap(),
            2,
            McodEngine::to_bytes,
            McodEngine::from_bytes,
        );
        check_engine(
            CpodEngine::new(32, None, 16, 0.05).unwrap(),
            2,
            CpodEngine::to_bytes,
            CpodEngine::from_bytes,
        );
        check_engine(
            KelosEngine::new(32, 0.5, 4).unwrap(),
            2,
            KelosEngine::to_bytes,
            KelosEngine::from_bytes,
        );
        check_engine(
            StareEngine::new(20, 4, 2, 0.5, 0.1).unwrap(),
            2,
            StareEngine::to_bytes,
            StareEngine::from_bytes,
        );
        check_engine(
            AnyOutEngine::new(None, "mean", 8, 0.001, 100).unwrap(),
            2,
            AnyOutEngine::to_bytes,
            AnyOutEngine::from_bytes,
        );
        check_engine(
            ApproxStormEngine::new(40, None, 4, 0.1, 16, 0.05, 42).unwrap(),
            2,
            ApproxStormEngine::to_bytes,
            ApproxStormEngine::from_bytes,
        );
        check_engine(
            D3Engine::new(32, 0.1, 0.5, 42).unwrap(),
            2,
            D3Engine::to_bytes,
            D3Engine::from_bytes,
        );
        check_engine(
            OnlineKMeansEngine::new(2, 8, 42).unwrap(),
            2,
            OnlineKMeansEngine::to_bytes,
            OnlineKMeansEngine::from_bytes,
        );
        check_engine(
            StreamingRhfEngine::new(8, 4, 3, 42).unwrap(),
            2,
            StreamingRhfEngine::to_bytes,
            StreamingRhfEngine::from_bytes,
        );
        check_engine(
            RsForestEngine::new(8, 4, 3, 2, 42).unwrap(),
            2,
            RsForestEngine::to_bytes,
            RsForestEngine::from_bytes,
        );
        check_engine(
            MemStreamEngine::new(8, 0.1, 1, 0.0, 0.01, 10, 42).unwrap(),
            2,
            MemStreamEngine::to_bytes,
            MemStreamEngine::from_bytes,
        );
        check_engine(
            SmartSifterEngine::new(2, 0.05, 2.0, 42).unwrap(),
            2,
            SmartSifterEngine::to_bytes,
            SmartSifterEngine::from_bytes,
        );
        check_engine(
            SeasonalEsdEngine::new(4, 9, 0.1, 0.05, EsdDirection::Pos, true, false).unwrap(),
            1,
            SeasonalEsdEngine::to_bytes,
            SeasonalEsdEngine::from_bytes,
        );
        check_engine(
            HtmEngine::new(-2.0, 5.0, 10, true, 16, 4, 42).unwrap(),
            2,
            HtmEngine::to_bytes,
            HtmEngine::from_bytes,
        );
        check_engine(
            InqmadEngine::new(2, 8, 1.0, 4, 0.05, 0.1, 1e-3, 42).unwrap(),
            2,
            InqmadEngine::to_bytes,
            InqmadEngine::from_bytes,
        );
        check_engine(
            FeedbackHstEngine::new(
                &[-2.0, -2.0],
                &[5.0, 5.0],
                8,
                4,
                3,
                3,
                0.05,
                true,
                true,
                0.05,
                0.2,
                0.001,
                10,
                0.9,
                1e-8,
                1.0,
                5,
                42,
                None,
            )
            .unwrap(),
            2,
            FeedbackHstEngine::to_bytes,
            FeedbackHstEngine::from_bytes,
        );
        check_engine(
            GngaEngine::new(5, 10, 20, 42).unwrap(),
            2,
            GngaEngine::to_bytes,
            GngaEngine::from_bytes,
        );
        check_engine(
            IdksEngine::new(2, 12, 8, 4, 42).unwrap(),
            2,
            IdksEngine::to_bytes,
            IdksEngine::from_bytes,
        );
        check_engine(
            MatrixProfileEngine::new(4, 24).unwrap(),
            1,
            MatrixProfileEngine::to_bytes,
            MatrixProfileEngine::from_bytes,
        );
        check_engine(
            PcbIsolationForestEngine::new(8, 12, 4, 0.05, 42).unwrap(),
            2,
            PcbIsolationForestEngine::to_bytes,
            PcbIsolationForestEngine::from_bytes,
        );
        check_engine(
            OesnnUadEngine::new(12, 5, 8, 0.17, 0.6, 0.6, 0.9, 4.0, 42).unwrap(),
            1,
            OesnnUadEngine::to_bytes,
            OesnnUadEngine::from_bytes,
        );
        check_engine(
            SedanSpotEngine::new(12, 1, 5, 0.15, 42).unwrap(),
            2,
            SedanSpotEngine::to_bytes,
            SedanSpotEngine::from_bytes,
        );
        check_engine(
            ChangeFinderEngine::new(2, 0.1, 3, true).unwrap(),
            1,
            ChangeFinderEngine::to_bytes,
            ChangeFinderEngine::from_bytes,
        );
        check_engine(
            StreamingAutoregressiveEngine::new(2, 0.05).unwrap(),
            1,
            StreamingAutoregressiveEngine::to_bytes,
            StreamingAutoregressiveEngine::from_bytes,
        );
        check_engine(
            SpectralResidualEngine::new(16, 3, 4, 3, 3).unwrap(),
            1,
            SpectralResidualEngine::to_bytes,
            SpectralResidualEngine::from_bytes,
        );
        check_engine(
            LocalPolynomialEngine::new(12, 1).unwrap(),
            1,
            LocalPolynomialEngine::to_bytes,
            LocalPolynomialEngine::from_bytes,
        );
        check_engine(
            AdemsEngine::new(Some(1), Some(2), None).unwrap(),
            3,
            AdemsEngine::to_bytes,
            AdemsEngine::from_bytes,
        );
        check_engine(
            FrahstEngine::new(0.96, 0.96, 0.98, 42).unwrap(),
            3,
            FrahstEngine::to_bytes,
            FrahstEngine::from_bytes,
        );
        check_engine(
            RelativeEntropyEngine::new(0.0, 1.0, 5, 5, 1, 1, 0.01).unwrap(),
            1,
            RelativeEntropyEngine::to_bytes,
            RelativeEntropyEngine::from_bytes,
        );
        check_engine(
            HoltWintersEngine::new(8, 0.1, 0.0035, 0.1, 2.0, 3, 1).unwrap(),
            1,
            HoltWintersEngine::to_bytes,
            HoltWintersEngine::from_bytes,
        );
        check_engine(
            CostSensitiveStreamEngine::new(1000.0, 0.01).unwrap(),
            3,
            CostSensitiveStreamEngine::to_bytes,
            CostSensitiveStreamEngine::from_bytes,
        );
        check_engine(
            ZeroShotEmbeddingEngine::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 3, 1.0, true)
                .unwrap(),
            3,
            ZeroShotEmbeddingEngine::to_bytes,
            ZeroShotEmbeddingEngine::from_bytes,
        );
    }

    #[test]
    fn wave_f_engines_run_and_roundtrip() {
        let data = [0.2, 0.5, 0.8, 0.4, 0.7, 1.0, 0.1, 0.3, 0.6];
        let mut out = vec![0.0f64; 9];

        let mut mm = MinMaxScalerEngine::new();
        mm.fit_transform_batch(&data, 3, 3, &mut out).unwrap();
        assert!(MinMaxScalerEngine::from_bytes(&mm.to_bytes()).is_ok());

        let iss = InstanceStandardScalerEngine::new();
        iss.transform_batch(&data, 3, 3, &mut out).unwrap();
        assert!(InstanceStandardScalerEngine::from_bytes(&iss.to_bytes()).is_ok());

        let iun = InstanceUnitNormScalerEngine::new(2.0);
        iun.transform_batch(&data, 3, 3, &mut out).unwrap();
        assert!(InstanceUnitNormScalerEngine::from_bytes(&iun.to_bytes()).is_ok());

        let mut sh = ShingleTransformerEngine::new(2).unwrap();
        let sh_out = sh.fit_transform_batch(&data, 3, 3).unwrap();
        assert_eq!(sh_out.len(), 18);
        assert!(ShingleTransformerEngine::from_bytes(&sh.to_bytes()).is_ok());

        let mut dec = SeasonalTrendDecomposerEngine::new(2, None).unwrap();
        dec.fit_transform_batch(&data, 3, 3, &mut out).unwrap();
        assert!(SeasonalTrendDecomposerEngine::from_bytes(&dec.to_bytes()).is_ok());

        let mut sp = StreamhashProjectorEngine::new(2, 1.0 / 3.0).unwrap();
        let sp_out = sp.transform_batch(&data, 3, 3);
        assert_eq!(sp_out.len(), 6);
        assert!(StreamhashProjectorEngine::from_bytes(&sp.to_bytes()).is_ok());

        let scores = [0.1, 0.2, 0.5, 0.8, 0.9, 1.5, 0.3, 0.4];
        let mut med = MedianPostprocessorEngine::new(Some(4)).unwrap();
        assert!(med.fit_transform_scalar(0.5).is_finite());
        assert!(MedianPostprocessorEngine::from_bytes(&med.to_bytes()).is_ok());

        let thr = ThresholdFilterEngine::new(0.5);
        assert_eq!(thr.transform_scalar(0.8), 1.0);
        assert!(ThresholdFilterEngine::from_bytes(&thr.to_bytes()).is_ok());

        let mut qf = QuantileFilterEngine::new(0.8).unwrap();
        assert!(qf.fit_transform_scalar(0.5).is_finite());
        assert!(QuantileFilterEngine::from_bytes(&qf.to_bytes()).is_ok());

        let mut ndt = NonparametricDynamicThresholdEngine::new(16, 4.0, 0.13, None).unwrap();
        assert!(ndt.fit_transform_scalar(0.5).unwrap().is_finite());
        assert!(NonparametricDynamicThresholdEngine::from_bytes(&ndt.to_bytes()).is_ok());

        let mut cal_out = vec![0.0f64; scores.len()];
        let mut gt = GaussianTailCalibratorEngine::new(Some(16), 2).unwrap();
        gt.fit_transform_batch(&scores, &mut cal_out);
        assert!(GaussianTailCalibratorEngine::from_bytes(&gt.to_bytes()).is_ok());

        let mut al = AnomalyLikelihoodCalibratorEngine::new(2, 2, 8, 2, 2).unwrap();
        al.fit_transform_batch(&scores, &mut cal_out);
        assert!(AnomalyLikelihoodCalibratorEngine::from_bytes(&al.to_bytes()).is_ok());

        let mut spot = SpotCalibratorEngine::new(0.01, 4, 0.95, 0, 20).unwrap();
        spot.fit_transform_batch(&scores, &mut cal_out);
        assert!(SpotCalibratorEngine::from_bytes(&spot.to_bytes()).is_ok());

        let mut ctsfm = ConformalTsfmCalibratorEngine::new(0.1, 0.05, 8, "simple", 0.95, true).unwrap();
        ctsfm.fit_transform_batch(&scores, &mut cal_out);
        assert!(ConformalTsfmCalibratorEngine::from_bytes(&ctsfm.to_bytes()).is_ok());
    }
}
