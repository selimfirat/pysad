#ifndef PYSAD_H
#define PYSAD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PySadOneShotStl PySadOneShotStl;
typedef struct PySadDamp PySadDamp;
typedef struct PySadConformal PySadConformal;
typedef struct PySadLoda PySadLoda;
typedef struct PySadPewma PySadPewma;

/* Thread-local error inspection & buffer cleanup */
const char* pysad_last_error(void);
void pysad_clear_error(void);
void pysad_free_bytes(uint8_t* ptr, size_t len);

/* OneShotSTL online seasonal-trend-residual transformer */
PySadOneShotStl* pysad_one_shot_stl_create(
    size_t period,
    double lam,
    size_t num_init_periods,
    size_t num_iterations,
    size_t shift_window,
    double shift_threshold);
void pysad_one_shot_stl_free(PySadOneShotStl* ptr);
int32_t pysad_one_shot_stl_fit_transform(
    PySadOneShotStl* ptr,
    double value,
    double* out_residual);
int32_t pysad_one_shot_stl_fit_transform_batch(
    PySadOneShotStl* ptr,
    const double* values,
    size_t n,
    double* out_residuals);
uint8_t* pysad_one_shot_stl_to_bytes(const PySadOneShotStl* ptr, size_t* out_len);
PySadOneShotStl* pysad_one_shot_stl_from_bytes(const uint8_t* data, size_t len);

/* DAMP univariate subsequence discord detector (pass 0 for probationary_period to use default 4*window_length) */
PySadDamp* pysad_damp_create(
    size_t window_length,
    size_t history_size,
    size_t probationary_period);
void pysad_damp_free(PySadDamp* ptr);
int32_t pysad_damp_fit_partial(PySadDamp* ptr, double value);
int32_t pysad_damp_score_partial(const PySadDamp* ptr, double value, double* out_score);
int32_t pysad_damp_fit_score_partial(PySadDamp* ptr, double value, double* out_score);
int32_t pysad_damp_fit_score_batch(
    PySadDamp* ptr,
    const double* values,
    size_t n,
    double* out_scores);
uint8_t* pysad_damp_to_bytes(const PySadDamp* ptr, size_t* out_len);
PySadDamp* pysad_damp_from_bytes(const uint8_t* data, size_t len);

/* ConformalProbabilityCalibrator */
PySadConformal* pysad_conformal_create(size_t window_size);
void pysad_conformal_free(PySadConformal* ptr);
int32_t pysad_conformal_fit_partial(PySadConformal* ptr, double score);
int32_t pysad_conformal_transform_partial(
    const PySadConformal* ptr,
    double score,
    double* out_prob);
int32_t pysad_conformal_fit_transform_partial(
    PySadConformal* ptr,
    double score,
    double* out_prob);
int32_t pysad_conformal_fit_transform_batch(
    PySadConformal* ptr,
    const double* scores,
    size_t n,
    double* out_probs);
uint8_t* pysad_conformal_to_bytes(const PySadConformal* ptr, size_t* out_len);
PySadConformal* pysad_conformal_from_bytes(const uint8_t* data, size_t len);

/* LODA multivariate detector */
PySadLoda* pysad_loda_create(
    size_t num_bins,
    size_t num_random_cuts,
    size_t window_size,
    uint32_t seed);
void pysad_loda_free(PySadLoda* ptr);
int32_t pysad_loda_fit_partial(PySadLoda* ptr, const double* x, size_t dim);
int32_t pysad_loda_score_partial(
    const PySadLoda* ptr,
    const double* x,
    size_t dim,
    double* out_score);
int32_t pysad_loda_fit_score_partial(
    PySadLoda* ptr,
    const double* x,
    size_t dim,
    double* out_score);
int32_t pysad_loda_fit_score_batch(
    PySadLoda* ptr,
    const double* x,
    size_t n,
    size_t dim,
    double* out_scores);
uint8_t* pysad_loda_to_bytes(const PySadLoda* ptr, size_t* out_len);
PySadLoda* pysad_loda_from_bytes(const uint8_t* data, size_t len);

/* PEWMA univariate detector */
PySadPewma* pysad_pewma_create(double alpha, double beta, size_t training_period);
void pysad_pewma_free(PySadPewma* ptr);
int32_t pysad_pewma_fit_partial(PySadPewma* ptr, double value);
int32_t pysad_pewma_score_partial(
    const PySadPewma* ptr,
    double value,
    double* out_score);
int32_t pysad_pewma_fit_score_partial(
    PySadPewma* ptr,
    double value,
    double* out_score);
int32_t pysad_pewma_fit_score_batch(
    PySadPewma* ptr,
    const double* values,
    size_t n,
    double* out_scores);
uint8_t* pysad_pewma_to_bytes(const PySadPewma* ptr, size_t* out_len);
PySadPewma* pysad_pewma_from_bytes(const uint8_t* data, size_t len);

/* Unified Detector & Pipeline C ABI */
typedef struct PySadDetector PySadDetector;
typedef struct PySadPipelineBuilder PySadPipelineBuilder;
typedef struct PySadPipeline PySadPipeline;

void pysad_detector_free(PySadDetector* ptr);
int32_t pysad_detector_fit_partial(PySadDetector* ptr, const double* x, size_t dim);
int32_t pysad_detector_score_partial(const PySadDetector* ptr, const double* x, size_t dim, double* out_score);
int32_t pysad_detector_fit_score_partial(PySadDetector* ptr, const double* x, size_t dim, double* out_score);
int32_t pysad_detector_fit_score_batch(PySadDetector* ptr, const double* x, size_t n, size_t dim, double* out_scores);
int32_t pysad_detector_fit_score_batch_f32(PySadDetector* ptr, const float* x, size_t n, size_t dim, double* out_scores);
uint8_t* pysad_detector_to_bytes(const PySadDetector* ptr, size_t* out_len);

PySadDetector* pysad_detector_new_loda(size_t num_bins, size_t num_random_cuts, size_t window_size, uint32_t seed);
PySadDetector* pysad_detector_new_hst(const double* feature_mins, const double* feature_maxes, size_t dim, size_t num_trees, size_t max_depth, size_t window_size, uint32_t seed);
PySadDetector* pysad_detector_new_rrcf(size_t num_trees, size_t shingle_size, size_t tree_size, double time_decay, uint32_t seed);
PySadDetector* pysad_detector_new_stream_km(size_t num_clusters, size_t coreset_size, size_t num_iterations, size_t n_max, uint32_t seed);
PySadDetector* pysad_detector_new_exact_storm(size_t window_size, double max_radius, size_t calibration_size, double outlier_fraction);
PySadDetector* pysad_detector_new_pewma(double alpha, double beta, size_t training_period);
PySadDetector* pysad_detector_new_mad(size_t window_size, double b, bool absolute);
PySadDetector* pysad_detector_new_sad(size_t window_size, bool use_median, bool absolute);
PySadDetector* pysad_detector_new_knn_cad(size_t probationary_period);
PySadDetector* pysad_detector_new_rs_hash(const double* feature_mins, const double* feature_maxes, size_t dim, double decay, size_t num_components, size_t num_hash, size_t hash_range, uint32_t seed);
PySadDetector* pysad_detector_new_xstream(size_t num_components, size_t n_chains, size_t depth, size_t window_size, uint32_t seed);
PySadDetector* pysad_detector_new_oif(size_t num_trees, size_t max_leaf_samples, size_t window_size, bool adaptive, double subsample, size_t branching_factor, uint32_t seed);
PySadDetector* pysad_detector_new_damp(size_t window_length, size_t history_size, size_t probationary_period);
PySadDetector* pysad_detector_new_sand(size_t subsequence_length, size_t centroid_length, size_t num_clusters, size_t batch_size, double alpha, double min_weight, uint32_t seed);
PySadDetector* pysad_detector_new_expose(size_t num_random_features, double gamma, double decay, uint32_t seed);
PySadDetector* pysad_detector_new_sdostream(size_t num_observers, size_t num_neighbors, double idle_fraction, double time_param, uint32_t seed);
PySadDetector* pysad_detector_new_loop(const double* initial_x, size_t n_initial, size_t num_features, size_t num_neighbors, double extent);
PySadDetector* pysad_detector_new_teda(void);
PySadDetector* pysad_detector_new_mstream(size_t num_hash_fns, size_t num_buckets, double alpha, size_t tick_size, bool log_transform, uint32_t seed);
PySadDetector* pysad_detector_new_incremental_lof(size_t num_neighbors, size_t window_size);
PySadDetector* pysad_detector_new_online_ocsvm(double nu, double learning_rate, double gamma, size_t window_size);
PySadDetector* pysad_detector_new_midas(size_t num_hash_fns, size_t num_buckets, size_t tick_size, uint32_t seed);
PySadDetector* pysad_detector_new_fluxev(size_t window_size, size_t period, size_t num_periods, size_t drift, size_t calibration_size, double alpha, double risk);
PySadDetector* pysad_detector_new_denstream(double decaying_factor, double epsilon, double beta, double mu, size_t init_samples, size_t stream_speed, size_t prune_interval);
PySadDetector* pysad_detector_new_kitnet(size_t max_size_ae, size_t fm_grace_period, size_t ad_grace_period, double lr, double hidden_ratio, uint32_t seed);
PySadDetector* pysad_detector_new_absad(size_t window_size, size_t num_neighbors, size_t num_references, double theta, double confidence);
PySadDetector* pysad_detector_new_dilof(size_t num_neighbors, size_t window_size, double threshold);
PySadDetector* pysad_detector_new_milof(size_t num_neighbors, size_t window_size, size_t num_summaries, uint32_t seed);
PySadDetector* pysad_detector_new_thresh_leap(size_t window_size, double max_radius, size_t num_neighbors, size_t calibration_size, double outlier_fraction);
PySadDetector* pysad_detector_new_nets(size_t window_size, double max_radius, size_t calibration_size, double outlier_fraction);
PySadDetector* pysad_detector_new_mcod(size_t window_size, double max_radius, size_t num_neighbors, size_t calibration_size, double outlier_fraction);
PySadDetector* pysad_detector_new_cpod(size_t window_size, double max_radius, size_t calibration_size, double outlier_fraction);
PySadDetector* pysad_detector_new_kelos(size_t window_size, double radius, size_t num_neighbors);
PySadDetector* pysad_detector_new_stare(size_t window_size, size_t slide_size, size_t num_neighbors, double cell_size, double skip_threshold);
PySadDetector* pysad_detector_new_anyout(size_t depth, bool use_density, size_t max_height, double decay, size_t snapshot_interval);
PySadDetector* pysad_detector_new_approx_storm(size_t window_size, double max_radius, size_t num_neighbors, double sample_fraction, size_t calibration_size, double outlier_fraction, uint32_t seed);
PySadDetector* pysad_detector_new_d3(size_t window_size, double sample_fraction, double max_radius, uint32_t seed);
PySadDetector* pysad_detector_new_online_kmeans(size_t num_clusters, size_t max_centers, uint32_t seed);
PySadDetector* pysad_detector_new_streaming_rhf(size_t window_size, size_t num_trees, size_t height, uint32_t seed);
PySadDetector* pysad_detector_new_rs_forest(size_t window_size, size_t num_trees, size_t max_depth, size_t node_size_limit, uint32_t seed);
PySadDetector* pysad_detector_new_memstream(size_t window_size, double beta, size_t num_neighbors, double gamma, double learning_rate, size_t num_epochs, uint32_t seed);
PySadDetector* pysad_detector_new_smart_sifter(size_t num_components, double discount, double alpha, uint32_t seed);
PySadDetector* pysad_detector_new_seasonal_esd(size_t period, size_t window_size, double max_anomalies, double alpha, uint8_t direction, bool robust, bool use_median);
PySadDetector* pysad_detector_new_htm(double min_val, double max_val, size_t probationary_period, bool likelihood, size_t num_columns, size_t num_cells_per_column, uint32_t seed);
PySadDetector* pysad_detector_new_inqmad(size_t input_shape, size_t dim_x, double sigma, size_t initial_size, double alpha, double beta, double learning_rate, uint32_t seed);
PySadDetector* pysad_detector_new_feedback_hst(const double* feature_mins, const double* feature_maxes, size_t dim, size_t window_size, size_t num_trees, size_t max_depth, size_t feedback_budget, double tau, bool random_work_space, bool check_kl_divergence, double kl_alpha, double replace_frac, uint32_t seed);
PySadDetector* pysad_detector_new_gnga(size_t k, int64_t max_age, size_t max_neurons, uint32_t seed);
PySadDetector* pysad_detector_new_idks(size_t input_shape, size_t window_size, size_t num_partitions, size_t num_samples, uint32_t seed);
PySadDetector* pysad_detector_new_matrix_profile(size_t window_length, size_t history_size);
PySadDetector* pysad_detector_new_pcb_isolation_forest(size_t num_trees, size_t window_size, size_t stat_size, double alpha, uint32_t seed);
PySadDetector* pysad_detector_new_oesnn_uad(size_t window_size, size_t num_input_neurons, size_t num_output_neurons, double sim, double mod_factor, double c, double xi, double epsilon, uint32_t seed);
PySadDetector* pysad_detector_new_sedanspot(size_t sample_size, size_t tick_size, size_t num_walks, double restart_prob, uint32_t seed);
PySadDetector* pysad_detector_new_change_finder(size_t order, double discount, size_t window_size, bool change_point);
PySadDetector* pysad_detector_new_streaming_autoregressive(size_t order, double discount);
PySadDetector* pysad_detector_new_spectral_residual(size_t window_size, size_t filter_size, size_t num_average_points, size_t num_estimated_points, size_t num_gradient_points);
PySadDetector* pysad_detector_new_local_polynomial(size_t window_size, size_t degree);
PySadDetector* pysad_detector_new_adems(int64_t num_components, int64_t sketch_size, bool has_threshold, double threshold);
PySadDetector* pysad_detector_new_frahst(double alpha, double energy_low, double energy_high, uint32_t seed);
PySadDetector* pysad_detector_new_relative_entropy(double min_val, double max_val, size_t num_bins, size_t window_size, size_t step, size_t c_th, double alpha);
PySadDetector* pysad_detector_new_holt_winters(size_t period, double alpha, double beta, double gamma, double delta, size_t window_size, size_t threshold);
PySadDetector* pysad_detector_new_cost_sensitive_stream(double cost_ratio, double learning_rate);
PySadDetector* pysad_detector_new_zero_shot_embedding(const double* anchors, size_t num_anchors, size_t embedding_dim, double temperature, bool normalize);

PySadPipelineBuilder* pysad_pipeline_builder_new(void);
void pysad_pipeline_builder_free(PySadPipelineBuilder* ptr);
int32_t pysad_pipeline_builder_push_standard_scaler(PySadPipelineBuilder* ptr);
int32_t pysad_pipeline_builder_push_min_max_scaler(PySadPipelineBuilder* ptr);
int32_t pysad_pipeline_builder_push_instance_standard_scaler(PySadPipelineBuilder* ptr);
int32_t pysad_pipeline_builder_push_instance_unit_norm_scaler(PySadPipelineBuilder* ptr, double pow);
int32_t pysad_pipeline_builder_push_shingle(PySadPipelineBuilder* ptr, size_t shingle_size);
int32_t pysad_pipeline_builder_push_seasonal_trend_decomposer(PySadPipelineBuilder* ptr, size_t season_length, size_t trend_window);
int32_t pysad_pipeline_builder_push_streamhash(PySadPipelineBuilder* ptr, size_t num_components, double density);
int32_t pysad_pipeline_builder_push_one_shot_stl(PySadPipelineBuilder* ptr, size_t period, double lam, size_t num_init_periods, size_t num_iterations, size_t shift_window, double shift_threshold);
int32_t pysad_pipeline_builder_set_detector(PySadPipelineBuilder* ptr, PySadDetector* det);
int32_t pysad_pipeline_builder_push_conformal(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_average_post(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_max_post(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_zscore_post(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_median_post(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_threshold_filter(PySadPipelineBuilder* ptr, double threshold);
int32_t pysad_pipeline_builder_push_quantile_filter(PySadPipelineBuilder* ptr, double q);
int32_t pysad_pipeline_builder_push_nonparametric_dynamic_threshold(PySadPipelineBuilder* ptr, size_t window_size, double span, double p, const double* z_values, size_t z_len);
int32_t pysad_pipeline_builder_push_gaussian_tail(PySadPipelineBuilder* ptr, size_t window_size, size_t short_window_size);
int32_t pysad_pipeline_builder_push_anomaly_likelihood(PySadPipelineBuilder* ptr, size_t learning_period, size_t num_estimation_samples, size_t window_size, size_t reestimation_period, size_t short_window_size);
int32_t pysad_pipeline_builder_push_spot(PySadPipelineBuilder* ptr, double q, size_t num_init, double level, size_t depth, size_t max_peaks);
int32_t pysad_pipeline_builder_push_conformal_tsfm(PySadPipelineBuilder* ptr, double alpha, double gamma, size_t window_size, const char* method, double momentum_bw, bool clip_alpha);
PySadPipeline* pysad_pipeline_builder_build(PySadPipelineBuilder* ptr);
void pysad_pipeline_free(PySadPipeline* ptr);
int32_t pysad_pipeline_fit_score_batch(PySadPipeline* ptr, const double* x, size_t n, size_t dim, double* out_scores);
int32_t pysad_pipeline_score_batch(PySadPipeline* ptr, const double* x, size_t n, size_t dim, double* out_scores);

/* Preprocessors, Drift Meters, Postprocessors, Calibrators, and Metrics C ABI */
typedef struct PySadPreprocessor PySadPreprocessor;
typedef struct PySadDriftMeter PySadDriftMeter;
typedef struct PySadPostprocessor PySadPostprocessor;
typedef struct PySadMetric PySadMetric;

PySadPreprocessor* pysad_preprocessor_new_standard_scaler(void);
PySadPreprocessor* pysad_preprocessor_new_min_max_scaler(void);
PySadPreprocessor* pysad_preprocessor_new_instance_standard_scaler(void);
PySadPreprocessor* pysad_preprocessor_new_instance_unit_norm_scaler(double pow);
PySadPreprocessor* pysad_preprocessor_new_shingle(size_t shingle_size);
PySadPreprocessor* pysad_preprocessor_new_seasonal_trend_decomposer(size_t season_length, size_t trend_window);
PySadPreprocessor* pysad_preprocessor_new_streamhash(size_t num_components, double density);
void pysad_preprocessor_free(PySadPreprocessor* ptr);
int32_t pysad_preprocessor_fit_transform_partial(PySadPreprocessor* ptr, const double* x, size_t dim, double* out, size_t out_cap, size_t* out_len);
int32_t pysad_preprocessor_transform_partial(PySadPreprocessor* ptr, const double* x, size_t dim, double* out, size_t out_cap, size_t* out_len);

PySadDriftMeter* pysad_drift_meter_new_adwin(double delta, size_t max_buckets);
PySadDriftMeter* pysad_drift_meter_new_ddm(double warning_level, double drift_level, size_t min_num_items);
PySadDriftMeter* pysad_drift_meter_new_eddm(double warning_threshold, double drift_threshold, size_t min_num_errors);
PySadDriftMeter* pysad_drift_meter_new_page_hinkley(double delta, double threshold, size_t min_instances);
void pysad_drift_meter_free(PySadDriftMeter* ptr);
int32_t pysad_drift_meter_update(PySadDriftMeter* ptr, double value, bool* out_drift_detected);
int32_t pysad_drift_meter_get(const PySadDriftMeter* ptr, double* out_val);
bool pysad_drift_meter_drift_detected(const PySadDriftMeter* ptr);

PySadPostprocessor* pysad_postprocessor_new_average(size_t window_size);
PySadPostprocessor* pysad_postprocessor_new_max(size_t window_size);
PySadPostprocessor* pysad_postprocessor_new_zscore(size_t window_size);
PySadPostprocessor* pysad_postprocessor_new_median(size_t window_size);
PySadPostprocessor* pysad_postprocessor_new_threshold_filter(double threshold);
PySadPostprocessor* pysad_postprocessor_new_quantile_filter(double q);
PySadPostprocessor* pysad_postprocessor_new_nonparametric_dynamic_threshold(size_t window_size, double span, double p, const double* z_values, size_t z_len);
PySadPostprocessor* pysad_postprocessor_new_gaussian_tail(size_t window_size, size_t short_window_size);
PySadPostprocessor* pysad_postprocessor_new_anomaly_likelihood(size_t learning_period, size_t num_estimation_samples, size_t window_size, size_t reestimation_period, size_t short_window_size);
PySadPostprocessor* pysad_postprocessor_new_spot(double q, size_t num_init, double level, size_t depth, size_t max_peaks);
PySadPostprocessor* pysad_postprocessor_new_conformal_tsfm(double alpha, double gamma, size_t window_size, const char* method, double momentum_bw, bool clip_alpha);
void pysad_postprocessor_free(PySadPostprocessor* ptr);
int32_t pysad_postprocessor_fit_transform_scalar(PySadPostprocessor* ptr, double score, double* out_score);
int32_t pysad_postprocessor_transform_scalar(const PySadPostprocessor* ptr, double score, double* out_score);

PySadMetric* pysad_metric_new_time_decayed_auroc(double decay_factor);
PySadMetric* pysad_metric_new_windowed_auroc(size_t window_size, bool ignore_nonempty_last);
void pysad_metric_free(PySadMetric* ptr);
int32_t pysad_metric_update(PySadMetric* ptr, int64_t y_true, double y_pred);
int32_t pysad_metric_update_batch(PySadMetric* ptr, const int64_t* y_true, const double* y_pred, size_t n);
int32_t pysad_metric_get(const PySadMetric* ptr, double* out_value);

#ifdef __cplusplus
}
#endif

#endif /* PYSAD_H */
