#ifndef PYSAD_KERNELS_H
#define PYSAD_KERNELS_H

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

PySadPipelineBuilder* pysad_pipeline_builder_new(void);
void pysad_pipeline_builder_free(PySadPipelineBuilder* ptr);
int32_t pysad_pipeline_builder_push_standard_scaler(PySadPipelineBuilder* ptr);
int32_t pysad_pipeline_builder_push_one_shot_stl(PySadPipelineBuilder* ptr, size_t period, double lam, size_t num_init_periods, size_t num_iterations, size_t shift_window, double shift_threshold);
int32_t pysad_pipeline_builder_set_detector(PySadPipelineBuilder* ptr, PySadDetector* det);
int32_t pysad_pipeline_builder_push_conformal(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_average_post(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_max_post(PySadPipelineBuilder* ptr, size_t window_size);
int32_t pysad_pipeline_builder_push_zscore_post(PySadPipelineBuilder* ptr, size_t window_size);
PySadPipeline* pysad_pipeline_builder_build(PySadPipelineBuilder* ptr);
void pysad_pipeline_free(PySadPipeline* ptr);
int32_t pysad_pipeline_fit_score_batch(PySadPipeline* ptr, const double* x, size_t n, size_t dim, double* out_scores);
int32_t pysad_pipeline_score_batch(PySadPipeline* ptr, const double* x, size_t n, size_t dim, double* out_scores);

#ifdef __cplusplus
}
#endif

#endif /* PYSAD_KERNELS_H */
