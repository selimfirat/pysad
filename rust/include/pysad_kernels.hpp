#ifndef PYSAD_KERNELS_HPP
#define PYSAD_KERNELS_HPP

#include "pysad_kernels.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace pysad {

namespace detail {

[[noreturn]] inline void throw_last_error(const char* fallback) {
    const char* msg = ::pysad_last_error();
    std::string text = (msg != nullptr && msg[0] != '\0') ? msg : fallback;
    ::pysad_clear_error();
    throw std::runtime_error(text);
}

inline void check_rc(int32_t rc, const char* fallback) {
    if (rc != 0) {
        throw_last_error(fallback);
    }
}

template <typename T>
inline T* check_ptr(T* ptr, const char* fallback) {
    if (ptr == nullptr) {
        throw_last_error(fallback);
    }
    return ptr;
}

}  // namespace detail

class Detector {
public:
    Detector() = default;
    explicit Detector(PySadDetector* raw) noexcept : handle_(raw) {}
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;
    Detector(Detector&&) noexcept = default;
    Detector& operator=(Detector&&) noexcept = default;

    static Detector loda(size_t num_bins = 10, size_t num_random_cuts = 100, size_t window_size = 256, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_loda(num_bins, num_random_cuts, window_size, seed), "Failed to create LODA"));
    }

    static Detector half_space_trees(std::span<const double> feature_mins, std::span<const double> feature_maxes, size_t num_trees = 25, size_t max_depth = 15, size_t window_size = 250, uint32_t seed = 0) {
        if (feature_mins.size() != feature_maxes.size()) {
            throw std::invalid_argument("feature_mins and feature_maxes size mismatch");
        }
        return Detector(detail::check_ptr(
            ::pysad_detector_new_hst(feature_mins.data(), feature_maxes.data(), feature_mins.size(), num_trees, max_depth, window_size, seed),
            "Failed to create HalfSpaceTrees"));
    }

    static Detector rrcf(size_t num_trees = 40, size_t shingle_size = 1, size_t tree_size = 256, double time_decay = 0.0, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_rrcf(num_trees, shingle_size, tree_size, time_decay, seed), "Failed to create RRCF"));
    }

    static Detector exact_storm(size_t window_size = 10000, double max_radius = -1.0, size_t calibration_size = 256, double outlier_fraction = 0.05) {
        return Detector(detail::check_ptr(::pysad_detector_new_exact_storm(window_size, max_radius, calibration_size, outlier_fraction), "Failed to create ExactStorm"));
    }

    static Detector pewma(double alpha = 0.99, double beta = 1.0, size_t training_period = 14) {
        return Detector(detail::check_ptr(::pysad_detector_new_pewma(alpha, beta, training_period), "Failed to create PEWMA"));
    }

    static Detector mad(size_t window_size = 500, double b = 1.4826, bool absolute = true) {
        return Detector(detail::check_ptr(::pysad_detector_new_mad(window_size, b, absolute), "Failed to create MAD"));
    }

    static Detector sad(size_t window_size = 500, bool use_median = false, bool absolute = true) {
        return Detector(detail::check_ptr(::pysad_detector_new_sad(window_size, use_median, absolute), "Failed to create SAD"));
    }

    static Detector xstream(size_t num_components = 100, size_t n_chains = 100, size_t depth = 15, size_t window_size = 256, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_xstream(num_components, n_chains, depth, window_size, seed), "Failed to create xStream"));
    }

    static Detector online_isolation_forest(size_t num_trees = 100, size_t max_leaf_samples = 32, size_t window_size = 2048, bool adaptive = true, double subsample = 1.0, size_t branching_factor = 2, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_oif(num_trees, max_leaf_samples, window_size, adaptive, subsample, branching_factor, seed), "Failed to create OnlineIsolationForest"));
    }

    static Detector damp(size_t window_length, size_t history_size = 10000, size_t probationary_period = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_damp(window_length, history_size, probationary_period), "Failed to create DAMP"));
    }

    static Detector expose(size_t num_random_features = 2000, double gamma = 1.0, double decay = -1.0, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_expose(num_random_features, gamma, decay, seed), "Failed to create EXPoSE"));
    }

    static Detector teda() {
        return Detector(detail::check_ptr(::pysad_detector_new_teda(), "Failed to create TEDA"));
    }

    static Detector mstream(size_t num_hash_fns = 2, size_t num_buckets = 1024, double alpha = 0.85, size_t tick_size = 1000, bool log_transform = false, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_mstream(num_hash_fns, num_buckets, alpha, tick_size, log_transform, seed), "Failed to create MStream"));
    }

    static Detector midas(size_t num_hash_fns = 2, size_t num_buckets = 1024, size_t tick_size = 1000, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_midas(num_hash_fns, num_buckets, tick_size, seed), "Failed to create MIDAS"));
    }

    void fit_partial(std::span<const double> x) {
        detail::check_rc(::pysad_detector_fit_partial(handle_.get(), x.data(), x.size()), "fit_partial failed");
    }

    [[nodiscard]] double score_partial(std::span<const double> x) const {
        double out = 0.0;
        detail::check_rc(::pysad_detector_score_partial(handle_.get(), x.data(), x.size(), &out), "score_partial failed");
        return out;
    }

    double fit_score_partial(std::span<const double> x) {
        double out = 0.0;
        detail::check_rc(::pysad_detector_fit_score_partial(handle_.get(), x.data(), x.size(), &out), "fit_score_partial failed");
        return out;
    }

    std::vector<double> fit_score_batch(std::span<const double> x, size_t n, size_t dim) {
        std::vector<double> out(n);
        detail::check_rc(::pysad_detector_fit_score_batch(handle_.get(), x.data(), n, dim, out.data()), "fit_score_batch failed");
        return out;
    }

    std::vector<double> fit_score_batch_f32(std::span<const float> x, size_t n, size_t dim) {
        std::vector<double> out(n);
        detail::check_rc(::pysad_detector_fit_score_batch_f32(handle_.get(), x.data(), n, dim, out.data()), "fit_score_batch_f32 failed");
        return out;
    }

    [[nodiscard]] std::vector<uint8_t> snapshot() const {
        size_t len = 0;
        uint8_t* raw = detail::check_ptr(::pysad_detector_to_bytes(handle_.get(), &len), "snapshot failed");
        std::vector<uint8_t> out(raw, raw + len);
        ::pysad_free_bytes(raw, len);
        return out;
    }

    [[nodiscard]] PySadDetector* release_raw() noexcept {
        return handle_.release();
    }

private:
    struct Deleter {
        void operator()(PySadDetector* p) const noexcept { ::pysad_detector_free(p); }
    };
    std::unique_ptr<PySadDetector, Deleter> handle_;
};

class Pipeline {
public:
    Pipeline() = default;
    explicit Pipeline(PySadPipeline* raw) noexcept : handle_(raw) {}

    std::vector<double> fit_score_batch(std::span<const double> x, size_t n, size_t dim) {
        std::vector<double> out(n);
        detail::check_rc(::pysad_pipeline_fit_score_batch(handle_.get(), x.data(), n, dim, out.data()), "pipeline fit_score_batch failed");
        return out;
    }

    std::vector<double> score_batch(std::span<const double> x, size_t n, size_t dim) {
        std::vector<double> out(n);
        detail::check_rc(::pysad_pipeline_score_batch(handle_.get(), x.data(), n, dim, out.data()), "pipeline score_batch failed");
        return out;
    }

private:
    struct Deleter {
        void operator()(PySadPipeline* p) const noexcept { ::pysad_pipeline_free(p); }
    };
    std::unique_ptr<PySadPipeline, Deleter> handle_;
};

class PipelineBuilder {
public:
    PipelineBuilder()
        : handle_(detail::check_ptr(::pysad_pipeline_builder_new(), "Failed to create PipelineBuilder")) {}

    PipelineBuilder& add_standard_scaler() {
        detail::check_rc(::pysad_pipeline_builder_push_standard_scaler(handle_.get()), "add_standard_scaler failed");
        return *this;
    }

    PipelineBuilder& add_one_shot_stl(size_t period = 24, double lam = 1.0, size_t num_init_periods = 4, size_t num_iterations = 8, size_t shift_window = 0, double shift_threshold = 0.0) {
        detail::check_rc(::pysad_pipeline_builder_push_one_shot_stl(handle_.get(), period, lam, num_init_periods, num_iterations, shift_window, shift_threshold), "add_one_shot_stl failed");
        return *this;
    }

    PipelineBuilder& set_detector(Detector&& det) {
        detail::check_rc(::pysad_pipeline_builder_set_detector(handle_.get(), det.release_raw()), "set_detector failed");
        return *this;
    }

    PipelineBuilder& add_conformal(size_t window_size = 256) {
        detail::check_rc(::pysad_pipeline_builder_push_conformal(handle_.get(), window_size), "add_conformal failed");
        return *this;
    }

    PipelineBuilder& add_average_post(size_t window_size = 0) {
        detail::check_rc(::pysad_pipeline_builder_push_average_post(handle_.get(), window_size), "add_average_post failed");
        return *this;
    }

    PipelineBuilder& add_max_post(size_t window_size = 0) {
        detail::check_rc(::pysad_pipeline_builder_push_max_post(handle_.get(), window_size), "add_max_post failed");
        return *this;
    }

    PipelineBuilder& add_zscore_post(size_t window_size = 0) {
        detail::check_rc(::pysad_pipeline_builder_push_zscore_post(handle_.get(), window_size), "add_zscore_post failed");
        return *this;
    }

    Pipeline build() {
        PySadPipeline* raw = detail::check_ptr(::pysad_pipeline_builder_build(handle_.release()), "pipeline build failed");
        return Pipeline(raw);
    }

private:
    struct Deleter {
        void operator()(PySadPipelineBuilder* p) const noexcept { ::pysad_pipeline_builder_free(p); }
    };
    std::unique_ptr<PySadPipelineBuilder, Deleter> handle_;
};

}  // namespace pysad

#endif  // PYSAD_KERNELS_HPP
