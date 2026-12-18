#ifndef PYSAD_HPP
#define PYSAD_HPP

#include "pysad.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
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

    static Detector stream_km(size_t num_clusters = 5, size_t coreset_size = 200, size_t num_iterations = 10, size_t n_max = 1000000, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_stream_km(num_clusters, coreset_size, num_iterations, n_max, seed), "Failed to create StreamKMPlusPlus"));
    }

    static Detector knn_cad(size_t probationary_period = 150) {
        return Detector(detail::check_ptr(::pysad_detector_new_knn_cad(probationary_period), "Failed to create KNNCAD"));
    }

    static Detector rs_hash(std::span<const double> feature_mins, std::span<const double> feature_maxes, double decay = 0.015, size_t num_components = 100, size_t num_hash = 1, size_t hash_range = 10000, uint32_t seed = 0) {
        if (feature_mins.size() != feature_maxes.size()) {
            throw std::invalid_argument("feature_mins and feature_maxes size mismatch");
        }
        return Detector(detail::check_ptr(
            ::pysad_detector_new_rs_hash(feature_mins.data(), feature_maxes.data(), feature_mins.size(), decay, num_components, num_hash, hash_range, seed),
            "Failed to create RSHash"));
    }

    static Detector sand(size_t subsequence_length = 10, size_t centroid_length = 20, size_t num_clusters = 6, size_t batch_size = 50, double alpha = 0.25, double min_weight = 0.0, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_sand(subsequence_length, centroid_length, num_clusters, batch_size, alpha, min_weight, seed), "Failed to create SAND"));
    }

    static Detector sdostream(size_t num_observers = 100, size_t num_neighbors = 6, double idle_fraction = 0.3, double time_param = 250.0, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_sdostream(num_observers, num_neighbors, idle_fraction, time_param, seed), "Failed to create SDOstream"));
    }

    static Detector loop(std::span<const double> initial_x, size_t n_initial, size_t num_features, size_t num_neighbors = 10, double extent = 3.0) {
        if (initial_x.size() != n_initial * num_features) {
            throw std::invalid_argument("initial_x size mismatch");
        }
        return Detector(detail::check_ptr(::pysad_detector_new_loop(initial_x.data(), n_initial, num_features, num_neighbors, extent), "Failed to create LocalOutlierProbability"));
    }

    static Detector incremental_lof(size_t num_neighbors = 10, size_t window_size = 1000) {
        return Detector(detail::check_ptr(::pysad_detector_new_incremental_lof(num_neighbors, window_size), "Failed to create IncrementalLOF"));
    }

    static Detector online_ocsvm(double nu = 0.5, double learning_rate = 0.01, double gamma = -1.0, size_t window_size = 1000) {
        return Detector(detail::check_ptr(::pysad_detector_new_online_ocsvm(nu, learning_rate, gamma, window_size), "Failed to create OnlineOneClassSVM"));
    }

    static Detector fluxev(size_t window_size = 20, size_t period = 0, size_t num_periods = 3, size_t drift = 2, size_t calibration_size = 200, double alpha = 0.2, double risk = 1e-4) {
        return Detector(detail::check_ptr(::pysad_detector_new_fluxev(window_size, period, num_periods, drift, calibration_size, alpha, risk), "Failed to create FluxEV"));
    }

    static Detector denstream(double decaying_factor = 0.05, double epsilon = 1.5, double beta = 0.5, double mu = 3.0, size_t init_samples = 50, size_t stream_speed = 1, size_t prune_interval = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_denstream(decaying_factor, epsilon, beta, mu, init_samples, stream_speed, prune_interval), "Failed to create DenStream"));
    }

    static Detector kitnet(size_t max_size_ae = 10, size_t fm_grace_period = 100, size_t ad_grace_period = 1000, double lr = 0.1, double hidden_ratio = 0.75, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_kitnet(max_size_ae, fm_grace_period, ad_grace_period, lr, hidden_ratio, seed), "Failed to create KitNet"));
    }

    static Detector absad(size_t window_size = 750, size_t num_neighbors = 100, size_t num_references = 100, double theta = 0.4, double confidence = 0.99) {
        return Detector(detail::check_ptr(::pysad_detector_new_absad(window_size, num_neighbors, num_references, theta, confidence), "Failed to create ABSAD"));
    }

    static Detector dilof(size_t num_neighbors = 8, size_t window_size = 400, double threshold = 1.5) {
        return Detector(detail::check_ptr(::pysad_detector_new_dilof(num_neighbors, window_size, threshold), "Failed to create DILOF"));
    }

    static Detector milof(size_t num_neighbors = 10, size_t window_size = 1000, size_t num_summaries = 10, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_milof(num_neighbors, window_size, num_summaries, seed), "Failed to create MiLOF"));
    }

    static Detector thresh_leap(size_t window_size = 10000, double max_radius = -1.0, size_t num_neighbors = 50, size_t calibration_size = 256, double outlier_fraction = 0.05) {
        return Detector(detail::check_ptr(::pysad_detector_new_thresh_leap(window_size, max_radius, num_neighbors, calibration_size, outlier_fraction), "Failed to create ThreshLEAP"));
    }

    static Detector nets(size_t window_size = 10000, double max_radius = -1.0, size_t calibration_size = 256, double outlier_fraction = 0.05) {
        return Detector(detail::check_ptr(::pysad_detector_new_nets(window_size, max_radius, calibration_size, outlier_fraction), "Failed to create NETS"));
    }

    static Detector mcod(size_t window_size = 10000, double max_radius = -1.0, size_t num_neighbors = 10, size_t calibration_size = 256, double outlier_fraction = 0.05) {
        return Detector(detail::check_ptr(::pysad_detector_new_mcod(window_size, max_radius, num_neighbors, calibration_size, outlier_fraction), "Failed to create MCOD"));
    }

    static Detector cpod(size_t window_size = 10000, double max_radius = -1.0, size_t calibration_size = 256, double outlier_fraction = 0.05) {
        return Detector(detail::check_ptr(::pysad_detector_new_cpod(window_size, max_radius, calibration_size, outlier_fraction), "Failed to create CPOD"));
    }

    static Detector kelos(size_t window_size = 1000, double radius = 0.5, size_t num_neighbors = 100) {
        return Detector(detail::check_ptr(::pysad_detector_new_kelos(window_size, radius, num_neighbors), "Failed to create KELOS"));
    }

    static Detector stare(size_t window_size = 1000, size_t slide_size = 50, size_t num_neighbors = 10, double cell_size = 0.1, double skip_threshold = 0.1) {
        return Detector(detail::check_ptr(::pysad_detector_new_stare(window_size, slide_size, num_neighbors, cell_size, skip_threshold), "Failed to create STARE"));
    }

    static Detector anyout(size_t depth = 0, bool use_density = false, size_t max_height = 8, double decay = 0.001, size_t snapshot_interval = 1000) {
        return Detector(detail::check_ptr(::pysad_detector_new_anyout(depth, use_density, max_height, decay, snapshot_interval), "Failed to create AnyOut"));
    }

    static Detector approx_storm(size_t window_size = 10000, double max_radius = -1.0, size_t num_neighbors = 50, double sample_fraction = 0.05, size_t calibration_size = 256, double outlier_fraction = 0.05, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_approx_storm(window_size, max_radius, num_neighbors, sample_fraction, calibration_size, outlier_fraction, seed), "Failed to create ApproxStorm"));
    }

    static Detector d3(size_t window_size = 10000, double sample_fraction = 0.05, double max_radius = 0.01, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_d3(window_size, sample_fraction, max_radius, seed), "Failed to create D3"));
    }

    static Detector online_kmeans(size_t num_clusters = 10, size_t max_centers = 100, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_online_kmeans(num_clusters, max_centers, seed), "Failed to create OnlineKMeans"));
    }

    static Detector streaming_rhf(size_t window_size = 50, size_t num_trees = 50, size_t height = 5, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_streaming_rhf(window_size, num_trees, height, seed), "Failed to create StreamingRHF"));
    }

    static Detector rs_forest(size_t window_size = 512, size_t num_trees = 30, size_t max_depth = 15, size_t node_size_limit = 10, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_rs_forest(window_size, num_trees, max_depth, node_size_limit, seed), "Failed to create RSForest"));
    }

    static Detector memstream(size_t window_size = 64, double beta = 0.1, size_t num_neighbors = 1, double gamma = 0.0, double learning_rate = 0.01, size_t num_epochs = 5000, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_memstream(window_size, beta, num_neighbors, gamma, learning_rate, num_epochs, seed), "Failed to create MemStream"));
    }

    static Detector smart_sifter(size_t num_components = 2, double discount = 0.01, double alpha = 2.0, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_smart_sifter(num_components, discount, alpha, seed), "Failed to create SmartSifter"));
    }

    static Detector seasonal_esd(size_t period = 12, size_t window_size = 100, double max_anomalies = 0.1, double alpha = 0.05, uint8_t direction = 0, bool robust = true, bool use_median = false) {
        return Detector(detail::check_ptr(::pysad_detector_new_seasonal_esd(period, window_size, max_anomalies, alpha, direction, robust, use_median), "Failed to create SeasonalESD"));
    }

    static Detector htm(double min_val, double max_val, size_t probationary_period = 750, bool likelihood = true, size_t num_columns = 2048, size_t num_cells_per_column = 32, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_htm(min_val, max_val, probationary_period, likelihood, num_columns, num_cells_per_column, seed), "Failed to create HTM"));
    }

    static Detector inqmad(size_t input_shape, size_t dim_x = 2000, double sigma = 1.0, size_t initial_size = 500, double alpha = 0.01, double beta = 0.1, double learning_rate = 1e-3, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_inqmad(input_shape, dim_x, sigma, initial_size, alpha, beta, learning_rate, seed), "Failed to create Inqmad"));
    }

    static Detector feedback_hst(std::span<const double> feature_mins, std::span<const double> feature_maxes, size_t window_size = 250, size_t num_trees = 25, size_t max_depth = 15, size_t feedback_budget = 30, double tau = 0.05, bool random_work_space = true, bool check_kl_divergence = true, double kl_alpha = 0.05, double replace_frac = 0.2, uint32_t seed = 0) {
        if (feature_mins.size() != feature_maxes.size()) {
            throw std::invalid_argument("feature_mins and feature_maxes size mismatch");
        }
        return Detector(detail::check_ptr(::pysad_detector_new_feedback_hst(feature_mins.data(), feature_maxes.data(), feature_mins.size(), window_size, num_trees, max_depth, feedback_budget, tau, random_work_space, check_kl_divergence, kl_alpha, replace_frac, seed), "Failed to create FeedbackHST"));
    }

    static Detector gnga(size_t k = 10, int64_t max_age = 10, size_t max_neurons = 100, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_gnga(k, max_age, max_neurons, seed), "Failed to create GNGA"));
    }

    static Detector idks(size_t input_shape, size_t window_size = 100, size_t num_partitions = 50, size_t num_samples = 4, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_idks(input_shape, window_size, num_partitions, num_samples, seed), "Failed to create IDKS"));
    }

    static Detector matrix_profile(size_t window_length, size_t history_size = 1000) {
        return Detector(detail::check_ptr(::pysad_detector_new_matrix_profile(window_length, history_size), "Failed to create MatrixProfile"));
    }

    static Detector pcb_isolation_forest(size_t num_trees = 100, size_t window_size = 200, size_t stat_size = 30, double alpha = 0.01, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_pcb_isolation_forest(num_trees, window_size, stat_size, alpha, seed), "Failed to create PCBIsolationForest"));
    }

    static Detector oesnn_uad(size_t window_size = 100, size_t num_input_neurons = 10, size_t num_output_neurons = 50, double sim = 0.17, double mod_factor = 0.6, double c = 0.6, double xi = 0.9, double epsilon = 4.0, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_oesnn_uad(window_size, num_input_neurons, num_output_neurons, sim, mod_factor, c, xi, epsilon, seed), "Failed to create OeSNNUAD"));
    }

    static Detector sedanspot(size_t sample_size = 50, size_t tick_size = 1, size_t num_walks = 10, double restart_prob = 0.15, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_sedanspot(sample_size, tick_size, num_walks, restart_prob, seed), "Failed to create SedanSpot"));
    }

    static Detector change_finder(size_t order = 1, double discount = 0.01, size_t window_size = 5, bool change_point = true) {
        return Detector(detail::check_ptr(::pysad_detector_new_change_finder(order, discount, window_size, change_point), "Failed to create ChangeFinder"));
    }

    static Detector streaming_autoregressive(size_t order = 1, double discount = 0.01) {
        return Detector(detail::check_ptr(::pysad_detector_new_streaming_autoregressive(order, discount), "Failed to create StreamingAutoregressiveDetector"));
    }

    static Detector spectral_residual(size_t window_size = 64, size_t filter_size = 3, size_t num_average_points = 21, size_t num_estimated_points = 5, size_t num_gradient_points = 5) {
        return Detector(detail::check_ptr(::pysad_detector_new_spectral_residual(window_size, filter_size, num_average_points, num_estimated_points, num_gradient_points), "Failed to create SpectralResidual"));
    }

    static Detector local_polynomial(size_t window_size = 50, size_t degree = 1) {
        return Detector(detail::check_ptr(::pysad_detector_new_local_polynomial(window_size, degree), "Failed to create LocalPolynomialDetector"));
    }

    static Detector adems(int64_t num_components = -1, int64_t sketch_size = -1, std::optional<double> threshold = std::nullopt) {
        return Detector(detail::check_ptr(::pysad_detector_new_adems(num_components, sketch_size, threshold.has_value(), threshold.value_or(0.0)), "Failed to create ADeMS"));
    }

    static Detector frahst(double alpha = 0.96, double energy_low = 0.96, double energy_high = 0.98, uint32_t seed = 0) {
        return Detector(detail::check_ptr(::pysad_detector_new_frahst(alpha, energy_low, energy_high, seed), "Failed to create FRAHST"));
    }

    static Detector relative_entropy(double min_val, double max_val, size_t num_bins = 5, size_t window_size = 52, size_t step = 1, size_t c_th = 1, double alpha = 0.01) {
        return Detector(detail::check_ptr(::pysad_detector_new_relative_entropy(min_val, max_val, num_bins, window_size, step, c_th, alpha), "Failed to create RelativeEntropy"));
    }

    static Detector holt_winters(size_t period, double alpha = 0.1, double beta = 0.0035, double gamma = 0.1, double delta = 2.0, size_t window_size = 9, size_t threshold = 7) {
        return Detector(detail::check_ptr(::pysad_detector_new_holt_winters(period, alpha, beta, gamma, delta, window_size, threshold), "Failed to create HoltWinters"));
    }

    static Detector cost_sensitive_stream(double cost_ratio = 1000.0, double learning_rate = 0.01) {
        return Detector(detail::check_ptr(::pysad_detector_new_cost_sensitive_stream(cost_ratio, learning_rate), "Failed to create CostSensitiveStreamModel"));
    }

    static Detector zero_shot_embedding(std::span<const double> anchors, size_t num_anchors, size_t embedding_dim, double temperature = 1.0, bool normalize = true) {
        return Detector(detail::check_ptr(::pysad_detector_new_zero_shot_embedding(anchors.data(), num_anchors, embedding_dim, temperature, normalize), "Failed to create ZeroShotEmbeddingDetector"));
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

    PipelineBuilder& add_min_max_scaler() {
        detail::check_rc(::pysad_pipeline_builder_push_min_max_scaler(handle_.get()), "add_min_max_scaler failed");
        return *this;
    }

    PipelineBuilder& add_instance_standard_scaler() {
        detail::check_rc(::pysad_pipeline_builder_push_instance_standard_scaler(handle_.get()), "add_instance_standard_scaler failed");
        return *this;
    }

    PipelineBuilder& add_instance_unit_norm_scaler(double pow = 2.0) {
        detail::check_rc(::pysad_pipeline_builder_push_instance_unit_norm_scaler(handle_.get(), pow), "add_instance_unit_norm_scaler failed");
        return *this;
    }

    PipelineBuilder& add_shingle(size_t shingle_size) {
        detail::check_rc(::pysad_pipeline_builder_push_shingle(handle_.get(), shingle_size), "add_shingle failed");
        return *this;
    }

    PipelineBuilder& add_seasonal_trend_decomposer(size_t season_length, size_t trend_window = 0) {
        detail::check_rc(::pysad_pipeline_builder_push_seasonal_trend_decomposer(handle_.get(), season_length, trend_window), "add_seasonal_trend_decomposer failed");
        return *this;
    }

    PipelineBuilder& add_streamhash(size_t num_components, double density = 1.0 / 3.0) {
        detail::check_rc(::pysad_pipeline_builder_push_streamhash(handle_.get(), num_components, density), "add_streamhash failed");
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

    PipelineBuilder& add_median_post(size_t window_size = 0) {
        detail::check_rc(::pysad_pipeline_builder_push_median_post(handle_.get(), window_size), "add_median_post failed");
        return *this;
    }

    PipelineBuilder& add_threshold_filter(double threshold) {
        detail::check_rc(::pysad_pipeline_builder_push_threshold_filter(handle_.get(), threshold), "add_threshold_filter failed");
        return *this;
    }

    PipelineBuilder& add_quantile_filter(double q = 0.95) {
        detail::check_rc(::pysad_pipeline_builder_push_quantile_filter(handle_.get(), q), "add_quantile_filter failed");
        return *this;
    }

    PipelineBuilder& add_nonparametric_dynamic_threshold(size_t window_size = 2100, double span = 105.0, double p = 0.13, std::span<const double> z_values = {}) {
        detail::check_rc(::pysad_pipeline_builder_push_nonparametric_dynamic_threshold(handle_.get(), window_size, span, p, z_values.empty() ? nullptr : z_values.data(), z_values.size()), "add_nonparametric_dynamic_threshold failed");
        return *this;
    }

    PipelineBuilder& add_gaussian_tail(size_t window_size = 8000, size_t short_window_size = 10) {
        detail::check_rc(::pysad_pipeline_builder_push_gaussian_tail(handle_.get(), window_size, short_window_size), "add_gaussian_tail failed");
        return *this;
    }

    PipelineBuilder& add_anomaly_likelihood(size_t learning_period = 288, size_t num_estimation_samples = 100, size_t window_size = 8640, size_t reestimation_period = 100, size_t short_window_size = 10) {
        detail::check_rc(::pysad_pipeline_builder_push_anomaly_likelihood(handle_.get(), learning_period, num_estimation_samples, window_size, reestimation_period, short_window_size), "add_anomaly_likelihood failed");
        return *this;
    }

    PipelineBuilder& add_spot(double q = 0.0001, size_t num_init = 1000, double level = 0.98, size_t depth = 0, size_t max_peaks = 1000) {
        detail::check_rc(::pysad_pipeline_builder_push_spot(handle_.get(), q, num_init, level, depth, max_peaks), "add_spot failed");
        return *this;
    }

    PipelineBuilder& add_conformal_tsfm(double alpha, double gamma, size_t window_size = 500, const char* method = "simple", double momentum_bw = 0.95, bool clip_alpha = true) {
        detail::check_rc(::pysad_pipeline_builder_push_conformal_tsfm(handle_.get(), alpha, gamma, window_size, method, momentum_bw, clip_alpha), "add_conformal_tsfm failed");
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

// Typed C++20 Detector Subclasses
class LODA : public Detector {
public:
    explicit LODA(size_t num_bins = 10, size_t num_random_cuts = 100, size_t window_size = 256, uint32_t seed = 0)
        : Detector(Detector::loda(num_bins, num_random_cuts, window_size, seed)) {}
};

class HalfSpaceTrees : public Detector {
public:
    HalfSpaceTrees(std::span<const double> feature_mins, std::span<const double> feature_maxes, size_t num_trees = 25, size_t max_depth = 15, size_t window_size = 250, uint32_t seed = 0)
        : Detector(Detector::half_space_trees(feature_mins, feature_maxes, num_trees, max_depth, window_size, seed)) {}
};

class RRCF : public Detector {
public:
    explicit RRCF(size_t num_trees = 40, size_t shingle_size = 1, size_t tree_size = 256, double time_decay = 0.0, uint32_t seed = 0)
        : Detector(Detector::rrcf(num_trees, shingle_size, tree_size, time_decay, seed)) {}
};

class ExactStorm : public Detector {
public:
    explicit ExactStorm(size_t window_size = 10000, double max_radius = -1.0, size_t calibration_size = 256, double outlier_fraction = 0.05)
        : Detector(Detector::exact_storm(window_size, max_radius, calibration_size, outlier_fraction)) {}
};

class PEWMA : public Detector {
public:
    explicit PEWMA(double alpha = 0.99, double beta = 1.0, size_t training_period = 14)
        : Detector(Detector::pewma(alpha, beta, training_period)) {}
};

class MAD : public Detector {
public:
    explicit MAD(size_t window_size = 500, double b = 1.4826, bool absolute = true)
        : Detector(Detector::mad(window_size, b, absolute)) {}
};

class SAD : public Detector {
public:
    explicit SAD(size_t window_size = 500, bool use_median = false, bool absolute = true)
        : Detector(Detector::sad(window_size, use_median, absolute)) {}
};

class TEDA : public Detector {
public:
    TEDA() : Detector(Detector::teda()) {}
};

class DAMP : public Detector {
public:
    explicit DAMP(size_t window_length, size_t history_size = 10000, size_t probationary_period = 0)
        : Detector(Detector::damp(window_length, history_size, probationary_period)) {}
};

class EXPoSE : public Detector {
public:
    explicit EXPoSE(size_t num_random_features = 2000, double gamma = 1.0, double decay = -1.0, uint32_t seed = 0)
        : Detector(Detector::expose(num_random_features, gamma, decay, seed)) {}
};

class XStream : public Detector {
public:
    explicit XStream(size_t num_components = 100, size_t n_chains = 100, size_t depth = 15, size_t window_size = 256, uint32_t seed = 0)
        : Detector(Detector::xstream(num_components, n_chains, depth, window_size, seed)) {}
};

class OnlineIsolationForest : public Detector {
public:
    explicit OnlineIsolationForest(size_t num_trees = 100, size_t max_leaf_samples = 32, size_t window_size = 2048, bool adaptive = true, double subsample = 1.0, size_t branching_factor = 2, uint32_t seed = 0)
        : Detector(Detector::online_isolation_forest(num_trees, max_leaf_samples, window_size, adaptive, subsample, branching_factor, seed)) {}
};

class FluxEV : public Detector {
public:
    explicit FluxEV(size_t window_size = 20, size_t period = 0, size_t num_periods = 3, size_t drift = 2, size_t calibration_size = 200, double alpha = 0.2, double risk = 1e-4)
        : Detector(Detector::fluxev(window_size, period, num_periods, drift, calibration_size, alpha, risk)) {}
};

class DenStream : public Detector {
public:
    explicit DenStream(double decaying_factor = 0.05, double epsilon = 1.5, double beta = 0.5, double mu = 3.0, size_t init_samples = 50, size_t stream_speed = 1, size_t prune_interval = 0)
        : Detector(Detector::denstream(decaying_factor, epsilon, beta, mu, init_samples, stream_speed, prune_interval)) {}
};

class KitNet : public Detector {
public:
    explicit KitNet(size_t max_size_ae = 10, size_t fm_grace_period = 100, size_t ad_grace_period = 1000, double lr = 0.1, double hidden_ratio = 0.75, uint32_t seed = 0)
        : Detector(Detector::kitnet(max_size_ae, fm_grace_period, ad_grace_period, lr, hidden_ratio, seed)) {}
};

class ABSAD : public Detector {
public:
    explicit ABSAD(size_t window_size = 750, size_t num_neighbors = 100, size_t num_references = 100, double theta = 0.4, double confidence = 0.99)
        : Detector(Detector::absad(window_size, num_neighbors, num_references, theta, confidence)) {}
};

class DILOF : public Detector {
public:
    explicit DILOF(size_t num_neighbors = 8, size_t window_size = 400, double threshold = 1.5)
        : Detector(Detector::dilof(num_neighbors, window_size, threshold)) {}
};

class MiLOF : public Detector {
public:
    explicit MiLOF(size_t num_neighbors = 10, size_t window_size = 1000, size_t num_summaries = 10, uint32_t seed = 0)
        : Detector(Detector::milof(num_neighbors, window_size, num_summaries, seed)) {}
};

class ThreshLEAP : public Detector {
public:
    explicit ThreshLEAP(size_t window_size = 10000, double max_radius = -1.0, size_t num_neighbors = 50, size_t calibration_size = 256, double outlier_fraction = 0.05)
        : Detector(Detector::thresh_leap(window_size, max_radius, num_neighbors, calibration_size, outlier_fraction)) {}
};

class NETS : public Detector {
public:
    explicit NETS(size_t window_size = 10000, double max_radius = -1.0, size_t calibration_size = 256, double outlier_fraction = 0.05)
        : Detector(Detector::nets(window_size, max_radius, calibration_size, outlier_fraction)) {}
};

class MCOD : public Detector {
public:
    explicit MCOD(size_t window_size = 10000, double max_radius = -1.0, size_t num_neighbors = 10, size_t calibration_size = 256, double outlier_fraction = 0.05)
        : Detector(Detector::mcod(window_size, max_radius, num_neighbors, calibration_size, outlier_fraction)) {}
};

class CPOD : public Detector {
public:
    explicit CPOD(size_t window_size = 10000, double max_radius = -1.0, size_t calibration_size = 256, double outlier_fraction = 0.05)
        : Detector(Detector::cpod(window_size, max_radius, calibration_size, outlier_fraction)) {}
};

class KELOS : public Detector {
public:
    explicit KELOS(size_t window_size = 1000, double radius = 0.5, size_t num_neighbors = 100)
        : Detector(Detector::kelos(window_size, radius, num_neighbors)) {}
};

class STARE : public Detector {
public:
    explicit STARE(size_t window_size = 1000, size_t slide_size = 50, size_t num_neighbors = 10, double cell_size = 0.1, double skip_threshold = 0.1)
        : Detector(Detector::stare(window_size, slide_size, num_neighbors, cell_size, skip_threshold)) {}
};

class AnyOut : public Detector {
public:
    explicit AnyOut(size_t depth = 0, bool use_density = false, size_t max_height = 8, double decay = 0.001, size_t snapshot_interval = 1000)
        : Detector(Detector::anyout(depth, use_density, max_height, decay, snapshot_interval)) {}
};

class ApproxStorm : public Detector {
public:
    explicit ApproxStorm(size_t window_size = 10000, double max_radius = -1.0, size_t num_neighbors = 50, double sample_fraction = 0.05, size_t calibration_size = 256, double outlier_fraction = 0.05, uint32_t seed = 0)
        : Detector(Detector::approx_storm(window_size, max_radius, num_neighbors, sample_fraction, calibration_size, outlier_fraction, seed)) {}
};

class D3 : public Detector {
public:
    explicit D3(size_t window_size = 10000, double sample_fraction = 0.05, double max_radius = 0.01, uint32_t seed = 0)
        : Detector(Detector::d3(window_size, sample_fraction, max_radius, seed)) {}
};

class OnlineKMeans : public Detector {
public:
    explicit OnlineKMeans(size_t num_clusters = 10, size_t max_centers = 100, uint32_t seed = 0)
        : Detector(Detector::online_kmeans(num_clusters, max_centers, seed)) {}
};

class StreamingRHF : public Detector {
public:
    explicit StreamingRHF(size_t window_size = 50, size_t num_trees = 50, size_t height = 5, uint32_t seed = 0)
        : Detector(Detector::streaming_rhf(window_size, num_trees, height, seed)) {}
};

class RSForest : public Detector {
public:
    explicit RSForest(size_t window_size = 512, size_t num_trees = 30, size_t max_depth = 15, size_t node_size_limit = 10, uint32_t seed = 0)
        : Detector(Detector::rs_forest(window_size, num_trees, max_depth, node_size_limit, seed)) {}
};

class HTM : public Detector {
public:
    HTM(double min_val, double max_val, size_t probationary_period = 750, bool likelihood = true, size_t num_columns = 2048, size_t num_cells_per_column = 32, uint32_t seed = 0)
        : Detector(Detector::htm(min_val, max_val, probationary_period, likelihood, num_columns, num_cells_per_column, seed)) {}
};

class Inqmad : public Detector {
public:
    explicit Inqmad(size_t input_shape, size_t dim_x = 2000, double sigma = 1.0, size_t initial_size = 500, double alpha = 0.01, double beta = 0.1, double learning_rate = 1e-3, uint32_t seed = 0)
        : Detector(Detector::inqmad(input_shape, dim_x, sigma, initial_size, alpha, beta, learning_rate, seed)) {}
};

class FeedbackHST : public Detector {
public:
    FeedbackHST(std::span<const double> feature_mins, std::span<const double> feature_maxes, size_t window_size = 250, size_t num_trees = 25, size_t max_depth = 15, size_t feedback_budget = 30, double tau = 0.05, bool random_work_space = true, bool check_kl_divergence = true, double kl_alpha = 0.05, double replace_frac = 0.2, uint32_t seed = 0)
        : Detector(Detector::feedback_hst(feature_mins, feature_maxes, window_size, num_trees, max_depth, feedback_budget, tau, random_work_space, check_kl_divergence, kl_alpha, replace_frac, seed)) {}
};

class GNGA : public Detector {
public:
    explicit GNGA(size_t k = 10, int64_t max_age = 10, size_t max_neurons = 100, uint32_t seed = 0)
        : Detector(Detector::gnga(k, max_age, max_neurons, seed)) {}
};

class IDKS : public Detector {
public:
    explicit IDKS(size_t input_shape, size_t window_size = 100, size_t num_partitions = 50, size_t num_samples = 4, uint32_t seed = 0)
        : Detector(Detector::idks(input_shape, window_size, num_partitions, num_samples, seed)) {}
};

class MatrixProfile : public Detector {
public:
    explicit MatrixProfile(size_t window_length, size_t history_size = 1000)
        : Detector(Detector::matrix_profile(window_length, history_size)) {}
};

class PCBIsolationForest : public Detector {
public:
    explicit PCBIsolationForest(size_t num_trees = 100, size_t window_size = 200, size_t stat_size = 30, double alpha = 0.01, uint32_t seed = 0)
        : Detector(Detector::pcb_isolation_forest(num_trees, window_size, stat_size, alpha, seed)) {}
};

class OeSNNUAD : public Detector {
public:
    explicit OeSNNUAD(size_t window_size = 100, size_t num_input_neurons = 10, size_t num_output_neurons = 50, double sim = 0.17, double mod_factor = 0.6, double c = 0.6, double xi = 0.9, double epsilon = 4.0, uint32_t seed = 0)
        : Detector(Detector::oesnn_uad(window_size, num_input_neurons, num_output_neurons, sim, mod_factor, c, xi, epsilon, seed)) {}
};

class SedanSpot : public Detector {
public:
    explicit SedanSpot(size_t sample_size = 50, size_t tick_size = 1, size_t num_walks = 10, double restart_prob = 0.15, uint32_t seed = 0)
        : Detector(Detector::sedanspot(sample_size, tick_size, num_walks, restart_prob, seed)) {}
};

class ChangeFinder : public Detector {
public:
    explicit ChangeFinder(size_t order = 1, double discount = 0.01, size_t window_size = 5, bool change_point = true)
        : Detector(Detector::change_finder(order, discount, window_size, change_point)) {}
};

class StreamingAutoregressiveDetector : public Detector {
public:
    explicit StreamingAutoregressiveDetector(size_t order = 1, double discount = 0.01)
        : Detector(Detector::streaming_autoregressive(order, discount)) {}
};

class SpectralResidual : public Detector {
public:
    explicit SpectralResidual(size_t window_size = 64, size_t filter_size = 3, size_t num_average_points = 21, size_t num_estimated_points = 5, size_t num_gradient_points = 5)
        : Detector(Detector::spectral_residual(window_size, filter_size, num_average_points, num_estimated_points, num_gradient_points)) {}
};

class LocalPolynomialDetector : public Detector {
public:
    explicit LocalPolynomialDetector(size_t window_size = 50, size_t degree = 1)
        : Detector(Detector::local_polynomial(window_size, degree)) {}
};

class ADeMS : public Detector {
public:
    explicit ADeMS(int64_t num_components = -1, int64_t sketch_size = -1, std::optional<double> threshold = std::nullopt)
        : Detector(Detector::adems(num_components, sketch_size, threshold)) {}
};

class FRAHST : public Detector {
public:
    explicit FRAHST(double alpha = 0.96, double energy_low = 0.96, double energy_high = 0.98, uint32_t seed = 0)
        : Detector(Detector::frahst(alpha, energy_low, energy_high, seed)) {}
};

class RelativeEntropy : public Detector {
public:
    RelativeEntropy(double min_val, double max_val, size_t num_bins = 5, size_t window_size = 52, size_t step = 1, size_t c_th = 1, double alpha = 0.01)
        : Detector(Detector::relative_entropy(min_val, max_val, num_bins, window_size, step, c_th, alpha)) {}
};

class HoltWinters : public Detector {
public:
    explicit HoltWinters(size_t period, double alpha = 0.1, double beta = 0.0035, double gamma = 0.1, double delta = 2.0, size_t window_size = 9, size_t threshold = 7)
        : Detector(Detector::holt_winters(period, alpha, beta, gamma, delta, window_size, threshold)) {}
};

class CostSensitiveStreamModel : public Detector {
public:
    explicit CostSensitiveStreamModel(double cost_ratio = 1000.0, double learning_rate = 0.01)
        : Detector(Detector::cost_sensitive_stream(cost_ratio, learning_rate)) {}
};

class ZeroShotEmbeddingDetector : public Detector {
public:
    ZeroShotEmbeddingDetector(std::span<const double> anchors, size_t num_anchors, size_t embedding_dim, double temperature = 1.0, bool normalize = true)
        : Detector(Detector::zero_shot_embedding(anchors, num_anchors, embedding_dim, temperature, normalize)) {}
};

// Preprocessors, Drift Meters, Postprocessors, Calibrators, and Metrics RAII wrappers
class Preprocessor {
public:
    Preprocessor() = default;
    explicit Preprocessor(PySadPreprocessor* raw, size_t out_multiplier = 1, size_t fixed_out = 0) noexcept
        : handle_(raw), out_multiplier_(out_multiplier), fixed_out_(fixed_out) {}
    Preprocessor(const Preprocessor&) = delete;
    Preprocessor& operator=(const Preprocessor&) = delete;
    Preprocessor(Preprocessor&&) noexcept = default;
    Preprocessor& operator=(Preprocessor&&) noexcept = default;

    static Preprocessor standard_scaler() {
        return Preprocessor(detail::check_ptr(::pysad_preprocessor_new_standard_scaler(), "Failed to create StandardScaler"));
    }

    static Preprocessor min_max_scaler() {
        return Preprocessor(detail::check_ptr(::pysad_preprocessor_new_min_max_scaler(), "Failed to create MinMaxScaler"));
    }

    static Preprocessor instance_standard_scaler() {
        return Preprocessor(detail::check_ptr(::pysad_preprocessor_new_instance_standard_scaler(), "Failed to create InstanceStandardScaler"));
    }

    static Preprocessor instance_unit_norm_scaler(double pow = 2.0) {
        return Preprocessor(detail::check_ptr(::pysad_preprocessor_new_instance_unit_norm_scaler(pow), "Failed to create InstanceUnitNormScaler"));
    }

    static Preprocessor shingle(size_t shingle_size) {
        return Preprocessor(detail::check_ptr(::pysad_preprocessor_new_shingle(shingle_size), "Failed to create ShingleTransformer"), shingle_size, 0);
    }

    static Preprocessor seasonal_trend_decomposer(size_t season_length, size_t trend_window = 0) {
        return Preprocessor(detail::check_ptr(::pysad_preprocessor_new_seasonal_trend_decomposer(season_length, trend_window), "Failed to create SeasonalTrendDecomposer"));
    }

    static Preprocessor streamhash(size_t num_components, double density = 1.0 / 3.0) {
        return Preprocessor(detail::check_ptr(::pysad_preprocessor_new_streamhash(num_components, density), "Failed to create StreamhashProjector"), 1, num_components);
    }

    std::vector<double> fit_transform_partial(std::span<const double> x, size_t max_out_dim = 0) {
        const size_t cap = max_out_dim > 0 ? max_out_dim : (fixed_out_ > 0 ? fixed_out_ : x.size() * out_multiplier_);
        std::vector<double> out(cap);
        size_t out_len = 0;
        detail::check_rc(::pysad_preprocessor_fit_transform_partial(handle_.get(), x.data(), x.size(), out.data(), out.size(), &out_len), "preprocessor fit_transform_partial failed");
        out.resize(out_len);
        return out;
    }

    std::vector<double> transform_partial(std::span<const double> x, size_t max_out_dim = 0) const {
        const size_t cap = max_out_dim > 0 ? max_out_dim : (fixed_out_ > 0 ? fixed_out_ : x.size() * out_multiplier_);
        std::vector<double> out(cap);
        size_t out_len = 0;
        detail::check_rc(::pysad_preprocessor_transform_partial(handle_.get(), x.data(), x.size(), out.data(), out.size(), &out_len), "preprocessor transform_partial failed");
        out.resize(out_len);
        return out;
    }

private:
    struct Deleter {
        void operator()(PySadPreprocessor* p) const noexcept { ::pysad_preprocessor_free(p); }
    };
    std::unique_ptr<PySadPreprocessor, Deleter> handle_;
    size_t out_multiplier_ = 1;
    size_t fixed_out_ = 0;
};

class DriftMeter {
public:
    DriftMeter() = default;
    explicit DriftMeter(PySadDriftMeter* raw) noexcept : handle_(raw) {}
    DriftMeter(const DriftMeter&) = delete;
    DriftMeter& operator=(const DriftMeter&) = delete;
    DriftMeter(DriftMeter&&) noexcept = default;
    DriftMeter& operator=(DriftMeter&&) noexcept = default;

    static DriftMeter adwin(double delta = 0.002, size_t max_buckets = 5) {
        return DriftMeter(detail::check_ptr(::pysad_drift_meter_new_adwin(delta, max_buckets), "Failed to create ADWIN"));
    }

    static DriftMeter ddm(double warning_level = 2.0, double drift_level = 3.0, size_t min_num_items = 30) {
        return DriftMeter(detail::check_ptr(::pysad_drift_meter_new_ddm(warning_level, drift_level, min_num_items), "Failed to create DDM"));
    }

    static DriftMeter eddm(double warning_threshold = 0.95, double drift_threshold = 0.9, size_t min_num_errors = 30) {
        return DriftMeter(detail::check_ptr(::pysad_drift_meter_new_eddm(warning_threshold, drift_threshold, min_num_errors), "Failed to create EDDM"));
    }

    static DriftMeter page_hinkley(double delta = 0.0, double threshold = 50.0, size_t min_instances = 30) {
        return DriftMeter(detail::check_ptr(::pysad_drift_meter_new_page_hinkley(delta, threshold, min_instances), "Failed to create PageHinkley"));
    }

    bool update(double value) {
        bool drift = false;
        detail::check_rc(::pysad_drift_meter_update(handle_.get(), value, &drift), "drift_meter update failed");
        return drift;
    }

    [[nodiscard]] double get() const {
        double val = 0.0;
        detail::check_rc(::pysad_drift_meter_get(handle_.get(), &val), "drift_meter get failed");
        return val;
    }

    [[nodiscard]] bool drift_detected() const noexcept {
        return ::pysad_drift_meter_drift_detected(handle_.get());
    }

private:
    struct Deleter {
        void operator()(PySadDriftMeter* p) const noexcept { ::pysad_drift_meter_free(p); }
    };
    std::unique_ptr<PySadDriftMeter, Deleter> handle_;
};

class Postprocessor {
public:
    Postprocessor() = default;
    explicit Postprocessor(PySadPostprocessor* raw) noexcept : handle_(raw) {}
    Postprocessor(const Postprocessor&) = delete;
    Postprocessor& operator=(const Postprocessor&) = delete;
    Postprocessor(Postprocessor&&) noexcept = default;
    Postprocessor& operator=(Postprocessor&&) noexcept = default;

    static Postprocessor average(size_t window_size = 0) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_average(window_size), "Failed to create AveragePostprocessor"));
    }

    static Postprocessor max(size_t window_size = 0) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_max(window_size), "Failed to create MaxPostprocessor"));
    }

    static Postprocessor zscore(size_t window_size = 0) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_zscore(window_size), "Failed to create ZScorePostprocessor"));
    }

    static Postprocessor median(size_t window_size = 0) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_median(window_size), "Failed to create MedianPostprocessor"));
    }

    static Postprocessor threshold_filter(double threshold) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_threshold_filter(threshold), "Failed to create ThresholdFilter"));
    }

    static Postprocessor quantile_filter(double q = 0.95) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_quantile_filter(q), "Failed to create QuantileFilter"));
    }

    static Postprocessor nonparametric_dynamic_threshold(size_t window_size = 2100, double span = 105.0, double p = 0.13, std::span<const double> z_values = {}) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_nonparametric_dynamic_threshold(window_size, span, p, z_values.empty() ? nullptr : z_values.data(), z_values.size()), "Failed to create NonparametricDynamicThresholdPostprocessor"));
    }

    static Postprocessor gaussian_tail(size_t window_size = 8000, size_t short_window_size = 10) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_gaussian_tail(window_size, short_window_size), "Failed to create GaussianTailProbabilityCalibrator"));
    }

    static Postprocessor anomaly_likelihood(size_t learning_period = 288, size_t num_estimation_samples = 100, size_t window_size = 8640, size_t reestimation_period = 100, size_t short_window_size = 10) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_anomaly_likelihood(learning_period, num_estimation_samples, window_size, reestimation_period, short_window_size), "Failed to create AnomalyLikelihoodProbabilityCalibrator"));
    }

    static Postprocessor spot(double q = 0.0001, size_t num_init = 1000, double level = 0.98, size_t depth = 0, size_t max_peaks = 1000) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_spot(q, num_init, level, depth, max_peaks), "Failed to create SPOTProbabilityCalibrator"));
    }

    static Postprocessor conformal_tsfm(double alpha, double gamma, size_t window_size = 500, const char* method = "simple", double momentum_bw = 0.95, bool clip_alpha = true) {
        return Postprocessor(detail::check_ptr(::pysad_postprocessor_new_conformal_tsfm(alpha, gamma, window_size, method, momentum_bw, clip_alpha), "Failed to create ConformalTSFMCalibrator"));
    }

    double fit_transform_scalar(double score) {
        double out = 0.0;
        detail::check_rc(::pysad_postprocessor_fit_transform_scalar(handle_.get(), score, &out), "postprocessor fit_transform_scalar failed");
        return out;
    }

    [[nodiscard]] double transform_scalar(double score) const {
        double out = 0.0;
        detail::check_rc(::pysad_postprocessor_transform_scalar(handle_.get(), score, &out), "postprocessor transform_scalar failed");
        return out;
    }

private:
    struct Deleter {
        void operator()(PySadPostprocessor* p) const noexcept { ::pysad_postprocessor_free(p); }
    };
    std::unique_ptr<PySadPostprocessor, Deleter> handle_;
};

class Metric {
public:
    Metric() = default;
    explicit Metric(PySadMetric* raw) noexcept : handle_(raw) {}
    Metric(const Metric&) = delete;
    Metric& operator=(const Metric&) = delete;
    Metric(Metric&&) noexcept = default;
    Metric& operator=(Metric&&) noexcept = default;

    static Metric time_decayed_auroc(double decay_factor = 0.99) {
        return Metric(detail::check_ptr(::pysad_metric_new_time_decayed_auroc(decay_factor), "Failed to create TimeDecayedAUROC"));
    }

    static Metric windowed_auroc(size_t window_size = 100, bool ignore_nonempty_last = false) {
        return Metric(detail::check_ptr(::pysad_metric_new_windowed_auroc(window_size, ignore_nonempty_last), "Failed to create WindowedAUROC"));
    }

    void update(int64_t y_true, double y_pred) {
        detail::check_rc(::pysad_metric_update(handle_.get(), y_true, y_pred), "metric update failed");
    }

    void update_batch(std::span<const int64_t> y_true, std::span<const double> y_pred) {
        if (y_true.size() != y_pred.size()) {
            throw std::invalid_argument("y_true and y_pred size mismatch");
        }
        detail::check_rc(::pysad_metric_update_batch(handle_.get(), y_true.data(), y_pred.data(), y_true.size()), "metric update_batch failed");
    }

    [[nodiscard]] double get() const {
        double val = 0.0;
        detail::check_rc(::pysad_metric_get(handle_.get(), &val), "metric get failed");
        return val;
    }

private:
    struct Deleter {
        void operator()(PySadMetric* p) const noexcept { ::pysad_metric_free(p); }
    };
    std::unique_ptr<PySadMetric, Deleter> handle_;
};

}  // namespace pysad

#endif  // PYSAD_HPP
