#include "pysad.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

int main() {
    // 1. Unified RAII TEDA detector + f32 batch + PSAD snapshot
    auto teda = pysad::Detector::teda();
    std::vector<float> f32_pts(64 * 4, 0.0f);
    for (size_t i = 0; i < 64; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            f32_pts[i * 4 + j] = static_cast<float>((i % 3) * 0.1 - 0.1);
        }
    }
    f32_pts[63 * 4 + 0] = 20.0f;
    auto teda_scores = teda.fit_score_batch_f32(f32_pts, 64, 4);
    CHECK(teda_scores.size() == 64, "TEDA f32 output size");
    CHECK(teda_scores.back() > 10.0, "TEDA detects f32 spike");

    auto snap = teda.snapshot();
    CHECK(snap.size() > 26 && snap[0] == 'P' && snap[1] == 'S' && snap[2] == 'A' && snap[3] == 'D',
          "PSAD snapshot header valid");

    // 2. Fused C++20 PipelineBuilder: StandardScaler | ExactStorm | Conformal
    std::vector<double> mv(120 * 3, 0.0);
    for (size_t i = 0; i < 120; ++i) {
        mv[i * 3 + 0] = (i % 4) * 0.05;
        mv[i * 3 + 1] = ((i + 1) % 4) * 0.05;
        mv[i * 3 + 2] = ((i + 2) % 4) * 0.05;
    }
    mv[119 * 3 + 0] = 15.0;
    mv[119 * 3 + 1] = -15.0;

    auto pipe = pysad::PipelineBuilder{}
                    .add_standard_scaler()
                    .set_detector(pysad::Detector::exact_storm(64, 1.0, 32, 0.05))
                    .add_conformal(64)
                    .build();

    auto probs = pipe.fit_score_batch(mv, 120, 3);
    CHECK(probs.size() == 120, "Pipeline output size");
    CHECK(probs.back() > 0.9, "Pipeline flags multivariate spike");

    // 3. Typed C++20 detector subclasses + Track-4 detectors
    pysad::LODA loda(8, 12, 32, 42);
    pysad::FluxEV fluxev(4, 12, 3, 1, 16, 0.2, 1e-4);
    pysad::DenStream denstream(0.05, 1.5, 0.5, 3.0, 12, 1, 0);
    pysad::KitNet kitnet(2, 12, 16, 0.1, 0.75, 42);
    pysad::ABSAD absad(20, 6, 4, 0.4, 0.99);
    pysad::DILOF dilof(4, 16, 1.5);
    pysad::MiLOF milof(4, 16, 3, 42);
    pysad::ThreshLEAP thresh_leap(32, -1.0, 4, 16, 0.05);
    pysad::NETS nets(32, -1.0, 16, 0.05);
    pysad::MCOD mcod(32, -1.0, 4, 16, 0.05);
    pysad::CPOD cpod(32, -1.0, 16, 0.05);
    pysad::KELOS kelos(32, 0.5, 4);
    pysad::STARE stare(20, 4, 2, 0.5, 0.1);
    pysad::AnyOut anyout(0, false, 8, 0.001, 100);
    pysad::ApproxStorm approx_storm(40, -1.0, 4, 0.1, 16, 0.05, 42);
    pysad::D3 d3(32, 0.1, 0.5, 42);
    pysad::OnlineKMeans online_kmeans(2, 8, 42);

    std::vector<double> pt(4, 0.0);
    double s_loda = 0.0, s_milof = 0.0, s_flux = 0.0;
    double s_mcod = 0.0, s_anyout = 0.0, s_okm = 0.0;
    for (size_t i = 0; i < 40; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            pt[j] = ((i % 5) * 0.05) + static_cast<double>(j) * 0.01;
        }
        if (i == 39) {
            pt[0] = 12.0;
        }
        s_loda = loda.fit_score_partial(pt);
        (void)denstream.fit_score_partial(pt);
        (void)kitnet.fit_score_partial(pt);
        (void)absad.fit_score_partial(pt);
        (void)dilof.fit_score_partial(pt);
        s_milof = milof.fit_score_partial(pt);
        (void)thresh_leap.fit_score_partial(pt);
        (void)nets.fit_score_partial(pt);
        s_mcod = mcod.fit_score_partial(pt);
        (void)cpod.fit_score_partial(pt);
        (void)kelos.fit_score_partial(pt);
        (void)stare.fit_score_partial(pt);
        s_anyout = anyout.fit_score_partial(pt);
        (void)approx_storm.fit_score_partial(pt);
        (void)d3.fit_score_partial(pt);
        s_okm = online_kmeans.fit_score_partial(pt);
        double uv = (i == 39) ? 25.0 : static_cast<double>(i % 4) * 0.2;
        s_flux = fluxev.fit_score_partial(std::span<const double>(&uv, 1));
    }
    CHECK(std::isfinite(s_loda) && s_milof > 1.0 && std::isfinite(s_flux) &&
              std::isfinite(s_mcod) && std::isfinite(s_anyout) && std::isfinite(s_okm),
          "Typed C++20 subclasses valid");

    // 4. DriftMeter, Postprocessor, and Metric RAII wrappers
    auto adwin = pysad::DriftMeter::adwin(0.01, 5);
    auto ph = pysad::DriftMeter::page_hinkley(0.0, 15.0, 10);
    bool ph_drift = false;
    for (int i = 0; i < 40; ++i) {
        double v = (i < 25) ? 0.0 : 10.0;
        (void)adwin.update(v);
        if (ph.update(v)) {
            ph_drift = true;
        }
    }
    CHECK(adwin.get() > 1.0 && ph_drift, "DriftMeter detects distribution shift");

    auto zpost = pysad::Postprocessor::zscore(32);
    for (int i = 0; i < 20; ++i) {
        (void)zpost.fit_transform_scalar((i % 2 == 0) ? 0.1 : -0.1);
    }
    double z_hi = zpost.fit_transform_scalar(5.0);
    CHECK(z_hi > 5.0, "ZScorePostprocessor flags elevated score");

    // 5. Wave F preprocessors, postprocessors, calibrators, and fused pipeline
    auto mm = pysad::Preprocessor::min_max_scaler();
    auto sh = pysad::Preprocessor::shingle(2);
    auto sp = pysad::Preprocessor::streamhash(2, 1.0 / 3.0);
    auto mm_out = mm.fit_transform_partial(std::span<const double>{pt.data(), 3});
    auto sh_out = sh.fit_transform_partial(std::span<const double>{pt.data(), 3});
    auto sp_out = sp.fit_transform_partial(std::span<const double>{pt.data(), 3});
    CHECK(mm_out.size() == 3 && sh_out.size() == 6 && sp_out.size() == 2, "Wave F preprocessors output sizes");

    auto med = pysad::Postprocessor::median(8);
    auto thr = pysad::Postprocessor::threshold_filter(0.5);
    auto qf = pysad::Postprocessor::quantile_filter(0.9);
    auto ndt = pysad::Postprocessor::nonparametric_dynamic_threshold(16, 4.0, 0.13);
    auto gt = pysad::Postprocessor::gaussian_tail(16, 3);
    auto al = pysad::Postprocessor::anomaly_likelihood(4, 4, 12, 4, 3);
    auto spot = pysad::Postprocessor::spot(0.01, 10, 0.95, 0, 20);
    auto ctsfm = pysad::Postprocessor::conformal_tsfm(0.1, 0.05, 16, "simple", 0.95, true);
    CHECK(std::isfinite(med.fit_transform_scalar(0.6)) &&
              thr.fit_transform_scalar(0.8) == 1.0 &&
              std::isfinite(qf.fit_transform_scalar(0.6)) &&
              std::isfinite(ndt.fit_transform_scalar(0.6)) &&
              std::isfinite(gt.fit_transform_scalar(0.6)) &&
              std::isfinite(al.fit_transform_scalar(0.6)) &&
              std::isfinite(spot.fit_transform_scalar(0.6)) &&
              std::isfinite(ctsfm.fit_transform_scalar(0.6)),
          "Wave F postprocessors and calibrators valid");

    auto pipe_f = pysad::PipelineBuilder{}
                      .add_min_max_scaler()
                      .set_detector(pysad::Detector::exact_storm(64, 1.0, 32, 0.05))
                      .add_quantile_filter(0.9)
                      .build();
    auto pipe_f_out = pipe_f.fit_score_batch(mv, 120, 3);
    CHECK(pipe_f_out.size() == 120 && std::isfinite(pipe_f_out.back()), "Wave F fused pipeline valid");

    auto td_auc = pysad::Metric::time_decayed_auroc(0.95);
    auto win_auc = pysad::Metric::windowed_auroc(6, true);
    std::vector<int64_t> y_true{0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1};
    std::vector<double> y_pred{0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.1, 0.2, 0.2, 0.8, 0.9, 0.95};
    td_auc.update_batch(y_true, y_pred);
    win_auc.update_batch(y_true, y_pred);
    CHECK(td_auc.get() > 0.99 && win_auc.get() > 0.99, "AUROC metrics exact");

    std::printf("cpp_consumer OK: teda_spike=%.2f pipe_spike=%.4f milof_spike=%.2f auc=%.3f snap_bytes=%zu\n",
                teda_scores.back(), probs.back(), s_milof, win_auc.get(), snap.size());
    return 0;
}
