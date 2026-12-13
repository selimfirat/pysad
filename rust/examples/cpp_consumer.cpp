#include "pysad_kernels.hpp"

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

    std::printf("cpp_consumer OK: teda_spike=%.2f pipe_spike=%.4f snap_bytes=%zu\n",
                teda_scores.back(), probs.back(), snap.size());
    return 0;
}
