#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "pysad.h"

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "CHECK FAILED at line %d: %s (err=%s)\n",        \
                    __LINE__, #cond,                                         \
                    pysad_last_error() ? pysad_last_error() : "none");       \
            return 1;                                                        \
        }                                                                    \
    } while (0)

int main(void) {
    /* 1. Pipeline: OneShotSTL -> DAMP -> ConformalProbabilityCalibrator */
    PySadOneShotStl* stl = pysad_one_shot_stl_create(12, 1.0, 4, 8, 0, 5.0);
    PySadDamp* damp = pysad_damp_create(14, 200, 48);
    PySadConformal* conf = pysad_conformal_create(100);
    CHECK(stl != NULL && damp != NULL && conf != NULL);

    const size_t n = 160;
    double normal_prob_sum = 0.0;
    size_t normal_prob_cnt = 0;
    double spike_prob = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double y = 50.0 + 10.0 * sin(2.0 * 3.141592653589793 * (double)i / 12.0) +
                   0.5 * sin(2.0 * 3.141592653589793 * (double)i / 7.0);
        if (i == 135) {
            y += 25.0; /* Anomaly spike well after STL and DAMP warmups */
        }
        double residual = 0.0;
        double score = 0.0;
        double prob = 0.0;
        CHECK(pysad_one_shot_stl_fit_transform(stl, y, &residual) == 0);
        CHECK(pysad_damp_fit_score_partial(damp, residual, &score) == 0);
        CHECK(pysad_conformal_fit_transform_partial(conf, score, &prob) == 0);
        CHECK(prob >= 0.0 && prob <= 1.0);
        if (i >= 100 && i < 130) {
            normal_prob_sum += prob;
            normal_prob_cnt += 1;
        }
        if (i == 135) {
            spike_prob = prob;
        }
    }
    CHECK(spike_prob > normal_prob_sum / (double)normal_prob_cnt);

    /* Snapshot roundtrip on DAMP */
    size_t damp_len = 0;
    uint8_t* damp_bytes = pysad_damp_to_bytes(damp, &damp_len);
    CHECK(damp_bytes != NULL && damp_len > 26);
    PySadDamp* damp2 = pysad_damp_from_bytes(damp_bytes, damp_len);
    CHECK(damp2 != NULL);
    double s1 = 0.0, s2 = 0.0;
    CHECK(pysad_damp_score_partial(damp, 12.5, &s1) == 0);
    CHECK(pysad_damp_score_partial(damp2, 12.5, &s2) == 0);
    CHECK(fabs(s1 - s2) < 1e-12);
    pysad_free_bytes(damp_bytes, damp_len);
    pysad_damp_free(damp2);

    /* 2. Multivariate LODA + snapshot roundtrip */
    PySadLoda* loda = pysad_loda_create(10, 20, 64, 42);
    CHECK(loda != NULL);
    double pt[4] = {0.1, -0.2, 0.3, 0.0};
    double ls = 0.0;
    for (int i = 0; i < 40; ++i) {
        pt[0] = 0.05 * i;
        CHECK(pysad_loda_fit_score_partial(loda, pt, 4, &ls) == 0);
    }
    size_t loda_len = 0;
    uint8_t* loda_bytes = pysad_loda_to_bytes(loda, &loda_len);
    CHECK(loda_bytes != NULL);
    PySadLoda* loda2 = pysad_loda_from_bytes(loda_bytes, loda_len);
    CHECK(loda2 != NULL);
    double ls1 = 0.0, ls2 = 0.0;
    CHECK(pysad_loda_score_partial(loda, pt, 4, &ls1) == 0);
    CHECK(pysad_loda_score_partial(loda2, pt, 4, &ls2) == 0);
    CHECK(fabs(ls1 - ls2) < 1e-12);
    pysad_free_bytes(loda_bytes, loda_len);
    pysad_loda_free(loda2);

    /* 3. Univariate PEWMA + error handling verification */
    PySadPewma* pewma = pysad_pewma_create(0.99, 1.0, 14);
    CHECK(pewma != NULL);
    double ps = 0.0;
    for (int i = 0; i < 30; ++i) {
        CHECK(pysad_pewma_fit_score_partial(pewma, (i % 2 == 0) ? 1.0 : -1.0, &ps) == 0);
    }
    CHECK(pysad_pewma_score_partial(pewma, 20.0, &ps) == 0);
    CHECK(ps > 5.0);

    /* Corrupted snapshot triggers last_error and returns NULL */
    uint8_t bad[8] = {'B', 'A', 'D', '!', 0, 0, 0, 0};
    CHECK(pysad_pewma_from_bytes(bad, sizeof(bad)) == NULL);
    CHECK(pysad_last_error() != NULL);
    pysad_clear_error();
    CHECK(pysad_last_error() == NULL);

    pysad_pewma_free(pewma);
    pysad_loda_free(loda);
    pysad_conformal_free(conf);
    pysad_damp_free(damp);
    pysad_one_shot_stl_free(stl);

    printf("c_consumer OK: spike_prob=%.4f normal_avg=%.4f pewma_z=%.4f\n",
           spike_prob, normal_prob_sum / (double)normal_prob_cnt, ps);
    return 0;
}
