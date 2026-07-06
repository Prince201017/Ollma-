// Standalone test for ggml_vec_dot_e8_2_q8_0.
//
// Two metrics:
//   correctness : vec_dot(E8_2(x), Q8_0(y)) vs dot(dequant_e8(x), dequant_q8(y))
//                 isolates the vec_dot math; must be tiny.
//   quant loss  : vec_dot(...) vs pure-float dot(x, y); inherent to 2-bit.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "quants.h"

#define NBLOCKS 32
#define N       (NBLOCKS * 128) // 4096
#define QK8     32
#define NTRIALS 200

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t next_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static float uniform01(void) {
    return (next_u64() >> 11) * (1.0f / 9007199254740992.0f);
}
static float gauss(float sigma) {
    float u1 = uniform01(); if (u1 < 1e-12f) u1 = 1e-12f;
    float u2 = uniform01();
    return sigma * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}

int main(void) {
    ggml_cpu_init();

    float * x  = malloc(sizeof(float) * N);
    float * y  = malloc(sizeof(float) * N);
    float * dx = malloc(sizeof(float) * N); // dequantized e8_2
    float * dy = malloc(sizeof(float) * N); // dequantized q8_0
    if (!x || !y || !dx || !dy) { fprintf(stderr, "alloc fail\n"); return 1; }

    const size_t xb_sz = ggml_row_size(GGML_TYPE_E8_2, N);
    const size_t yb_sz = ggml_row_size(GGML_TYPE_Q8_0, N);
    void * xb = malloc(xb_sz);
    void * yb = malloc(yb_sz);
    if (!xb || !yb) { fprintf(stderr, "alloc fail\n"); return 1; }

    double sum_corr = 0.0, sum_corr_w = 0.0; // |dotq-dotref|/|dotref|, weighted
    double sum_loss = 0.0, sum_loss_w = 0.0; // |dotq-dotf|/|dotf|, weighted
    int    n_corr = 0, n_loss = 0;
    double worst_corr = 0.0;

    for (int t = 0; t < NTRIALS; t++) {
        for (int i = 0; i < N; i++) {
            x[i] = gauss(1.0f);
            y[i] = gauss(1.0f);
        }

        double dotf = 0.0;
        for (int i = 0; i < N; i++) dotf += (double)x[i] * (double)y[i];

        quantize_row_e8_2_ref(x, xb, N);
        quantize_row_q8_0_ref(y, yb, N);

        dequantize_row_e8_2(xb, dx, N);
        dequantize_row_q8_0(yb, dy, N);

        double dotr = 0.0; // dequant reference
        for (int i = 0; i < N; i++) dotr += (double)dx[i] * (double)dy[i];

        float dotq = 0.0f;
        ggml_vec_dot_e8_2_q8_0(N, &dotq, 0, xb, 0, yb, 0, 1);

        // correctness: vec_dot vs dequant reference (weighted by |dotref|)
        if (fabs(dotr) > 1e-6) {
            double rc = fabs((double)dotq - dotr) / fabs(dotr);
            sum_corr += rc * fabs(dotr);
            sum_corr_w += fabs(dotr);
            if (rc > worst_corr) worst_corr = rc;
            n_corr++;
        }
        // quant loss: vec_dot vs pure float
        if (fabs(dotf) > 1e-6) {
            double rl = fabs((double)dotq - dotf) / fabs(dotf);
            sum_loss += rl * fabs(dotf);
            sum_loss_w += fabs(dotf);
            n_loss++;
        }
    }

    double mean_corr = sum_corr_w > 0 ? sum_corr / sum_corr_w : 0.0;
    double mean_loss = sum_loss_w > 0 ? sum_loss / sum_loss_w : 0.0;

    printf("ggml_vec_dot_e8_2_q8_0 test (N=%d, %d trials, Gaussian std=1)\n", N, NTRIALS);
    printf("  correctness (vec_dot vs dequant ref) :\n");
    printf("     weighted-mean rel err = %.4f%%\n", 100.0 * mean_corr);
    printf("     worst       rel err   = %.4f%%\n", 100.0 * worst_corr);
    printf("  quant loss   (vec_dot vs pure float)  :\n");
    printf("     weighted-mean rel err = %.4f%%\n", 100.0 * mean_loss);
    printf("  verdict: vec_dot math %s (< 1%% vs dequant ref)\n",
           mean_corr < 0.01 ? "PASS" : "FAIL");

    free(x); free(y); free(dx); free(dy); free(xb); free(yb);
    return mean_corr < 0.01 ? 0 : 2;
}
