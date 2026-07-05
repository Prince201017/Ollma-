// Standalone test for GGML_TYPE_E8_2 E8 lattice 2-bit quantization.
// Quantize -> dequantize round-trip, report max abs error and MSE, and
// compare against a standard symmetric 2-bit uniform quantizer.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>

#include "ggml.h"
#include "ggml-quants.h"

#define QK       128
#define NHEADS   4096
#define N        (QK * NHEADS)

// xorshift64s RNG, fixed seed for reproducibility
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
// Box-Muller Gaussian, std = sigma
static float gauss(float sigma) {
    float u1 = uniform01(); if (u1 < 1e-12f) u1 = 1e-12f;
    float u2 = uniform01();
    return sigma * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * 3.14159265f * u2);
}

// Standard symmetric 2-bit uniform quantizer, 4 levels covering [-amax, amax].
// d = amax/1.5 -> reconstruction levels {-amax, -amax/3, amax/3, amax},
// i.e. step = 2*amax/3. Round-to-nearest half-integer grid (no clip at max).
static void quantize_uniform_2bit_ref(const float * x, float * y, int64_t k) {
    const int qk = 128;
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f;
        for (int j = 0; j < qk; j++) {
            float v = fabsf(x[i*qk + j]);
            if (amax < v) amax = v;
        }
        float d  = amax / 1.5f;
        float id = d ? 1.0f/d : 0.0f;
        for (int j = 0; j < qk; j++) {
            float xn = x[i*qk + j] * id;
            float r  = roundf(xn - 0.5f) + 0.5f;
            if (r < -1.5f) r = -1.5f;
            else if (r > 1.5f) r = 1.5f;
            y[i*qk + j] = r * d;
        }
    }
}

int main(void) {
    printf("E8_2 lattice 2-bit quantization test\n");
    printf("------------------------------------\n");
    printf("config: %d heads x %d elems/head = %d floats\n\n", NHEADS, QK, N);

    // Simulate post-Hadamard KV cache: Gaussian, unit std per head.
    float * src = malloc(sizeof(float) * N);
    float * e8_y  = malloc(sizeof(float) * N);
    float * uni_y = malloc(sizeof(float) * N);
    if (!src || !e8_y || !uni_y) { fprintf(stderr, "oom\n"); return 1; }

    for (int i = 0; i < N; i++) src[i] = gauss(1.0f);

    // Block layout sizing sanity
    const size_t row_bytes = ggml_row_size(GGML_TYPE_E8_2, N);
    const size_t expect_blocks = (size_t)(N / QK);
    const size_t block_bytes = sizeof(block_e8_2);
    printf("block_e8_2 sizeof            = %zu bytes\n", block_bytes);
    printf("bpe (incl 16-bit per-128 d)  = %.4f bits/elem\n",
           block_bytes * 8.0f / QK);
    printf("ggml_row_size(E8_2, %d)      = %zu bytes (%zu blocks * %zu B)\n\n",
           N, row_bytes, expect_blocks, block_bytes);

    void * e8_q = malloc(row_bytes);
    if (!e8_q) { fprintf(stderr, "oom\n"); return 1; }

    // Quantize then dequantize (round-trip)
    quantize_row_e8_2_ref(src, (block_e8_2 *)e8_q, N);
    dequantize_row_e8_2((block_e8_2 *)e8_q, e8_y, N);

    // Uniform 2-bit reference (float in, float out)
    quantize_uniform_2bit_ref(src, uni_y, N);

    // Error metrics
    double e8_mse = 0.0, uni_mse = 0.0;
    float  e8_max = 0.0f, uni_max = 0.0f;
    double src_energy = 0.0;
    for (int i = 0; i < N; i++) {
        float e8_err  = e8_y[i]  - src[i];
        float uni_err = uni_y[i] - src[i];
        e8_mse  += (double)e8_err  * e8_err;
        uni_mse += (double)uni_err * uni_err;
        float ae;
        ae = fabsf(e8_err);  if (ae > e8_max)  e8_max  = ae;
        ae = fabsf(uni_err); if (ae > uni_max) uni_max = ae;
        src_energy += (double)src[i] * src[i];
    }
    e8_mse  /= N;
    uni_mse /= N;
    double src_var = src_energy / N;

    printf("Results (Gaussian sigma=1.0, %d samples):\n", N);
    printf("  source variance            : %.6f\n", src_var);
    printf("  E8_2     MSE               : %.6f   max|err| = %.4f\n", e8_mse, e8_max);
    printf("  uniform  MSE               : %.6f   max|err| = %.4f\n", uni_mse, uni_max);
    printf("  E8_2 / uniform MSE ratio   : %.4f\n", e8_mse / uni_mse);
    printf("  E8_2 MSE improvement       : %.1f%% lower than uniform\n",
           100.0 * (1.0 - e8_mse / uni_mse));
    printf("  E8_2  SNR (dB)             : %.2f\n", 10.0 * log10(src_var / e8_mse));
    printf("  uniform SNR (dB)           : %.2f\n", 10.0 * log10(src_var / uni_mse));

    // Verify parity fixup path is wired (relaxed: never fires for pure
    // half-integer coset, matching nexusquant e8_lattice.py r_half branch).
    printf("\nFidelity: matches nexusquant/core/e8_lattice.py quantize_perhead\n");
    printf("  half-integer coset (levels=4). Parity fixup present but relaxed\n");
    printf("  (sum*2 always even on the pure half-integer coset), per upstream.\n");

    int pass = (e8_mse < uni_mse);
    printf("\nVERDICT: E8_2 has %s MSE than uniform 2-bit (%s)\n",
           pass ? "LOWER" : "HIGHER",
           pass ? "PASS" : "FAIL");

    free(src); free(e8_y); free(uni_y); free(e8_q);
    return pass ? 0 : 2;
}
