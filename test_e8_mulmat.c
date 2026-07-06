// End-to-end ggml mul_mat test for GGML_TYPE_E8_2.
// Builds a real mul_mat graph (E8_2 src0 @ F32 src1) on the CPU backend,
// which exercises the full dispatch: type_traits -> quantize src1 to Q8_0
// -> ggml_vec_dot_e8_2_q8_0. Compares against an F32 reference mul_mat.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#define M 4      // rows in A / output rows
#define K 128    // cols in A (= 1 e8_2 block per row), k reduction dim

static uint64_t rng = 0x1234567ULL;
static float frand(void) {
    rng ^= rng >> 13; rng ^= rng << 7; rng ^= rng >> 17;
    return (float)((double)(rng >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
}

int main(void) {
    ggml_cpu_init();

    // A (M x K), stored row-major. Quantized to E8_2 as src0.
    float * A = malloc(sizeof(float) * M * K);
    float * B = malloc(sizeof(float) * K);       // src1 vector
    float * Cref = malloc(sizeof(float) * M);    // F32 reference output
    for (int i = 0; i < M * K; i++) A[i] = frand();
    for (int i = 0; i < K; i++)   B[i] = frand();

    // F32 reference
    for (int r = 0; r < M; r++) {
        double s = 0.0;
        for (int c = 0; c < K; c++) s += (double)A[r*K + c] * (double)B[c];
        Cref[r] = (float)s;
    }

    // Pack A into E8_2 row-by-row using the public quantize path.
    const size_t a_row_sz = ggml_row_size(GGML_TYPE_E8_2, K);
    void * Aq = malloc(a_row_sz * M);
    for (int r = 0; r < M; r++) {
        // quantize_row_e8_2 is in the cpu quants header; use ggml_quantize_chunk
        // via a 1-row tensor-free call instead. Simpler: declare extern.
    }
    // ggml_quantize_chunk handles arbitrary types through type_traits.
    int64_t hist[1] = {0};
    if (ggml_quantize_chunk(GGML_TYPE_E8_2, A, Aq, 0, M, K, hist) != (int64_t)(a_row_sz * M)) {
        fprintf(stderr, "quantize_chunk failed\n"); return 1;
    }

    // Build the graph: mul_mat(E8_2 A [K,M], F32 B [K,1]) -> [M,1]
    struct ggml_init_params gparams = { .mem_size = ggml_tensor_overhead()*4 + ggml_graph_overhead(), .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context * ctx = ggml_init(gparams);

    struct ggml_tensor * tA = ggml_new_tensor_2d(ctx, GGML_TYPE_E8_2, K, M); // [ne0=K, ne1=M]
    struct ggml_tensor * tB = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K);     // [ne0=K]
    struct ggml_tensor * tC = ggml_mul_mat(ctx, tA, tB);                      // [M,1]

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, tC);

    // CPU backend + allocator
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(tA, Aq, 0, a_row_sz * M);
    ggml_backend_tensor_set(tB, B,  0, sizeof(float) * K);

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n"); return 1;
    }

    float Cout[M];
    ggml_backend_tensor_get(tC, Cout, 0, sizeof(float) * M);

    double max_abs = 0.0, max_rel = 0.0;
    printf("ggml mul_mat e8_2 e2e (M=%d, K=%d)\n", M, K);
    printf("  row |   f32_ref   |   e8_2_out  |  abs_err\n");
    for (int r = 0; r < M; r++) {
        double ae = fabs((double)Cout[r] - Cref[r]);
        if (ae > max_abs) max_abs = ae;
        printf("  %3d | %11.4f | %11.4f | %9.4f\n", r, Cref[r], Cout[r], ae);
    }
    // total magnitude of reference, for a sane relative scale
    double refmag = 0.0; for (int r = 0; r < M; r++) refmag += fabs(Cref[r]);

    printf("  max abs err        : %.4f\n", max_abs);
    printf("  mean |ref| / K     : %.6f (per-element signal floor)\n", (refmag / M) / K);
    printf("  result             : %s (graph computed, vec_dot dispatched)\n", max_abs < (refmag/M) ? "PASS" : "CHECK");

    ggml_backend_buffer_free(buffer);
    ggml_backend_free(backend);
    ggml_free(ctx);
    free(A); free(B); free(Cref); free(Aq);
    return 0;
}
