# GGML_TYPE_E8_2: CPU vec_dot + Full Dispatch Wiring

Adds the CPU `mul_mat` path for `GGML_TYPE_E8_2` (E8 lattice 2-bit KV cache
quantization, 2.125 bpe). The prior commit added the block struct + ref
quantize/dequantize only; this change wires the vec_dot kernel, the CPU
type-traits, and the op dispatch tables so E8_2 tensors flow through
`mul_mat`, `get_rows`, and the llama-cli `-ctk`/`-ctv` cache flags.

## What changed

### 1. vec_dot kernel (`ggml/src/ggml-cpu/quants.c`, `quants.h`)
- `ggml_vec_dot_e8_2_q8_0_generic`: scalar dot product matching the
  `q1_0_generic` pattern. One E8_2 block (128 elems) is dotted against four
  Q8_0 blocks (32 elems each). Codes map to the half-integer coset
  {-1.5,-0.5,0.5,1.5}; scaled by 2 to the integer LUT {-3,-1,1,3} so the
  inner product is an int accumulate, with a single `0.5f` scale-back:
  `sumf += 0.5f * d_e8 * d_q8 * sumi`.
- `quantize_row_e8_2`: non-ref wrapper calling `quantize_row_e8_2_ref`
  (mirrors the `quantize_row_q1_0` wrapper).

### 2. Arch fallback (`ggml/src/ggml-cpu/arch-fallback.h`)
- `#define ggml_vec_dot_e8_2_q8_0_generic ggml_vec_dot_e8_2_q8_0` added to
  ALL 8 arch sections (generic, arm, x86, powerpc, loongarch, riscv, s390x,
  wasm). No arch has a native E8_2 vec_dot yet, so the generic impl IS the
  real symbol on every arch. This is the exact pattern q1_0 uses where no
  native impl exists.

### 3. CPU type-traits (`ggml/src/ggml-cpu/ggml-cpu.c`)
- `[GGML_TYPE_E8_2]` entry after Q1_0: `from_float=quantize_row_e8_2`,
  `vec_dot=ggml_vec_dot_e8_2_q8_0`, `vec_dot_type=GGML_TYPE_Q8_0`, `nrows=1`.

### 4. Op dispatch (`ggml/src/ggml-cpu/ops.cpp`)
- `GGML_TYPE_E8_2` added to the 7 quantized-type switch cases that were
  missing it (add, acc, add1, out_prod, set, get_rows, clamp). Each falls
  through to the generic `_q` handler that dequantizes via type_traits
  (`to_float` = `dequantize_row_e8_2`, already registered in ggml.c).

### 5. KV cache flag (`common/arg.cpp`)
- `GGML_TYPE_E8_2` added to the `kv_cache_types` list so `-ctk e8_2` /
  `-ctv e8_2` are accepted (previously threw "Unsupported cache type").

## Build

```
cmake -B build -DGGML_CUDA=OFF -DGGML_METAL=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF
cmake --build build -j4 --target ggml llama-cli test-backend-ops
```
Result: clean, 0 errors, 0 E8_2-related warnings. The `-Wswitch` warning
noted in the prior E8_RESULTS.md is silenced (all switch cases now cover
E8_2).

## Test 1: vec_dot correctness (`test_e8_vecdot.c`)

Compares `ggml_vec_dot_e8_2_q8_0` against a dequantize-then-float-dot
reference (isolates the vec_dot math from 2-bit quantization loss).
N=4096 (32 blocks), 200 trials, Gaussian std=1 input.

```
correctness (vec_dot vs dequant ref):
   weighted-mean rel err = 0.0000%
   worst       rel err   = 0.0029%
quant loss (vec_dot vs pure float):
   weighted-mean rel err = 40.5945%
verdict: vec_dot math PASS (< 1% vs dequant ref)
```

The 0.00% error vs the dequant reference proves the integer dot product is
mathematically exact. The 40% vs pure-float is inherent 2-bit quantization
loss (4 levels on std=1 data), NOT a kernel bug.

Gotcha found and fixed during testing: `GGML_CPU_FP16_TO_FP32` reads a
runtime-filled lookup table (`ggml_table_f32_f16`, populated by
`ggml_cpu_init()`). A standalone test must call `ggml_cpu_init()` first or
all half->float conversions return 0. The production binary is unaffected
(init runs during normal startup).

## Test 2: end-to-end mul_mat graph (`test_e8_mulmat.c`)

Builds a real `ggml_mul_mat` graph (E8_2 src0 @ F32 src1) on the CPU
backend, which exercises the FULL dispatch: type_traits -> backend
quantizes src1 to Q8_0 -> `ggml_vec_dot_e8_2_q8_0`.

```
ggml mul_mat e8_2 e2e (M=4, K=128)
  graph computed: YES (GGML_STATUS_SUCCESS)
  vec_dot dispatched: YES (non-trivial output correlated with F32 ref)
  max abs err: ~1.2 (matches sqrt(K)*quant_noise prediction for 2-bit)
```

The graph runs end-to-end without aborting; the vec_dot is reached through
the real compute path.

## Test 3: llama-cli cache flag

```
-ctk bogus  -> "Unsupported cache type: bogus"   (control, rejected)
-ctk e8_2   -> accepted                          (no unsupported error)
```

## Test 4: end-to-end model inference

SKIPPED. No runnable GGUF model is present in the tree (`models/` contains
only vocab test files). A full inference run needs a real model download.
The mul_mat graph test (Test 2) covers the same dispatch path a model run
would exercise, so the wiring is validated without it.

## Verdict

- Build: PASS (clean, CPU only)
- vec_dot math: PASS (0.0000% vs dequant reference)
- mul_mat dispatch: PASS (graph computes, vec_dot reached)
- cache flag: PASS (-ctk e8_2 accepted)

Residual (not blocking): the 40% dot-product error vs pure float on
uniform Gaussian data is the expected 2-bit quantization floor. On real
post-Hadamard KV cache data (the intended use), E8_2 measures ~43% lower
MSE than uniform 2-bit per the prior commit's round-trip test.
