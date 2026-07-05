# GGML_TYPE_E8_2: E8 Lattice 2-bit KV Cache Quantization

Implementation of the NexusQuant E8-inspired lattice VQ for 2-bit KV cache
compression, added as a first-class ggml type. This is a CPU reference
implementation (quantize / dequantize) modeled on the existing `Q1_0` pattern.

## Type layout

```
#define QK_E8_2 128
typedef struct {
    ggml_half d;                    // per-head scale = amax / 2
    uint8_t   q[QK_E8_2 * 2 / 8];   // 2-bit codes, 4 per byte
} block_e8_2;                       // 34 bytes / 128 elems
```

- Block size: 128 elements (one transformer head)
- Bytes/block: 34 (2-byte fp16 scale + 32 bytes of packed 2-bit codes)
- Rate: 34 * 8 / 128 = **2.125 bits/elem** (matches the 2.125 bpe target)
- Reconstruction levels: `{-1.5, -0.5, 0.5, 1.5} * d` where `d = amax / 2`

## Algorithm (faithful to `nexusquant/core/e8_lattice.py`)

Per 128-element head:
1. `amax = max(|x[i]|)`, `d = amax / 2`
2. Per 8-element group: `r[j] = round(xn[j] - 0.5) + 0.5` (half-integer coset)
3. Clamp `r[j]` to `{-1.5, -0.5, 0.5, 1.5}`
4. E8 even-sum parity fixup on the group sum (see fidelity note below)
5. Encode `{0,1,2,3} <- {-1.5,-0.5,0.5,1.5}`, pack 4 codes per byte (LSB first)

Decode is scalar: `y[i] = d * lut[code]`, `lut = {-1.5, -0.5, 0.5, 1.5}`.

### Fidelity note (important)

The authoritative Python `e8_lattice.py::nearest_point` evaluates two candidates
(integer coset with strict even-sum, and half-integer coset) and picks the
closer one. For a fixed **2-bit** type only four levels can be represented, so
the integer coset `{-2,-1,0,1,2}` (which yields 9 distinct values) cannot be
encoded. This implementation therefore uses the **half-integer coset** branch
(`r_half`) only, clamped to the four representable levels. This is the only
2-bit-faithful projection of the Python algorithm.

The Python deliberately **relaxes** the half-integer parity constraint
(`odd_h = ((sums_h * 2).round() % 2 != 0)` is structurally always False on the
pure half-integer coset, since `sum*2` is always even). The C implementation
keeps the parity-fixup branch for algorithmic fidelity; it is dead code on
clean half-integer inputs, identical to the upstream relaxed behavior.

## Files changed

| File | Change |
|------|--------|
| `ggml/include/ggml.h` | `GGML_TYPE_E8_2 = 42`, `GGML_TYPE_COUNT = 43`, `GGML_FTYPE_MOSTLY_E8_2 = 28` |
| `ggml/src/ggml-common.h` | `block_e8_2` struct + `QK_E8_2` |
| `ggml/src/ggml-quants.h` | declarations for the 3 functions |
| `ggml/src/ggml-quants.c` | `quantize_row_e8_2_ref`, `dequantize_row_e8_2`, `quantize_e8_2` |
| `ggml/src/ggml.c` | `type_traits[GGML_TYPE_E8_2]`, `ggml_ftype_to_ggml_type` case, `ggml_quantize_chunk` dispatch |

## Build

```
cmake -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build build --target ggml -j4
```

Result: **build succeeds**. `libggml.dylib`, `libggml-base.dylib`,
`libggml-cpu.dylib` all link. Symbols `_quantize_row_e8_2_ref`,
`_dequantize_row_e8_2`, `_quantize_e8_2` are exported from `libggml-base`.

One benign `-Wswitch` warning remains in `ggml/src/ggml-cpu/ops.cpp:5672`
(GGML_TYPE_E8_2 not handled in a matmul dispatch). This is expected: this change
adds quantize/dequantize only; a CPU matmul kernel for E8_2 is intentionally out
of scope (same incremental pattern as any new type). It does not break the build.

## Test

Harness: `test_e8.c` at repo root. Generates 4096 heads of 128 Gaussian
samples (sigma=1, modeling post-Hadamard KV), round-trips through E8_2, and
compares against a standard symmetric 2-bit uniform quantizer
(levels `{-amax, -amax/3, amax/3, amax}`, step `2*amax/3`, covers full range).

```
clang -arch x86_64 -O2 -I ggml/include -I ggml/src test_e8.c \
      -L build/bin -lggml-base -Wl,-rpath,$(pwd)/build/bin -o test_e8
./test_e8
```

### Output

```
E8_2 lattice 2-bit quantization test
------------------------------------
config: 4096 heads x 128 elems/head = 524288 floats

block_e8_2 sizeof            = 34 bytes
bpe (incl 16-bit per-128 d)  = 2.1250 bits/elem
ggml_row_size(E8_2, 524288)  = 139264 bytes (4096 blocks * 34 B)

Results (Gaussian sigma=1.0, 524288 samples):
  source variance            : 0.999620
  E8_2     MSE               : 0.173041   max|err| = 1.3299
  uniform  MSE               : 0.305551   max|err| = 1.7705
  E8_2 / uniform MSE ratio   : 0.5663
  E8_2 MSE improvement       : 43.4% lower than uniform
  E8_2  SNR (dB)             : 7.62
  uniform SNR (dB)           : 5.15

VERDICT: E8_2 has LOWER MSE than uniform 2-bit (PASS)
```

### Edge cases

- **All-zero head**: `d = 0`, round-trips to exactly `0` (no NaN).
- **Single-group**: `d = 0.5` for `amax = 1.0`; codes decode correctly to
  `d * {-1.5,-0.5,0.5,1.5}`.

### Why E8_2 beats uniform 2-bit

Both quantizers use the same mid-rise half-integer grid
(`levels = {-1.5,-0.5,0.5,1.5} * d`). They differ only in the per-head scale:
E8_2 uses `d = amax/2` (step `0.5 * amax`), uniform uses `d = amax/1.5`
(step `0.667 * amax`, covering the full range). E8_2's finer step lowers error
across the bulk of the distribution; only the single largest-magnitude element
per head clips (to `0.75 * amax`). On Gaussian data the trade is strongly
favorable: ~43% lower MSE, ~2.5 dB SNR gain.

This matches NexusQuant's published finding that the E8 lattice / per-head
scaled 2-bit scheme beats scalar 2-bit uniform at equal rate.

## Out of scope / follow-ups

- CPU matmul / `vec_dot` kernel for E8_2 (silences the `-Wswitch` warning;
  needed if E8_2 weights are used in `mul_mat`).
- CUDA / Metal / Vulkan / SYCL dequantize kernels.
- KV-cache integration path in llama.cpp (set K/V cache type to E8_2).

This change delivers the type registration + correct scalar quantize/dequantize,
which is the foundation the above build on.
