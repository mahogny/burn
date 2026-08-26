# PR Prep: Avoid NCHW to NHWC Repack in Flex Convolution

## Summary

`burn-flex` generic convolution currently repacks the whole contiguous input
tensor from NCHW-like layout into NHWC before building each tiled im2col matrix.
For StarDist-style 2D U-Net inference this extra full-input copy is a major
CPU cost and makes Burn slower than the original Python StarDist CPU backend.

The proposed change removes that full input repack from
`crates/burn-flex/src/ops/conv.rs` and makes `im2col_3d_tile` read directly
from the existing contiguous NCHW storage.

This preserves convolution semantics. It only changes how the backend gathers
input values for the existing tiled im2col + GEMM path.

## Motivation

The StarDist 2D demo model is dominated by same-padded 3x3 convolutions in a
U-Net:

- input `1x1x512x512`
- early layers `1->32`, `32->32`
- down path `32->64`, `64->64`, `64->128`, `128->128`, `128->256`, `256->256`
- up path after concat, e.g. `384->128`, `192->64`, `96->32`
- feature conv `32->128`
- 1x1 heads `128->1`, `128->32`

Original Python StarDist CPU generally runs through TensorFlow/Keras CPU
convolution kernels backed by optimized convolution implementations such as
oneDNN/MKL on x86. Those kernels do not pay a separate whole-tensor layout copy
before every generic convolution.

Burn Flex previously did:

1. Convert the entire input from NCHW to NHWC.
2. Build a tiled im2col buffer from NHWC.
3. Run GEMM per tile.
4. Scatter the GEMM result back to NCHW output.

For long chains of large feature maps, step 1 is pure memory traffic repeated
for every convolution layer. Removing it closes the StarDist CPU raw-inference
gap without changing StarDist model code or prediction behavior.

## Proposed Code Change

In `crates/burn-flex/src/ops/conv.rs`:

- Remove the `x_nhwc` allocation and NCHW-to-NHWC copy in `conv3d_impl`.
- Replace `nhwc_stride` with direct contiguous input strides:

```rust
let x_stride = (
    channels_in * in_d * in_h * in_w,
    in_d * in_h * in_w,
    in_h * in_w,
    in_w,
    1,
);
```

- Pass `x_data` and `x_stride` into `im2col_3d_tile`.
- In `im2col_3d_tile`, compute the source index directly:

```rust
let inp_idx = b * x_stride.0
    + (in_c_start + c) * x_stride.1
    + id * x_stride.2
    + ih * x_stride.3
    + iw * x_stride.4;
col_tile[local_idx * col_len + col_offset] = x_data[inp_idx];
```

## What It Fixes

This fixes a backend performance issue where generic Flex convolution performed
an unnecessary full input repack before im2col. The change is especially
important for CPU inference networks with many batch-1 2D convolutions over
large spatial planes, including StarDist 2D.

It does not change:

- StarDist model topology
- StarDist weight loading
- Prediction thresholds
- Sparse prediction semantics
- Label rendering/postprocessing behavior
- Convolution mathematical semantics

## StarDist CPU Benchmark

Benchmark fixture:

```text
/home/mahogny/github/claude/stardist-rs/.tmp/bench_original_real_2d.npz
```

Command:

```bash
cargo +1.98.0 run --release --features burn --example bench_burn_real_data -- \
  2d .tmp/bench_original_real_2d.npz
```

Recorded baseline from the fixture summary:

| Backend | Raw Inference |
| --- | ---: |
| Original Python StarDist CPU | `0.3379s` |
| Rust Burn CPU before fix | `0.4559s` |
| Rust Burn CPU after fix | `0.3108s` |
| Rust Burn CPU after fix, confirmation run | `0.3159s` |
| Rust Burn CPU after push, confirmation run | `0.3097s` |

Correctness from the same benchmark:

- labels: exact match, `mismatches = 0`
- `raw_prob` max abs diff: `1.013e-6`
- `raw_dist` max abs diff: `2.2888e-5`
- sparse points: exact
- instance points: exact

The raw network path moved from about 35% slower than Python CPU to slightly
faster than the recorded Python CPU run.

## Validation Run

Burn Flex convolution tests:

```bash
CARGO_TARGET_DIR=/tmp/burn-target cargo +1.98.0 test -p burn-flex conv2d --lib
```

Result:

```text
38 passed; 0 failed
```

Teresa workspace checks against the patched Burn:

```bash
cargo check
cargo test -p blockflow_segment
```

Results:

```text
cargo check: passed
blockflow_segment: 20 passed; 0 failed
```

Fresh validation after pushing `mahogny/burn` commit
`ed3ba37973d2d55a3acad0979b33b2525fe4fd88`:

```bash
cargo +1.98.0 run --release --features burn --example bench_burn_real_data -- \
  2d .tmp/bench_original_real_2d.npz
```

Result:

```text
raw_inference_seconds: 0.309729954
predict_sparse_seconds: 0.298563025
postprocess_seconds: 0.047925429
labels mismatches: 0
raw_prob max_abs: 0.000001013
raw_dist max_abs: 0.000022888
sparse_points max_abs: 0
points max_abs: 0
```

## Notes for Review

This patch intentionally avoids broader algorithm changes. During exploration,
these alternatives were tested and not kept:

- Increasing generic im2col tile size from 512 to 4096.
  - Regressed StarDist raw inference and increased memory.
- Repacking weights column-major to avoid GEMM LHS packing.
  - Only marginal benefit when combined with other changes and not needed for
    parity.
- Expanding the small-channel direct path to `1 -> 64`.
  - Only marginally helped the first StarDist layer and did not address the
    main workload.

The final proposed patch is therefore the direct NCHW read only.

## Follow-Up Work

Further CPU speedups may still be possible, but should be separate PRs:

- Add a native Flex 2D convolution path instead of routing 2D through generic
  3D expansion.
- Specialize the common f32 `3x3`, stride-1, dilation-1, same-padding interior
  path and handle borders separately.
- Consider a oneDNN-backed CPU convolution option for x86 apples-to-apples
  parity with Python framework CPU backends.

For GPU parity with original Python StarDist, the practical target is cuDNN
convolution parity. Burn CubeCL and Candle CUDA can be fast, but Python GPU
usually relies on cuDNN algorithm selection for implicit GEMM, direct, FFT, or
Winograd convolution kernels.
