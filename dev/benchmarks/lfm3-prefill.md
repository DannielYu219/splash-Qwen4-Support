# LFM3 prefill on M5 Pro

Measured locally on 2026-12-21, Apple M5 Pro (20 GPU cores), 64 GB,
Minico-M2-1.7B-Q4_K_M with its local DFlash draft, INT8 KV, 8192 maximum
context. These are performance measurements, not a model-quality evaluation.

## Short convolution

`make benchmark-lfm3-conv` alternates the original and four-output kernels
in AB/BA order, after warmup, with 16 repeated dispatches per command.
Median GPU microseconds over ten commands:

| Rows | Original | Four-output reuse | Ratio |
| ---: | ---: | ---: | ---: |
| 64 | 43.86 | 27.18 | 1.61x |
| 512 | 55.88 | 22.80 | 2.45x |
| 1024 | 109.72 | 42.52 | 2.58x |
| 2016 | 214.22 | 112.84 | 1.90x |
| 2048 | 217.61 | 114.67 | 1.90x |

Four consecutive outputs share ten B*U products and seven taps, instead of
28 products and 28 tap loads. The tree/acceptance path is unchanged.

## Whole model and limits

The existing backend benchmark's `--scenario short --max-context 8192`
runs cold random-token prompts from 480 through 2016 tokens, not human chat
quality checks. Before these changes the 2016-row GPU time was 218.81 ms
(9213 tokens/s); after ANE execution wiring it was 217.92 ms (9251 tokens/s).
With the convolution optimization, three samples gave a median 218.34 ms
(9233 tokens/s). These runs were sequential, with automatic ANE calibration
varying across starts, so they do not establish a whole-model speedup.
They do **not** demonstrate 15000 tokens/s.

After aligning the output-only verification baseline, a final one-sample
run measured 217.46 ms / 9270 tokens/s at 2016 rows. Its smaller prompts
were slower (68.55 ms at 480 rows and 120.13 ms at 1024), underscoring that
these sequential runs cannot substantiate a whole-model improvement.

The former LFM path accepted an ANE split but still encoded its FFN solely
on the GPU. It now explicitly adds and joins the ANE contribution before
LFM's sandwich post norm. An output-only mode preserves the target's BF16
FFN output and residual ordering; startup verification uses the same mode.
The generic two-step calibration was tuned for deferred joins, whereas LFM
must join before its post norm. Whole-model overlap still needs tuning.

Most projections in this Q4_K_M model do not use the existing GPU A8 GEMM:
its supported formats remain AF4G64/AF5G64/AF8G64/Q8_0. Q4_K A8 GEMM and
mixed-format handling need their own kernels and numerical validation;
enabling the activation option alone does not add that support.
