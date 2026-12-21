#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/rms_inverse.h"

kernel void lfm3_rms(device const bfloat *x, device const float *w, device bfloat *y, device const bfloat *skip,
                     constant uint &residual, uint row [[threadgroup_position_in_grid]],
                     uint t [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  uint offset = row * 2048;
  float scale = rms_inverse_of_sums(row_squares(x + offset, 2048, t), 2048, sums, t, t % 32, t / 32, 1e-5f);
  for (uint i = t; i < 2048; i += 256) {
    float v = float(x[offset + i]) * scale * w[i];
    y[offset + i] = bfloat(v + (residual ? float(skip[offset + i]) : 0.f));
  }
}

kernel void lfm3_gate(device const bfloat *x, device const float *w, device bfloat *y, constant uint &width,
                      uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  float dot = 0;
  for (uint i = t; i < width; i += 256)
    dot += float(x[g.y * width + i]) * w[g.x * width + i];
  dot = simd_sum(dot);
  if (!(t % 32))
    sums[t / 32] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gain = 1.f / (1.f + exp(-simd_sum(t % 32 < 8 ? sums[t % 32] : 0.f)));
  if (t < 128) {
    uint i = g.y * width + g.x * 128 + t;
    y[i] = bfloat(float(y[i]) * gain);
  }
}

kernel void lfm3_rope(device float *cosine, device float *sine, device const float *freqs,
                      device const SplashLaneRows *lanes, device const SplashTreeRow *tree, constant uint4 &p,
                      uint2 g [[thread_position_in_grid]]) {
  SplashLaneRows lane = lanes[p.x];
  if (g.y >= lane.rows)
    return;
  uint row = lane.first + g.y, pos = p.y + (p.z ? tree[row].depth : g.y);
  float angle = float(pos) * pow(p.w ? 10000.f : 1000000.f, -float(g.x) / 64.f) / (p.w ? 1.f : freqs[g.x]);
  cosine[row * 64 + g.x] = cos(angle);
  sine[row * 64 + g.x] = sin(angle);
}

inline float lfm3_bu(device const bfloat *x, uint r, uint c) {
  return float(x[r * 6144 + c]) * float(x[r * 6144 + 4096 + c]);
}

// Four consecutive prefill outputs per thread. Reuse the ten B*U values
// and seven weights instead of loading 28 pairs and 28 weights. Decode's
// tree walk and acceptance tape remain on the original kernel below.
kernel void lfm3_conv_prefill(device const bfloat *x, device const float *w, device const float *history,
                              device bfloat *out, device float *, device const SplashLaneRows *lanes,
                              device const SplashTreeRow *, constant uint4 &p,
                              uint2 g [[thread_position_in_grid]]) {
  const SplashLaneRows lane = lanes[p.x];
  const uint first = g.y * 4, c = g.x;
  if (first >= lane.rows) return;
  float values[10];
  for (uint k = 0; k < 10; ++k) {
    const int at = int(first) + int(k) - 6;
    values[k] = at < 0 ? history[(p.y * 6 + uint(at + 6)) * 2048 + c]
                       : uint(at) < lane.rows ? lfm3_bu(x, lane.first + uint(at), c) : 0.f;
  }
  float sums[4] = {0.f, 0.f, 0.f, 0.f};
  // Preserve each output's tap accumulation order and its final BF16 round.
  for (int k = 6; k >= 0; --k) {
    const float weight = w[c * 7 + k];
    for (uint r = 0; r < 4; ++r) sums[r] += values[r + k] * weight;
  }
  for (uint r = 0; r < 4 && first + r < lane.rows; ++r) {
    const uint row = lane.first + first + r;
    out[row * 2048 + c] = bfloat(sums[r] * float(x[row * 6144 + 2048 + c]));
  }
}

// Each branch reads only its ancestors. Cache B*U for the later acceptance pass.
kernel void lfm3_conv(device const bfloat *x, device const float *w, device const float *history, device bfloat *out,
                      device float *tape, device const SplashLaneRows *lanes, device const SplashTreeRow *tree,
                      constant uint4 &p, uint2 g [[thread_position_in_grid]]) {
  SplashLaneRows lane = lanes[p.x];
  if (g.y >= lane.rows)
    return;
  uint c = g.x, r = lane.first + g.y;
  uint path = p.z ? tree[r].ancestors : 0;
  uint count = p.z ? popcount(path) : g.y + 1;
  float sum = 0;
  for (int k = 6; k >= 0; --k) {
    int at = int(g.y) + k - 6;
    if (p.z) {
      at = path ? int(31 - clz(path)) : -1;
      if (path)
        path ^= 1u << at;
    }
    float v = at >= 0 ? lfm3_bu(x, lane.first + at, c) : history[(p.y * 6 + k + count - 1) * 2048 + c];
    sum += v * w[c * 7 + k];
    if (p.z && k == 6)
      tape[(p.y * p.w + r) * 2048 + c] = v;
  }
  out[r * 2048 + c] = bfloat(sum * float(x[r * 6144 + 2048 + c]));
}

kernel void lfm3_history(device const bfloat *x, device const float *history, device float *out, constant uint4 &p,
                         uint c [[thread_position_in_grid]]) {
  for (uint k = 0; k < 6; ++k) {
    uint at = p.y + k;
    out[(p.z * 6 + k) * 2048 + c] = at < 6 ? history[(p.z * 6 + at) * 2048 + c] : lfm3_bu(x, p.x + at - 6, c);
  }
}

kernel void lfm3_commit(device const float *tape, device const float *history, device float *out,
                        device const SplashLaneRows *lanes, device const uint *kept, constant uint4 &p,
                        uint2 g [[thread_position_in_grid]]) {
  uint path = kept[p.x], n = popcount(path);
  for (uint k = 0; k < 6; ++k) {
    uint at = n + k;
    float value;
    if (at < 6)
      value = history[(g.y * 6 + at) * 2048 + g.x];
    else {
      uint bits = path;
      for (uint j = 6; j < at; ++j)
        bits &= bits - 1;
      value = tape[(g.y * p.y + lanes[p.x].first + ctz(bits)) * 2048 + g.x];
    }
    out[(g.y * 6 + k) * 2048 + g.x] = value;
  }
}

kernel void lfm3_taps(device bfloat *x, constant uint &width, uint row [[threadgroup_position_in_grid]],
                      uint t [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  x += row * width;
  float inv = rms_inverse_of_sums(row_squares(x, width, t), width, sums, t, t % 32, t / 32);
  for (uint i = t; i < width; i += 256)
    x[i] = bfloat(float(x[i]) * inv);
}

kernel void lfm3_draft_norm(device const bfloat *x, device const bfloat *w, device bfloat *out, constant uint &width,
                            uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup float sums[8];
  x += row * width;
  float inv = rms_inverse_of_sums(row_squares(x, width, t), width, sums, t, t % 32, t / 32, 1e-5f);
  for (uint i = t; i < width; i += 256)
    out[row * width + i] = bfloat(float(x[i]) * inv * float(w[i]));
}

kernel void lfm3_draft_input(device bfloat *x, device const bfloat *mask, device const bfloat *gain,
                             device const uchar *window, device const uint *positions, constant uint &lane,
                             uint c [[thread_position_in_grid]]) {
  uint pos = positions[lane * SPLASH_TARGET_VERIFY_ROWS];
  uint slot = (pos + SPLASH_DRAFT_SLIDING_WINDOW - 1) % SPLASH_DRAFT_SLIDING_WINDOW;
  auto groups = reinterpret_cast<device const half2 *>(window + draft_context_codes_bytes(2048));
  half2 meta = groups[slot * 32 + c / 64];
  uint code = (window[slot * 1024 + c / 2] >> (4 * (c % 2))) & 15;
  float ctx = pos ? fma(float(code), float(meta.x), float(meta.y)) : 0.f;
  x += lane * 8 * 2048 + c;
  float anchor = float(x[0]) + ctx * float(gain[c]);
  for (uint r = 0; r < 8; ++r)
    x[r * 2048] = bfloat(anchor + float(mask[r * 2048 + c]));
}

kernel void lfm3_vocab(device float *logits, device const uchar *allowed, constant uint &width,
                       uint2 g [[thread_position_in_grid]]) {
  if (g.x < width && !allowed[g.x])
    logits[g.y * width + g.x] = -INFINITY;
}
