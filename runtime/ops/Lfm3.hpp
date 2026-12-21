#pragma once
#include "metal/CommandGraph.hpp"
#include <array>

namespace splash::ops::lfm3 {
using Params = std::array<uint32_t, 4>;
inline void rms(metal::CommandGraph &graph, metal::BufferList buffers, uint32_t residual, uint32_t rows) {
  graph.add("lfm3_rms", std::move(buffers), residual, {rows, 1, 1}, {256, 1, 1});
}
inline void commit(metal::CommandGraph &graph, metal::BufferList buffers, Params params, uint32_t layers) {
  graph.add("lfm3_commit", std::move(buffers), params, {8, layers, 1}, {256, 1, 1});
}
inline void rope(metal::CommandGraph &graph, metal::BufferList buffers, Params params, uint32_t rows) {
  graph.add("lfm3_rope", std::move(buffers), params, {1, rows, 1}, {64, 1, 1});
}
inline void conv(metal::CommandGraph &graph, metal::BufferList buffers, Params params, uint32_t rows) {
  const bool prefill = !params[2] && rows >= 4;
  graph.add(prefill ? "lfm3_conv_prefill" : "lfm3_conv", std::move(buffers), params,
            {8, prefill ? (rows + 3) / 4 : rows, 1}, {256, 1, 1});
}
inline void history(metal::CommandGraph &graph, metal::BufferList buffers, Params params) {
  graph.add("lfm3_history", std::move(buffers), params, {8, 1, 1}, {256, 1, 1});
}
inline void draft_norm(metal::CommandGraph &graph, metal::BufferList buffers, uint32_t rows) {
  graph.add("lfm3_draft_norm", std::move(buffers), 2048u, {rows, 1, 1}, {256, 1, 1});
}
inline void taps(metal::CommandGraph &graph, metal::BufferList buffers, uint32_t rows) {
  graph.add("lfm3_taps", std::move(buffers), 2048u, {rows, 1, 1}, {256, 1, 1});
}
inline void vocab(metal::CommandGraph &graph, metal::BufferList buffers, uint32_t width, uint32_t rows) {
  graph.add("lfm3_vocab", std::move(buffers), width, {(width + 255) / 256, rows, 1}, {256, 1, 1});
}
inline void draft_input(metal::CommandGraph &graph, metal::BufferList buffers, uint32_t lane) {
  graph.add("lfm3_draft_input", std::move(buffers), lane, {8, 1, 1}, {256, 1, 1});
}
inline void gate(metal::CommandGraph &graph, metal::BufferList buffers, uint32_t heads, uint32_t rows) {
  graph.add("lfm3_gate", std::move(buffers), 2048u, {heads, rows, 1}, {256, 1, 1});
}
} // namespace splash::ops::lfm3
