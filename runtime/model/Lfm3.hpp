#pragma once

#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"

namespace splash::model {

struct Lfm3Layout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "lfm3";
  static constexpr bool flatConfig = true;
  static constexpr std::string_view ggufArchitecture = "lfm3";
  constexpr Lfm3Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .layers = 24,
                          .hiddenSize = 2048,
                          .vocabularySize = 128000,
                          .packedFullWidth = 3072,
                          .attentionWidth = 2048,
                          .attentionQueryHeads = 16,
                          .attentionKvHeads = 4,
                          .attentionHeadDimension = 128,
                          .attentionGate = false,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.0F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 1'000'000.0F,
                          .slidingWindow = 256,
                          .slidingLayers = 0b1010101010,
                          .fullAttentionPeriod = 2,
                          .firstAttentionLayer = 2,
                           .shortConvTaps = 7,
                           .rmsEpsilon = SPLASH_RMS_EPSILON_E5,
                           .stopTokens = {124895, 124900},
                           .ffnKind = QwenFfnKind::Dense,
                           .intermediateSize = 7680,
                           .activations = ops::Int8Activations::On},
                         "LFM3-1.7B"} {}
  bool operator==(const Lfm3Layout &) const = default;
};

struct ShortConvWeights final {
  ops::Projection inputProjection;
  metal::MetalBuffer taps;
  ops::Projection outputProjection;
};
using Lfm3Mixer = std::variant<ShortConvWeights, QwenAttentionWeights>;
inline void includeMixer(QwenTargetGeometry &geometry, const Lfm3Mixer &mixer) {
  std::visit([&](const auto &kind) { includeMixer(geometry, kind); }, mixer);
}
struct Lfm3LayerWeights final {
  ops::NormWeights inputNorm, mixerNorm, ffnNorm, outputNorm;
  Lfm3Mixer mixer;
  metal::MetalBuffer gate, frequencies;
  ops::Projection gateProjection, upProjection, downProjection;
};
using Lfm3Weights = QwenTargetWeights<Lfm3Layout, Lfm3LayerWeights>;
inline const ops::BlockMoeWeights *qwenMoeBlock(const Lfm3LayerWeights &) noexcept { return nullptr; }
inline std::optional<ops::SwiGluProjections> denseFfn(const Lfm3LayerWeights &layer) noexcept {
  return ops::SwiGluProjections{&layer.gateProjection, &layer.upProjection, &layer.downProjection};
}
Lfm3Weights loadLfm3Weights(metal::MetalBackend &, Lfm3Layout, const QwenTargetFiles &);

std::unique_ptr<QwenTarget> makeQwenTarget(const Lfm3Weights &, const QwenTargetGeometry &, metal::MetalBackend &,
                                           const ops::ExecutionPlans &, uint32_t);
QwenTargetScratchBytes qwenTargetScratchBytes(const Lfm3Layout &, const QwenTargetGeometry &, uint32_t, uint64_t);

} // namespace splash::model
