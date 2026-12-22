#pragma once

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/RoPE.h"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <string_view>

namespace splash::model {

struct Qwen3_8Layout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture; a safetensors
  // checkpoint of it loads too.
  static constexpr std::string_view modelType = "qwen3_5_text";
  static constexpr std::string_view ggufArchitecture = "qwen35";

  // Qwen3.8-27B's, its first family (kFamilies).
  constexpr Qwen3_8Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 64,
                          .hiddenSize = 5120,
                          .vocabularySize = 248320,
                          .packedGdnWidth = 16640,
                          .packedFullWidth = 14336,
                          .convolutionDimension = 10240,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 48,
                          .gdnHeadDimension = 128,
                          .attentionWidth = 6144,
                          .attentionQueryHeads = 24,
                          .attentionKvHeads = 4,
                          .attentionHeadDimension = 256,
                          .attentionNormMean = 1.491F,
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248070,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 17408},
                         "Qwen3.8-27B"} {}
  bool operator==(const Qwen3_8Layout &) const = default;
};

struct NanbeigeLayout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "nanbeige";
  static constexpr std::string_view ggufArchitecture = "nanbeige";
  constexpr NanbeigeLayout()
      : QwenHybridLayout{{.nativeContextTokens = 524'288, .layers = 44, .weightLayers = 22,
                          .hiddenSize = 3072, .vocabularySize = 166144, .packedFullWidth = 8192,
                          .attentionWidth = 6144, .attentionQueryHeads = 48, .attentionKvHeads = 8,
                          .attentionHeadDimension = 128, .attentionGate = false, .attentionQkNorm = false,
                          .attentionNormMean = 1.0F, .rotaryPairs = 64, .rotaryTheta = 120'000'000.0F,
                          .fullAttentionPeriod = 1, .rmsEpsilon = 1e-5, .maskToken = 166143, .stopTokens = {166101},
                          .ffnKind = QwenFfnKind::Dense, .intermediateSize = 10752,
                          .activations = ops::Int8Activations::On},
                         "Nanbeige4.3-3B"} {}
  bool operator==(const NanbeigeLayout &) const = default;
};

struct NanbeigeLayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::Projection gateProjection, upProjection, downProjection;
};

using NanbeigeWeights = QwenTargetWeights<NanbeigeLayout, NanbeigeLayerWeights>;
[[nodiscard]] NanbeigeWeights loadNanbeigeWeights(metal::MetalBackend &, NanbeigeLayout,
                                                   const QwenTargetFiles &);

struct Qwen3_8LayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
};

// Its every layer's FFN is dense (QwenTarget.hpp's qwenMoeBlock).
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Qwen3_8LayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Qwen3_8LayerWeights &layer) noexcept;
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const NanbeigeLayerWeights &) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const NanbeigeLayerWeights &) noexcept;

using Qwen3_8Weights = QwenTargetWeights<Qwen3_8Layout, Qwen3_8LayerWeights>;

[[nodiscard]] Qwen3_8Weights
loadQwen3_8Weights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                   const QwenTargetFiles &files);

} // namespace splash::model
