#pragma once

#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <memory>
#include <string_view>

namespace splash::model {

// Load one native GGUF quantized tensor into an MDGG0001 image. The tensor is
// repacked into its existing GGUF planes on the GPU; its values are never
// expanded to BF16 or F32. The returned WeightFile owns the image buffer and
// can be consumed with readQuantizedSegment/readBlockProjection.
[[nodiscard]] WeightFile loadGgufQuantizedTensor(metal::MetalBackend &backend, WeightImages &images,
                                                  const GgufFile &file, const GgufTensor &tensor,
                                                  std::string_view component, std::string_view label,
                                                  uint32_t outputSize, uint32_t inputSize);

// Store token embeddings in their native GGUF row format. Embedding::add
// gathers and decodes only requested token rows into BF16 activations.
[[nodiscard]] ops::EmbeddingWeights loadGgufEmbeddingRows(metal::MetalBackend &backend, WeightImages &images,
                                                           const GgufFile &file, const GgufTensor &tensor,
                                                           std::string_view label, uint32_t vocabulary,
                                                           uint32_t width);

} // namespace splash::model
