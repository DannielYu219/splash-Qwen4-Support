#include "model/GgufSingleTensor.hpp"

#include "model/GgufPreparation.hpp"
#include "model/GgufImageLayout.hpp"

#include <functional>
#include <memory>
#include <stdexcept>

namespace splash::model {

WeightFile loadGgufQuantizedTensor(metal::MetalBackend &backend, WeightImages &images, const GgufFile &file,
                                   const GgufTensor &tensor, std::string_view component, std::string_view label,
                                   uint32_t outputSize, uint32_t inputSize) {
  if (tensor.columns() != inputSize || tensor.rows() != outputSize)
    throw GgufError("unexpected GGUF shape for " + tensor.name);
  const uint32_t format = gguf_format_of(tensor.type);
  if (format == GGUF_FMT_COUNT ||
      format == GGUF_FMT_BF16 || format == GGUF_FMT_F16)
    throw GgufError("GGUF tensor is not a native quantized matrix: " + tensor.name);
  const uint64_t rows = tensor.rows();
  const uint64_t rowBytes = tensor.bytes / rows;
  if (!rowBytes || tensor.bytes % rows) throw GgufError("invalid GGUF row bytes for " + tensor.name);

  gguf::TensorRows source{tensor.name, tensor.type, tensor.offset, rows, rowBytes, {}, &file.source(tensor.file)};
  gguf::ImageBuilder builder(std::string(component), 0, 0);
  gguf::Repack repack = builder.planes(format, rows, inputSize, std::string(label));
  repack.sources.push_back(std::move(source));
  builder.repack(std::move(repack));
  auto plan = std::make_shared<gguf::Image>(builder.finish());
  return loadImage(backend, images, "target/", std::move(plan), [&file] {
    file.source(0).checkUnchanged();
  });
}

ops::EmbeddingWeights loadGgufEmbeddingRows(metal::MetalBackend &backend, WeightImages &images, const GgufFile &file,
                                             const GgufTensor &tensor, std::string_view label, uint32_t vocabulary,
                                             uint32_t width) {
  if (tensor.rows() != vocabulary || tensor.columns() != width)
    throw GgufError("unexpected GGUF embedding shape for " + tensor.name);
  const uint32_t format = gguf_format_of(tensor.type);
  if (format == GGUF_FMT_COUNT)
    throw GgufError("unsupported GGUF embedding type for " + tensor.name);
  const uint64_t rowBytes = quant_stored_row_bytes(format, width);
  if (!rowBytes || tensor.rows() * rowBytes != tensor.bytes)
    throw GgufError("invalid stored GGUF embedding rows for " + tensor.name);
  const gguf::TensorRows source{tensor.name, tensor.type, tensor.offset, tensor.rows(), rowBytes, {},
                                &file.source(tensor.file)};
  gguf::ImageBuilder builder("embedding-rows.bin", 0, 4);
  builder.descriptor(tensor.type, vocabulary, width, {}, {tensor.bytes, 0, 0}, std::string(label));
  builder.copy(source);
  auto plan = std::make_shared<gguf::Image>(builder.finish());
  WeightFile image = loadImage(backend, images, "target/", plan, [&file] { file.source(0).checkUnchanged(); });
  ops::EmbeddingWeights result = readBlockEmbedding(image, vocabulary, width, label);
  image.finish();
  return result;
}

} // namespace splash::model
