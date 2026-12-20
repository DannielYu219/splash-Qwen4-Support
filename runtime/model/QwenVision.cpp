#include "model/QwenVision.hpp"
#include <string>
#include <utility>

namespace splash::model {
namespace {

ops::LayerNormWeights readNorm(vision::ImageReader &read, uint32_t width, std::string_view label) {
  return {read.values(width, 1, label), read.values(width, 1, label)};
}

} // namespace

ops::VisionWeights readQwenVision(WeightFile &file, const ops::VisionLayout &layout, const vision::Plan &plan) {
  vision::ImageReader read(file, plan, layout.hiddenSize);
  ops::VisionWeights result;
  result.layout = layout;
  result.blocks.reserve(layout.depth);
  result.patchEmbedding = read.affine(layout.hiddenSize, layout.patchDimension, "patch-embed", "v.patch_embd.weight");
  result.positionTable = read.values(uint64_t{layout.positionGridSide} * layout.positionGridSide,
                                     layout.hiddenSize, "position-table");
  for (uint32_t blockIndex = 0; blockIndex < layout.depth; ++blockIndex) {
    const std::string name = "v.blk." + std::to_string(blockIndex) + ".";
    ops::VisionBlock block;
    block.norm1 = readNorm(read, layout.hiddenSize, "norm1");
    block.qkv = read.affine(3 * layout.hiddenSize, layout.hiddenSize, "qkv", name + "attn_qkv.weight");
    block.projection = read.affine(layout.hiddenSize, layout.hiddenSize, "proj", name + "attn_out.weight");
    block.norm2 = readNorm(read, layout.hiddenSize, "norm2");
    block.upProjection = read.affine(layout.paddedIntermediateSize, layout.hiddenSize, "fc1",
                                     name + "ffn_up.weight");
    block.downProjection = read.affine(layout.hiddenSize, layout.paddedIntermediateSize, "fc2",
                                       name + "ffn_down.weight");
    result.blocks.push_back(std::move(block));
  }
  result.mergerNorm = readNorm(read, layout.hiddenSize, "merger-norm");
  result.mergerUpProjection = read.affine(layout.mergedHiddenSize, layout.mergedHiddenSize, "merger-fc1", "mm.0.weight");
  result.mergerDownProjection = read.affine(layout.outputHiddenSize, layout.mergedHiddenSize, "merger-fc2", "mm.2.weight");
  return result;
}

} // namespace splash::model
