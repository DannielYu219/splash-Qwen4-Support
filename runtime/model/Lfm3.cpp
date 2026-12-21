#include "ops/Lfm3.hpp"
#include "model/Lfm3.hpp"
#include "model/QwenTargetLoader.hpp"
#include "ops/AneFfn.hpp"

namespace splash::model {

Lfm3Weights loadLfm3Weights(metal::MetalBackend &backend, Lfm3Layout layout, const QwenTargetFiles &files) {
  return loadQwenTarget<Lfm3Weights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        Lfm3Weights result;
        result.layout = layout;
        const uint32_t h = layout.hiddenSize;
        result.layers.reserve(layout.layers);
        for (uint32_t i = 0; i < layout.layers; ++i) {
          WeightFile file = loader.layer(i);
          const auto floats = [&](uint32_t rows, uint32_t columns, std::string_view name) {
            auto segment = readFloatSegment(file, name);
            if (segment.formatId != ops::QuantizedSegment::kFloat32 || segment.inputSize != columns ||
                segment.outputSize != rows)
              throw WeightStoreError("invalid LFM3 tensor: " + std::string(name));
            return segment.plane0;
          };
          auto &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, h, "input-norm");
          if (layout.isFullAttentionLayer(i)) {
            layer.mixer = readQwenAttention(file, format, layout);
            layer.gate = floats(layout.attentionQueryHeads, h, "attention-gate");
          } else {
            layer.mixer = ShortConvWeights{format.projection(file, 3 * h, h, "shortconv-in"),
                                           floats(h, layout.shortConvTaps, "shortconv-taps"),
                                           format.projection(file, h, h, "shortconv-out")};
          }
          layer.mixerNorm = format.norm(file, h, "mixer-output-norm");
          layer.ffnNorm = format.norm(file, h, "ffn-norm");
          layer.gateProjection = format.projection(file, layout.intermediateSize, h, "mlp-gate");
          layer.upProjection = format.projection(file, layout.intermediateSize, h, "mlp-up");
          layer.downProjection = format.projection(file, h, layout.intermediateSize, "mlp-down");
          layer.outputNorm = format.norm(file, h, "ffn-output-norm");
          file.finish();
          result.files.push_back(file.record());
        }
        WeightFile head = loader.head();
        auto frequencies = head.section(layout.rotaryPairs * sizeof(float), "rope-frequencies");
        for (auto &layer : result.layers)
          if (layer.gate)
            layer.frequencies = frequencies;
        result.finalNorm = format.norm(head, h, "final-norm");
        result.logitsProjection = format.projection(head, layout.vocabularySize, h, "logits");
        result.logitsProjection.destination = ops::FloatOutput::Float32;
        head.finish();
        result.files.push_back(head.record());
        WeightFile embedding = loader.embedding();
        result.tokenEmbedding = format.embedding(embedding, layout.vocabularySize, h);
        embedding.finish();
        result.files.push_back(embedding.record());
        return result;
      });
}

} // namespace splash::model

namespace splash::model {
QwenTargetScratchBytes qwenTargetScratchBytes(const Lfm3Layout &l, const QwenTargetGeometry &g, uint32_t, uint64_t) {
  return {.decode = uint64_t{l.layers - l.attentionLayerCount()} * g.stepRows() * l.hiddenSize * sizeof(float)};
}
class Lfm3Target final : public QwenTarget {
  const Lfm3Weights &weights_;
  metal::MetalBuffer tape_;
  using Params = std::array<uint32_t, 4>;
  using Buffer = metal::MetalBuffer;
  static void norm(metal::CommandGraph &graph, Buffer input, const ops::NormWeights &w, Buffer output, uint32_t n,
                   Buffer skip = {}) {
    ops::lfm3::rms(graph, {input, w.buffer, output, skip ? skip : input}, uint32_t(bool(skip)), n);
  }

public:
  Lfm3Target(const Lfm3Weights &weights, const QwenTargetGeometry &g, metal::MetalBackend &backend,
             const ops::ExecutionPlans &ops)
      : QwenTarget(weights, g, backend, ops), weights_(weights),
        tape_(backend.allocateBuffer(qwenTargetScratchBytes(weights.layout, g, 0, 0).decode,
                                     metal::BufferStorage::Private, "shortconv-tape")) {
    requireLayers(std::span<const Lfm3LayerWeights>(weights.layers));
    requireSharedAttention();
    requireDraftRows(false, false);
  }
  QwenTargetScratchBytes allocatedScratchBytes() const noexcept override {
    return qwenTargetScratchBytes(weights_.layout, geometry_, 0, 0);
  }
  std::vector<Buffer> addPrefill(metal::CommandGraph &graph, std::span<const QwenTargetPrefillChunk> chunks,
                                 const kv::PageStorage &kv, SpilledKvReads &spilled, QwenPrefillLayers layers,
                                 ops::AneFfn *aneFfn) override {
    auto steps = prefillSteps(graph, chunks, kv, spilled, layers, aneFfn);
    for (auto &s : steps)
      planAttention(s);
    return addPrefillLayers(std::span(steps), *this, layers);
  }
  void addHeadBatch(metal::CommandGraph &graph, Buffer h, Buffer final, Buffer logits, uint32_t n,
                    ops::LinearScratch scratch) const override {
    norm(graph, h, weights_.finalNorm, final, n);
    addHead(graph, operators_.linear(), final, logits, n, scratch, {});
  }
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers b,
                      const ops::StepRows &step) const override {
    QwenTarget::addStateCommit(graph, b, step);
    for (uint32_t i = 0; i < step.lanes; ++i)
      ops::lfm3::commit(graph, {tape_, b.auxiliaryIn[i], b.auxiliaryOut[i], b.laneRows, b.retainedRows},
                        Params{i, geometry_.stepRows(), 0, 0}, geometry_.layers - geometry_.attentionLayerCount());
  }
  void addPrefillBegin(PrefillStep &) const {}
  bool attends(uint32_t i) const { return geometry_.isFullAttentionLayer(i); }
  const ops::BlockMoeWeights *moe(uint32_t) const { return nullptr; }
  void addPrefillLayer(PrefillStep &s, uint32_t i) const {
    const auto &l = weights_.layers[i];
    const auto &b = s.buffers;
    const auto &op = linear(s);
    auto &graph = s.graph;
    auto in = b.hidden[i % 2], out = b.hidden[1 - i % 2];
    norm(graph, in, l.inputNorm, b.normalized, s.rows);
    auto tree = s.decode ? s.decode->tree : b.laneRows;
    if (auto *a = std::get_if<QwenAttentionWeights>(&l.mixer)) {
      for (uint32_t j = 0; j < s.sequences.size(); ++j) {
        const auto &q = s.sequences[j];
        ops::lfm3::rope(graph, {b.ropeCos, b.ropeSin, l.frequencies, b.laneRows, tree},
                        Params{j, q.chunk.committed_tokens, uint32_t(s.decode != nullptr),
                               uint32_t(geometry_.kvLayout.windowed(s.attentionLayer))},
                        q.chunk.chunk_tokens);
      }
      addPrefillMixer(s, *a, {}, {b.attentionOutput, {}}, {}, l.gate);
    } else {
      const auto &c = std::get<ShortConvWeights>(l.mixer);
      auto packed = b.denseIntermediate;
      op.add(graph, {.input = b.normalized, .output = packed, .scratch = b.linearScratch}, c.inputProjection,
             op.plan(c.inputProjection, s.rows));
      uint32_t index = i - s.attentionLayer;
      for (uint32_t j = 0; j < s.sequences.size(); ++j) {
        const auto &q = s.sequences[j];
        ops::lfm3::conv(graph, {packed, c.taps, q.auxiliaryIn, b.attentionHidden, tape_, b.laneRows, tree},
                        Params{j, index, uint32_t(s.decode != nullptr), geometry_.stepRows()}, q.chunk.chunk_tokens);
        if (!s.decode) {
          auto history = [&](uint32_t n, Buffer dst) {
            ops::lfm3::history(graph, {packed, q.auxiliaryIn, dst}, Params{q.rowBegin, n, index, 0});
          };
          for (auto &cap : q.stateCaptures)
            history(cap.row, cap.auxiliary);
          history(q.rows, q.auxiliaryOut);
        }
      }
      op.add(graph, {.input = b.attentionHidden, .output = b.attentionOutput, .scratch = b.linearScratch},
             c.outputProjection, op.plan(c.outputProjection, s.rows));
    }
    norm(graph, b.attentionOutput, l.mixerNorm, out, s.rows, in);
    // The sandwich norm must read the complete FFN before adding its residual.
    if (s.aneFfn) s.aneFfn->join(graph);
    norm(graph, out, l.ffnNorm, b.normalized, s.rows);
    if (s.splitsFfn()) {
      s.aneFfn->add(graph, i, b.ffn(), {}, b.attentionOutput, s.rows);
      s.aneFfn->join(graph);
    } else {
      op.addSwiGlu(graph, *denseFfn(l), b.ffn(), {}, b.attentionOutput, s.rows);
    }
    norm(graph, b.attentionOutput, l.outputNorm, out, s.rows, out);
  }
  void addPrefillExperts(PrefillStep &s, uint32_t i) const { addDraftCapture(s, i, s.buffers.hidden[1 - i % 2]); }
  Buffer addPrefillEnd(PrefillStep &s) const {
    auto h = s.buffers.hidden[geometry_.layers % 2];
    if (auto *d = s.decode) {
      norm(s.graph, h, weights_.finalNorm, d->finalHidden, s.rows);
      addHead(s.graph, linear(s), d->finalHidden, d->logits, s.rows, s.buffers.linearScratch, {});
    }
    return h;
  }
};
std::unique_ptr<QwenTarget> makeQwenTarget(const Lfm3Weights &w, const QwenTargetGeometry &g,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &ops, uint32_t) {
  return std::make_unique<Lfm3Target>(w, g, backend, ops);
}
} // namespace splash::model
