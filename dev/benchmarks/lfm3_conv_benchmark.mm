// Compare the tree-capable and row-reusing LFM prefill convolution kernels.
// lfm3-conv-benchmark METALLIB: median GPU microseconds, alternating AB/BA.
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/VerifyTree.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc != 2) return 2;
      using namespace splash::metal;
      MetalBackend backend(argv[1]);
      auto allocate = [&](uint64_t size) {
        auto buffer = backend.allocateBuffer(size, BufferStorage::Shared, "LFM convolution benchmark");
        std::memset(buffer.contents(), 0, size);
        return buffer;
      };
      auto input = allocate(2048ull * 6144 * 2), weights = allocate(2048 * 7 * 4);
      auto history = allocate(6 * 2048 * 4), output = allocate(2048ull * 2048 * 2);
      auto lanes = allocate(sizeof(SplashLaneRows)), unused = allocate(4096);
      auto *values = static_cast<uint16_t *>(input.contents());
      for (uint32_t i = 0; i < 2048u * 6144; ++i) values[i] = uint16_t(0x3e00 + i % 512);
      auto *taps = static_cast<float *>(weights.contents());
      for (uint32_t i = 0; i < 2048 * 7; ++i) taps[i] = (int(i % 13) - 6) / 32.f;
      for (uint32_t rows : {64u, 512u, 1024u, 2016u, 2048u}) {
        *static_cast<SplashLaneRows *>(lanes.contents()) = {.first = 0, .rows = rows};
        auto time = [&](bool tiled) {
          CommandGraph graph;
          for (uint32_t i = 0; i < 16; ++i)
            graph.add(tiled ? "lfm3_conv_prefill" : "lfm3_conv",
                      {input, weights, history, output, unused, lanes, unused},
                      std::array<uint32_t, 4>{0, 0, 0, 0},
                      {8, tiled ? (rows + 3) / 4 : rows, 1}, {256, 1, 1});
          return backend.submitCommandAsync(graph.dispatches()).wait().gpuSeconds * 1e6 / 16;
        };
        for (int i = 0; i < 3; ++i) { time(false); time(true); }
        std::array<std::vector<double>, 2> samples;
        for (int round = 0; round < 10; ++round)
          for (int i = 0; i < 2; ++i) {
            const int which = (round & 1) ? 1 - i : i;
            samples[which].push_back(time(which));
          }
        for (auto &sample : samples) std::sort(sample.begin(), sample.end());
        std::printf("%u rows: original %.2f us, reuse %.2f us, speedup %.3fx\n", rows,
                    samples[0][5], samples[1][5], samples[0][5] / samples[1][5]);
      }
    } catch (const std::exception &error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
  }
}
