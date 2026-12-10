/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <memory>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/nvptx_compiler.h"
#include "xla/backends/gpu/tests/dnn_graph_test_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

std::optional<std::string> DnnGraphTestSkipReason(
    const se::DeviceDescription& device_description) {
  if (!device_description.cuda_compute_capability().IsAtLeastAmpere() ||
      device_description.dnn_version().major_version() < 9) {
    return "cuDNN GEMM fusion is not tested before Ampere / cuDNN 9.";
  }
  return std::nullopt;
}

std::unique_ptr<GpuCompiler> CreateDnnGraphTestCompiler() {
  return std::make_unique<NVPTXCompiler>();
}

absl::StatusOr<bool> SerializedDnnGraphHasPointwise(
    absl::string_view serialized_graph, absl::string_view mode) {
  // cuDNN: a graph is serialized as the UBJSON form of its JSON description.
  const nlohmann::json graph = nlohmann::json::from_ubjson(
      serialized_graph.begin(), serialized_graph.end());
  for (const auto& node : graph["nodes"]) {
    if (node.value("mode", "") == mode) {
      return true;
    }
  }
  return false;
}

}  // namespace xla::gpu
