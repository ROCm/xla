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

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "xla/backends/gpu/amdgpu_compiler.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/tests/dnn_graph_test_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu/cudnn_graph.h"
#include "xla/stream_executor/rocm/hip_dnn_graph.pb.h"

namespace xla::gpu {

std::optional<std::string> DnnGraphTestSkipReason(
    const se::DeviceDescription& device_description) {
  // hipDNN: the tests are built where XLA is built with hipDNN, and run on
  // every device of ROCm. A hipDNN that cannot be used fails them.
  return std::nullopt;
}

std::unique_ptr<GpuCompiler> CreateDnnGraphTestCompiler() {
  return std::make_unique<AMDGPUCompiler>();
}

absl::StatusOr<bool> SerializedDnnGraphHasPointwise(
    absl::string_view serialized_graph, absl::string_view mode) {
  // hipDNN: a graph is serialized in an envelope, see
  // CudnnGraph::Serialize() in hip_dnn.cc. hipDNN describes the graph of the
  // envelope as JSON, in which a pointwise operation has its mode by the name
  // that the cuDNN frontend has for it, in lower case.
  se::gpu::HipDnnGraphProto proto;
  if (!proto.ParseFromString(serialized_graph)) {
    return absl::InvalidArgumentError("Not a serialized hipDNN graph.");
  }
  std::string json;
  ABSL_RETURN_IF_ERROR(se::gpu::WithCudnnFrontend([&]() -> absl::Status {
    cudnn_frontend::graph::Graph graph;
    const std::vector<uint8_t> data(proto.graph().begin(), proto.graph().end());
    const cudnn_frontend::error_t error = graph.deserialize(data);
    if (error.is_bad()) {
      return absl::InternalError(error.get_message());
    }
    json = graph.print();
    return absl::OkStatus();
  }));
  return absl::StrContains(
      json,
      absl::StrCat("\"operation\":\"", absl::AsciiStrToLower(mode), "\""));
}

}  // namespace xla::gpu
