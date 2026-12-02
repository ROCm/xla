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

#ifndef XLA_STREAM_EXECUTOR_ROCM_ROCM_HIPDNN_H_
#define XLA_STREAM_EXECUTOR_ROCM_ROCM_HIPDNN_H_

// The hipDNN Graph API as XLA uses it on ROCm.
//
// This header must not include hipDNN (or any other ROCm) headers: it is the
// boundary behind which the hipDNN frontend, its handles, engine selection
// and plan state live. Everything above it describes graphs with the
// vendor-neutral HipDnnGraphSpec proto. The implementation is selected at
// build time: rocm_hipdnn.cc when the ROCm toolkit ships a usable hipDNN,
// rocm_hipdnn_stub.cc otherwise.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor {
namespace gpu {

// The hipDNN stack in use.
struct HipDnnInfo {
  // The frontend XLA was built against and the backend library that was
  // loaded, as "major.minor.patch[.tweak]".
  std::string frontend_version;
  std::string backend_version;
  // File names of the engine plugins (providers) the backend loaded, sorted.
  std::vector<std::string> engine_plugins;

  // Identifies the stack for cache keys: two processes with equal identities
  // select engines from the same set.
  std::string Identity() const {
    return absl::StrCat("hipdnn-", frontend_version, "/", backend_version, "[",
                        absl::StrJoin(engine_plugins, ","), "]");
  }
};

struct HipDnnPlanRequest {
  // Only consider engines that guarantee bit-reproducible results.
  bool require_determinism = false;
  // The engine to build the plan with. If unset, hipDNN's heuristic chooses.
  std::optional<int64_t> engine_id;
};

struct HipDnnPlanInfo {
  int64_t engine_id = 0;
  std::string engine_name;
  int64_t workspace_size = 0;
};

// Counters for tests and diagnostics. They only ever increase.
struct HipDnnStats {
  int64_t plans_built = 0;
  int64_t graphs_loaded = 0;
  // Successful executions of loaded graphs and of norm runners.
  int64_t executions = 0;
};

// The hipDNN graph backend of one StreamExecutor. Thread-safe.
//
// Nothing is loaded when the object is created: the backend library is
// resolved by the first call that needs it. If the library, a compatible
// version of it, or its engine plugins are missing, calls fail with a status
// that says so; they never abort.
class HipDnn {
 public:
  virtual ~HipDnn() = default;

  virtual absl::StatusOr<HipDnnInfo> Info() = 0;

  // Reports the plan hipDNN would run `spec` with, without keeping it.
  // Returns kUnimplemented if no engine accepts the graph under `request`.
  virtual absl::StatusOr<HipDnnPlanInfo> Probe(
      const HipDnnGraphSpec& spec, const HipDnnPlanRequest& request) = 0;

  // Builds a plan for `spec` and returns a serialized HipDnnCompiledGraph that
  // records the chosen engine and the workspace the plan needs.
  virtual absl::StatusOr<std::string> Compile(
      const HipDnnGraphSpec& spec, const HipDnnPlanRequest& request) = 0;

  // Rebuilds a graph compiled by Compile() for execution on `stream`'s device,
  // with the recorded engine. Fails if that engine is gone or would need more
  // workspace than was recorded.
  virtual absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> Load(
      Stream& stream, absl::string_view serialized_compiled_graph) = 0;

  // Returns a runner for a single-node layer-norm graph. `engine_id` and
  // `workspace_size` are the values recorded when the graph was probed; the
  // operands of the returned runner follow the tensors' operand indices.
  virtual absl::StatusOr<std::unique_ptr<const dnn::NormRunner>> NormRunner(
      const HipDnnGraphSpec& spec, int64_t engine_id,
      int64_t workspace_size) = 0;

  virtual HipDnnStats stats() const = 0;
};

// Whether hipDNN support was compiled into this binary.
bool IsHipDnnCompiledIn();

// Creates the hipDNN backend of `executor`. Returns kUnimplemented, with the
// reason, if hipDNN support was not compiled in.
absl::StatusOr<std::unique_ptr<HipDnn>> CreateHipDnn(StreamExecutor* executor);

// Parses a HipDnnCompiledGraph serialized by HipDnn::Compile().
inline absl::StatusOr<HipDnnCompiledGraph> ParseHipDnnCompiledGraph(
    absl::string_view serialized_compiled_graph) {
  HipDnnCompiledGraph compiled;
  if (!compiled.ParseFromArray(serialized_compiled_graph.data(),
                               serialized_compiled_graph.size())) {
    return absl::InvalidArgumentError(
        "The executable does not contain a valid compiled hipDNN graph.");
  }
  return compiled;
}

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_ROCM_HIPDNN_H_
