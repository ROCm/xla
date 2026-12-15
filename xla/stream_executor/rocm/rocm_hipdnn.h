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
#include "xla/stream_executor/device_address_allocator.h"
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

// Where HipDnn keeps what its measurements find between processes.
//
// A measurement runs a graph with every engine that accepts it, which is what
// compiling a module with hipDNN graphs mostly takes. With a directory, the
// outcome of every measurement is written to a file of its own in the
// subdirectory "hipdnn" (see hipdnn_measurement_cache.h), and a graph that
// has a file there is not run: its engine is the one that was chosen when it
// was measured, on the same device and with the same hipDNN, by whichever
// process did. Nothing of the engine has run on the device then, so what an
// engine does once (MIOpen's search for its algorithm) happens when the plan
// first executes instead.
//
// The files are not checked against anything else that may have changed
// since: a directory is as good as the measurements in it, and deleting it is
// how they are made again.
struct HipDnnMeasurementCache {
  // Empty: measurements are remembered by the HipDnn object only.
  std::string directory;
  // Take what the directory has.
  bool read = true;
  // Add what is measured to the directory.
  bool write = true;

  bool reads() const { return !directory.empty() && read; }
  bool writes() const { return !directory.empty() && write; }
};

struct HipDnnPlanRequest {
  // Only consider engines that guarantee bit-reproducible results.
  bool require_determinism = false;
  // The engine to build the plan with. If unset, hipDNN chooses: by
  // measurement if `measure` is set, by its heuristic otherwise.
  std::optional<int64_t> engine_id;
  // Choose the engine by running the graph. hipDNN often has several engines
  // for a graph, and the first one of its heuristic is not always the fastest
  // one. With this set, every engine that accepts the graph executes it on
  // the device, on scratch operands (zeros, and sequence lengths spread from
  // short to full over a batch), and the plan of the fastest one is reported
  // together with its time. A graph is measured once per HipDnn, and once
  // per `cache` if that names a directory. If
  // it cannot be measured (the device has no memory for its operands, or the
  // operands cannot be made up), the heuristic chooses and no time is
  // reported. Ignored if `engine_id` is set.
  //
  // The choice depends on timing, so compilations that have to be
  // reproducible must not set this.
  bool measure = false;
  // Where the scratch operands of a measurement come from. If null, they are
  // allocated from the device directly.
  DeviceAddressAllocator* allocator = nullptr;
  // Where measurements are kept between processes.
  HipDnnMeasurementCache cache;
  // With `measure`: only report what is remembered of a measurement of the
  // graph, by this HipDnn or in `cache`. Nothing runs and no plan is built;
  // the answer is kNotFound if the graph has not been measured. This is for
  // a caller that wants to know what a graph takes before it asks for its
  // plan, which is not free for every graph. A plan that is reported this
  // way is the one that was measured: nothing has checked that the engine
  // still builds it, and its workspace_size is the one it had then.
  bool remembered_only = false;
};

struct HipDnnPlanInfo {
  int64_t engine_id = 0;
  std::string engine_name;
  int64_t workspace_size = 0;
  // What one execution of the plan took on the device, in milliseconds. Only
  // set for plans that were chosen by measurement.
  std::optional<double> execution_ms;
};

// Counters for tests and diagnostics. They only ever increase.
struct HipDnnStats {
  // Every plan that was built, the candidates of measurements included.
  int64_t plans_built = 0;
  int64_t graphs_loaded = 0;
  // Successful executions of loaded graphs and of norm runners. The
  // executions of measurements do not count.
  int64_t executions = 0;
  // Graphs whose engine was chosen by measurement. A graph that is asked for
  // again is not measured again.
  int64_t graphs_measured = 0;
  // Graphs and copies that were not measured because a HipDnnMeasurementCache
  // had them.
  int64_t measurements_reused = 0;
  // How often hipDNN's handle was bound to a stream. Calls that follow each
  // other on one stream bind it once.
  int64_t stream_bindings = 0;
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

  // Measures what it takes the device to copy `byte_size` bytes from one of
  // its buffers to another one, in milliseconds. This is what the cheapest
  // kernel that reads and writes that much data costs, and with it what an
  // elementwise operation costs as a kernel of its own: the yardstick for a
  // graph that fuses such an operation with something else. A size is
  // measured once per HipDnn; `allocator` and `cache` are as in
  // HipDnnPlanRequest.
  virtual absl::StatusOr<double> MeasureCopy(
      int64_t byte_size, DeviceAddressAllocator* allocator,
      const HipDnnMeasurementCache& cache) = 0;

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

  // Tells the backend that `stream` is about to be destroyed. hipDNN's handle
  // stays bound to the stream of the last execution, and a later execution on
  // the same stream does not bind it again: binding makes MIOpen query the
  // device, which takes about as long as launching a small kernel. A stream
  // that is created later can have the address of one that is gone, so the
  // binding to a stream is forgotten when the stream goes away.
  virtual void NotifyStreamDestroyed(Stream* stream) {}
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
