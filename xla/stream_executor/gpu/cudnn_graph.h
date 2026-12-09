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

// Graphs of the cuDNN frontend API as dnn::DnnGraph, and the builders of the
// graphs that are not derived from HLO.
//
// The cuDNN frontend API (cudnn_frontend) is implemented by two libraries:
// NVIDIA's cuDNN frontend on top of cuDNN, and the cuDNN compatibility layer of
// the hipDNN frontend on top of hipDNN. What is declared here is written
// against the API alone, and is defined once for each of the two, by the DNN
// plugin of the platform:
//
//   cuDNN:  xla/stream_executor/cuda/cuda_dnn.cc
//   (//xla/stream_executor/cuda:cudnn_plugin) hipDNN:
//   xla/stream_executor/rocm/hip_dnn.cc
//   (//xla/stream_executor/rocm:hipdnn_plugin)
//
// A binary has one of the two. Code that builds, compiles and runs graphs
// through these declarations is the same source for both.

#ifndef XLA_STREAM_EXECUTOR_GPU_CUDNN_GRAPH_H_
#define XLA_STREAM_EXECUTOR_GPU_CUDNN_GRAPH_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "xla/stream_executor/cuda/cudnn_sdpa_score_mod.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream.h"

namespace stream_executor {
namespace gpu {

class CudnnGraph : public dnn::DnnGraph {
 public:
  // What the library behind the cuDNN frontend API keeps with a graph in
  // addition to the frontend graph. Defined along with the member functions.
  struct BackendState;

  explicit CudnnGraph(cudnn_frontend::graph::Graph&& graph);
  // For a graph that comes with its state, as a deserialized one does.
  CudnnGraph(cudnn_frontend::graph::Graph&& graph,
             std::unique_ptr<BackendState> backend_state);
  CudnnGraph(CudnnGraph&& other) noexcept;
  ~CudnnGraph() override;

  // Prepares a graph and checks whether it is generally supported.
  absl::Status Prepare(dnn::DnnSupport*,
                       const DeviceDescription& gpu_device_info,
                       const EngineOptions&) override;
  // Builds single plan of the graph with given ID.
  absl::Status Build(dnn::DnnSupport*, const DeviceDescription& gpu_device_info,
                     std::optional<int64_t> plan_id) override;
  // Builds all the plans
  absl::Status Execute(Stream& stream, absl::Span<DeviceAddressBase> operands,
                       int64_t local_device_ordinal) const override;
  const cudnn_frontend::graph::Graph& Graph() const { return graph_; }
  void InitDropoutState(int64_t local_device_count, int64_t seed,
                        int64_t increment) override {
    dropout_rng_seed_ = seed;
    current_dropout_rng_offset_ = std::vector<int64_t>(local_device_count, 0);
    dropout_rng_offset_increment_ = increment;
  }
  void UpdateDropoutState(int64_t local_device_ordinal) const {
    current_dropout_rng_offset_[local_device_ordinal] +=
        dropout_rng_offset_increment_;
  }
  absl::StatusOr<bool> SupportsExplicitCommandBufferConstruction()
      const override;
  absl::Status PopulateOrUpdateRawCommandBuffer(
      Stream&, absl::Span<DeviceAddressBase> operands, RawCommandBufferHandle,
      bool do_update) override;

  // Serializes the graph with the plan that Build() built, into what
  // dnn::DnnSupport::DeserializeGraph() of the same platform takes.
  absl::StatusOr<std::string> Serialize() const;

  // Returns the size in bytes of the workspace that the plan that Build()
  // built needs for an execution.
  int64_t WorkspaceSize() const;

  // Returns the behavior notes of the plan with the given ID, of a graph that
  // Prepare() succeeded for.
  absl::StatusOr<std::vector<cudnn_frontend::BehaviorNote_t>> PlanBehaviorNotes(
      int64_t plan_id) const;

  // Returns the graph as JSON, for debugging.
  std::string DebugJson();

 private:
  cudnn_frontend::graph::Graph graph_;
  // Set by Prepare() from EngineOptions::force_tensor_ir, and consulted by
  // Build() (which isn't itself passed EngineOptions) to decide whether the
  // TensorIR-specific context-deactivation workaround applies. See the
  // comment on that workaround in Prepare()'s device branch.
  bool force_tensor_ir_ = false;
  int64_t dropout_rng_seed_;
  mutable std::vector<int64_t> current_dropout_rng_offset_;
  int64_t dropout_rng_offset_increment_ = 0;
  std::unique_ptr<BackendState> backend_state_;
  using VariantPack = std::unordered_map<int64_t, void*>;
  VariantPack PackOperands(
      absl::Span<DeviceAddressBase> operands, DeviceAddressBase& workspace,
      std::optional<int64_t> local_device_ordinal = std::nullopt) const;
};

// Runs `fn`, which describes a graph through the cuDNN frontend API, and
// returns its status.
//
// Code that calls the cuDNN frontend API anywhere else than in the member
// functions of CudnnGraph and of the DNN support has to do so from within `fn`:
// the library behind the API may first have to be made usable in the calling
// thread, and may report an error of the caller by an exception, which is
// returned as a status then.
absl::Status WithCudnnFrontend(absl::FunctionRef<absl::Status()> fn);

// Minimum cuDNN runtime for deviceless cuDNN graph compilation.
inline constexpr SemanticVersion kMinDevicelessCudnnVersion{9, 15, 0};

// Returns whether the loaded cuDNN runtime is at least
// kMinDevicelessCudnnVersion. CudnnGraph::Prepare refuses deviceless
// preparation on older runtimes, and with a library other than cuDNN behind
// the cuDNN frontend API, for which this returns false.
bool SupportsDevicelessCudnnCompilation();

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_descriptor,
    const dnn::MatmulTensorDescriptor& k_descriptor,
    const dnn::MatmulTensorDescriptor& v_descriptor,
    const dnn::TensorDescriptor& o_descriptor,
    std::optional<dnn::TensorDescriptor> bias_descriptor,
    std::optional<dnn::TensorDescriptor> stats_descriptor,
    std::optional<dnn::TensorDescriptor> page_table_k_descriptor,
    std::optional<dnn::TensorDescriptor> page_table_v_descriptor, double scale,
    bool use_dropout, std::optional<double> dropout_rate,
    dnn::FMHAMaskKind mask_type, int sliding_window_length,
    int max_seg_per_batch, ScoreModFunc* score_mod);

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionF8OperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_descriptor,
    const dnn::MatmulTensorDescriptor& k_descriptor,
    const dnn::MatmulTensorDescriptor& v_descriptor,
    const dnn::TensorDescriptor& o_descriptor,
    const std::optional<dnn::TensorDescriptor>& stats_descriptor, double scale,
    dnn::FMHAMaskKind mask_type);

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionBackwardOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_desc,
    const dnn::MatmulTensorDescriptor& k_desc,
    const dnn::MatmulTensorDescriptor& p_desc,
    const dnn::MatmulTensorDescriptor& v_desc,
    const dnn::MatmulTensorDescriptor& do_desc,
    const dnn::TensorDescriptor& dq_desc, const dnn::TensorDescriptor& dk_desc,
    const dnn::TensorDescriptor& dv_desc,
    const std::optional<dnn::TensorDescriptor> bias_descriptor,
    const std::optional<dnn::TensorDescriptor> dbias_descriptor,
    std::optional<double> dropout_rate, std::optional<int64_t> seed,
    double scale, bool use_dropout, bool use_bias,
    const dnn::FMHAMaskKind mask_type, bool force_deterministic,
    const int sliding_window_length, const int max_seg_per_batch,
    ScoreModFunc* score_mod);

absl::StatusOr<CudnnGraph> GetCudnnFlashAttentionBackwardF8OperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::MatmulTensorDescriptor& q_desc,
    const dnn::MatmulTensorDescriptor& k_desc,
    const dnn::MatmulTensorDescriptor& p_desc,
    const dnn::MatmulTensorDescriptor& v_desc,
    const dnn::MatmulTensorDescriptor& do_desc,
    const dnn::TensorDescriptor& dq_desc, const dnn::TensorDescriptor& dk_desc,
    const dnn::TensorDescriptor& dv_desc, double scale,
    dnn::FMHAMaskKind mask_type);

absl::StatusOr<CudnnGraph> GetCudnnBlockScaledDotOperationGraph(
    dnn::DnnSupport* dnn_support, const DeviceDescription& gpu_device_info,
    const dnn::TensorDescriptor& lhs_data,
    const dnn::TensorDescriptor& lhs_scale,
    const dnn::TensorDescriptor& rhs_data,
    const dnn::TensorDescriptor& rhs_scale, dnn::DataType result_type,
    int block_size, bool has_global_scale);

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_GPU_CUDNN_GRAPH_H_
