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

// hipDNN graph support for ROCm, on hipDNN's native C++ frontend.
//
// HipDnnGraph and HipDnnSupport are the counterparts of CudnnGraph and of the
// graph part of CudnnSupport in xla/stream_executor/cuda/cuda_dnn.h, and keep
// their structure. Everything else that DnnSupport offers stays with MIOpen,
// which HipDnnSupport forwards it to.
//
// hipDNN is loaded at run time, at the first call that needs it, see
// CheckHipDnnAvailable(). Code that includes this header must be compiled with
// -fexceptions, which the hipDNN frontend requires.

#ifndef XLA_STREAM_EXECUTOR_ROCM_HIP_DNN_H_
#define XLA_STREAM_EXECUTOR_ROCM_HIP_DNN_H_

// The C library defines major() and minor() as macros in <sys/types.h> before
// glibc 2.28, and the hipDNN frontend has a struct with members of these names.
#include <sys/types.h>
#undef major
#undef minor

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "hipdnn_frontend.hpp"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/scratch_allocator.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/protobuf/dnn.pb.h"

namespace stream_executor {
namespace gpu {

class HipDnnSupport;

class HipDnnGraph : public dnn::DnnGraph {
 public:
  explicit HipDnnGraph(hipdnn_frontend::graph::Graph&& graph)
      : graph_(std::move(graph)) {}
  // hipDNN: unlike a CudnnGraph, a graph has to be destroyed the way it is
  // built: with the compilation handle of its device held. The engines of
  // hipDNN keep what they know about the plans of a graph with the handle that
  // the plans were built with, in state that is not synchronized, and take it
  // from there when the graph is destroyed. Graphs are destroyed on any
  // thread: the autotuner compiles the plans of a fusion, and other fusions,
  // on several.
  HipDnnGraph(HipDnnGraph&& other) noexcept;
  HipDnnGraph& operator=(HipDnnGraph&& other) noexcept;
  ~HipDnnGraph() override;
  // Prepares a graph and checks whether it is generally supported.
  //
  // hipDNN: there is no deviceless mode. The DnnSupport must be that of a ROCm
  // device, otherwise this returns an Unimplemented error.
  absl::Status Prepare(dnn::DnnSupport*,
                       const DeviceDescription& gpu_device_info,
                       const EngineOptions&) override;
  // Builds single plan of the graph with given ID, or the plan that hipDNN
  // ranks first if no ID is given.
  absl::Status Build(dnn::DnnSupport*, const DeviceDescription& gpu_device_info,
                     std::optional<int64_t> plan_id) override;
  // Executes the plan of the graph on `stream`. The operands are the buffers
  // of the graph's tensors in the order of their UIDs, followed by the
  // workspace if WorkspaceSize() is not zero.
  absl::Status Execute(Stream& stream, absl::Span<DeviceAddressBase> operands,
                       int64_t local_device_ordinal) const override;
  const hipdnn_frontend::graph::Graph& Graph() const { return graph_; }
  // hipDNN: the size in bytes of the workspace of the graph, which is the one
  // that hipDNN reported for the plan when Build() built it. It stands in for
  // Graph().get_workspace_size(), which CudnnGraph's users call: for a
  // convolution, the workspace of a plan depends on the state of MIOpen's find
  // database when the plan is built, and DeserializeGraph() builds the plan
  // again. This size is the one that Serialize() records and that
  // DeserializeGraph() holds the plan it builds to.
  absl::StatusOr<int64_t> WorkspaceSize() const;
  // hipDNN: serializes the graph for HipDnnSupport::DeserializeGraph(), as a
  // HipDnnGraphProto. It stands in for Graph().serialize(), which CudnnGraph's
  // users call: hipDNN leaves the execution plans of the MIOpen engines out of
  // what it serializes, so that the engine of the plan and WorkspaceSize()
  // have to be recorded with the graph. Requires a successful Build().
  absl::StatusOr<std::string> Serialize() const;
  // hipDNN: the graphs that XLA builds have no dropout.
  void InitDropoutState(int64_t local_device_count, int64_t seed,
                        int64_t increment) override {}
  absl::StatusOr<bool> SupportsExplicitCommandBufferConstruction()
      const override;
  absl::Status PopulateOrUpdateRawCommandBuffer(
      Stream&, absl::Span<DeviceAddressBase> operands, RawCommandBufferHandle,
      bool do_update) override;

 private:
  friend class HipDnnSupport;

  // What is known about the execution plan of graph_ when it was compiled.
  struct ExecutionPlan {
    // Id of the hipDNN engine the plan was built on.
    int64_t engine_id;
    // Size in bytes of the workspace the plan needed.
    int64_t workspace_size;
  };

  hipdnn_frontend::graph::Graph graph_;
  // Set by Build(), and by HipDnnSupport::DeserializeGraph() from the
  // serialized graph.
  std::optional<ExecutionPlan> execution_plan_;
  // The DNN support with whose compilation handle the plans of graph_ are
  // built: set by Prepare() and by HipDnnSupport::DeserializeGraph(), null
  // before. Not owned. It is the DNN support of the device, which outlives the
  // graphs of the device.
  const HipDnnSupport* hipdnn_support_ = nullptr;
  // Destroys the graph and its plans, with the compilation handle held, and
  // leaves graph_ empty.
  void DestroyGraph();
  using VariantPack = std::unordered_map<int64_t, void*>;
  VariantPack PackOperands(absl::Span<DeviceAddressBase> operands,
                           DeviceAddressBase& workspace) const;
};

// hipdnn-library based DNN support: hipDNN for graphs, MIOpen for everything
// else that DnnSupport offers. For details on the interface functions, see
// dnn.h.
//
// When XLA is built with hipDNN, this is the DNN support of every ROCm device,
// whether or not hipDNN is used. hipDNN is loaded, and the hipDNN handles of
// the device are created, at the first call that needs them.
//
// hipDNN: unlike CudnnSupport, which implements all of DnnSupport itself, this
// class adds graphs to what MIOpenSupport (rocm_dnn.h) implements. It wraps a
// MIOpenSupport instead of deriving from it, because no class outside
// rocm_dnn.cc can derive from MIOpenSupport: its destructor is implicit, and
// the class of one of its members, MIOpenAccess, is complete in rocm_dnn.cc
// only. Every virtual member function of DnnSupport except DeserializeGraph
// therefore has to be overridden here, to forward to the MIOpenSupport: also
// those that MIOpenSupport leaves as they are in DnnSupport, so that the rule
// has no exceptions. A virtual member function that is added to DnnSupport has
// to be added here too. hip_dnn_support_test fails until it is.
class HipDnnSupport : public dnn::DnnSupport {
 public:
  explicit HipDnnSupport(StreamExecutor* parent);
  // For tests: wraps `miopen` instead of a new MIOpenSupport.
  HipDnnSupport(StreamExecutor* parent,
                std::unique_ptr<dnn::DnnSupport> miopen);
  ~HipDnnSupport() override;

  absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> DeserializeGraph(
      Stream& stream, absl::string_view serialized_data,
      const std::optional<dnn::DnnGraphTargetDevice>& target_device)
      const override;

  // Forwards to MIOpen, and forgets the stream for hipDNN.
  void NotifyStreamDestroyed(Stream* stream) override;

  // The rest of the virtual member functions of DnnSupport, in its order. Each
  // forwards to the function of the same name of MIOpen's DNN support.

  absl::Status Init() override { return miopen_->Init(); }

  absl::StatusOr<dnn::VersionInfo> GetVersion() override {
    return miopen_->GetVersion();
  }

  bool DoBatchNormalizationForward(
      Stream* stream, const DeviceAddress<float>& x,
      const DeviceAddress<float>& scale, const DeviceAddress<float>& offset,
      const DeviceAddress<float>& estimated_mean,
      const DeviceAddress<float>& estimated_variance,
      const DeviceAddress<float>& side_input,
      const dnn::BatchDescriptor& x_desc,
      const dnn::BatchDescriptor& scale_offset_desc, const double epsilon,
      const double exponential_average_factor,
      dnn::ActivationMode activation_mode, DeviceAddress<float>* y,
      DeviceAddress<float>* batch_mean, DeviceAddress<float>* batch_var,
      DeviceAddress<float>* reserve_space_1,
      DeviceAddress<float>* reserve_space_2, bool is_training,
      ScratchAllocator* reserve_space_allocator,
      ScratchAllocator* workspace_allocator) override {
    return miopen_->DoBatchNormalizationForward(
        stream, x, scale, offset, estimated_mean, estimated_variance,
        side_input, x_desc, scale_offset_desc, epsilon,
        exponential_average_factor, activation_mode, y, batch_mean, batch_var,
        reserve_space_1, reserve_space_2, is_training, reserve_space_allocator,
        workspace_allocator);
  }

  bool DoBatchNormalizationForward(
      Stream* stream, const DeviceAddress<Eigen::half>& x,
      const DeviceAddress<float>& scale, const DeviceAddress<float>& offset,
      const DeviceAddress<float>& estimated_mean,
      const DeviceAddress<float>& estimated_variance,
      const DeviceAddress<Eigen::half>& side_input,
      const dnn::BatchDescriptor& x_desc,
      const dnn::BatchDescriptor& scale_offset_desc, const double epsilon,
      const double exponential_average_factor,
      dnn::ActivationMode activation_mode, DeviceAddress<Eigen::half>* y,
      DeviceAddress<float>* batch_mean, DeviceAddress<float>* batch_var,
      DeviceAddress<float>* reserve_space_1,
      DeviceAddress<float>* reserve_space_2, bool is_training,
      ScratchAllocator* reserve_space_allocator,
      ScratchAllocator* workspace_allocator) override {
    return miopen_->DoBatchNormalizationForward(
        stream, x, scale, offset, estimated_mean, estimated_variance,
        side_input, x_desc, scale_offset_desc, epsilon,
        exponential_average_factor, activation_mode, y, batch_mean, batch_var,
        reserve_space_1, reserve_space_2, is_training, reserve_space_allocator,
        workspace_allocator);
  }

  bool DoBatchNormalizationForward(
      Stream* stream, const DeviceAddress<Eigen::bfloat16>& x,
      const DeviceAddress<float>& scale, const DeviceAddress<float>& offset,
      const DeviceAddress<float>& estimated_mean,
      const DeviceAddress<float>& estimated_variance,
      const DeviceAddress<Eigen::bfloat16>& side_input,
      const dnn::BatchDescriptor& x_desc,
      const dnn::BatchDescriptor& scale_offset_desc, const double epsilon,
      const double exponential_average_factor,
      dnn::ActivationMode activation_mode, DeviceAddress<Eigen::bfloat16>* y,
      DeviceAddress<float>* batch_mean, DeviceAddress<float>* batch_var,
      DeviceAddress<float>* reserve_space_1,
      DeviceAddress<float>* reserve_space_2, bool is_training,
      ScratchAllocator* reserve_space_allocator,
      ScratchAllocator* workspace_allocator) override {
    return miopen_->DoBatchNormalizationForward(
        stream, x, scale, offset, estimated_mean, estimated_variance,
        side_input, x_desc, scale_offset_desc, epsilon,
        exponential_average_factor, activation_mode, y, batch_mean, batch_var,
        reserve_space_1, reserve_space_2, is_training, reserve_space_allocator,
        workspace_allocator);
  }

  bool DoBatchNormalizationBackward(
      Stream* stream, const DeviceAddress<float>& y_backprop,
      const DeviceAddress<float>& x, const DeviceAddress<float>& scale,
      const DeviceAddress<float>& offset, const DeviceAddress<float>& mean,
      const DeviceAddress<float>& inv_var, const DeviceAddress<float>& y,
      const dnn::BatchDescriptor& x_desc,
      const dnn::BatchDescriptor& scale_offset_desc, const double epsilon,
      dnn::ActivationMode activation_mode, DeviceAddress<float>* x_backprop,
      DeviceAddress<float>* scale_backprop,
      DeviceAddress<float>* offset_backprop,
      DeviceAddress<float>* side_input_backprop,
      DeviceAddress<uint8_t>* reserve_space_data,
      ScratchAllocator* workspace_allocator) override {
    return miopen_->DoBatchNormalizationBackward(
        stream, y_backprop, x, scale, offset, mean, inv_var, y, x_desc,
        scale_offset_desc, epsilon, activation_mode, x_backprop, scale_backprop,
        offset_backprop, side_input_backprop, reserve_space_data,
        workspace_allocator);
  }

  bool DoBatchNormalizationBackward(
      Stream* stream, const DeviceAddress<Eigen::half>& y_backprop,
      const DeviceAddress<Eigen::half>& x, const DeviceAddress<float>& scale,
      const DeviceAddress<float>& offset, const DeviceAddress<float>& mean,
      const DeviceAddress<float>& inv_var, const DeviceAddress<Eigen::half>& y,
      const dnn::BatchDescriptor& x_desc,
      const dnn::BatchDescriptor& scale_offset_desc, const double epsilon,
      dnn::ActivationMode activation_mode,
      DeviceAddress<Eigen::half>* x_backprop,
      DeviceAddress<float>* scale_backprop,
      DeviceAddress<float>* offset_backprop,
      DeviceAddress<Eigen::half>* side_input_backprop,
      DeviceAddress<uint8_t>* reserve_space_data,
      ScratchAllocator* workspace_allocator) override {
    return miopen_->DoBatchNormalizationBackward(
        stream, y_backprop, x, scale, offset, mean, inv_var, y, x_desc,
        scale_offset_desc, epsilon, activation_mode, x_backprop, scale_backprop,
        offset_backprop, side_input_backprop, reserve_space_data,
        workspace_allocator);
  }

  bool DoBatchNormalizationBackward(
      Stream* stream, const DeviceAddress<Eigen::bfloat16>& y_backprop,
      const DeviceAddress<Eigen::bfloat16>& x,
      const DeviceAddress<float>& scale, const DeviceAddress<float>& offset,
      const DeviceAddress<float>& mean, const DeviceAddress<float>& inv_var,
      const DeviceAddress<Eigen::bfloat16>& y,
      const dnn::BatchDescriptor& x_desc,
      const dnn::BatchDescriptor& scale_offset_desc, const double epsilon,
      dnn::ActivationMode activation_mode,
      DeviceAddress<Eigen::bfloat16>* x_backprop,
      DeviceAddress<float>* scale_backprop,
      DeviceAddress<float>* offset_backprop,
      DeviceAddress<Eigen::bfloat16>* side_input_backprop,
      DeviceAddress<uint8_t>* reserve_space_data,
      ScratchAllocator* workspace_allocator) override {
    return miopen_->DoBatchNormalizationBackward(
        stream, y_backprop, x, scale, offset, mean, inv_var, y, x_desc,
        scale_offset_desc, epsilon, activation_mode, x_backprop, scale_backprop,
        offset_backprop, side_input_backprop, reserve_space_data,
        workspace_allocator);
  }

  absl::Status DoFusedConvolve(
      Stream* stream, dnn::DataType input_type, dnn::DataType side_input_type,
      dnn::DataType bias_type, dnn::DataType output_type,
      const dnn::BatchDescriptor& conv_input_descriptor,
      DeviceAddressBase conv_input_data, double conv_input_scale,
      const dnn::FilterDescriptor& filter_descriptor,
      DeviceAddressBase filter_data,
      const dnn::ConvolutionDescriptor& convolution_descriptor,
      DeviceAddressBase side_input_data, double side_input_scale,
      const dnn::BatchDescriptor& bias_descriptor, DeviceAddressBase biases,
      dnn::ActivationMode activation_mode,
      const dnn::BatchDescriptor& output_descriptor,
      DeviceAddressBase output_data, ScratchAllocator* scratch_allocator,
      const dnn::AlgorithmConfig& algorithm_config,
      dnn::ProfileResult* output_profile_result) override {
    return miopen_->DoFusedConvolve(
        stream, input_type, side_input_type, bias_type, output_type,
        conv_input_descriptor, conv_input_data, conv_input_scale,
        filter_descriptor, filter_data, convolution_descriptor, side_input_data,
        side_input_scale, bias_descriptor, biases, activation_mode,
        output_descriptor, output_data, scratch_allocator, algorithm_config,
        output_profile_result);
  }

  absl::Status CudnnReorderConvolutionFilterAndBias(
      Stream* stream, const dnn::FilterDescriptor& filter_descriptor,
      const DeviceAddress<int8_t>& filter_input,
      DeviceAddress<int8_t>* filter_output,
      std::optional<const DeviceAddress<float>> bias_input,
      std::optional<DeviceAddress<float>> bias_output) override {
    return miopen_->CudnnReorderConvolutionFilterAndBias(
        stream, filter_descriptor, filter_input, filter_output,
        std::move(bias_input), std::move(bias_output));
  }

  absl::Status GetConvolveRunners(
      dnn::ConvolutionKind kind, dnn::DataType input_type,
      dnn::DataType output_type, Stream* stream,
      const dnn::BatchDescriptor& input_descriptor,
      DeviceAddressBase input_data,
      const dnn::FilterDescriptor& filter_descriptor,
      DeviceAddressBase filter_data,
      const dnn::BatchDescriptor& output_descriptor,
      DeviceAddressBase output_data,
      const dnn::ConvolutionDescriptor& convolution_descriptor,
      bool use_fallback, ScratchAllocator* scratch_allocator,
      const EngineOptions& engine_options,
      std::vector<std::unique_ptr<const dnn::ConvRunner>>* out_exec_plans)
      override {
    return miopen_->GetConvolveRunners(
        kind, input_type, output_type, stream, input_descriptor, input_data,
        filter_descriptor, filter_data, output_descriptor, output_data,
        convolution_descriptor, use_fallback, scratch_allocator, engine_options,
        out_exec_plans);
  }

  absl::StatusOr<std::unique_ptr<const dnn::ConvRunner>> ConvolveRunnerFromDesc(
      Stream* stream, const dnn::AlgorithmDesc& algorithm_desc,
      dnn::ConvolutionKind kind, dnn::DataType element_type,
      dnn::DataType output_type, const dnn::BatchDescriptor& input_descriptor,
      const dnn::FilterDescriptor& filter_descriptor,
      const dnn::BatchDescriptor& output_descriptor,
      const dnn::ConvolutionDescriptor& convolution_descriptor) override {
    return miopen_->ConvolveRunnerFromDesc(
        stream, algorithm_desc, kind, element_type, output_type,
        input_descriptor, filter_descriptor, output_descriptor,
        convolution_descriptor);
  }

  absl::Status GetGraphConvolveRunners(
      dnn::ConvolutionKind kind, dnn::DataType input_type,
      dnn::DataType output_type, Stream* stream,
      const dnn::BatchDescriptor& input_descriptor,
      const dnn::FilterDescriptor& filter_descriptor,
      const dnn::BatchDescriptor& output_descriptor,
      const dnn::ConvolutionDescriptor& convolution_descriptor,
      bool use_fallback, const EngineOptions& engine_options,
      std::vector<std::unique_ptr<const dnn::GraphConvRunner>>* out_exec_plans,
      std::string serialized_graph) override {
    return miopen_->GetGraphConvolveRunners(
        kind, input_type, output_type, stream, input_descriptor,
        filter_descriptor, output_descriptor, convolution_descriptor,
        use_fallback, engine_options, out_exec_plans,
        std::move(serialized_graph));
  }

  absl::StatusOr<std::unique_ptr<const dnn::GraphConvRunner>>
  GraphConvolveRunnerFromDesc(
      Stream* stream, const dnn::AlgorithmDesc& algorithm_desc,
      dnn::ConvolutionKind kind, dnn::DataType element_type,
      dnn::DataType output_type, const dnn::BatchDescriptor& input_descriptor,
      const dnn::FilterDescriptor& filter_descriptor,
      const dnn::BatchDescriptor& output_descriptor,
      const dnn::ConvolutionDescriptor& convolution_descriptor,
      std::string serialized_graph) override {
    return miopen_->GraphConvolveRunnerFromDesc(
        stream, algorithm_desc, kind, element_type, output_type,
        input_descriptor, filter_descriptor, output_descriptor,
        convolution_descriptor, std::move(serialized_graph));
  }

  absl::Status GetFusedConvolveRunners(
      dnn::ConvolutionKind kind, dnn::DataType element_type,
      dnn::DataType bias_type, dnn::DataType output_type,
      double conv_input_scale, double side_input_scale, double leakyrelu_alpha,
      Stream* stream, const dnn::BatchDescriptor& input_descriptor,
      const dnn::FilterDescriptor& filter_descriptor,
      const dnn::BatchDescriptor& bias_descriptor,
      const dnn::BatchDescriptor& output_descriptor,
      const dnn::ConvolutionDescriptor& convolution_descriptor,
      bool use_fallback, dnn::ActivationMode activation_mode,
      const EngineOptions& engine_options,
      std::vector<std::unique_ptr<const dnn::FusedConvRunner>>* out_exec_plans)
      override {
    return miopen_->GetFusedConvolveRunners(
        kind, element_type, bias_type, output_type, conv_input_scale,
        side_input_scale, leakyrelu_alpha, stream, input_descriptor,
        filter_descriptor, bias_descriptor, output_descriptor,
        convolution_descriptor, use_fallback, activation_mode, engine_options,
        out_exec_plans);
  }

  absl::Status GetFusedMatmulRunners(
      dnn::DataType element_type, dnn::DataType bias_type,
      dnn::DataType output_type, Stream* stream, bool trans_a, bool trans_b,
      uint64_t m, uint64_t n, uint64_t k, int64_t lda, int64_t ldb, int64_t ldc,
      dnn::ActivationMode activation_mode, bool use_fallback,
      const EngineOptions& engine_options,
      std::vector<std::unique_ptr<const dnn::FusedMatmulRunner>>*
          out_exec_plans) override {
    return miopen_->GetFusedMatmulRunners(
        element_type, bias_type, output_type, stream, trans_a, trans_b, m, n, k,
        lda, ldb, ldc, activation_mode, use_fallback, engine_options,
        out_exec_plans);
  }

  absl::StatusOr<std::unique_ptr<const dnn::FusedConvRunner>>
  FusedConvolveRunnerFromDesc(
      Stream* stream, const dnn::AlgorithmDesc& algorithm_desc,
      dnn::ConvolutionKind kind, dnn::DataType element_type,
      dnn::DataType bias_type, dnn::DataType output_type, double conv_scale,
      double side_input_scale, double leakyrelu_alpha,
      const dnn::BatchDescriptor& input_descriptor,
      const dnn::FilterDescriptor& filter_descriptor,
      const dnn::BatchDescriptor& bias_descriptor,
      const dnn::BatchDescriptor& output_descriptor,
      const dnn::ConvolutionDescriptor& convolution_descriptor,
      dnn::ActivationMode activation_mode) override {
    return miopen_->FusedConvolveRunnerFromDesc(
        stream, algorithm_desc, kind, element_type, bias_type, output_type,
        conv_scale, side_input_scale, leakyrelu_alpha, input_descriptor,
        filter_descriptor, bias_descriptor, output_descriptor,
        convolution_descriptor, activation_mode);
  }

  absl::StatusOr<std::unique_ptr<const dnn::NormRunner>> NormRunnerFromDesc(
      Stream* stream, const dnn::AlgorithmDesc& algorithm_desc,
      dnn::NormKind kind, double epsilon,
      const dnn::TensorDescriptor& x_descriptor,
      const dnn::TensorDescriptor& scale_descriptor,
      const dnn::TensorDescriptor& y_or_dx_descriptor,
      std::optional<dnn::TensorDescriptor> bias_descriptor,
      std::optional<dnn::TensorDescriptor> dy_descriptor,
      std::optional<dnn::TensorDescriptor> expectation_descriptor,
      std::optional<dnn::TensorDescriptor> norm_factor_descriptor,
      std::optional<dnn::TensorDescriptor> dscale_descriptor,
      std::optional<dnn::TensorDescriptor> dbias_descriptor) override {
    return miopen_->NormRunnerFromDesc(
        stream, algorithm_desc, kind, epsilon, x_descriptor, scale_descriptor,
        y_or_dx_descriptor, std::move(bias_descriptor),
        std::move(dy_descriptor), std::move(expectation_descriptor),
        std::move(norm_factor_descriptor), std::move(dscale_descriptor),
        std::move(dbias_descriptor));
  }

  bool GetMIOpenConvolveAlgorithms(
      dnn::ConvolutionKind kind, dnn::DataType element_type,
      dnn::DataType output_type, Stream* stream,
      const dnn::BatchDescriptor& input_descriptor,
      DeviceAddressBase input_data,
      const dnn::FilterDescriptor& filter_descriptor,
      DeviceAddressBase filter_data,
      const dnn::BatchDescriptor& output_descriptor,
      DeviceAddressBase output_data,
      const dnn::ConvolutionDescriptor& convolution_descriptor,
      ScratchAllocator* scratch_allocator,
      std::vector<dnn::ProfileResult>* out_algorithms) override {
    return miopen_->GetMIOpenConvolveAlgorithms(
        kind, element_type, output_type, stream, input_descriptor, input_data,
        filter_descriptor, filter_data, output_descriptor, output_data,
        convolution_descriptor, scratch_allocator, out_algorithms);
  }

  bool GetRnnAlgorithms(
      std::vector<dnn::AlgorithmDesc>* out_algorithms) override {
    return miopen_->GetRnnAlgorithms(out_algorithms);
  }

  absl::Status DoPoolForward(dnn::DataType element_type, Stream* stream,
                             const dnn::PoolingDescriptor& pooling_dimensions,
                             const dnn::BatchDescriptor& input_dimensions,
                             DeviceAddressBase input_data,
                             const dnn::BatchDescriptor& output_dimensions,
                             DeviceAddressBase output_data,
                             ScratchAllocator* workspace_allocator) override {
    return miopen_->DoPoolForward(
        element_type, stream, pooling_dimensions, input_dimensions, input_data,
        output_dimensions, output_data, workspace_allocator);
  }

  absl::Status DoPoolForward(dnn::DataType element_type, Stream* stream,
                             const dnn::PoolingDescriptor& pooling_dimensions,
                             const EngineOptions& engine_options,
                             const dnn::BatchDescriptor& input_dimensions,
                             DeviceAddressBase input_data,
                             const dnn::BatchDescriptor& output_dimensions,
                             DeviceAddressBase output_data,
                             ScratchAllocator* workspace_allocator) override {
    return miopen_->DoPoolForward(element_type, stream, pooling_dimensions,
                                  engine_options, input_dimensions, input_data,
                                  output_dimensions, output_data,
                                  workspace_allocator);
  }

  absl::Status DoPoolBackward(dnn::DataType element_type, Stream* stream,
                              const dnn::PoolingDescriptor& pooling_dimensions,
                              const dnn::BatchDescriptor& input_dimensions,
                              DeviceAddressBase input_data,
                              const dnn::BatchDescriptor& output_dimensions,
                              DeviceAddressBase output_data,
                              DeviceAddressBase input_diff_data,
                              DeviceAddressBase output_diff_data,
                              ScratchAllocator* workspace_allocator) override {
    return miopen_->DoPoolBackward(
        element_type, stream, pooling_dimensions, input_dimensions, input_data,
        output_dimensions, output_data, input_diff_data, output_diff_data,
        workspace_allocator);
  }

  absl::Status DoPoolBackward(dnn::DataType element_type, Stream* stream,
                              const dnn::PoolingDescriptor& pooling_dimensions,
                              const EngineOptions& engine_options,
                              const dnn::BatchDescriptor& input_dimensions,
                              DeviceAddressBase input_data,
                              const dnn::BatchDescriptor& output_dimensions,
                              DeviceAddressBase output_data,
                              DeviceAddressBase input_diff_data,
                              DeviceAddressBase output_diff_data,
                              ScratchAllocator* workspace_allocator) override {
    return miopen_->DoPoolBackward(
        element_type, stream, pooling_dimensions, engine_options,
        input_dimensions, input_data, output_dimensions, output_data,
        input_diff_data, output_diff_data, workspace_allocator);
  }

  bool DoNormalizeWithDimensions(
      Stream* stream, const dnn::NormalizeDescriptor& normalize_descriptor,
      const dnn::BatchDescriptor& dimensions,
      const DeviceAddress<float>& input_data,
      DeviceAddress<float>* output_data) override {
    return miopen_->DoNormalizeWithDimensions(
        stream, normalize_descriptor, dimensions, input_data, output_data);
  }

  bool DoNormalizeBackwardWithDimensions(
      Stream* stream, const dnn::NormalizeDescriptor& normalize_descriptor,
      const dnn::BatchDescriptor& dimensions,
      const DeviceAddress<float>& raw_data,
      const DeviceAddress<float>& normalized_data,
      const DeviceAddress<float>& normalized_variable_gradient,
      DeviceAddress<float>* raw_variable_gradient,
      ScratchAllocator* workspace_allocator) override {
    return miopen_->DoNormalizeBackwardWithDimensions(
        stream, normalize_descriptor, dimensions, raw_data, normalized_data,
        normalized_variable_gradient, raw_variable_gradient,
        workspace_allocator);
  }

  absl::StatusOr<std::unique_ptr<dnn::RnnDescriptor>> CreateRnnDescriptor(
      int num_layers, int hidden_size, int input_size, int cell_size,
      int batch_size, dnn::RnnInputMode input_mode,
      dnn::RnnDirectionMode direction_mode, dnn::RnnMode rnn_mode,
      dnn::DataType data_type, const dnn::AlgorithmConfig& algorithm_config,
      const EngineOptions& engine_options, float dropout, uint64_t seed,
      ScratchAllocator* state_allocator, bool use_padded_io) override {
    return miopen_->CreateRnnDescriptor(
        num_layers, hidden_size, input_size, cell_size, batch_size, input_mode,
        direction_mode, rnn_mode, data_type, algorithm_config, engine_options,
        dropout, seed, state_allocator, use_padded_io);
  }

  absl::StatusOr<std::unique_ptr<dnn::RnnSequenceTensorDescriptor>>
  CreateRnnSequenceTensorDescriptor(int max_seq_length, int batch_size,
                                    int data_size,
                                    dnn::DataType data_type) override {
    return miopen_->CreateRnnSequenceTensorDescriptor(
        max_seq_length, batch_size, data_size, data_type);
  }

  absl::StatusOr<std::unique_ptr<dnn::RnnSequenceTensorDescriptor>>
  CreateRnnSequenceTensorDescriptor(int max_seq_length, int batch_size,
                                    int data_size,
                                    const absl::Span<const int>& seq_lengths,
                                    bool time_major,
                                    dnn::DataType data_type) override {
    return miopen_->CreateRnnSequenceTensorDescriptor(
        max_seq_length, batch_size, data_size, seq_lengths, time_major,
        data_type);
  }

  absl::StatusOr<std::unique_ptr<dnn::RnnStateTensorDescriptor>>
  CreateRnnStateTensorDescriptor(int num_layer, int batch_size, int data_size,
                                 dnn::DataType data_type) override {
    return miopen_->CreateRnnStateTensorDescriptor(num_layer, batch_size,
                                                   data_size, data_type);
  }

  bool DoRnnForward(Stream* stream, const dnn::RnnDescriptor& rnn_desc,
                    const dnn::RnnSequenceTensorDescriptor& input_desc,
                    const DeviceAddress<Eigen::half>& input_data,
                    const DeviceAddress<int>& seq_lengths_data,
                    const dnn::RnnStateTensorDescriptor& input_h_desc,
                    const DeviceAddress<Eigen::half>& input_h_data,
                    const dnn::RnnStateTensorDescriptor& input_c_desc,
                    const DeviceAddress<Eigen::half>& input_c_data,
                    const DeviceAddress<Eigen::half>& params,
                    const dnn::RnnSequenceTensorDescriptor& output_desc,
                    DeviceAddress<Eigen::half>* output_data,
                    const dnn::RnnStateTensorDescriptor& output_h_desc,
                    DeviceAddress<Eigen::half>* output_h_data,
                    const dnn::RnnStateTensorDescriptor& output_c_desc,
                    DeviceAddress<Eigen::half>* output_c_data, bool is_training,
                    ScratchAllocator* reserve_space_allocator,
                    ScratchAllocator* workspace_allocator,
                    dnn::ProfileResult* output_profile_result) override {
    return miopen_->DoRnnForward(
        stream, rnn_desc, input_desc, input_data, seq_lengths_data,
        input_h_desc, input_h_data, input_c_desc, input_c_data, params,
        output_desc, output_data, output_h_desc, output_h_data, output_c_desc,
        output_c_data, is_training, reserve_space_allocator,
        workspace_allocator, output_profile_result);
  }

  bool DoRnnForward(Stream* stream, const dnn::RnnDescriptor& rnn_desc,
                    const dnn::RnnSequenceTensorDescriptor& input_desc,
                    const DeviceAddress<float>& input_data,
                    const DeviceAddress<int>& seq_lengths_data,
                    const dnn::RnnStateTensorDescriptor& input_h_desc,
                    const DeviceAddress<float>& input_h_data,
                    const dnn::RnnStateTensorDescriptor& input_c_desc,
                    const DeviceAddress<float>& input_c_data,
                    const DeviceAddress<float>& params,
                    const dnn::RnnSequenceTensorDescriptor& output_desc,
                    DeviceAddress<float>* output_data,
                    const dnn::RnnStateTensorDescriptor& output_h_desc,
                    DeviceAddress<float>* output_h_data,
                    const dnn::RnnStateTensorDescriptor& output_c_desc,
                    DeviceAddress<float>* output_c_data, bool is_training,
                    ScratchAllocator* reserve_space_allocator,
                    ScratchAllocator* workspace_allocator,
                    dnn::ProfileResult* output_profile_result) override {
    return miopen_->DoRnnForward(
        stream, rnn_desc, input_desc, input_data, seq_lengths_data,
        input_h_desc, input_h_data, input_c_desc, input_c_data, params,
        output_desc, output_data, output_h_desc, output_h_data, output_c_desc,
        output_c_data, is_training, reserve_space_allocator,
        workspace_allocator, output_profile_result);
  }

  bool DoRnnForward(Stream* stream, const dnn::RnnDescriptor& rnn_desc,
                    const dnn::RnnSequenceTensorDescriptor& input_desc,
                    const DeviceAddress<double>& input_data,
                    const DeviceAddress<int>& seq_lengths_data,
                    const dnn::RnnStateTensorDescriptor& input_h_desc,
                    const DeviceAddress<double>& input_h_data,
                    const dnn::RnnStateTensorDescriptor& input_c_desc,
                    const DeviceAddress<double>& input_c_data,
                    const DeviceAddress<double>& params,
                    const dnn::RnnSequenceTensorDescriptor& output_desc,
                    DeviceAddress<double>* output_data,
                    const dnn::RnnStateTensorDescriptor& output_h_desc,
                    DeviceAddress<double>* output_h_data,
                    const dnn::RnnStateTensorDescriptor& output_c_desc,
                    DeviceAddress<double>* output_c_data, bool is_training,
                    ScratchAllocator* reserve_space_allocator,
                    ScratchAllocator* workspace_allocator,
                    dnn::ProfileResult* output_profile_result) override {
    return miopen_->DoRnnForward(
        stream, rnn_desc, input_desc, input_data, seq_lengths_data,
        input_h_desc, input_h_data, input_c_desc, input_c_data, params,
        output_desc, output_data, output_h_desc, output_h_data, output_c_desc,
        output_c_data, is_training, reserve_space_allocator,
        workspace_allocator, output_profile_result);
  }

  bool DoRnnBackward(Stream* stream, const dnn::RnnDescriptor& rnn_desc,
                     const dnn::RnnSequenceTensorDescriptor& input_desc,
                     const DeviceAddress<Eigen::half>& input_data,
                     const DeviceAddress<int>& seq_lengths_data,
                     const dnn::RnnStateTensorDescriptor& input_h_desc,
                     const DeviceAddress<Eigen::half>& input_h_data,
                     const dnn::RnnStateTensorDescriptor& input_c_desc,
                     const DeviceAddress<Eigen::half>& input_c_data,
                     const DeviceAddress<Eigen::half>& params,
                     const dnn::RnnSequenceTensorDescriptor& output_desc,
                     const DeviceAddress<Eigen::half>& output_data,
                     const dnn::RnnStateTensorDescriptor& output_h_desc,
                     const DeviceAddress<Eigen::half>& output_h_data,
                     const dnn::RnnStateTensorDescriptor& output_c_desc,
                     const DeviceAddress<Eigen::half>& output_c_data,
                     const DeviceAddress<Eigen::half>& output_backprop_data,
                     const DeviceAddress<Eigen::half>& output_h_backprop_data,
                     const DeviceAddress<Eigen::half>& output_c_backprop_data,
                     DeviceAddress<Eigen::half>* input_backprop_data,
                     DeviceAddress<Eigen::half>* input_h_backprop_data,
                     DeviceAddress<Eigen::half>* input_c_backprop_data,
                     DeviceAddress<Eigen::half>* params_backprop_data,
                     DeviceAddress<uint8_t>* reserve_space_data,
                     ScratchAllocator* workspace_allocator,
                     dnn::ProfileResult* output_profile_result) override {
    return miopen_->DoRnnBackward(
        stream, rnn_desc, input_desc, input_data, seq_lengths_data,
        input_h_desc, input_h_data, input_c_desc, input_c_data, params,
        output_desc, output_data, output_h_desc, output_h_data, output_c_desc,
        output_c_data, output_backprop_data, output_h_backprop_data,
        output_c_backprop_data, input_backprop_data, input_h_backprop_data,
        input_c_backprop_data, params_backprop_data, reserve_space_data,
        workspace_allocator, output_profile_result);
  }

  bool DoRnnBackward(Stream* stream, const dnn::RnnDescriptor& rnn_desc,
                     const dnn::RnnSequenceTensorDescriptor& input_desc,
                     const DeviceAddress<float>& input_data,
                     const DeviceAddress<int>& seq_lengths_data,
                     const dnn::RnnStateTensorDescriptor& input_h_desc,
                     const DeviceAddress<float>& input_h_data,
                     const dnn::RnnStateTensorDescriptor& input_c_desc,
                     const DeviceAddress<float>& input_c_data,
                     const DeviceAddress<float>& params,
                     const dnn::RnnSequenceTensorDescriptor& output_desc,
                     const DeviceAddress<float>& output_data,
                     const dnn::RnnStateTensorDescriptor& output_h_desc,
                     const DeviceAddress<float>& output_h_data,
                     const dnn::RnnStateTensorDescriptor& output_c_desc,
                     const DeviceAddress<float>& output_c_data,
                     const DeviceAddress<float>& output_backprop_data,
                     const DeviceAddress<float>& output_h_backprop_data,
                     const DeviceAddress<float>& output_c_backprop_data,
                     DeviceAddress<float>* input_backprop_data,
                     DeviceAddress<float>* input_h_backprop_data,
                     DeviceAddress<float>* input_c_backprop_data,
                     DeviceAddress<float>* params_backprop_data,
                     DeviceAddress<uint8_t>* reserve_space_data,
                     ScratchAllocator* workspace_allocator,
                     dnn::ProfileResult* output_profile_result) override {
    return miopen_->DoRnnBackward(
        stream, rnn_desc, input_desc, input_data, seq_lengths_data,
        input_h_desc, input_h_data, input_c_desc, input_c_data, params,
        output_desc, output_data, output_h_desc, output_h_data, output_c_desc,
        output_c_data, output_backprop_data, output_h_backprop_data,
        output_c_backprop_data, input_backprop_data, input_h_backprop_data,
        input_c_backprop_data, params_backprop_data, reserve_space_data,
        workspace_allocator, output_profile_result);
  }

  bool DoRnnBackward(Stream* stream, const dnn::RnnDescriptor& rnn_desc,
                     const dnn::RnnSequenceTensorDescriptor& input_desc,
                     const DeviceAddress<double>& input_data,
                     const DeviceAddress<int>& seq_lengths_data,
                     const dnn::RnnStateTensorDescriptor& input_h_desc,
                     const DeviceAddress<double>& input_h_data,
                     const dnn::RnnStateTensorDescriptor& input_c_desc,
                     const DeviceAddress<double>& input_c_data,
                     const DeviceAddress<double>& params,
                     const dnn::RnnSequenceTensorDescriptor& output_desc,
                     const DeviceAddress<double>& output_data,
                     const dnn::RnnStateTensorDescriptor& output_h_desc,
                     const DeviceAddress<double>& output_h_data,
                     const dnn::RnnStateTensorDescriptor& output_c_desc,
                     const DeviceAddress<double>& output_c_data,
                     const DeviceAddress<double>& output_backprop_data,
                     const DeviceAddress<double>& output_h_backprop_data,
                     const DeviceAddress<double>& output_c_backprop_data,
                     DeviceAddress<double>* input_backprop_data,
                     DeviceAddress<double>* input_h_backprop_data,
                     DeviceAddress<double>* input_c_backprop_data,
                     DeviceAddress<double>* params_backprop_data,
                     DeviceAddress<uint8_t>* reserve_space_data,
                     ScratchAllocator* workspace_allocator,
                     dnn::ProfileResult* output_profile_result) override {
    return miopen_->DoRnnBackward(
        stream, rnn_desc, input_desc, input_data, seq_lengths_data,
        input_h_desc, input_h_data, input_c_desc, input_c_data, params,
        output_desc, output_data, output_h_desc, output_h_data, output_c_desc,
        output_c_data, output_backprop_data, output_h_backprop_data,
        output_c_backprop_data, input_backprop_data, input_h_backprop_data,
        input_c_backprop_data, params_backprop_data, reserve_space_data,
        workspace_allocator, output_profile_result);
  }

  absl::Status DoCtcLoss(Stream* stream, dnn::DataType element_type,
                         const dnn::RnnStateTensorDescriptor& probs_desc,
                         DeviceAddressBase probs_data,
                         absl::Span<const int> labels_data,
                         absl::Span<const int> labels_lengths_data,
                         absl::Span<const int> input_lengths_data,
                         DeviceAddressBase costs_data,
                         const dnn::RnnStateTensorDescriptor& grads_desc,
                         DeviceAddressBase grads_data,
                         DeviceAddress<uint8_t> scratch_memory,
                         int ctc_loss_algo_id) override {
    return miopen_->DoCtcLoss(stream, element_type, probs_desc, probs_data,
                              labels_data, labels_lengths_data,
                              input_lengths_data, costs_data, grads_desc,
                              grads_data, scratch_memory, ctc_loss_algo_id);
  }

  bool DoTransformTensor(Stream* stream, const dnn::BatchDescriptor& input_desc,
                         dnn::DataType input_type,
                         const DeviceAddressBase& input_data,
                         const dnn::BatchDescriptor& output_desc,
                         dnn::DataType output_type, float scale,
                         DeviceAddressBase* output_data) override {
    return miopen_->DoTransformTensor(stream, input_desc, input_type,
                                      input_data, output_desc, output_type,
                                      scale, output_data);
  }

 private:
  friend class HipDnnGraph;
  friend absl::Status CheckHipDnnAvailable(dnn::DnnSupport* dnn_support);

  // Forwards to MIOpen like the functions above. It is private in DnnSupport.
  absl::Status DoPrepareForCtcLoss(
      Stream* stream, dnn::DataType element_type,
      const dnn::RnnStateTensorDescriptor& probs_desc,
      const dnn::RnnStateTensorDescriptor& grads_desc,
      absl::Span<const int> labels_data,
      absl::Span<const int> labels_lengths_data,
      absl::Span<const int> input_lengths_data,
      const EngineOptions& engine_options, ScratchAllocator* scratch_allocator,
      DeviceAddress<uint8_t>* scratch_memory, int* ctc_loss_algo_id) override;

  StreamExecutor* parent_;  // Parent executor object. Not owned.

  // MIOpen's DNN support, which everything but graphs is forwarded to.
  std::unique_ptr<dnn::DnnSupport> miopen_;

  // Provide access to the hipDNN handles.
  std::unique_ptr<class HipDnnAccess> hipdnn_;
};

// Returns OK if hipDNN can run convolutions on the device of `dnn_support`:
// its backend library can be loaded, handles can be created on the device, and
// the MIOpen engines, which run the convolutions, are among its engines.
// Otherwise the error says what is missing. Loads hipDNN if it is not loaded.
// `dnn_support` must be the DnnSupport of a ROCm device, or null, which is an
// error: hipDNN needs a device.
//
// Call this before the first use of the hipDNN frontend in a process, be it
// only to construct a graph: the frontend loads hipDNN's backend library by
// itself at its first call, but does not find it in every binary that XLA is
// built into, and does not try again.
absl::Status CheckHipDnnAvailable(dnn::DnnSupport* dnn_support);

// Returns the version of the loaded hipDNN backend library, as the library
// reports it, for example "0.5.0.20cf0822c" - or an error if hipDNN cannot be
// loaded. Loads hipDNN if it is not loaded.
//
// This is not the version of the hipDNN frontend that XLA is built with
// (TF_HIPDNN_VERSION): the two are versioned independently, and the frontend
// accepts any backend of its major version.
absl::StatusOr<std::string> GetLoadedHipDnnVersion();

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_HIP_DNN_H_
