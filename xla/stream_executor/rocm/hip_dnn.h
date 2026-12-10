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

// The hipDNN-specific DNN library support, implementing the general DnnSupport
// interface.
//
// hipDNN is the graph-based DNN library of ROCm, and for XLA the counterpart
// of the Graph API of cuDNN >= 9: XLA describes a graph through the cuDNN
// frontend API, which the cuDNN compatibility layer of the hipDNN frontend
// implements, and hipDNN selects an engine that runs it. This file is to
// hipDNN what cuda_dnn.h is to the Graph API of cuDNN. The graphs themselves
// are declared in xla/stream_executor/gpu/cudnn_graph.h, for both libraries.

#ifndef XLA_STREAM_EXECUTOR_ROCM_HIP_DNN_H_
#define XLA_STREAM_EXECUTOR_ROCM_HIP_DNN_H_

#include <memory>
#include <optional>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/gpu/cudnn_graph.h"
#include "xla/stream_executor/rocm/rocm_dnn.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor {
namespace gpu {

// hipdnn-library based DNN support. For details on overridden interface
// functions, see dnn.h.
//
// This is the DNN support of MIOpen with the graphs of hipDNN added to it.
// Everything that is not a graph is what it is in MIOpenSupport, so a ROCm
// device has this DNN support whether hipDNN is used or not, where XLA is
// built with hipDNN.
//
// hipDNN is loaded, and its handles are created, at the first use of a graph.
// It is an optional part of a ROCm installation, and a process that does not
// use it does not load it.
class HipDnnSupport : public MIOpenSupport {
 public:
  explicit HipDnnSupport(StreamExecutor* parent);
  ~HipDnnSupport() override;

  void NotifyStreamDestroyed(Stream* stream) override;

  absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> DeserializeGraph(
      Stream& stream, absl::string_view serialized_data,
      const std::optional<dnn::DnnGraphTargetDevice>& target_device)
      const override;

  // Returns OK if hipDNN can be used on the device of this DNN support, and
  // otherwise why not, in a way that tells a user what to do about it. Loads
  // hipDNN if it is not loaded.
  absl::Status CheckAvailable() const;

 private:
  // Uses as friend to access private field hipdnn_.
  friend class CudnnGraph;

  StreamExecutor* parent_;  // Parent executor object. Not owned.

  // Provides access to the hipDNN handles.
  std::unique_ptr<class HipDnnAccess> hipdnn_;

  HipDnnSupport(const HipDnnSupport&) = delete;
  void operator=(const HipDnnSupport&) = delete;
};

// Returns OK if hipDNN can be used through `dnn_support`, which is the DNN
// support of a ROCm device or null. See HipDnnSupport::CheckAvailable().
absl::Status CheckHipDnnAvailable(dnn::DnnSupport* dnn_support);

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_HIP_DNN_H_
