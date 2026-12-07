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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_COMPILER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_COMPILER_H_

#include <string>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla {
namespace gpu {

// Converts HLO fusions with cuDNN backend config to hipDNN graphs,
// compiles them using a hipDNN handle and serializes them.
//
// This is the counterpart of CuDnnFusionCompiler for ROCm: on a ROCm device
// with --xla_gpu_enable_hipdnn, the fusions of kind `__cudnn$fusion` are the
// convolutions that hipDNN runs (see hipdnn_fusion_utils.h). A fusion without
// a convolution is not supported.
//
// hipDNN is an optional part of a ROCm SDK. This header does not depend on it,
// so that code which is built with every ROCm SDK can use the class. If XLA is
// built with a ROCm SDK without hipDNN, every function below returns an error
// that says so (hipdnn_fusion_compiler_stub.cc).
class HipDnnFusionCompiler : public HloModulePass {
 public:
  // If `cache` is not null, built graphs are looked up in and inserted into it.
  explicit HipDnnFusionCompiler(
      se::StreamExecutor* absl_nullable stream_exec,
      const se::DeviceDescription& gpu_device_info,
      BinaryMap& compilation_results,
      CompiledCudnnGraphCache* absl_nullable cache = nullptr)
      : stream_exec_(stream_exec),
        gpu_device_info_(gpu_device_info),
        compilation_results_(compilation_results),
        cache_(cache) {}

  absl::string_view name() const override { return "hipdnn-fusion-compiler"; }

  static absl::StatusOr<int> GetAvailablePlanCount(
      se::dnn::DnnSupport* dnn_support,
      const se::DeviceDescription& gpu_device_info,
      const HloFusionInstruction& hlo);

  // Returns OK if hipDNN fusions can be compiled for, and run on, the device
  // of `stream_exec`. Otherwise the error says what is missing: XLA was built
  // without hipDNN, there is no device (hipDNN has no deviceless compilation),
  // the device is not a ROCm device, or hipDNN cannot be loaded or lacks the
  // engines that run convolutions. Loads hipDNN if it is not loaded.
  //
  // cuDNN has no counterpart: it is part of every CUDA build of XLA and is
  // loaded with the device, while hipDNN is used on request only.
  static absl::Status CheckAvailable(
      se::StreamExecutor* absl_nullable stream_exec);

  // Returns the version of the hipDNN library that is loaded, as the library
  // reports it, or an error if hipDNN cannot be loaded. Loads hipDNN if it is
  // not loaded.
  //
  // The cuDNN version is in the description of a device (`dnn_version()`). On
  // a ROCm device that is the version of MIOpen.
  static absl::StatusOr<std::string> GetLoadedVersion();

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  se::StreamExecutor* absl_nullable stream_exec_;
  const se::DeviceDescription& gpu_device_info_;
  BinaryMap& compilation_results_;
  CompiledCudnnGraphCache* absl_nullable cache_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_HIPDNN_FUSION_COMPILER_H_
