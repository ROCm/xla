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

// The HipDnnFusionCompiler of a build of XLA without hipDNN: the ROCm SDK that
// XLA is built with has no hipDNN frontend, or one that is too old. hipDNN
// fusions cannot be compiled then, and every function says so.

#include <string>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_compiler.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla {
namespace gpu {

namespace {

absl::Status BuiltWithoutHipDnnError() {
  return absl::FailedPreconditionError(
      "This build of XLA has no hipDNN support: the ROCm SDK that it was "
      "built with has no hipDNN frontend of version 0.6.0 or newer. Build XLA "
      "with a ROCm SDK that includes hipDNN.");
}

}  // namespace

absl::StatusOr<bool> HipDnnFusionCompiler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return BuiltWithoutHipDnnError();
}

absl::StatusOr<int> HipDnnFusionCompiler::GetAvailablePlanCount(
    se::dnn::DnnSupport* dnn_support,
    const se::DeviceDescription& gpu_device_info,
    const HloFusionInstruction& hlo) {
  return BuiltWithoutHipDnnError();
}

absl::Status HipDnnFusionCompiler::CheckAvailable(
    se::StreamExecutor* absl_nullable stream_exec) {
  return BuiltWithoutHipDnnError();
}

absl::StatusOr<std::string> HipDnnFusionCompiler::GetLoadedVersion() {
  return BuiltWithoutHipDnnError();
}

}  // namespace gpu
}  // namespace xla
