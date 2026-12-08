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

// The counterpart of the part of cudnn.cc that is for cuDNN fusions, for
// hipDNN. A comment that starts with "hipDNN:" marks a place where hipDNN makes
// this file differ from it, and says why.
//
// hipDNN: there is nothing for the custom calls of convolutions here. On ROCm
// those are MIOpen's, and MIOpenBackend has them.

#include "xla/backends/gpu/core/autotuner/hipdnn.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_compiler.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/compiler.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {

namespace se = ::stream_executor;

using HipDnnBackendConfig = stream_executor::dnn::AlgorithmProto;

namespace {

bool IsSupportedHipDnnFusion(const HloInstruction& instr,
                             const Compiler::GpuTargetConfig& target_config,
                             const DebugOptions& debug_options) {
  // hipDNN: hipDNN runs fusions on a ROCm device, and only on request. cuDNN
  // is what runs them on every CUDA device, so the cuDNN backend has no such
  // condition.
  if (!IsHipDnnConvFusionEnabled(
          debug_options,
          target_config.device_description.gpu_compute_capability())) {
    VLOG(1) << "hipDNN is not enabled, or the device is not a ROCm device.";
    return false;
  }

  // hipDNN: a convolution is the only hero of a fusion that hipDNN runs. The
  // conditions that the cuDNN backend has for a fusion with one do not apply:
  // which convolutions hipDNN runs does not depend on the version of a
  // library, and ConvKindAssignment has decided it before the convolution
  // became a fusion (IsConvSupportedByHipDnn).
  const HloComputation* computation = instr.fused_instructions_computation();
  const HloInstruction* hero = hlo_query::GetFirstInstructionWithOpcode(
      *computation, HloOpcode::kConvolution);
  if (hero == nullptr) {
    VLOG(1) << "Fusion is not supported by hipDNN.";
    return false;
  }
  return true;
}

absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
GetHipDnnFusionConfigs(const HloInstruction& instr,
                       se::StreamExecutor* stream_executor,
                       const Compiler::GpuTargetConfig& target_config) {
  // hipDNN: there is no deviceless compilation, for which the cuDNN backend
  // resolves the DNN support. Without a device there is no DNN support, and
  // GetAvailablePlanCount() returns the error that says so.
  se::dnn::DnnSupport* dnn_support =
      stream_executor != nullptr ? stream_executor->AsDnn() : nullptr;
  ABSL_ASSIGN_OR_RETURN(int plan_count,
                        HipDnnFusionCompiler::GetAvailablePlanCount(
                            dnn_support, target_config.device_description,
                            *DynCast<HloFusionInstruction>(&instr)));

  std::vector<std::unique_ptr<BackendConfig>> configs;

  VLOG(2) << "Found " << plan_count << " plans for hipDNN fusion.";
  configs.reserve(plan_count);
  for (int plan_id = 0; plan_id < plan_count; ++plan_id) {
    auto config = std::make_unique<BackendConfig>();
    config->mutable_algorithm()->set_algo_id(plan_id);
    configs.push_back(std::move(config));
  }
  return configs;
}

absl::Status ApplyConfigToHipDnnFusion(HloInstruction& instr,
                                       const HipDnnBackendConfig& config) {
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                        instr.backend_config<GpuBackendConfig>());
  FusionBackendConfig* backend_config =
      gpu_config.mutable_fusion_backend_config();
  backend_config->set_kind(kCuDnnFusionKind);
  backend_config->mutable_cudnn_fusion_config()->set_plan_id(config.algo_id());
  ABSL_RETURN_IF_ERROR(instr.set_backend_config(std::move(gpu_config)));
  instr.set_fusion_kind(HloInstruction::FusionKind::kCustom);
  return absl::OkStatus();
}

}  // namespace

bool HipDnnBackend::IsSupported(const HloInstruction& instr) {
  if (instr.opcode() == HloOpcode::kFusion) {
    return IsSupportedHipDnnFusion(instr, target_config(), debug_options());
  }

  return false;
}

absl::StatusOr<std::unique_ptr<BackendConfig>> HipDnnBackend::GetDefaultConfig(
    const HloInstruction& instr) {
  if (instr.opcode() != HloOpcode::kFusion) {
    return absl::InvalidArgumentError(
        "Cannot get default hipDNN config: backend only supports fusion "
        "instructions");
  }

  if (IsSupportedHipDnnFusion(instr, target_config(), debug_options())) {
    ABSL_ASSIGN_OR_RETURN(
        std::vector<std::unique_ptr<BackendConfig>> configs,
        GetHipDnnFusionConfigs(instr, stream_executor(), target_config()));
    if (!configs.empty()) {
      return std::move(configs[0]);
    }
  }

  return absl::InvalidArgumentError(
      "Cannot get default hipDNN config: not supported by hipDNN fusion.");
}

absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
HipDnnBackend::GetSupportedConfigs(const HloInstruction& instr) {
  if (!IsSupported(instr)) {
    return std::vector<std::unique_ptr<BackendConfig>>();
  }
  if (instr.opcode() == HloOpcode::kFusion) {
    return GetHipDnnFusionConfigs(instr, stream_executor(), target_config());
  }

  return std::vector<std::unique_ptr<BackendConfig>>();
}

absl::Status HipDnnBackend::ApplyConfig(HloInstruction& instr,
                                        const BackendConfig& config) {
  if (!config.has_algorithm()) {
    return absl::InvalidArgumentError(
        "Expected AlgorithmProto config for HipDnnBackend.");
  }
  const HipDnnBackendConfig& algorithm_config = config.algorithm();
  if (instr.opcode() == HloOpcode::kFusion) {
    return ApplyConfigToHipDnnFusion(instr, algorithm_config);
  }

  return absl::UnimplementedError(
      "hipDNN backend doesn't support this instruction.");
}

std::string HipDnnBackend::version() const {
  absl::StatusOr<std::string> version =
      HipDnnFusionCompiler::GetLoadedVersion();
  if (!version.ok()) {
    // hipDNN: the version is that of a library that is loaded at run time,
    // which can fail. Every config of the backend fails then too.
    VLOG(1) << "The version of hipDNN is unknown: " << version.status();
    return "unknown";
  }
  return *version;
}

}  // namespace gpu
}  // namespace xla
