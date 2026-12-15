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

#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_compiler.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_utils.h"
#include "xla/codegen/emitters/computation_fingerprint.h"
#include "xla/hlo/ir/dfs_hlo_visitor_with_default.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cudnn_support_utils.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/stream_executor_util.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tsl/platform/errors.h"
#include "xla/util.h"

namespace xla {
namespace gpu {
namespace {

class HipDnnFusionVisitor : public DfsHloRewriteVisitor {
 public:
  HipDnnFusionVisitor(const absl::StatusOr<se::gpu::HipDnn*>& hipdnn,
                      const se::DeviceDescription& gpu_device_info,
                      BinaryMap& compilation_results,
                      CompiledCudnnGraphCache* absl_nullable cache)
      : hipdnn_(hipdnn),
        compilation_results_(compilation_results),
        cache_(cache),
        device_fingerprint_(gpu_device_info) {}

  absl::Status HandleFusion(HloInstruction* hlo) override {
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                          hlo->backend_config<GpuBackendConfig>());
    if (gpu_config.fusion_backend_config().kind() != kCuDnnFusionKind) {
      return absl::OkStatus();
    }
    VLOG(4) << "Processing " << hlo->ToString();

    absl::Status status = ProcessFusion(hlo, gpu_config);
    if (!status.ok()) {
      tsl::errors::AppendToMessage(
          &status, "\nFailed to compile hipDNN fusion: ", hlo->ToString(),
          "\nComputation:\n",
          hlo->fused_instructions_computation()->ToString());
    }
    return status;
  }

 private:
  // Returns hipDNN, and remembers what identifies it in cache keys.
  absl::StatusOr<se::gpu::HipDnn*> ResolveHipDnn() {
    if (!hipdnn_.ok()) {
      return absl::Status(
          hipdnn_.status().code(),
          absl::StrCat("The module has a fusion only hipDNN can run, but "
                       "hipDNN cannot be used: ",
                       hipdnn_.status().message()));
    }
    if (!backend_identity_.has_value()) {
      ABSL_ASSIGN_OR_RETURN(const se::gpu::HipDnnInfo info, (*hipdnn_)->Info());
      backend_identity_ = info.Identity();
    }
    return *hipdnn_;
  }

  // Compiles the graph of `fusion`, or finds it in the cache.
  absl::StatusOr<CompiledCudnnGraph> GetCompiledGraph(
      const HloFusionInstruction& fusion, const CuDnnFusionConfig& config,
      absl::string_view fingerprint) {
    ABSL_ASSIGN_OR_RETURN(se::gpu::HipDnn * hipdnn, ResolveHipDnn());
    se::gpu::HipDnnPlanRequest request;
    request.require_determinism =
        RequireDeterminism(fusion.GetModule()->config());
    if (config.has_plan_id()) {
      request.engine_id = config.plan_id();
    }
    CompiledCudnnGraphCacheKey key{
        device_fingerprint_,
        /*deviceless=*/false,
        request.require_determinism,
        /*allow_tf32=*/false,
        /*force_tensor_ir=*/false,
        request.engine_id,
        ComputationFingerprint{std::string(fingerprint)},
        *backend_identity_};
    if (cache_ != nullptr) {
      if (std::optional<CompiledCudnnGraph> cached = cache_->Lookup(key)) {
        VLOG(4) << "Compiled graph cache hit for " << fusion.name();
        return *std::move(cached);
      }
    }
    ABSL_ASSIGN_OR_RETURN(const se::gpu::HipDnnGraphSpec spec,
                          HipDnnConvFusionSpec(fusion));
    ABSL_ASSIGN_OR_RETURN(std::string serialized,
                          hipdnn->Compile(spec, request));
    ABSL_ASSIGN_OR_RETURN(const se::gpu::HipDnnCompiledGraph envelope,
                          se::gpu::ParseHipDnnCompiledGraph(serialized));
    CompiledCudnnGraph compiled{envelope.engine_id(), envelope.workspace_size(),
                                std::move(serialized)};
    if (cache_ != nullptr) {
      cache_->Insert(std::move(key), compiled);
    }
    return compiled;
  }

  absl::Status ProcessFusion(HloInstruction*& hlo,
                             GpuBackendConfig& gpu_config) {
    const HloFusionInstruction* fusion = Cast<HloFusionInstruction>(hlo);
    const CuDnnFusionConfig& config =
        gpu_config.fusion_backend_config().cudnn_fusion_config();
    const std::string fingerprint = emitters::GetComputationFingerprint(
        hlo->fused_instructions_computation(), {});

    if (IsWorkspaceAllocationRoot(*hlo->fused_expression_root())) {
      // The fusion was given its workspace by an earlier run. The graph is
      // rebuilt with the engine recorded then; it has to fit the workspace.
      if (compilation_results_.contains(fingerprint)) {
        return absl::OkStatus();
      }
      ABSL_ASSIGN_OR_RETURN(CompiledCudnnGraph compiled,
                            GetCompiledGraph(*fusion, config, fingerprint));
      const int64_t reserved = ShapeUtil::ByteSizeOf(
          hlo->fused_expression_root()->operands().back()->shape());
      if (compiled.workspace_size > reserved) {
        return FailedPrecondition(
            "The hipDNN plan of fusion %s needs a workspace of %d bytes, but "
            "the fusion reserves %d. Recompile the program from its "
            "unoptimized form.",
            hlo->name(), compiled.workspace_size, reserved);
      }
      compilation_results_[fingerprint] = std::move(compiled.serialized_graph);
      return absl::OkStatus();
    }

    // Identical fusions share one compilation. `workspace_sizes_` remembers
    // the fingerprints seen in this module, so that the compiled graph is not
    // looked up again.
    auto workspace_size_it = workspace_sizes_.find(fingerprint);
    int64_t workspace_size = 0;
    std::optional<CompiledCudnnGraph> compiled;
    if (workspace_size_it == workspace_sizes_.end()) {
      ABSL_ASSIGN_OR_RETURN(compiled,
                            GetCompiledGraph(*fusion, config, fingerprint));
      workspace_size = compiled->workspace_size;
      workspace_sizes_.emplace(fingerprint, workspace_size);
    } else {
      workspace_size = workspace_size_it->second;
    }
    if (compiled.has_value() && !config.has_plan_id()) {
      gpu_config.mutable_fusion_backend_config()
          ->mutable_cudnn_fusion_config()
          ->set_plan_id(compiled->plan_id);
      ABSL_RETURN_IF_ERROR(hlo->set_backend_config(gpu_config));
      MarkAsChanged();
    }
    if (workspace_size > 0) {
      ABSL_ASSIGN_OR_RETURN(hlo, AddWorkspace(*hlo, workspace_size));
      SetVisited(*hlo);
      MarkAsChanged();
    }
    if (compiled.has_value()) {
      compilation_results_[emitters::GetComputationFingerprint(
          hlo->fused_instructions_computation(), {})] =
          std::move(compiled->serialized_graph);
    }
    return absl::OkStatus();
  }

  const absl::StatusOr<se::gpu::HipDnn*>& hipdnn_;
  // <HLO computation fingerprint, serialized HipDnnCompiledGraph>.
  BinaryMap& compilation_results_;
  CompiledCudnnGraphCache* absl_nullable cache_;
  DeviceFingerprint device_fingerprint_;
  std::optional<std::string> backend_identity_;
  // Fingerprint of a fused computation before it has a workspace -> the
  // workspace its plan needs.
  absl::flat_hash_map<std::string, int64_t> workspace_sizes_;
};

}  // namespace

absl::StatusOr<bool> HipDnnFusionCompiler::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return HipDnnFusionVisitor(hipdnn_, gpu_device_info_, compilation_results_,
                             cache_)
      .RunOnModule(module, execution_threads);
}

}  // namespace gpu
}  // namespace xla
