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

#include "xla/backends/gpu/codegen/flydsl/fusion.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xla/backends/gpu/codegen/flydsl/fusion_compiler.h"
#include "xla/backends/gpu/codegen/kernel_compiler.h"
#include "xla/backends/gpu/codegen/kernels/custom_kernel.h"
#include "xla/backends/gpu/codegen/kernels/ptx_custom_kernel.h"
#include "xla/backends/gpu/runtime/custom_kernel_thunk.h"
#include "xla/backends/gpu/runtime/gpu_constants.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/thunk_emitter/kernel_reuse_cache.h"
#include "xla/backends/gpu/thunk_emitter/thunk_emitter_context.h"
#include "xla/codegen/emitters/kernel_arguments.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "tsl/platform/protobuf.h"

namespace xla::gpu {

AsyncThunkSequence FlyDslFusion::Emit(
    ThunkEmitterContext& thunk_emitter_context,
    const HloFusionInstruction& fusion) const {
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_backend_config,
                        fusion.backend_config<GpuBackendConfig>());
  const FusionBackendConfig& backend_config =
      gpu_backend_config.fusion_backend_config();
  if (backend_config.kind() != kFlyDslFusionKind) {
    return absl::InternalError(absl::StrCat(
        "FlyDslFusion: unsupported fusion kind: ", backend_config.kind()));
  }
  if (!backend_config.has_block_level_fusion_config()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FlyDslFusion: missing block_level_fusion_config for fusion: ",
        fusion.ToString()));
  }
  const xtile::BlockLevelParameters block_level_parameters =
      xtile::BlockLevelParameters::FromBlockLevelFusionConfig(
          backend_config.block_level_fusion_config());

  ABSL_ASSIGN_OR_RETURN(emitters::KernelArguments kernel_arguments,
                        emitters::KernelArguments::Create(
                            thunk_emitter_context.buffer_assignment(),
                            GetDefaultBufferAlignment(), &fusion));

  // How the kernel loads its tiles. A fusion without a flydsl_gemm_config
  // takes the default.
  const FlyDslGemmConfig::LoadPath load_path =
      backend_config.flydsl_gemm_config().load_path();

  // Kernels are shared between identical fusions. The tiling and the load
  // path are part of the key because the same computation compiles to a
  // different kernel for each. `TextFormat::Printer` rather than
  // `ShortDebugString` so that the key is the same in every process.
  tsl::protobuf::TextFormat::Printer printer;
  printer.SetSingleLineMode(true);
  std::string config_str;
  if (!printer.PrintToString(backend_config.block_level_fusion_config(),
                             &config_str)) {
    return absl::InternalError(
        "FlyDslFusion: failed to serialize the block-level fusion config.");
  }
  const std::string discriminator =
      absl::StrCat("FlyDslFusion:", config_str,
                   " load_path:", FlyDslGemmConfig::LoadPath_Name(load_path));

  auto [future_entry, cached] =
      thunk_emitter_context.kernel_cache().GetWithStatus(
          fusion.fused_instructions_computation(), kernel_arguments,
          discriminator, [&]() -> xla::Future<KernelReuseCache::Entry> {
            // Compiled here, on the emitting thread and with the kernel cache
            // locked, rather than on the compilation thread pool as Triton
            // kernels are. That keeps FlyDSL out of the interface that every
            // kernel compiler implements, at the price of compiling these
            // kernels one after another.
            // TODO: compile through KernelCompiler once there is more than a
            // handful of these fusions in a module.
            BorrowedMlirContext borrowed_context =
                thunk_emitter_context.BorrowMlirContext();
            ABSL_ASSIGN_OR_RETURN(
                FlyDslKernel kernel,
                CompileFlyDslFusion(
                    **borrowed_context, thunk_emitter_context.gpu_device_info(),
                    fusion,
                    thunk_emitter_context.GetSanitizedUniqueName(
                        std::string(fusion.name())),
                    block_level_parameters, load_path));
            // The thunk passes one pointer per kernel argument, in order. A
            // kernel that expects another number would read or write through
            // the wrong pointers.
            if (kernel.num_arguments !=
                static_cast<int64_t>(kernel_arguments.args().size())) {
              return absl::InternalError(absl::StrCat(
                  "FlyDslFusion: the kernel of ", fusion.name(), " takes ",
                  kernel.num_arguments, " buffers, but the fusion has ",
                  kernel_arguments.args().size(), " kernel arguments"));
            }
            return KernelReuseCache::Entry{
                std::move(kernel.name), kernel.launch_dimensions,
                /*shmem_bytes=*/0,
                std::make_shared<const std::vector<uint8_t>>(
                    std::move(kernel.binary))};
          });

  Thunk::ThunkInfo thunk_info = Thunk::ThunkInfo::WithProfileAnnotation(
      &fusion, thunk_emitter_context.GetNextThunkId());
  return future_entry.Map(
      [fusion_name = std::string(fusion.name()),
       thunk_info = std::move(thunk_info), cached = cached,
       devices_in_process =
           thunk_emitter_context.gpu_topology().num_devices_per_process()](
          KernelReuseCache::Kernel entry) mutable
      -> absl::StatusOr<ThunkSequence> {
        if (cached) {
          VLOG(3) << "Reuse: " << fusion_name << " -> " << entry.spec.name();
        }
        // The helper is named for CUDA's binary format, but it wraps whatever
        // code object the platform loads; here that is an HSACO.
        ABSL_ASSIGN_OR_RETURN(
            CustomKernel custom_kernel,
            kernel::CreateSharedCubinCustomKernel(entry.spec, entry.binary));
        return ThunkSequence::Of<CustomKernelThunk>(
            thunk_info, std::move(custom_kernel), entry.spec.kernel_arguments(),
            devices_in_process);
      });
}

}  // namespace xla::gpu
