/* Copyright 2017 The OpenXLA Authors.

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
#include "xla/backends/gpu/amdgpu_compiler.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "llvm/IR/Module.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/gpu_compiler.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/gpu_pipeline.h"
#include "xla/backends/gpu/hlo/transforms/algebraic_simplifier.h"
#include "xla/backends/gpu/hlo/transforms/conv_kind_assignment.h"
#include "xla/backends/gpu/hlo/transforms/conv_padding_legalization.h"
#include "xla/backends/gpu/hlo/transforms/conv_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fused_conv_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_fusion_utils.h"
#include "xla/backends/gpu/hlo/transforms/cudnn_norm_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/fusion/conv_fusion_rewriter.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_conv_fusion_delegate.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_custom_call_compiler.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fmha_head_dim_padding.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_compiler.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_fusion_planner.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_norm_planner.h"
#include "xla/backends/gpu/hlo/transforms/triangular_solve_rewriter.h"
#include "xla/backends/gpu/target_lowering/amdgpu_backend.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_fix.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/transforms/simplifiers/algebraic_simplifier.h"
#include "xla/hlo/transforms/simplifiers/convert_mover.h"
#include "xla/hlo/transforms/simplifiers/float_normalization.h"
#include "xla/hlo/transforms/simplifiers/hlo_constant_folding.h"
#include "xla/hlo/transforms/simplifiers/reshape_mover.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/service/compilation_stats.h"
#include "xla/service/compiler.h"
#include "xla/service/float_support.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/gpu/stream_executor_util.h"
#include "xla/service/gpu/target_constants.h"
#include "xla/service/gpu_topology.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_verifier.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/rocm/rocm_dnn_hipdnn.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/semantic_version.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

class ConvBfloat16Support : public FloatSupport {
 public:
  explicit ConvBfloat16Support(const se::RocmComputeCapability& rocm)
      : FloatSupport(BF16),
        // TODO: MIOpen does not support bf16 convolutions yet
        is_conv_bf16_supported_(rocm.has_bf16_dtype_support()) {}

  bool SupportsLowPrecisionOperand(const HloInstruction& hlo,
                                   int64_t operand_index) const override {
    return (hlo.opcode() != HloOpcode::kConvolution) || is_conv_bf16_supported_;
  }

  bool SupportsLowPrecisionOutput(const HloInstruction& hlo) const override {
    return (hlo.opcode() != HloOpcode::kConvolution) || is_conv_bf16_supported_;
  }

  bool SupportsMixedPrecisions(const HloInstruction& hlo) const override {
    // Skip all HLOs other than convolutions.
    return (hlo.opcode() != HloOpcode::kConvolution);
  }

 private:
  bool is_conv_bf16_supported_;
};

// Whether `module` routes the graphs hipDNN has engines for through hipDNN.
bool IsHipDnnEnabled(const HloModule& module) {
  const DebugOptions& debug_options = module.config().debug_options();
  if (!debug_options.xla_gpu_enable_hipdnn() ||
      debug_options.xla_gpu_experimental_disable_binary_libraries()) {
    return false;
  }
  if (!se::gpu::IsHipDnnCompiledIn()) {
    LOG_FIRST_N(WARNING, 1)
        << "--xla_gpu_enable_hipdnn is set, but XLA was built without hipDNN "
           "support. Convolutions keep running through MIOpen.";
    return false;
  }
  return true;
}

// Returns the hipDNN of the device behind `stream_exec`, or why `module`
// cannot use it.
absl::StatusOr<se::gpu::HipDnn*> GetHipDnnForModule(
    const HloModule& module, se::StreamExecutor* stream_exec) {
  if (!module.config().debug_options().xla_gpu_enable_hipdnn()) {
    return absl::FailedPreconditionError(
        "hipDNN is disabled. Enable it with "
        "XLA_FLAGS=--xla_gpu_enable_hipdnn=true.");
  }
  if (stream_exec == nullptr) {
    return absl::FailedPreconditionError(
        "hipDNN builds its execution plans on the device they run on, and "
        "this compilation has no device.");
  }
  return se::gpu::GetHipDnn(stream_exec);
}

// Where hipDNN keeps what it measures for a module compiled with
// `debug_options` between processes: the directory and the mode of XLA's
// autotune cache, which is what the measurements are. No directory, no cache.
se::gpu::HipDnnMeasurementCache HipDnnMeasurementCacheFor(
    const DebugOptions& debug_options) {
  // As for the autotuner (see config_assigner_pass.cc): the new fields win,
  // the deprecated ones still apply.
  se::gpu::HipDnnMeasurementCache cache;
  cache.directory = !debug_options.xla_autotune_cache_dir().empty()
                        ? debug_options.xla_autotune_cache_dir()
                        : debug_options.xla_gpu_per_fusion_autotune_cache_dir();
  const DebugOptions::AutotuneCacheMode mode =
      debug_options.xla_autotune_cache_mode() !=
              DebugOptions::AUTOTUNE_CACHE_MODE_UNSPECIFIED
          ? debug_options.xla_autotune_cache_mode()
          : debug_options.xla_gpu_experimental_autotune_cache_mode();
  cache.read = mode != DebugOptions::AUTOTUNE_CACHE_MODE_WRITE_ONLY;
  cache.write = mode != DebugOptions::AUTOTUNE_CACHE_MODE_READ;
  return cache;
}

}  // namespace

absl::Status AMDGPUCompiler::OptimizeHloConvolutionCanonicalization(
    HloModule* hlo_module, const se::GpuComputeCapability& gpu_version,
    se::dnn::VersionInfo dnn_version,
    const se::SemanticVersion& toolkit_version,
    CompilationStats* compilation_stats) {
  // Convert convolutions into CustomCalls to MIOpen, then canonicalize them
  // (PadInsertion).
  HloPassPipeline pipeline("conv_canonicalization", compilation_stats);
  pipeline.AddInvariantCheckerDebug<HloVerifier>(
      /*layout_sensitive=*/false,
      /*allow_mixed_precision=*/false);

  // Convert unsupported bf16 convolutions to f32.
  ConvBfloat16Support conv_bf16_support(*gpu_version.rocm_compute_capability());
  pipeline.AddPass<FloatNormalization>(&conv_bf16_support);

  if (!hlo_module->config()
           .debug_options()
           .xla_gpu_experimental_disable_binary_libraries()) {
    if (IsHipDnnEnabled(*hlo_module)) {
      // Give the convolutions hipDNN may run a kind. ConvRewriter leaves them
      // alone; after layout assignment they become hipDNN fusions, or
      // convolution custom calls after all if hipDNN turns them down.
      pipeline.AddPass<ConvKindAssignment>(gpu_version, dnn_version);
    }
    pipeline.AddPass<ConvRewriter>(gpu_version);
    pipeline.AddPass<ConvPaddingLegalization>();
    pipeline.AddPass<CudnnFusedConvRewriter>(gpu_version, dnn_version,
                                             toolkit_version);
  }

  // ConvPaddingLegalization leaves behind unnecessary tuple/get-tuple-element
  // pairs that TupleSimplifier fixes.
  pipeline.AddPass<TupleSimplifier>();

  // tf2xla bridge, DepthwiseConvolutionConverter and ConvRewriter
  // introduces reshapes and transposes that can be eliminated using
  // AlgebraicSimplifier  We run algsimp to a fixed point.
  AlgebraicSimplifierOptions algsimp_options = GetAlgebraicSimplifierOptions(
      AlgebraicSimplifierMode::kGpuConvoluationCanonicalization,
      hlo_module->config().debug_options(), gpu_version);
  pipeline.AddPass<HloPassFix<GpuAlgebraicSimplifier>>(algsimp_options,
                                                       gpu_version);

  // tf2xla bridge, DepthwiseConvolutionConverter, ConvRewriter, and
  // CudnnSimplifyPadding introduce reshapes and transposes.  Run ReshapeMover
  // to a fixed point.  Include algsimp because ReshapeMover relies on it.
  [&, &pipeline = pipeline.AddPass<HloPassFix<HloPassPipeline>>(
          "reshape_mover_after_conv_canonicalization")] {
    ReshapeMoverOptions reshape_mover_options;
    reshape_mover_options.reshape_of_1d_broadcast_is_cheap = true;
    pipeline.AddPass<ReshapeMover>(reshape_mover_options);
    pipeline.AddPass<GpuAlgebraicSimplifier>(algsimp_options, gpu_version);
  }();

  // The reshapes and transposes can possibly be eliminated using
  // AlgebraicSimplifier. ConvertMover and ReshapeMover fight with each other.
  // ConvertMover wants to move some converts down the graph, but ReshapeMover
  // wants to move them up the graph. We run ConvertMover and algsimp to a fixed
  // point.
  [&, &pipeline = pipeline.AddPass<HloPassFix<HloPassPipeline>>(
          "simplify_after_conv_canonicalization")] {
    pipeline.AddPass<ConvertMover>();
    pipeline.AddPass<GpuAlgebraicSimplifier>(algsimp_options, gpu_version);
  }();

  // ConvRewriter, ConvPaddingLegalization and
  // CudnnConvPadForTensorCores may add instructions which can be simplified
  // by constant folding.
  pipeline.AddPass<HloConstantFolding>();
  ABSL_RETURN_IF_ERROR(
      pipeline
          .Run(hlo_module,
               /*execution_threads=*/{HloInstruction::kMainExecutionThread})
          .status());

  return absl::OkStatus();
}

absl::Status AMDGPUCompiler::OptimizeHloPostLayoutAssignment(
    HloModule* hlo_module, se::StreamExecutor* stream_exec,
    const CompileOptions& options, const GpuTopology& gpu_topology,
    const GpuAliasInfo* alias_info, tsl::thread::ThreadPool* thread_pool,
    CompilationStats* compilation_stats, mlir::MLIRContext* mlir_context) {
  // With --xla_gpu_enable_hipdnn, the hipDNN of the device the module is
  // compiled for, or why it cannot be used.
  const bool hipdnn_enabled = IsHipDnnEnabled(*hlo_module);
  const absl::StatusOr<se::gpu::HipDnn*> hipdnn =
      hipdnn_enabled ? GetHipDnnForModule(*hlo_module, stream_exec)
                     : absl::FailedPreconditionError("hipDNN is disabled.");
  if (hipdnn_enabled && !hipdnn.ok()) {
    LOG_FIRST_N(WARNING, 1)
        << "--xla_gpu_enable_hipdnn is set, but hipDNN cannot be used. "
           "Convolutions keep running through MIOpen: "
        << hipdnn.status();
  }
  // hipDNN often has more than one plan for a graph. Where XLA autotunes, the
  // plans are run on the device and the fastest one is taken.
  const bool measure =
      stream_exec != nullptr &&
      IsHipDnnMeasurementEnabled(hlo_module->config().debug_options());
  const se::gpu::HipDnnMeasurementCache measurement_cache =
      HipDnnMeasurementCacheFor(hlo_module->config().debug_options());

  if (hipdnn.ok()) {
    HloPassPipeline pre_pipeline("AMDGPU post-layout_assignment part 1",
                                 compilation_stats);
    // Fused attention with a head dim hipDNN has no engine for (among the
    // deterministic ones, if the module asks for determinism) runs with a
    // padded head dim, if hipDNN has an engine for one. The pads and slices
    // need to be there before fusion.
    pre_pipeline.AddPass<HipDnnFmhaHeadDimPadding>(
        *hipdnn, RequireDeterminism(hlo_module->config()));
    if (hlo_module->config()
            .debug_options()
            .xla_gpu_enable_cudnn_layer_norm()) {
      // Rewrite the layer norms hipDNN has a plan for into Custom Calls. This
      // needs to run before GemmRewriter, which is part of
      // OptimizeHloPostLayoutAssignment().
      pre_pipeline.AddPass<CudnnNormRewriter>(
          HipDnnNormPlanner(*hipdnn, RequireDeterminism(hlo_module->config())));
    }
    ABSL_RETURN_IF_ERROR(
        pre_pipeline
            .Run(hlo_module,
                 /*execution_threads=*/{HloInstruction::kMainExecutionThread})
            .status());
  }

  ABSL_RETURN_IF_ERROR(GpuCompiler::OptimizeHloPostLayoutAssignment(
      hlo_module, stream_exec, options, gpu_topology, alias_info, thread_pool,
      compilation_stats, mlir_context));

  HloPassPipeline post_pipeline("AMDGPU post-layout_assignment",
                                compilation_stats);

  // Transform TriangularSolve ops into custom-calls, so we can add temp
  // memory.
  post_pipeline.AddPass<TriangularSolveRewriter>();

  ABSL_RETURN_IF_ERROR(
      post_pipeline
          .Run(hlo_module,
               /*execution_threads=*/{HloInstruction::kMainExecutionThread})
          .status());

  if (hipdnn_enabled) {
    // Turn the convolutions that have a kind into hipDNN fusions. This is the
    // one place that asks the device: a convolution hipDNN has no execution
    // plan for goes back to MIOpen, which also covers a missing or unusable
    // hipDNN and compilations without a device.
    HipDnnConvFusionDelegate delegate(hipdnn.ok() ? *hipdnn : nullptr,
                                      RequireDeterminism(hlo_module->config()),
                                      measure, options.device_allocator,
                                      measurement_cache);
    HloPassPipeline conv_fusion_pipeline("AMDGPU hipDNN convolution fusion",
                                         compilation_stats);
    conv_fusion_pipeline.AddPass<ConvFusionRewriter>(
        gpu_topology.gpu_target_config().device_description, &delegate);
    ABSL_RETURN_IF_ERROR(
        conv_fusion_pipeline
            .Run(hlo_module,
                 /*execution_threads=*/{HloInstruction::kMainExecutionThread})
            .status());
    VLOG(1) << "hipDNN convolution fusion of module " << hlo_module->name()
            << ": " << delegate.accepted_fusions()
            << " fusions run through hipDNN, "
            << delegate.unfused_convolutions()
            << " convolutions went back to MIOpen, "
            << delegate.slower_epilogues()
            << " epilogues were left to XLA because the convolution alone is "
               "faster";
  }

  // DNN-library graph fusions that were already in the module have no engine
  // yet. Give them one, or say why hipDNN cannot run them; the autotuner that
  // runs next has nothing to offer for them on ROCm. This also runs without
  // --xla_gpu_enable_hipdnn: such a module cannot be compiled then, and the
  // error names the flag.
  HloPassPipeline fusion_planner_pipeline("AMDGPU hipDNN fusion planner",
                                          compilation_stats);
  fusion_planner_pipeline.AddPass<HipDnnFusionPlanner>(
      GetHipDnnForModule(*hlo_module, stream_exec),
      RequireDeterminism(hlo_module->config()), measure,
      options.device_allocator, measurement_cache);
  ABSL_RETURN_IF_ERROR(
      fusion_planner_pipeline
          .Run(hlo_module,
               /*execution_threads=*/{HloInstruction::kMainExecutionThread})
          .status());

  return absl::OkStatus();
}

absl::Status AMDGPUCompiler::RunCudnnCompilerPasses(
    HloModule* module, se::StreamExecutor* stream_exec,
    const GpuTargetConfig& gpu_target_config, BinaryMap* dnn_compiled_graphs) {
  if (module->config()
          .debug_options()
          .xla_gpu_experimental_disable_binary_libraries()) {
    return absl::OkStatus();
  }
  // Stream-annotated calls are wrapped into async computations on the parallel
  // execution thread, and their graphs must be compiled as well.
  const absl::flat_hash_set<absl::string_view> execution_threads = {
      HloInstruction::kMainExecutionThread,
      HloInstruction::kParallelExecutionThread};
  // Both passes only ask for hipDNN when the module has something for it, so
  // a module without hipDNN graphs compiles the same with or without it.
  HipDnnFusionCompiler fusion_compiler(GetHipDnnForModule(*module, stream_exec),
                                       gpu_target_config.device_description,
                                       *dnn_compiled_graphs,
                                       &hipdnn_graph_cache_);
  ABSL_RETURN_IF_ERROR(fusion_compiler.Run(module, execution_threads).status());
  // Attention is where hipDNN has the most engines to choose from. Their
  // scratch operands come from the device itself: this stage of the
  // compilation has no allocator.
  HipDnnCustomCallCompiler call_compiler(
      GetHipDnnForModule(*module, stream_exec), *dnn_compiled_graphs,
      /*measure=*/stream_exec != nullptr &&
          IsHipDnnMeasurementEnabled(module->config().debug_options()),
      HipDnnMeasurementCacheFor(module->config().debug_options()));
  return call_compiler.Run(module, execution_threads).status();
}

AMDGPUCompiler::AMDGPUCompiler()
    : GpuCompiler(stream_executor::rocm::kROCmPlatformId,
                  amdgpu::TargetTriple(), amdgpu::DataLayout()) {}

absl::StatusOr<GpuCompiler::BackendCompileResult>
AMDGPUCompiler::CompileTargetBinary(
    const HloModuleConfig& module_config, llvm::Module* llvm_module,
    absl::string_view kernel_fingerprint,
    const se::DeviceDescription& device_description, bool relocatable,
    const HloModule* debug_module, std::optional<int> shard_number) {
  if (relocatable) {
    return Unimplemented("relocatable target binary is not implemented");
  }

  amdgpu::HsacoResult hsaco_result;
  {
    // This may print multiple lines per HLO compilation because of the
    // parallelized compilation of LLVM modules.
    XLA_SCOPED_LOGGING_TIMER_IF(
        "AMDGPUCompiler::CompileTargetBinary - CompileToHsaco",
        module_config.debug_options().xla_enable_scoped_logging_timers());
    // NODE: module_config.compilation_cache_key() is not used in the current
    // implementation of CompileToHsaco since it invalidates the persistent
    // file cache.
    ABSL_ASSIGN_OR_RETURN(
        hsaco_result,
        amdgpu::CompileToHsaco(llvm_module,
                               device_description.gpu_compute_capability(),
                               module_config.debug_options(),
                               "" /*module_config.compilation_cache_key()*/));
  }

  return BackendCompileResult{"", std::move(hsaco_result.hsaco),
                              std::move(hsaco_result.module_stats)};
}

std::vector<std::string> AMDGPUCompiler::GetLLVMCommandLineOptions(
    const DebugOptions& debug_options) const {
  return amdgpu::GetAMDGPUBackendOptions(debug_options);
}
}  // namespace gpu
}  // namespace xla
