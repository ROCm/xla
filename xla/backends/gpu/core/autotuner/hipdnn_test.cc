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

#include "xla/backends/gpu/core/autotuner/hipdnn.h"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/amdgpu_compiler.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/autotuner/factory.h"
#include "xla/backends/gpu/core/autotuner/fission_backend.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/backends/gpu/hlo/transforms/fusion/conv_fusion_rewriter.h"
#include "xla/backends/gpu/target_config/target_config.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/platform_util.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.pb.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

// Returns the first device executor of the default platform.
se::StreamExecutor* GetDefaultStreamExecutor() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      (*platform)->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

}  // namespace

using HipDnnBackendConfig = stream_executor::dnn::AlgorithmProto;

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::SizeIs;

// A config whose algorithm is the plan `plan_id`.
auto IsPlan(int64_t plan_id) {
  return Pointee(
      AllOf(Property(&BackendConfig::has_algorithm, true),
            Property(&BackendConfig::algorithm,
                     Property(&HipDnnBackendConfig::algo_id, plan_id))));
}

absl::string_view kHipDnnConvolutionFusionHlo = R"hlo(
  fusion1 {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    ROOT c = f32[2,6,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=bf01_oi01->bf01,
      convolution_kind=fprop
  }

  ENTRY e {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    ROOT _ = f32[2,6,7,10] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$fusion",
        }
      }
  })hlo";

// A convolution with a bias and a ReLU in the layout NHWC. The only engine of
// hipDNN that runs it in one graph is not deterministic.
absl::string_view kHipDnnConvolutionBiasReluFusionHlo = R"hlo(
  fusion1 {
    p0 = f32[2,7,10,4] parameter(0)
    p1 = f32[6,3,3,4] parameter(1)
    c = f32[2,7,10,6] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    p2 = f32[6] parameter(2)
    bias = f32[2,7,10,6] broadcast(p2), dimensions={3}
    sum = f32[2,7,10,6] add(c, bias)
    zero = f32[] constant(0)
    zeros = f32[2,7,10,6] broadcast(zero), dimensions={}
    ROOT relu = f32[2,7,10,6] maximum(sum, zeros)
  }

  ENTRY e {
    p0 = f32[2,7,10,4] parameter(0)
    p1 = f32[6,3,3,4] parameter(1)
    p2 = f32[6] parameter(2)
    ROOT _ = f32[2,7,10,6] fusion(p0, p1, p2), kind=kCustom, calls=fusion1,
      backend_config={
        "fusion_backend_config": {
          "kind": "__cudnn$fusion",
        }
      }
  })hlo";

// A fusion of the kind of hipDNN fusions that has no convolution.
absl::string_view kDotFusionHlo = R"hlo(
  fusion1 {
    p0 = f32[3,28,32] parameter(0)
    p1 = f32[3,28,32] parameter(1)
    ROOT d = f32[3,32,32] dot(p0, p1),
      lhs_batch_dims={0}, rhs_batch_dims={0},
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
  }

  ENTRY e {
    p0 = f32[3,28,32] parameter(0)
    p1 = f32[3,28,32] parameter(1)
    ROOT _ = f32[3,32,32] fusion(p0, p1), kind=kCustom, calls=fusion1,
      backend_config={"fusion_backend_config": {kind: "__cudnn$fusion"}}
  })hlo";

absl::string_view kLoopFusionHlo = R"hlo(
  fusion1 {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    ROOT sum = f32[4] add(p0, p1)
  }

  ENTRY e {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    ROOT _ = f32[4] fusion(p0, p1), kind=kLoop, calls=fusion1
  })hlo";

// A convolution that MIOpen runs: one that hipDNN is not asked to run.
absl::string_view kMIOpenCustomCallHlo = R"hlo(
  ENTRY e {
    arg0 = f32[3,56,56,16]{2,1,0,3} parameter(0)
    arg1 = f32[3,3,3,64]{2,1,0,3} parameter(1)
    cudnn-conv = (f32[54,54,16,64]{1,0,3,2}, u8[0]{0})
      custom-call(arg0, arg1), custom_call_target="__cudnn$convForward",
      window={size=3x3},
      dim_labels=f01b_i01o->01bf,
      backend_config={
        "cudnn_conv_backend_config":{
          "activation_mode":"kNone",
          "conv_result_scale":1,
          "side_input_scale":0,
          "leakyrelu_alpha":0
        },
      }
    ROOT get-tuple-element = f32[54,54,16,64]{1,0,3,2} get-tuple-element(cudnn-conv), index=0
  })hlo";

class HipDnnBackendTest : public HloHardwareIndependentTestBase {
 protected:
  HipDnnBackendTest()
      : stream_executor_(GetDefaultStreamExecutor()),
        target_config_(stream_executor_),
        allocator_(stream_executor_),
        debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        debug_options_without_hipdnn_(debug_options_) {
    debug_options_.set_xla_gpu_enable_hipdnn(true);
    deterministic_debug_options_ = debug_options_;
    deterministic_debug_options_.set_xla_gpu_deterministic_ops(true);
    backend_ = std::make_unique<HipDnnBackend>(
        stream_executor_, &debug_options_, &compiler_, &target_config_);
    deterministic_backend_ = std::make_unique<HipDnnBackend>(
        stream_executor_, &deterministic_debug_options_, &compiler_,
        &target_config_);
  }

  // The backend that takes the convolution of a hipDNN fusion out of it, as
  // the factory of the backends of a ROCm device builds it.
  std::unique_ptr<FissionBackend> CreateFissionBackend(
      const DebugOptions* debug_options) {
    auto pipeline = std::make_unique<HloPassPipeline>("hipdnn_fission");
    pipeline->AddPass(std::make_unique<ConvFusionRewriter>(
        target_config_.device_description, /*fuse_epilogue=*/false));
    return std::make_unique<FissionBackend>(
        debug_options, &compiler_, &target_config_,
        std::make_unique<HipDnnBackend>(stream_executor_, debug_options,
                                        &compiler_, &target_config_),
        std::move(pipeline), &alias_info_, &mlir_context_pool_,
        stream_executor_);
  }

  // Parses `hlo` as a module with the options `debug_options`, which is what a
  // module has that the backends of these options are asked about.
  absl::StatusOr<std::unique_ptr<HloModule>> ParseModule(
      absl::string_view hlo, const DebugOptions& debug_options) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.set_debug_options(debug_options);
    return ParseAndReturnVerifiedModule(hlo, config);
  }

  // The backends of a ROCm device, for the options and the device of
  // `target_config`.
  std::vector<autotuner::Backend> BackendsOfTheFactory(
      const DebugOptions& debug_options,
      const Compiler::GpuTargetConfig& target_config,
      std::vector<autotuner::Backend> allowlist = {}) {
    auto& registry =
        stream_executor::PlatformObjectRegistry::GetGlobalRegistry();
    auto get_codegen_backends =
        registry.FindObject<GetCodegenBackends>(se::rocm::kROCmPlatformId);
    CHECK_OK(get_codegen_backends.status());
    mlir::MLIRContext mlir_context;
    AliasInfo alias_info;
    xla::RegisterSymbolicExprStorage(&mlir_context);
    std::vector<std::unique_ptr<CodegenBackend>> backends =
        get_codegen_backends->get()(
            stream_executor_, &allocator_, &debug_options, &compiler_,
            &target_config, &alias_info, &mlir_context,
            /*shape_size_fn=*/[](const Shape&) { return 0; }, allowlist,
            /*thread_pool=*/nullptr, &mlir_context_pool_);
    std::vector<autotuner::Backend> ids;
    for (const std::unique_ptr<CodegenBackend>& backend : backends) {
      ids.push_back(backend->backend());
    }
    return ids;
  }

  AMDGPUCompiler compiler_;
  se::StreamExecutor* stream_executor_;
  Compiler::GpuTargetConfig target_config_;
  stream_executor::StreamExecutorAddressAllocator allocator_;
  // With --xla_gpu_enable_hipdnn, which the backend needs.
  DebugOptions debug_options_;
  // The same and --xla_gpu_deterministic_ops.
  DebugOptions deterministic_debug_options_;
  DebugOptions debug_options_without_hipdnn_;
  std::unique_ptr<HipDnnBackend> backend_;
  std::unique_ptr<HipDnnBackend> deterministic_backend_;
  GpuAliasInfo alias_info_{target_config_.device_description};
  MlirContextPool mlir_context_pool_{CreateMlirContext};
};

TEST_F(HipDnnBackendTest, CanCreateHipDnnBackend) {
  ASSERT_NE(nullptr, backend_);
  EXPECT_EQ(backend_->name(), "HIPDNN");
  EXPECT_EQ(backend_->backend(), autotuner::Backend::HIPDNN);
  // The plans of a convolution are the engines of hipDNN, which do not have to
  // agree.
  EXPECT_TRUE(backend_->CanProduceWrongResults());

  std::unique_ptr<FissionBackend> fission_backend =
      CreateFissionBackend(&debug_options_);
  EXPECT_EQ(fission_backend->name(), "HIPDNN_FISSION");
  EXPECT_EQ(fission_backend->backend(), autotuner::Backend::HIPDNN_FISSION);
  EXPECT_TRUE(fission_backend->CanProduceWrongResults());
}

TEST_F(HipDnnBackendTest, VersionIsTheVersionOfHipDnn) {
  EXPECT_THAT(backend_->version(),
              ::testing::MatchesRegex("[0-9]+\\.[0-9]+\\.[0-9]+.*"));
  EXPECT_EQ(CreateFissionBackend(&debug_options_)->version(),
            backend_->version());
}

TEST_F(HipDnnBackendTest, GetSupportedConfigsFromHipDnnConvolutionFusion) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, debug_options_));
  const HloInstruction& fusion =
      *hlo_module->entry_computation()->root_instruction();
  EXPECT_TRUE(backend_->IsSupported(fusion));
  // The plans of the two engines of hipDNN that run a convolution.
  EXPECT_THAT(backend_->GetSupportedConfigs(fusion),
              IsOkAndHolds(ElementsAre(IsPlan(0), IsPlan(1))));
}

TEST_F(HipDnnBackendTest, GetSupportedConfigsFromFusedConvolution) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionBiasReluFusionHlo, debug_options_));
  const HloInstruction& fusion =
      *hlo_module->entry_computation()->root_instruction();
  EXPECT_TRUE(backend_->IsSupported(fusion));
  EXPECT_THAT(backend_->GetSupportedConfigs(fusion),
              IsOkAndHolds(ElementsAre(IsPlan(0))));
}

TEST_F(HipDnnBackendTest, GetSupportedConfigsFromFusionWithoutConvolution) {
  for (absl::string_view hlo : {kDotFusionHlo, kLoopFusionHlo}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseModule(hlo, debug_options_));
    const HloInstruction& fusion =
        *hlo_module->entry_computation()->root_instruction();
    EXPECT_FALSE(backend_->IsSupported(fusion));
    EXPECT_THAT(backend_->GetSupportedConfigs(fusion), IsOkAndHolds(IsEmpty()));
    EXPECT_THAT(backend_->GetDefaultConfig(fusion),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

// The custom calls of convolutions are MIOpen's on ROCm.
TEST_F(HipDnnBackendTest, DoesNotSupportTheCustomCallOfAConvolution) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseModule(kMIOpenCustomCallHlo, debug_options_));
  HloInstruction* custom_call =
      hlo_module->entry_computation()->root_instruction()->mutable_operand(0);
  EXPECT_FALSE(backend_->IsSupported(*custom_call));
  EXPECT_THAT(backend_->GetSupportedConfigs(*custom_call),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(backend_->GetDefaultConfig(*custom_call),
              StatusIs(absl::StatusCode::kInvalidArgument));
  BackendConfig config;
  config.mutable_algorithm()->set_algo_id(0);
  EXPECT_THAT(backend_->ApplyConfig(*custom_call, config),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST_F(HipDnnBackendTest, SupportsNothingWithoutTheFlag) {
  HipDnnBackend backend(stream_executor_, &debug_options_without_hipdnn_,
                        &compiler_, &target_config_);
  for (absl::string_view hlo :
       {kHipDnnConvolutionFusionHlo, kHipDnnConvolutionBiasReluFusionHlo}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseModule(hlo, debug_options_without_hipdnn_));
    const HloInstruction& fusion =
        *hlo_module->entry_computation()->root_instruction();
    EXPECT_FALSE(backend.IsSupported(fusion));
    EXPECT_THAT(backend.GetSupportedConfigs(fusion), IsOkAndHolds(IsEmpty()));
    EXPECT_THAT(backend.GetDefaultConfig(fusion),
                StatusIs(absl::StatusCode::kInvalidArgument));
    EXPECT_THAT(CreateFissionBackend(&debug_options_without_hipdnn_)
                    ->GetSupportedConfigs(fusion),
                IsOkAndHolds(IsEmpty()));
  }
}

TEST_F(HipDnnBackendTest, SupportsNothingOnADeviceThatIsNotARocmDevice) {
  ASSERT_OK_AND_ASSIGN(stream_executor::GpuTargetConfigProto proto,
                       GetGpuTargetConfig(GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(Compiler::GpuTargetConfig cuda_target_config,
                       Compiler::GpuTargetConfig::FromProto(proto));
  HipDnnBackend backend(stream_executor_, &debug_options_, &compiler_,
                        &cuda_target_config);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, debug_options_));
  const HloInstruction& fusion =
      *hlo_module->entry_computation()->root_instruction();
  EXPECT_FALSE(backend.IsSupported(fusion));
  EXPECT_THAT(backend.GetSupportedConfigs(fusion), IsOkAndHolds(IsEmpty()));
}

// hipDNN has no deviceless compilation.
TEST_F(HipDnnBackendTest, GetSupportedConfigsWithoutADeviceIsAnError) {
  HipDnnBackend backend_without_stream_executor(
      /*stream_executor=*/nullptr, &debug_options_, &compiler_,
      &target_config_);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, debug_options_));
  const HloInstruction& fusion =
      *hlo_module->entry_computation()->root_instruction();
  EXPECT_THAT(backend_without_stream_executor.GetSupportedConfigs(fusion),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("hipDNN cannot be used without a device")));
  EXPECT_THAT(backend_without_stream_executor.GetDefaultConfig(fusion),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("hipDNN cannot be used without a device")));
}

TEST_F(HipDnnBackendTest, GetDefaultConfigFromHipDnnConvolutionFusion) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, debug_options_));
  EXPECT_THAT(backend_->GetDefaultConfig(
                  *hlo_module->entry_computation()->root_instruction()),
              IsOkAndHolds(IsPlan(0)));
}

TEST_F(HipDnnBackendTest, ApplyConfigToHipDnnFusion) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, debug_options_));
  HipDnnBackendConfig config;
  config.set_algo_id(1);
  HloInstruction* fusion_instr =
      hlo_module->entry_computation()->root_instruction();
  BackendConfig backend_config;
  *backend_config.mutable_algorithm() = config;
  ASSERT_OK(backend_->ApplyConfig(*fusion_instr, backend_config));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       fusion_instr->backend_config<GpuBackendConfig>());
  EXPECT_EQ(gpu_config.fusion_backend_config().kind(), kCuDnnFusionKind);
  EXPECT_EQ(gpu_config.fusion_backend_config().cudnn_fusion_config().plan_id(),
            1);
}

TEST_F(HipDnnBackendTest, ApplyConfigWithoutAnAlgorithmIsInvalid) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, debug_options_));
  EXPECT_THAT(backend_->ApplyConfig(
                  *hlo_module->entry_computation()->root_instruction(),
                  BackendConfig()),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(HipDnnBackendTest, CompilesEveryPlanOfAConvolution) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, debug_options_));
  const HloInstruction& fusion =
      *hlo_module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, SizeIs(2));
  for (const std::unique_ptr<BackendConfig>& config : configs) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                         backend_->Compile(fusion, *config));
    EXPECT_NE(executable, nullptr);
  }
}

// With determinism required, the plan of the engine that is not deterministic
// remains a config, and does not compile.
TEST_F(HipDnnBackendTest, DeterminismKeepsThePlansAndCompilesTheDeterministic) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionFusionHlo, deterministic_debug_options_));
  const HloInstruction& fusion =
      *hlo_module->entry_computation()->root_instruction();
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       deterministic_backend_->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, ElementsAre(IsPlan(0), IsPlan(1)));
  EXPECT_THAT(deterministic_backend_->Compile(fusion, *configs[0]),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to process hipDNN fusion")));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       deterministic_backend_->Compile(fusion, *configs[1]));
  EXPECT_NE(executable, nullptr);
}

TEST_F(HipDnnBackendTest, FissionDoesNotSupportAFusionWithNothingToTakeApart) {
  std::unique_ptr<FissionBackend> fission_backend =
      CreateFissionBackend(&debug_options_);
  // A convolution only, no convolution, and not a hipDNN fusion.
  for (absl::string_view hlo :
       {kHipDnnConvolutionFusionHlo, kDotFusionHlo, kLoopFusionHlo}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                         ParseModule(hlo, debug_options_));
    HloInstruction& fusion =
        *hlo_module->entry_computation()->root_instruction();
    EXPECT_FALSE(fission_backend->IsSupported(fusion));
    EXPECT_THAT(fission_backend->GetSupportedConfigs(fusion),
                IsOkAndHolds(IsEmpty()));
    BackendConfig config;
    config.mutable_algorithm()->set_algo_id(0);
    EXPECT_THAT(fission_backend->ApplyConfig(fusion, config),
                StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST_F(HipDnnBackendTest, FissionOffersThePlansOfTheConvolutionOfAFusion) {
  std::unique_ptr<FissionBackend> fission_backend =
      CreateFissionBackend(&debug_options_);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> hlo_module,
      ParseModule(kHipDnnConvolutionBiasReluFusionHlo, debug_options_));
  const HloInstruction& fusion =
      *hlo_module->entry_computation()->root_instruction();
  EXPECT_TRUE(fission_backend->IsSupported(fusion));
  // The fusion has one plan, and its convolution has two.
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend->GetSupportedConfigs(fusion));
  ASSERT_THAT(configs, ElementsAre(IsPlan(0), IsPlan(1)));
  EXPECT_THAT(fission_backend->GetDefaultConfig(fusion),
              StatusIs(absl::StatusCode::kUnimplemented));
  for (const std::unique_ptr<BackendConfig>& config : configs) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                         fission_backend->Compile(fusion, *config));
    EXPECT_NE(executable, nullptr);
  }
}

// With determinism required, hipDNN has no plan for the convolution with a
// bias and a ReLU in NHWC. Its convolution alone has the plan of the
// deterministic engine: the fission backend is what runs the fusion then.
TEST_F(HipDnnBackendTest, FusedConvolutionFallsToFissionWithDeterminism) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> hlo_module,
                       ParseModule(kHipDnnConvolutionBiasReluFusionHlo,
                                   deterministic_debug_options_));
  HloInstruction* fusion = hlo_module->entry_computation()->root_instruction();

  EXPECT_TRUE(deterministic_backend_->IsSupported(*fusion));
  EXPECT_THAT(
      deterministic_backend_->GetSupportedConfigs(*fusion),
      StatusIs(absl::StatusCode::kInternal,
               HasSubstr("hipDNN has no execution plan for the fusion")));
  EXPECT_THAT(deterministic_backend_->GetDefaultConfig(*fusion),
              StatusIs(absl::StatusCode::kInternal));

  std::unique_ptr<FissionBackend> fission_backend =
      CreateFissionBackend(&deterministic_debug_options_);
  EXPECT_TRUE(fission_backend->IsSupported(*fusion));
  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       fission_backend->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, ElementsAre(IsPlan(0), IsPlan(1)));
  EXPECT_THAT(fission_backend->Compile(*fusion, *configs[0]),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("Failed to process hipDNN fusion")));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<Executable> executable,
                       fission_backend->Compile(*fusion, *configs[1]));
  EXPECT_NE(executable, nullptr);

  // The fusion becomes a hipDNN fusion of the convolution alone, with the
  // plan, and a fusion of the bias and the ReLU that is not hipDNN's.
  ASSERT_OK(fission_backend->ApplyConfig(*fusion, *configs[1]));
  const HloInstruction* epilogue =
      hlo_module->entry_computation()->root_instruction();
  ASSERT_EQ(epilogue->opcode(), HloOpcode::kFusion);
  EXPECT_FALSE(IsCudnnFusion(*epilogue));
  EXPECT_EQ(epilogue->fused_expression_root()->opcode(), HloOpcode::kMaximum);
  EXPECT_FALSE(hlo_query::ContainsInstrWithOpcode(
      epilogue->fused_instructions_computation(), {HloOpcode::kConvolution}));
  const HloInstruction* conv_fusion = nullptr;
  for (const HloInstruction* operand : epilogue->operands()) {
    if (operand->opcode() == HloOpcode::kFusion) {
      conv_fusion = operand;
    }
  }
  ASSERT_NE(conv_fusion, nullptr);
  EXPECT_TRUE(IsCudnnFusion(*conv_fusion));
  EXPECT_EQ(conv_fusion->fused_expression_root()->opcode(),
            HloOpcode::kConvolution);
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       conv_fusion->backend_config<GpuBackendConfig>());
  EXPECT_EQ(gpu_config.fusion_backend_config().cudnn_fusion_config().plan_id(),
            1);
}

// The backends of a ROCm device include those of hipDNN only where hipDNN runs
// convolutions.
TEST_F(HipDnnBackendTest, FactoryCreatesTheBackendsOnlyWithTheFlagOnRocm) {
  using autotuner::Backend;
  const std::vector<Backend> backends =
      BackendsOfTheFactory(debug_options_, target_config_);
  // They come after the backend of MIOpen and before the backends that have a
  // config for any fusion; the fusion as it is comes before its convolution
  // alone.
  EXPECT_THAT(backends,
              ElementsAre(Backend::TRITON, Backend::MIOPEN, Backend::HIPDNN,
                          Backend::HIPDNN_FISSION, Backend::HIPBLASLT,
                          Backend::HIPBLASLT_FISSION, Backend::NATIVE_EMITTER,
                          Backend::BLOCK_LEVEL_EMITTER));
  EXPECT_THAT(BackendsOfTheFactory(debug_options_, target_config_,
                                   {Backend::HIPDNN_FISSION}),
              ElementsAre(Backend::HIPDNN_FISSION));

  EXPECT_THAT(
      BackendsOfTheFactory(debug_options_without_hipdnn_, target_config_),
      ElementsAre(Backend::TRITON, Backend::MIOPEN, Backend::HIPBLASLT,
                  Backend::HIPBLASLT_FISSION, Backend::NATIVE_EMITTER,
                  Backend::BLOCK_LEVEL_EMITTER));
  EXPECT_THAT(
      BackendsOfTheFactory(debug_options_without_hipdnn_, target_config_,
                           {Backend::HIPDNN, Backend::HIPDNN_FISSION}),
      IsEmpty());

  ASSERT_OK_AND_ASSIGN(stream_executor::GpuTargetConfigProto proto,
                       GetGpuTargetConfig(GpuModel::H100_SXM));
  ASSERT_OK_AND_ASSIGN(Compiler::GpuTargetConfig cuda_target_config,
                       Compiler::GpuTargetConfig::FromProto(proto));
  EXPECT_THAT(BackendsOfTheFactory(debug_options_, cuda_target_config),
              AllOf(Not(::testing::Contains(Backend::HIPDNN)),
                    Not(::testing::Contains(Backend::HIPDNN_FISSION))));
}

}  // namespace gpu
}  // namespace xla
