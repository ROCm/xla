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

#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/autotuning.pb.h"
#include "xla/backends/core/autotuner/backends.pb.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/amdgpu_compiler.h"
#include "xla/backends/gpu/codegen/emitters/mlir_kernel_emitter.h"
#include "xla/backends/gpu/core/autotuner/factory.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/compiler.h"
#include "xla/service/executable.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/platform_util.h"
#include "xla/shape.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform/platform_object_registry.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::SizeIs;

// Returns the first device executor of the default platform.
se::StreamExecutor* GetDefaultStreamExecutor() {
  absl::StatusOr<se::Platform*> platform = PlatformUtil::GetDefaultPlatform();
  CHECK_OK(platform.status());
  absl::StatusOr<se::StreamExecutor*> stream_executor =
      (*platform)->ExecutorForDevice(0);
  CHECK_OK(stream_executor.status());
  return *stream_executor;
}

// A cuDNN fusion of a convolution: $0 is the convolution, with the operands
// p0 and p1 and the result of the shape $1.
constexpr absl::string_view kConvolutionFusionHlo = R"(
  fused_conv {
    p0 = $2 parameter(0)
    p1 = $3 parameter(1)
    ROOT conv = $1 $0
  }

  ENTRY main {
    p0 = $2 parameter(0)
    p1 = $3 parameter(1)
    ROOT fusion = $1 fusion(p0, p1), kind=kCustom, calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$$fusion"}}
  })";

// A convolution of a cuDNN fusion.
struct ConvolutionCase {
  std::string name;
  std::string convolution;
  std::string result_shape;
  std::string p0_shape;
  std::string p1_shape;

  std::string Hlo() const {
    return absl::Substitute(kConvolutionFusionHlo, convolution, result_shape,
                            p0_shape, p1_shape);
  }
};

void PrintTo(const ConvolutionCase& convolution_case, std::ostream* os) {
  *os << convolution_case.name;
}

std::vector<ConvolutionCase> ConvolutionCases() {
  return {
      {"fprop_nchw",
       "convolution(p0, p1), window={size=3x3 pad=1_1x1_1}, "
       "dim_labels=bf01_oi01->bf01, convolution_kind=fprop",
       "f32[2,16,12,14]", "f32[2,8,12,14]", "f32[16,8,3,3]"},
      {"fprop_nhwc",
       "convolution(p0, p1), window={size=3x3 pad=1_1x1_1}, "
       "dim_labels=b01f_o01i->b01f, convolution_kind=fprop",
       "f32[2,12,14,16]", "f32[2,12,14,8]", "f32[16,3,3,8]"},
      {"dgrad_nchw",
       "convolution(p0, p1), window={size=3x3 pad=1_1x1_1}, "
       "dim_labels=bf01_io01->bf01, convolution_kind=dgrad",
       "f32[2,8,12,14]", "f32[2,16,12,14]", "f32[16,8,3,3]"},
      {"wgrad_nchw",
       "convolution(p0, p1), window={size=12x14 pad=1_1x1_1}, "
       "dim_labels=fb01_io01->fb01, convolution_kind=wgrad",
       "f32[16,8,3,3]", "f32[2,8,12,14]", "f32[2,16,12,14]"},
  };
}

// A cuDNN fusion of a matrix multiplication, which cuDNN runs.
constexpr absl::string_view kDotFusionHlo = R"(
  fused_dot {
    p0 = f32[3,28,32] parameter(0)
    p1 = f32[3,28,32] parameter(1)
    ROOT d = f32[3,32,32] dot(p0, p1),
      lhs_batch_dims={0}, rhs_batch_dims={0},
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
  }

  ENTRY main {
    p0 = f32[3,28,32] parameter(0)
    p1 = f32[3,28,32] parameter(1)
    ROOT fusion = f32[3,32,32] fusion(p0, p1), kind=kCustom, calls=fused_dot,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

// A custom call of a convolution, which MIOpen runs on ROCm devices.
constexpr absl::string_view kConvolutionCustomCallHlo = R"(
  ENTRY main {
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
    ROOT get-tuple-element = f32[54,54,16,64]{1,0,3,2}
      get-tuple-element(cudnn-conv), index=0
  })";

// Tests of the codegen backend that determines the execution plans of cuDNN
// fusions on ROCm devices: CudnnBackend, built against hipDNN.
class HipDnnBackendTest : public HloHardwareIndependentTestBase {
 protected:
  HipDnnBackendTest()
      : debug_options_(
            HloHardwareIndependentTestBase::GetDebugOptionsForTest()),
        stream_executor_(GetDefaultStreamExecutor()),
        target_config_(stream_executor_) {
    debug_options_.set_xla_gpu_enable_hipdnn(true);
  }

  // Creates the backend for `debug_options_` as they are at this point.
  std::unique_ptr<CodegenBackend> CreateBackend() {
    return CreateHipDnnBackend(stream_executor_, &debug_options_, &compiler_,
                               &target_config_);
  }

  DebugOptions debug_options_;
  AMDGPUCompiler compiler_;
  se::StreamExecutor* stream_executor_;
  Compiler::GpuTargetConfig target_config_;
};

TEST_F(HipDnnBackendTest, IsTheBackendOfCudnnFusions) {
  std::unique_ptr<CodegenBackend> backend = CreateBackend();
  ASSERT_NE(backend, nullptr);
  EXPECT_EQ(backend->backend(), autotuner::Backend::CUDNN);
}

class HipDnnBackendConvolutionTest
    : public HipDnnBackendTest,
      public ::testing::WithParamInterface<ConvolutionCase> {};

// hipDNN has two execution plans for a convolution. Each is a config of the
// fusion, which the backend applies and compiles.
TEST_P(HipDnnBackendConvolutionTest, ConfigsAreTheExecutionPlans) {
  std::unique_ptr<CodegenBackend> backend = CreateBackend();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().Hlo()));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, SizeIs(2));
  for (int plan_id = 0; plan_id < 2; ++plan_id) {
    ASSERT_TRUE(configs[plan_id]->has_algorithm());
    EXPECT_EQ(configs[plan_id]->algorithm().algo_id(), plan_id);
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<BackendConfig> default_config,
                       backend->GetDefaultConfig(*fusion));
  ASSERT_TRUE(default_config->has_algorithm());
  EXPECT_EQ(default_config->algorithm().algo_id(), 0);

  for (const std::unique_ptr<BackendConfig>& config : configs) {
    EXPECT_THAT(backend->Compile(*fusion, *config), IsOk());
  }

  ASSERT_OK(backend->ApplyConfig(*fusion, *configs[1]));
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_EQ(gpu_config.fusion_backend_config().cudnn_fusion_config().plan_id(),
            1);
}

// --xla_gpu_cudnn_gemm_max_plans limits the plans that are tried.
TEST_P(HipDnnBackendConvolutionTest, ConfigsAreLimitedToTheMaximumOfPlans) {
  debug_options_.set_xla_gpu_cudnn_gemm_max_plans(1);
  std::unique_ptr<CodegenBackend> backend = CreateBackend();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().Hlo()));
  EXPECT_THAT(backend->GetSupportedConfigs(
                  *module->entry_computation()->root_instruction()),
              IsOkAndHolds(SizeIs(1)));
}

// Without --xla_gpu_enable_hipdnn nothing runs a cuDNN fusion on a ROCm
// device: the backend supports none.
TEST_P(HipDnnBackendConvolutionTest, IsNotSupportedWithoutHipDnn) {
  debug_options_.set_xla_gpu_enable_hipdnn(false);
  std::unique_ptr<CodegenBackend> backend = CreateBackend();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().Hlo()));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  EXPECT_THAT(backend->GetSupportedConfigs(fusion), IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(backend->GetDefaultConfig(fusion), Not(IsOk()));
}

INSTANTIATE_TEST_SUITE_P(
    All, HipDnnBackendConvolutionTest, ::testing::ValuesIn(ConvolutionCases()),
    [](const ::testing::TestParamInfo<ConvolutionCase>& info) {
      return info.param.name;
    });

// hipDNN runs the fusions of convolutions. The fusions of matrix
// multiplications, which cuDNN runs on CUDA devices, are not the backend's on
// ROCm devices.
TEST_F(HipDnnBackendTest, DoesNotSupportFusionsOfMatrixMultiplications) {
  std::unique_ptr<CodegenBackend> backend = CreateBackend();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kDotFusionHlo));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  EXPECT_THAT(backend->GetSupportedConfigs(fusion), IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(backend->GetDefaultConfig(fusion), Not(IsOk()));
}

// The custom calls of convolutions are MIOpen's on ROCm devices, with hipDNN
// as without it: MIOpenBackend determines their algorithms.
TEST_F(HipDnnBackendTest, LeavesCustomCallsOfConvolutionsToMIOpen) {
  std::unique_ptr<CodegenBackend> backend = CreateBackend();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kConvolutionCustomCallHlo));
  const HloInstruction& custom_call =
      *module->entry_computation()->root_instruction()->operand(0);
  EXPECT_THAT(backend->GetSupportedConfigs(custom_call),
              IsOkAndHolds(IsEmpty()));
  EXPECT_THAT(backend->GetDefaultConfig(custom_call), Not(IsOk()));
}

// hipDNN compiles a graph on the device that runs it: without one the backend
// has no config for a fusion.
TEST_F(HipDnnBackendTest, HasNoConfigWithoutADevice) {
  std::unique_ptr<CodegenBackend> backend = CreateHipDnnBackend(
      /*stream_executor=*/nullptr, &debug_options_, &compiler_,
      &target_config_);
  ASSERT_NE(backend, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(ConvolutionCases()[0].Hlo()));
  const HloInstruction& fusion =
      *module->entry_computation()->root_instruction();
  EXPECT_THAT(backend->GetSupportedConfigs(fusion), Not(IsOk()));
  EXPECT_THAT(backend->GetDefaultConfig(fusion), Not(IsOk()));
}

// A cuDNN fusion of a forward convolution with a bias and a ReLU, as
// ConvFusionRewriter makes it for hipDNN.
constexpr absl::string_view kConvolutionBiasReluFusionHlo = R"(
  fused_conv {
    p0 = f32[2,12,14,8] parameter(0)
    p1 = f32[16,3,3,8] parameter(1)
    p2 = f32[16] parameter(2)
    conv = f32[2,12,14,16] convolution(p0, p1), window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f, convolution_kind=fprop
    bias = f32[2,12,14,16] broadcast(p2), dimensions={3}
    sum = f32[2,12,14,16] add(conv, bias)
    zero = f32[] constant(0)
    zeros = f32[2,12,14,16] broadcast(zero), dimensions={}
    ROOT relu = f32[2,12,14,16] maximum(sum, zeros)
  }

  ENTRY main {
    p0 = f32[2,12,14,8] parameter(0)
    p1 = f32[16,3,3,8] parameter(1)
    p2 = f32[16] parameter(2)
    ROOT fusion = f32[2,12,14,16] fusion(p0, p1, p2), kind=kCustom,
      calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })";

// Tests of the fission of cuDNN fusions on ROCm devices: of the backend that
// runs the convolution of a fusion alone with hipDNN, where the fusion has
// more than the convolution.
class HipDnnFissionBackendTest : public HipDnnBackendTest {
 protected:
  // Returns the fission backend among the backends of the platform, or null
  // if there is none.
  std::unique_ptr<CodegenBackend> CreateFissionBackend() {
    auto& registry =
        stream_executor::PlatformObjectRegistry::GetGlobalRegistry();
    const GetCodegenBackends::Type& get_codegen_backends =
        registry
            .FindObject<GetCodegenBackends>(
                stream_executor_->GetPlatform()->id())
            .value();
    xla::RegisterSymbolicExprStorage(&mlir_context_);
    std::vector<std::unique_ptr<CodegenBackend>> backends =
        get_codegen_backends(
            stream_executor_, &allocator_, &debug_options_, &compiler_,
            &target_config_, &alias_info_, &mlir_context_,
            /*shape_size_fn=*/[](const Shape&) { return 0; },
            /*backend_allowlist=*/{autotuner::Backend::CUDNN_FISSION},
            /*thread_pool=*/nullptr, &mlir_context_pool_);
    if (backends.size() != 1) {
      return nullptr;
    }
    return std::move(backends[0]);
  }

  stream_executor::StreamExecutorAddressAllocator allocator_{stream_executor_};
  mlir::MLIRContext mlir_context_;
  GpuAliasInfo alias_info_{target_config_.device_description};
  MlirContextPool mlir_context_pool_{CreateMlirContext};
};

// The configs of the fission are the plans of hipDNN for the convolution
// alone. Applying one leaves hipDNN the convolution, and the rest of the
// fusion to the other emitters.
TEST_F(HipDnnFissionBackendTest, RunsTheConvolutionOfAFusionAlone) {
  std::unique_ptr<CodegenBackend> backend = CreateFissionBackend();
  ASSERT_NE(backend, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(kConvolutionBiasReluFusionHlo));
  HloInstruction* fusion = module->entry_computation()->root_instruction();

  ASSERT_OK_AND_ASSIGN(std::vector<std::unique_ptr<BackendConfig>> configs,
                       backend->GetSupportedConfigs(*fusion));
  ASSERT_THAT(configs, SizeIs(2));
  for (const std::unique_ptr<BackendConfig>& config : configs) {
    EXPECT_THAT(backend->Compile(*fusion, *config), IsOk());
  }

  ASSERT_OK(backend->ApplyConfig(*fusion, *configs[1]));
  int convolution_fusions = 0;
  int other_fusions = 0;
  for (const HloInstruction* instruction :
       module->entry_computation()->instructions()) {
    if (instruction->opcode() != HloOpcode::kFusion) {
      continue;
    }
    if (!IsCudnnFusion(*instruction)) {
      ++other_fusions;
      continue;
    }
    ++convolution_fusions;
    // The convolution alone, with the plan of the config.
    EXPECT_EQ(instruction->fused_expression_root()->opcode(),
              HloOpcode::kConvolution);
    ASSERT_OK_AND_ASSIGN(GpuBackendConfig gpu_config,
                         instruction->backend_config<GpuBackendConfig>());
    EXPECT_EQ(
        gpu_config.fusion_backend_config().cudnn_fusion_config().plan_id(), 1);
  }
  EXPECT_EQ(convolution_fusions, 1);
  // The bias and the ReLU.
  EXPECT_EQ(other_fusions, 1);
}

// There is nothing to take apart in a fusion that is a convolution alone.
TEST_F(HipDnnFissionBackendTest, HasNoConfigForAConvolutionAlone) {
  std::unique_ptr<CodegenBackend> backend = CreateFissionBackend();
  ASSERT_NE(backend, nullptr);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(ConvolutionCases()[0].Hlo()));
  EXPECT_THAT(backend->GetSupportedConfigs(
                  *module->entry_computation()->root_instruction()),
              IsOkAndHolds(IsEmpty()));
}

// Without hipDNN there is no fission of cuDNN fusions on a ROCm device.
TEST_F(HipDnnFissionBackendTest, IsNotThereWithoutHipDnn) {
  debug_options_.set_xla_gpu_enable_hipdnn(false);
  EXPECT_EQ(CreateFissionBackend(), nullptr);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
