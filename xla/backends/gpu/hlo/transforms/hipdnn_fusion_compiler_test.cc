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
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "json/json.h"
#include "xla/backends/gpu/hlo/transforms/compiled_cudnn_graph_cache.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/cudnn_support_utils.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/hip_dnn_graph.pb.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/env.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

// The engines of hipDNN that run a convolution: plan 0 and plan 1 of its
// graph.
constexpr int64_t kMIOpenEngine = 0x15B46865C717A122;
constexpr int64_t kMIOpenDeterministicEngine =
    static_cast<int64_t>(0xA258541A6DAA1DE3);

// MIOpen keeps what it finds out about a convolution in a find database in
// the home directory, and the workspace of a hipDNN plan depends on whether
// the convolution is in there. Point MIOpen at a database of this test's own,
// which starts empty, so that the workspace sizes do not depend on earlier
// runs.
class MIOpenFindDbEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    std::string directory =
        absl::StrCat(::testing::TempDir(), "/miopen_user_db_XXXXXX");
    ASSERT_NE(mkdtemp(directory.data()), nullptr);
    ASSERT_EQ(setenv("MIOPEN_USER_DB_PATH", directory.c_str(), 1), 0);
  }
};

const ::testing::Environment* const kMIOpenFindDbEnvironment =
    ::testing::AddGlobalTestEnvironment(new MIOpenFindDbEnvironment);

// What HipDnnFusionCompiler makes of the hipDNN fusion of a module.
struct CompiledFusion {
  // The serialized graph, as the runtime gets it.
  stream_executor::gpu::HipDnnGraphProto serialized;
  // The plan of the graph that the fusion has in its backend config.
  std::optional<int64_t> plan_id;
  // The size of the workspace that the fusion allocates: of the last element
  // of its result, or 0 if it has no workspace.
  int64_t workspace_size = 0;
  // The hipDNN graph that the compiler built, as hipDNN writes it.
  Json::Value graph;
};

// Returns the tensor of `graph` that has the name `name`.
Json::Value Tensor(const Json::Value& graph, absl::string_view name) {
  for (const Json::Value& tensor : graph["tensors"]) {
    if (tensor["name"].asString() == name) {
      return tensor;
    }
  }
  ADD_FAILURE() << "The graph has no tensor " << name << ": "
                << graph.toStyledString();
  return Json::Value();
}

std::vector<int64_t> Int64s(const Json::Value& array) {
  std::vector<int64_t> values;
  for (const Json::Value& value : array) {
    values.push_back(value.asInt64());
  }
  return values;
}

// Returns the operations of the nodes of `graph` in their order: the type of a
// node, and for a pointwise node the operation.
std::vector<std::string> Operations(const Json::Value& graph) {
  std::vector<std::string> operations;
  for (const Json::Value& node : graph["nodes"]) {
    operations.push_back(node["type"].asString() == "PointwiseAttributes"
                             ? node["inputs"]["operation"].asString()
                             : node["type"].asString());
  }
  return operations;
}

class HipDnnFusionCompilerTest : public HloPjRtGpuTestBase {
 protected:
  void SetUp() override {
    HloPjRtGpuTestBase::SetUp();
    // The names of parameterized tests have a slash.
    dump_directory_ = absl::StrCat(
        ::testing::TempDir(), "/hipdnn_fusion_compiler_test_",
        absl::StrReplaceAll(
            ::testing::UnitTest::GetInstance()->current_test_info()->name(),
            {{"/", "_"}}));
    ASSERT_OK(tsl::Env::Default()->RecursivelyCreateDir(dump_directory_));
  }

  se::StreamExecutor* stream_executor() const {
    auto platform =
        se::PlatformManager::PlatformWithId(stream_executor_platform_id());
    CHECK_OK(platform);
    absl::StatusOr<se::StreamExecutor*> executor =
        (*platform)->ExecutorForDevice(0);
    CHECK_OK(executor);
    return *executor;
  }

  // The options of the modules of the tests: hipDNN is enabled, and the
  // compiler dumps the hipDNN graphs that it builds.
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions options = HloPjRtGpuTestBase::GetDebugOptionsForTest();
    options.set_xla_gpu_enable_hipdnn(true);
    options.set_xla_dump_to(dump_directory_);
    return options;
  }

  // Returns the hipDNN fusion of `module`, which has one in its entry
  // computation.
  static HloInstruction* FindFusion(const HloModule& module) {
    for (HloInstruction* instruction :
         module.entry_computation()->instructions()) {
      if (IsCudnnFusion(*instruction)) {
        return instruction;
      }
    }
    return nullptr;
  }

  // Runs the compiler on `module` and returns what it made of its fusion.
  absl::StatusOr<CompiledFusion> Compile(
      HloModule& module, CompiledCudnnGraphCache* cache = nullptr) {
    return CompileWithExecutor(stream_executor(), module, cache);
  }

  // The same with the device of `executor`, which may be null.
  absl::StatusOr<CompiledFusion> CompileWithExecutor(
      se::StreamExecutor* executor, HloModule& module,
      CompiledCudnnGraphCache* cache = nullptr) {
    BinaryMap compilation_results;
    HipDnnFusionCompiler compiler(executor, device_description(),
                                  compilation_results, cache);
    ABSL_RETURN_IF_ERROR(compiler.Run(&module).status());
    if (compilation_results.size() != 1) {
      return absl::InternalError(
          absl::StrCat("Expected exactly one compiled hipDNN graph, got ",
                       compilation_results.size()));
    }
    CompiledFusion compiled;
    if (!compiled.serialized.ParseFromString(
            compilation_results.begin()->second)) {
      return absl::InternalError("The compiled graph is not a proto");
    }
    const HloInstruction* fusion = FindFusion(module);
    if (fusion == nullptr) {
      return absl::InternalError("The module has no hipDNN fusion any more");
    }
    ABSL_ASSIGN_OR_RETURN(GpuBackendConfig config,
                          fusion->backend_config<GpuBackendConfig>());
    if (config.fusion_backend_config().cudnn_fusion_config().has_plan_id()) {
      compiled.plan_id =
          config.fusion_backend_config().cudnn_fusion_config().plan_id();
    }
    const HloInstruction* root = fusion->fused_expression_root();
    if (IsWorkspaceAllocationRoot(*root)) {
      compiled.workspace_size = ShapeUtil::ByteSizeOf(
          root->operand(root->operand_count() - 1)->shape());
    }
    ABSL_ASSIGN_OR_RETURN(compiled.graph, ReadGraphDump());
    return compiled;
  }

  // Returns the hipDNN graph that the compiler dumped last.
  absl::StatusOr<Json::Value> ReadGraphDump() {
    std::vector<std::string> files;
    ABSL_RETURN_IF_ERROR(tsl::Env::Default()->GetMatchingPaths(
        absl::StrCat(dump_directory_, "/*hipdnn_fusion_*.json"), &files));
    if (files.empty()) {
      return absl::NotFoundError("The compiler dumped no hipDNN graph");
    }
    std::string text;
    ABSL_RETURN_IF_ERROR(
        tsl::ReadFileToString(tsl::Env::Default(), files.back(), &text));
    Json::Value graph;
    Json::CharReaderBuilder builder;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    std::string errors;
    if (!reader->parse(text.data(), text.data() + text.size(), &graph,
                       &errors)) {
      return absl::InternalError(absl::StrCat(
          "The dump of the hipDNN graph is not JSON (", errors, "): ", text));
    }
    return graph;
  }

  std::string dump_directory_;
};

// A module whose fusion is a plain convolution of the kind and the element
// type `type_name`, in the layout NCHW:
//   forward: [2,4,7,10] * [6,4,3,3] -> [2,6,7,10], padding 1.
std::string PlainConvolutionModule(ConvolutionKind kind,
                                   absl::string_view type_name,
                                   absl::string_view backend_config = "") {
  absl::string_view body;
  switch (kind) {
    case CONVOLUTION_KIND_FPROP:
      body = R"(
  fused_conv {
    p0 = $0[2,4,7,10] parameter(0)
    p1 = $0[6,4,3,3] parameter(1)
    ROOT conv = $0[2,6,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      convolution_kind=fprop
  }

  ENTRY e {
    p0 = $0[2,4,7,10] parameter(0)
    p1 = $0[6,4,3,3] parameter(1)
    ROOT fusion = $0[2,6,7,10] fusion(p0, p1), kind=kCustom, calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$$fusion"$1}}
  })";
      break;
    case CONVOLUTION_KIND_DGRAD:
      body = R"(
  fused_conv {
    p0 = $0[2,6,7,10] parameter(0)
    p1 = $0[6,4,3,3] parameter(1)
    ROOT conv = $0[2,4,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_io01->bf01,
      convolution_kind=dgrad
  }

  ENTRY e {
    p0 = $0[2,6,7,10] parameter(0)
    p1 = $0[6,4,3,3] parameter(1)
    ROOT fusion = $0[2,4,7,10] fusion(p0, p1), kind=kCustom, calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$$fusion"$1}}
  })";
      break;
    case CONVOLUTION_KIND_WGRAD:
      body = R"(
  fused_conv {
    p0 = $0[2,4,7,10] parameter(0)
    p1 = $0[2,6,7,10] parameter(1)
    ROOT conv = $0[6,4,3,3] convolution(p0, p1),
      window={size=7x10 pad=1_1x1_1}, dim_labels=fb01_io01->fb01,
      convolution_kind=wgrad
  }

  ENTRY e {
    p0 = $0[2,4,7,10] parameter(0)
    p1 = $0[2,6,7,10] parameter(1)
    ROOT fusion = $0[6,4,3,3] fusion(p0, p1), kind=kCustom, calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$$fusion"$1}}
  })";
      break;
    default:
      LOG(FATAL) << "No module for the convolution kind " << kind;
  }
  return absl::Substitute(body, type_name, backend_config);
}

// A module whose fusion is the forward convolution of PlainConvolutionModule
// in the layout NHWC ([2,7,10,4] * [6,3,3,4] -> [2,7,10,6]) or NCHW with the
// instructions of `epilogue` after it. `epilogue` computes its ROOT from
// `conv` and, if `has_bias`, from the parameter `bias` of the type $0[6]. In
// it, $0 is the element type, $1 the shape of the result of the convolution
// and $2 the feature dimension.
std::string FusedConvolutionModule(absl::string_view type_name, bool nhwc,
                                   bool has_bias, absl::string_view epilogue) {
  const std::string result_shape =
      absl::StrCat(type_name, nhwc ? "[2,7,10,6]" : "[2,6,7,10]");
  const std::string fused_epilogue =
      absl::Substitute(epilogue, type_name, result_shape, nhwc ? 3 : 1);
  return absl::Substitute(
      R"(
  fused_conv {
    p0 = $0$1 parameter(0)
    p1 = $0$2 parameter(1)
    conv = $3 convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=$4, convolution_kind=fprop
    $5
    $6
  }

  ENTRY e {
    p0 = $0$1 parameter(0)
    p1 = $0$2 parameter(1)
    $5
    ROOT fusion = $3 fusion(p0, p1$7), kind=kCustom, calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$$fusion"}}
  })",
      type_name, nhwc ? "[2,7,10,4]" : "[2,4,7,10]",
      nhwc ? "[6,3,3,4]" : "[6,4,3,3]", result_shape,
      nhwc ? "b01f_o01i->b01f" : "bf01_oi01->bf01",
      has_bias ? absl::StrCat("bias = ", type_name, "[6] parameter(2)") : "",
      fused_epilogue, has_bias ? ", bias" : "");
}

constexpr absl::string_view kRelu = R"(
    zero = $0[] constant(0)
    zeros = $1 broadcast(zero), dimensions={}
    ROOT relu = $1 maximum(conv, zeros))";

constexpr absl::string_view kBiasRelu = R"(
    bias_broadcast = $1 broadcast(bias), dimensions={$2}
    sum = $1 add(conv, bias_broadcast)
    zero = $0[] constant(0)
    zeros = $1 broadcast(zero), dimensions={}
    ROOT relu = $1 maximum(sum, zeros))";

constexpr absl::string_view kBiasClamp = R"(
    bias_broadcast = $1 broadcast(bias), dimensions={$2}
    sum = $1 add(conv, bias_broadcast)
    lower = $0[] constant(0)
    upper = $0[] constant(6)
    ROOT clamp = $1 clamp(lower, sum, upper))";

// The name of an element type in a hipDNN graph.
std::string HipDnnTypeName(PrimitiveType type) {
  switch (type) {
    case F16:
      return "half";
    case BF16:
      return "bfloat16";
    default:
      return "float";
  }
}

class HipDnnFusionCompilerKindAndTypeTest
    : public HipDnnFusionCompilerTest,
      public ::testing::WithParamInterface<
          std::tuple<ConvolutionKind, PrimitiveType>> {};

TEST_P(HipDnnFusionCompilerKindAndTypeTest, CompilesPlainConvolution) {
  const auto [kind, type] = GetParam();
  const std::string type_name =
      primitive_util::LowercasePrimitiveTypeName(type);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(PlainConvolutionModule(kind, type_name)));

  ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*module));

  // Without a plan in its config, the fusion gets the first plan that can be
  // built, which is the one of the MIOpen engine.
  EXPECT_EQ(compiled.plan_id, 0);
  EXPECT_EQ(compiled.serialized.engine_id(), kMIOpenEngine);
  EXPECT_FALSE(compiled.serialized.graph().empty());
  // The fusion allocates the workspace that the plan was compiled with.
  EXPECT_EQ(compiled.workspace_size, compiled.serialized.workspace_size());

  // The graph is the convolution, on tensors in the layout of the fusion and
  // of its type. The convolution computes in float, whatever its type.
  EXPECT_THAT(
      Operations(compiled.graph),
      ElementsAre(kind == CONVOLUTION_KIND_FPROP ? "ConvolutionFwdAttributes"
                  : kind == CONVOLUTION_KIND_DGRAD
                      ? "ConvolutionBwdAttributes"
                      : "ConvolutionWrwAttributes"));
  const Json::Value& node = compiled.graph["nodes"][0];
  EXPECT_EQ(node["compute_data_type"].asString(), "float");
  EXPECT_EQ(node["parameters"]["conv_mode"].asString(), "CROSS_CORRELATION");
  EXPECT_THAT(Int64s(node["parameters"]["pre_padding"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(node["parameters"]["post_padding"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(node["parameters"]["stride"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(node["parameters"]["dilation"]), ElementsAre(1, 1));
  ASSERT_EQ(compiled.graph["tensors"].size(), 3);
  for (const Json::Value& tensor : compiled.graph["tensors"]) {
    EXPECT_EQ(tensor["data_type"].asString(), HipDnnTypeName(type));
    EXPECT_FALSE(tensor["virtual"].asBool());
    EXPECT_FALSE(tensor["is_runtime_pass_by_value"].asBool());
  }
  // The parameters are the tensors 1 and 2 and the result is the tensor 3.
  // For a backward-filter convolution, hipDNN takes the operands in the other
  // order than XLA has them.
  const Json::Value& inputs = node["inputs"];
  const Json::Value& outputs = node["outputs"];
  switch (kind) {
    case CONVOLUTION_KIND_FPROP:
      EXPECT_EQ(inputs["x_tensor_uid"].asInt(), 1);
      EXPECT_EQ(inputs["w_tensor_uid"].asInt(), 2);
      EXPECT_EQ(outputs["y_tensor_uid"].asInt(), 3);
      break;
    case CONVOLUTION_KIND_DGRAD:
      EXPECT_EQ(inputs["dy_tensor_uid"].asInt(), 1);
      EXPECT_EQ(inputs["w_tensor_uid"].asInt(), 2);
      EXPECT_EQ(outputs["dx_tensor_uid"].asInt(), 3);
      break;
    default:
      EXPECT_EQ(inputs["x_tensor_uid"].asInt(), 1);
      EXPECT_EQ(inputs["dy_tensor_uid"].asInt(), 2);
      EXPECT_EQ(outputs["dw_tensor_uid"].asInt(), 3);
      break;
  }
}

INSTANTIATE_TEST_SUITE_P(
    All, HipDnnFusionCompilerKindAndTypeTest,
    ::testing::Combine(::testing::Values(CONVOLUTION_KIND_FPROP,
                                         CONVOLUTION_KIND_DGRAD,
                                         CONVOLUTION_KIND_WGRAD),
                       ::testing::Values(F32, F16, BF16)),
    [](const ::testing::TestParamInfo<
        std::tuple<ConvolutionKind, PrimitiveType>>& info) {
      return absl::StrCat(
          ConvolutionKind_Name(std::get<0>(info.param)), "_",
          primitive_util::LowercasePrimitiveTypeName(std::get<1>(info.param)));
    });

TEST_F(HipDnnFusionCompilerTest, BuildsThePlanOfTheConfig) {
  for (const auto& [plan_id, engine_id] :
       {std::pair<int64_t, int64_t>{0, kMIOpenEngine},
        std::pair<int64_t, int64_t>{1, kMIOpenDeterministicEngine}}) {
    SCOPED_TRACE(absl::StrCat("plan ", plan_id));
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(PlainConvolutionModule(
            CONVOLUTION_KIND_FPROP, "f32",
            absl::StrCat(R"(, "cudnn_fusion_config": {"plan_id": ")", plan_id,
                         R"("})"))));
    ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*module));
    EXPECT_EQ(compiled.plan_id, plan_id);
    EXPECT_EQ(compiled.serialized.engine_id(), engine_id);
  }
}

TEST_F(HipDnnFusionCompilerTest, RejectsAPlanThatDoesNotExist) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(PlainConvolutionModule(
                           CONVOLUTION_KIND_FPROP, "f32",
                           R"(, "cudnn_fusion_config": {"plan_id": "2"})")));
  EXPECT_THAT(Compile(*module), StatusIs(absl::StatusCode::kInternal,
                                         HasSubstr("plan does not exist")));
}

TEST_F(HipDnnFusionCompilerTest, OffersBothPlansOfAConvolution) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(PlainConvolutionModule(
                           CONVOLUTION_KIND_FPROP, "f32")));
  EXPECT_THAT(HipDnnFusionCompiler::GetAvailablePlanCount(
                  stream_executor()->AsDnn(), device_description(),
                  *Cast<HloFusionInstruction>(FindFusion(*module))),
              IsOkAndHolds(2));
}

// With determinism required, the plan of the engine that is not deterministic
// stays in the list of the plans, and cannot be built.
TEST_F(HipDnnFusionCompilerTest, DeterminismSelectsTheDeterministicEngine) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(
          PlainConvolutionModule(CONVOLUTION_KIND_FPROP, "f32"), config));
  EXPECT_THAT(HipDnnFusionCompiler::GetAvailablePlanCount(
                  stream_executor()->AsDnn(), device_description(),
                  *Cast<HloFusionInstruction>(FindFusion(*module))),
              IsOkAndHolds(2));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*module));
  EXPECT_EQ(compiled.plan_id, 1);
  EXPECT_EQ(compiled.serialized.engine_id(), kMIOpenDeterministicEngine);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_with_plan_0,
                       ParseAndReturnVerifiedModule(
                           PlainConvolutionModule(
                               CONVOLUTION_KIND_FPROP, "f32",
                               R"(, "cudnn_fusion_config": {"plan_id": "0"})"),
                           config));
  EXPECT_THAT(Compile(*module_with_plan_0),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("numerical note filter"),
                             HasSubstr("Failed to process hipDNN fusion"))));
}

// --xla_gpu_cudnn_gemm_max_plans limits the plans of a fusion that are
// compared. With determinism required nothing is compared: the first plan
// that can be built is taken, and the first plans of the list are the ones
// that cannot be built. The limit must not cut the others off.
TEST_F(HipDnnFusionCompilerTest, PlanLimitKeepsTheDeterministicPlan) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_cudnn_gemm_max_plans(1);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(
          PlainConvolutionModule(CONVOLUTION_KIND_FPROP, "f32"), config));
  EXPECT_THAT(HipDnnFusionCompiler::GetAvailablePlanCount(
                  stream_executor()->AsDnn(), device_description(),
                  *Cast<HloFusionInstruction>(FindFusion(*module))),
              IsOkAndHolds(1));

  config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> deterministic_module,
      ParseAndReturnVerifiedModule(
          PlainConvolutionModule(CONVOLUTION_KIND_FPROP, "f32"), config));
  ASSERT_OK_AND_ASSIGN(
      const int plan_count,
      HipDnnFusionCompiler::GetAvailablePlanCount(
          stream_executor()->AsDnn(), device_description(),
          *Cast<HloFusionInstruction>(FindFusion(*deterministic_module))));
  // One of the plans that are offered can be built: the last one.
  ASSERT_EQ(plan_count, 2);
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module_with_last_plan,
      ParseAndReturnVerifiedModule(
          PlainConvolutionModule(
              CONVOLUTION_KIND_FPROP, "f32",
              absl::StrCat(R"(, "cudnn_fusion_config": {"plan_id": ")",
                           plan_count - 1, R"("})")),
          config));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled,
                       Compile(*module_with_last_plan));
  EXPECT_EQ(compiled.serialized.engine_id(), kMIOpenDeterministicEngine);
}

// hipDNN has no deterministic engine for this fused convolution (NHWC), so
// that with determinism required it has no plan. The autotuner then runs the
// convolution on its own (HIPDNN_FISSION).
TEST_F(HipDnnFusionCompilerTest, DeterminismLeavesAFusedConvolutionNoPlan) {
  HloModuleConfig config = GetModuleConfigForTest();
  config.mutable_debug_options().set_xla_gpu_deterministic_ops(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(
                           FusedConvolutionModule("f32", /*nhwc=*/true,
                                                  /*has_bias=*/true, kBiasRelu),
                           config));
  const absl::StatusOr<int> plan_count =
      HipDnnFusionCompiler::GetAvailablePlanCount(
          stream_executor()->AsDnn(), device_description(),
          *Cast<HloFusionInstruction>(FindFusion(*module)));
  EXPECT_THAT(plan_count,
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("numerical note filter"),
                             HasSubstr("hipDNN has no execution plan for the "
                                       "fusion fusion of the convolution: "))));
  // Without determinism it has the plan of the MIOpen engine.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module_without_determinism,
      ParseAndReturnVerifiedModule(FusedConvolutionModule(
          "f32", /*nhwc=*/true, /*has_bias=*/true, kBiasRelu)));
  EXPECT_THAT(
      HipDnnFusionCompiler::GetAvailablePlanCount(
          stream_executor()->AsDnn(), device_description(),
          *Cast<HloFusionInstruction>(FindFusion(*module_without_determinism))),
      IsOkAndHolds(1));
}

TEST_F(HipDnnFusionCompilerTest, ReusesTheGraphOfTheCache) {
  CompiledCudnnGraphCache cache;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(PlainConvolutionModule(
                           CONVOLUTION_KIND_FPROP, "f32")));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion first, Compile(*module, &cache));
  EXPECT_EQ(cache.size(), 1);

  // The same fusion in another module, with and without the plan.
  for (absl::string_view backend_config :
       {"", R"(, "cudnn_fusion_config": {"plan_id": "0"})"}) {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> other_module,
                         ParseAndReturnVerifiedModule(PlainConvolutionModule(
                             CONVOLUTION_KIND_FPROP, "f32", backend_config)));
    ASSERT_OK_AND_ASSIGN(const CompiledFusion other,
                         Compile(*other_module, &cache));
    EXPECT_EQ(other.plan_id, 0);
    EXPECT_EQ(other.workspace_size, first.workspace_size);
    EXPECT_EQ(other.serialized.engine_id(), first.serialized.engine_id());
    if (backend_config.empty()) {
      // This one is the graph of the cache.
      EXPECT_EQ(other.serialized.SerializeAsString(),
                first.serialized.SerializeAsString());
    }
  }
  // The graph of the plan that was chosen, and the graph of the plan 0.
  EXPECT_EQ(cache.size(), 2);

  // Another plan of the fusion is another graph.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module_with_plan_1,
                       ParseAndReturnVerifiedModule(PlainConvolutionModule(
                           CONVOLUTION_KIND_FPROP, "f32",
                           R"(, "cudnn_fusion_config": {"plan_id": "1"})")));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion plan_1,
                       Compile(*module_with_plan_1, &cache));
  EXPECT_EQ(plan_1.serialized.engine_id(), kMIOpenDeterministicEngine);
  EXPECT_EQ(cache.size(), 3);
}

// A fusion that has its workspace, because the compiler has run on its module
// before, is compiled again for the workspace that it has.
TEST_F(HipDnnFusionCompilerTest, CompilesAFusionThatHasItsWorkspace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(PlainConvolutionModule(
                           CONVOLUTION_KIND_FPROP, "f32")));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion first, Compile(*module));
  // The plan of the MIOpen engine needs a workspace for a convolution that
  // MIOpen has not run, and no test here runs one.
  ASSERT_GT(first.workspace_size, 0);

  ASSERT_OK_AND_ASSIGN(const CompiledFusion second, Compile(*module));
  EXPECT_EQ(second.plan_id, first.plan_id);
  EXPECT_EQ(second.workspace_size, first.workspace_size);
  EXPECT_EQ(second.serialized.engine_id(), first.serialized.engine_id());
  EXPECT_LE(second.serialized.workspace_size(), first.workspace_size);
}

// Fusions of a module that are the same are compiled once: they share the
// graph that is compiled for the first of them, and each gets the workspace of
// its plan.
TEST_F(HipDnnFusionCompilerTest, CompilesTheSameFusionOnce) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  fused_conv_a {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[4,4,3,3] parameter(1)
    ROOT conv = f32[2,4,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      convolution_kind=fprop
  }

  fused_conv_b {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[4,4,3,3] parameter(1)
    ROOT conv = f32[2,4,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      convolution_kind=fprop
  }

  fused_conv_c {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    ROOT conv = f32[2,6,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      convolution_kind=fprop
  }

  ENTRY e {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[4,4,3,3] parameter(1)
    p2 = f32[4,4,3,3] parameter(2)
    p3 = f32[6,4,3,3] parameter(3)
    a = f32[2,4,7,10] fusion(p0, p1), kind=kCustom, calls=fused_conv_a,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
    b = f32[2,4,7,10] fusion(a, p2), kind=kCustom, calls=fused_conv_b,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
    ROOT c = f32[2,6,7,10] fusion(b, p3), kind=kCustom, calls=fused_conv_c,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })"));
  BinaryMap compilation_results;
  HipDnnFusionCompiler compiler(stream_executor(), device_description(),
                                compilation_results);
  EXPECT_THAT(compiler.Run(module.get()), IsOkAndHolds(true));
  EXPECT_EQ(compilation_results.size(), 2);
  // The compiler dumps the graph of a fusion when it converts the fusion to
  // one, under the name of the fusion: it has converted two of the three.
  std::vector<std::string> graph_dumps;
  ASSERT_OK(tsl::Env::Default()->GetMatchingPaths(
      absl::StrCat(dump_directory_, "/*hipdnn_fusion_*.json"), &graph_dumps));
  EXPECT_THAT(graph_dumps, ::testing::SizeIs(2));

  // The workspace of every fusion is that of a graph, and the two fusions of
  // the same convolution have the same one.
  std::vector<int64_t> graph_workspace_sizes;
  for (const auto& [fingerprint, serialized] : compilation_results) {
    stream_executor::gpu::HipDnnGraphProto proto;
    ASSERT_TRUE(proto.ParseFromString(serialized));
    EXPECT_EQ(proto.engine_id(), kMIOpenEngine);
    graph_workspace_sizes.push_back(proto.workspace_size());
  }
  std::vector<int64_t> fusion_workspace_sizes;
  for (const HloInstruction* instruction :
       module->entry_computation()->MakeInstructionPostOrder()) {
    if (!IsCudnnFusion(*instruction)) {
      continue;
    }
    const HloInstruction* root = instruction->fused_expression_root();
    ASSERT_TRUE(IsWorkspaceAllocationRoot(*root)) << instruction->ToString();
    fusion_workspace_sizes.push_back(ShapeUtil::ByteSizeOf(
        root->operand(root->operand_count() - 1)->shape()));
  }
  ASSERT_THAT(fusion_workspace_sizes, ::testing::SizeIs(3));
  EXPECT_EQ(fusion_workspace_sizes[0], fusion_workspace_sizes[1]);
  EXPECT_THAT(fusion_workspace_sizes,
              ::testing::Each(::testing::AnyOfArray(graph_workspace_sizes)));
}

// The workspace of a plan of a convolution depends on what MIOpen knows about
// the convolution when the plan is built. A fusion that has its workspace is
// compiled for a plan that fits it; a plan that needs more is an error, which
// says that the module has to be optimized again.
TEST_F(HipDnnFusionCompilerTest, RefusesAPlanThatNeedsMoreThanTheWorkspace) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(PlainConvolutionModule(
                           CONVOLUTION_KIND_FPROP, "f32")));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion first, Compile(*module));
  // See CompilesAFusionThatHasItsWorkspace.
  ASSERT_GT(first.workspace_size, 1);

  // The fusion as the compiler leaves it, with a workspace of `size` bytes.
  const auto module_with_workspace = [&](int64_t size) {
    return ParseAndReturnVerifiedModule(absl::Substitute(R"(
  fused_conv {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    conv = f32[2,6,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01,
      convolution_kind=fprop
    workspace = s8[$0] custom-call(), custom_call_target="__nop"
    ROOT result = (f32[2,6,7,10], s8[$0]) tuple(conv, workspace)
  }

  ENTRY e {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    fusion = (f32[2,6,7,10], s8[$0]) fusion(p0, p1), kind=kCustom,
      calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$$fusion",
                      "cudnn_fusion_config": {"plan_id": "0"}}}
    ROOT conv = f32[2,6,7,10] get-tuple-element(fusion), index=0
  })",
                                                         size));
  };

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> too_small,
                       module_with_workspace(first.workspace_size - 1));
  EXPECT_THAT(
      Compile(*too_small),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr(absl::StrCat("needs a workspace of ",
                                            first.workspace_size, " bytes")),
                     HasSubstr(absl::StrCat(
                         "has one of ", first.workspace_size - 1, " bytes")),
                     HasSubstr("has to be optimized again"),
                     HasSubstr("Failed to process hipDNN fusion"))));

  // A workspace of the size that the plan needs, and a larger one, are fine.
  // The size that is serialized for the plan is the one that it needs.
  for (int64_t size : {first.workspace_size, first.workspace_size + 4096}) {
    SCOPED_TRACE(size);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> sufficient,
                         module_with_workspace(size));
    ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*sufficient));
    EXPECT_EQ(compiled.workspace_size, size);
    EXPECT_EQ(compiled.serialized.workspace_size(), first.workspace_size);
    EXPECT_EQ(compiled.serialized.engine_id(), kMIOpenEngine);
  }
}

// The graph of a forward convolution in the layout NHWC: the convolution of
// CuDnnFusionFileCheckTest.ConvFpropGraphConvertedCorrectly (cudnn_test.cc),
// as hipDNN writes its graph. The tensors are described to hipDNN as they are
// to cuDNN: dimensions in the order batch, features, spatial dimensions, with
// the strides that the layout gives them.
TEST_F(HipDnnFusionCompilerTest, ConvFpropGraphConvertedCorrectly) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
fusion {
  input = f32[2,9,9,17] parameter(0)
  filter = f32[32,3,3,17] parameter(1)
  ROOT conv = f32[2,9,9,32] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_o01i->b01f, feature_group_count=1, convolution_kind=fprop
}

ENTRY Test {
  input = f32[2,9,9,17] parameter(0)
  filter = f32[32,3,3,17] parameter(1)
  ROOT conv = f32[2,9,9,32] fusion(input, filter), kind=kCustom, calls=fusion, backend_config={"fusion_backend_config": {kind: "__cudnn$fusion"}}
})"));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*module));
  const Json::Value& graph = compiled.graph;

  ASSERT_EQ(graph["nodes"].size(), 1);
  const Json::Value& node = graph["nodes"][0];
  EXPECT_EQ(node["type"].asString(), "ConvolutionFwdAttributes");
  EXPECT_EQ(node["compute_data_type"].asString(), "float");
  EXPECT_THAT(Int64s(node["parameters"]["dilation"]), ElementsAre(1, 1));
  EXPECT_EQ(node["inputs"]["w_tensor_uid"].asInt(), 2);
  EXPECT_EQ(node["inputs"]["x_tensor_uid"].asInt(), 1);
  EXPECT_EQ(node["parameters"]["conv_mode"].asString(), "CROSS_CORRELATION");
  EXPECT_EQ(node["outputs"]["y_tensor_uid"].asInt(), 3);
  EXPECT_THAT(Int64s(node["parameters"]["post_padding"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(node["parameters"]["pre_padding"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(node["parameters"]["stride"]), ElementsAre(1, 1));

  ASSERT_EQ(graph["tensors"].size(), 3);
  const Json::Value input = Tensor(graph, "input");
  EXPECT_EQ(input["data_type"].asString(), "float");
  EXPECT_THAT(Int64s(input["dims"]), ElementsAre(2, 17, 9, 9));
  EXPECT_THAT(Int64s(input["strides"]), ElementsAre(1377, 1, 153, 17));
  const Json::Value filter = Tensor(graph, "filter");
  EXPECT_EQ(filter["data_type"].asString(), "float");
  EXPECT_THAT(Int64s(filter["dims"]), ElementsAre(32, 17, 3, 3));
  EXPECT_THAT(Int64s(filter["strides"]), ElementsAre(153, 1, 51, 17));
  const Json::Value result = Tensor(graph, "conv");
  EXPECT_EQ(result["data_type"].asString(), "float");
  EXPECT_THAT(Int64s(result["dims"]), ElementsAre(2, 32, 9, 9));
  EXPECT_THAT(Int64s(result["strides"]), ElementsAre(2592, 1, 288, 32));
}

// The tensors of a convolution with one spatial dimension have a dummy
// spatial dimension of size 1 in front of it. hipDNN needs that dimension to
// have the stride of a packed tensor: the stride of the spatial dimension
// times its size.
TEST_F(HipDnnFusionCompilerTest, OneDimensionalConvolutionHasPackedStrides) {
  // NCW: [2,3,5] * [4,3,3] -> [2,4,5].
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> ncw_module,
                       ParseAndReturnVerifiedModule(R"(
  fused_conv {
    p0 = f32[2,4,5] parameter(0)
    p1 = f32[4,3,3] parameter(1)
    ROOT conv = f32[2,3,5] convolution(p0, p1),
      window={size=3 pad=1_1}, dim_labels=bf0_io0->bf0, convolution_kind=dgrad
  }

  ENTRY e {
    p0 = f32[2,4,5] parameter(0)
    p1 = f32[4,3,3] parameter(1)
    ROOT fusion = f32[2,3,5] fusion(p0, p1), kind=kCustom, calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })"));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion ncw, Compile(*ncw_module));
  EXPECT_THAT(Int64s(Tensor(ncw.graph, "p0")["dims"]), ElementsAre(2, 4, 1, 5));
  EXPECT_THAT(Int64s(Tensor(ncw.graph, "p0")["strides"]),
              ElementsAre(20, 5, 5, 1));
  EXPECT_THAT(Int64s(Tensor(ncw.graph, "p1")["dims"]), ElementsAre(4, 3, 1, 3));
  EXPECT_THAT(Int64s(Tensor(ncw.graph, "p1")["strides"]),
              ElementsAre(9, 3, 3, 1));
  EXPECT_THAT(Int64s(Tensor(ncw.graph, "conv")["dims"]),
              ElementsAre(2, 3, 1, 5));
  EXPECT_THAT(Int64s(Tensor(ncw.graph, "conv")["strides"]),
              ElementsAre(15, 5, 5, 1));
  const Json::Value& parameters = ncw.graph["nodes"][0]["parameters"];
  EXPECT_THAT(Int64s(parameters["pre_padding"]), ElementsAre(0, 1));
  EXPECT_THAT(Int64s(parameters["post_padding"]), ElementsAre(0, 1));
  EXPECT_THAT(Int64s(parameters["stride"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(parameters["dilation"]), ElementsAre(1, 1));

  // NWC, with a bias and a ReLU: [2,5,3] * [4,3,3] -> [2,5,4].
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> nwc_module,
                       ParseAndReturnVerifiedModule(R"(
  fused_conv {
    p0 = f32[2,5,3] parameter(0)
    p1 = f32[4,3,3] parameter(1)
    conv = f32[2,5,4] convolution(p0, p1),
      window={size=3 pad=1_1}, dim_labels=b0f_o0i->b0f, convolution_kind=fprop
    bias = f32[4] parameter(2)
    bias_broadcast = f32[2,5,4] broadcast(bias), dimensions={2}
    sum = f32[2,5,4] add(conv, bias_broadcast)
    zero = f32[] constant(0)
    zeros = f32[2,5,4] broadcast(zero), dimensions={}
    ROOT relu = f32[2,5,4] maximum(sum, zeros)
  }

  ENTRY e {
    p0 = f32[2,5,3] parameter(0)
    p1 = f32[4,3,3] parameter(1)
    bias = f32[4] parameter(2)
    ROOT fusion = f32[2,5,4] fusion(p0, p1, bias), kind=kCustom,
      calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })"));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion nwc, Compile(*nwc_module));
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "p0")["dims"]), ElementsAre(2, 3, 1, 5));
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "p0")["strides"]),
              ElementsAre(15, 1, 15, 3));
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "p1")["dims"]), ElementsAre(4, 3, 1, 3));
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "p1")["strides"]),
              ElementsAre(9, 1, 9, 3));
  // The bias is a tensor of the rank of the convolution with the strides of a
  // packed tensor too, and has the name of its broadcast.
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "bias_broadcast")["dims"]),
              ElementsAre(1, 4, 1, 1));
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "bias_broadcast")["strides"]),
              ElementsAre(4, 1, 4, 4));
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "relu")["dims"]),
              ElementsAre(2, 4, 1, 5));
  EXPECT_THAT(Int64s(Tensor(nwc.graph, "relu")["strides"]),
              ElementsAre(20, 1, 20, 4));
}

class HipDnnFusionCompilerTypeTest
    : public HipDnnFusionCompilerTest,
      public ::testing::WithParamInterface<PrimitiveType> {};

// hipDNN runs a convolution, an optional bias and a ReLU in one graph, in a
// form that differs from the one that cuDNN takes in the types.
TEST_P(HipDnnFusionCompilerTypeTest, FusedConvolutionHasTheTypesOfHipDnn) {
  const PrimitiveType type = GetParam();
  const std::string type_name =
      primitive_util::LowercasePrimitiveTypeName(type);
  const std::string hipdnn_type = HipDnnTypeName(type);

  // A ReLU of the convolution.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> relu_module,
      ParseAndReturnVerifiedModule(FusedConvolutionModule(
          type_name, /*nhwc=*/false, /*has_bias=*/false, kRelu)));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion relu, Compile(*relu_module));
  EXPECT_THAT(Operations(relu.graph),
              ElementsAre("ConvolutionFwdAttributes", "relu_fwd"));
  // Both operations compute in float, and the result of the convolution, which
  // the ReLU reads, is a float tensor of the graph. The result of the fusion
  // has its type.
  EXPECT_EQ(relu.graph["nodes"][0]["compute_data_type"].asString(), "float");
  EXPECT_EQ(relu.graph["nodes"][1]["compute_data_type"].asString(), "float");
  EXPECT_EQ(Tensor(relu.graph, "conv")["data_type"].asString(), "float");
  EXPECT_TRUE(Tensor(relu.graph, "conv")["virtual"].asBool());
  EXPECT_EQ(Tensor(relu.graph, "relu")["data_type"].asString(), hipdnn_type);
  EXPECT_FALSE(Tensor(relu.graph, "relu")["virtual"].asBool());
  // The ReLU is not a maximum with a tensor of zeros: no operation of the
  // graph reads a constant.
  EXPECT_TRUE(relu.graph["nodes"][1]["inputs"]["in_1_tensor_uid"].isNull());
  EXPECT_TRUE(relu.graph["nodes"][1]["inputs"]["relu_lower_clip"].isNull());
  EXPECT_TRUE(relu.graph["nodes"][1]["inputs"]["relu_upper_clip"].isNull());
  EXPECT_EQ(relu.graph["tensors"].size(), 4);

  // A bias in between.
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> bias_module,
      ParseAndReturnVerifiedModule(FusedConvolutionModule(
          type_name, /*nhwc=*/false, /*has_bias=*/true, kBiasRelu)));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion bias, Compile(*bias_module));
  EXPECT_THAT(Operations(bias.graph),
              ElementsAre("ConvolutionFwdAttributes", "add", "relu_fwd"));
  // The addition of the bias computes in the type of its tensors, which the
  // result of the convolution now has.
  EXPECT_EQ(bias.graph["nodes"][0]["compute_data_type"].asString(), "float");
  EXPECT_EQ(bias.graph["nodes"][1]["compute_data_type"].asString(),
            hipdnn_type);
  EXPECT_EQ(bias.graph["nodes"][2]["compute_data_type"].asString(), "float");
  EXPECT_EQ(Tensor(bias.graph, "conv")["data_type"].asString(), hipdnn_type);
  EXPECT_EQ(Tensor(bias.graph, "sum")["data_type"].asString(), hipdnn_type);
  EXPECT_EQ(Tensor(bias.graph, "relu")["data_type"].asString(), hipdnn_type);
  // The bias has the rank of the convolution and the strides of a packed
  // tensor of its dimensions in the layout of the convolution, here NCHW.
  const Json::Value bias_tensor = Tensor(bias.graph, "bias_broadcast");
  EXPECT_EQ(bias_tensor["data_type"].asString(), hipdnn_type);
  EXPECT_THAT(Int64s(bias_tensor["dims"]), ElementsAre(1, 6, 1, 1));
  EXPECT_THAT(Int64s(bias_tensor["strides"]), ElementsAre(6, 1, 1, 1));
  EXPECT_EQ(bias_tensor["uid"].asInt(), 3);
  EXPECT_EQ(Tensor(bias.graph, "relu")["uid"].asInt(), 4);
}

INSTANTIATE_TEST_SUITE_P(
    All, HipDnnFusionCompilerTypeTest, ::testing::Values(F32, F16, BF16),
    [](const ::testing::TestParamInfo<PrimitiveType>& info) {
      return std::string(
          primitive_util::LowercasePrimitiveTypeName(info.param));
    });

// The graph of a convolution with a bias and a clamp, for f16 in NHWC, is the
// one that hipDNN was seen to accept and to compute correctly before XLA built
// any: every tensor and every operation of it.
TEST_F(HipDnnFusionCompilerTest, ClampIsAReluWithClips) {
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<HloModule> module,
      ParseAndReturnVerifiedModule(FusedConvolutionModule(
          "f16", /*nhwc=*/true, /*has_bias=*/true, kBiasClamp)));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*module));
  const Json::Value& graph = compiled.graph;

  EXPECT_EQ(graph["intermediate_data_type"].asString(), "float");
  EXPECT_THAT(Operations(graph),
              ElementsAre("ConvolutionFwdAttributes", "add", "relu_fwd"));
  // The clamp is one operation, which clips at the bounds. They are attributes
  // of it and not tensors.
  const Json::Value& clamp = graph["nodes"][2];
  EXPECT_EQ(clamp["compute_data_type"].asString(), "float");
  EXPECT_EQ(clamp["inputs"]["relu_lower_clip"].asFloat(), 0.0f);
  EXPECT_EQ(clamp["inputs"]["relu_upper_clip"].asFloat(), 6.0f);
  EXPECT_TRUE(clamp["inputs"]["relu_lower_clip_slope"].isNull());
  EXPECT_TRUE(clamp["inputs"]["in_1_tensor_uid"].isNull());
  EXPECT_TRUE(clamp["inputs"]["in_2_tensor_uid"].isNull());
  EXPECT_EQ(graph["nodes"][0]["compute_data_type"].asString(), "float");
  EXPECT_EQ(graph["nodes"][1]["compute_data_type"].asString(), "half");

  // The tensors: the three parameters, the result, and the two results inside
  // the graph.
  ASSERT_EQ(graph["tensors"].size(), 6);
  for (const Json::Value& tensor : graph["tensors"]) {
    EXPECT_EQ(tensor["data_type"].asString(), "half");
    EXPECT_FALSE(tensor["is_runtime_pass_by_value"].asBool());
  }
  const Json::Value input = Tensor(graph, "p0");
  EXPECT_THAT(Int64s(input["dims"]), ElementsAre(2, 4, 7, 10));
  EXPECT_THAT(Int64s(input["strides"]), ElementsAre(280, 1, 40, 4));
  EXPECT_EQ(input["uid"].asInt(), 1);
  const Json::Value filter = Tensor(graph, "p1");
  EXPECT_THAT(Int64s(filter["dims"]), ElementsAre(6, 4, 3, 3));
  EXPECT_THAT(Int64s(filter["strides"]), ElementsAre(36, 1, 12, 4));
  EXPECT_EQ(filter["uid"].asInt(), 2);
  const Json::Value bias = Tensor(graph, "bias_broadcast");
  EXPECT_THAT(Int64s(bias["dims"]), ElementsAre(1, 6, 1, 1));
  EXPECT_THAT(Int64s(bias["strides"]), ElementsAre(6, 1, 6, 6));
  EXPECT_EQ(bias["uid"].asInt(), 3);
  EXPECT_FALSE(bias["virtual"].asBool());
  const Json::Value result = Tensor(graph, "clamp");
  EXPECT_THAT(Int64s(result["dims"]), ElementsAre(2, 6, 7, 10));
  EXPECT_THAT(Int64s(result["strides"]), ElementsAre(420, 1, 60, 6));
  EXPECT_EQ(result["uid"].asInt(), 4);
  EXPECT_FALSE(result["virtual"].asBool());
  for (absl::string_view name : {"conv", "sum"}) {
    const Json::Value tensor = Tensor(graph, name);
    EXPECT_THAT(Int64s(tensor["dims"]), ElementsAre(2, 6, 7, 10));
    EXPECT_TRUE(tensor["virtual"].asBool());
  }
  // The operations are connected through them.
  const int conv_uid = Tensor(graph, "conv")["uid"].asInt();
  const int sum_uid = Tensor(graph, "sum")["uid"].asInt();
  EXPECT_EQ(graph["nodes"][0]["outputs"]["y_tensor_uid"].asInt(), conv_uid);
  EXPECT_EQ(graph["nodes"][1]["inputs"]["in_0_tensor_uid"].asInt(), conv_uid);
  EXPECT_EQ(graph["nodes"][1]["inputs"]["in_1_tensor_uid"].asInt(), 3);
  EXPECT_EQ(graph["nodes"][1]["outputs"]["out_0_tensor_uid"].asInt(), sum_uid);
  EXPECT_EQ(clamp["inputs"]["in_0_tensor_uid"].asInt(), sum_uid);
  EXPECT_EQ(clamp["outputs"]["out_0_tensor_uid"].asInt(), 4);
}

TEST_F(HipDnnFusionCompilerTest, ClampOfAConvolutionHasItsBoundsAsClips) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(FusedConvolutionModule(
                           "bf16", /*nhwc=*/false, /*has_bias=*/false, R"(
    lower = $0[] constant(-0.5)
    lower_broadcast = $1 broadcast(lower), dimensions={}
    upper = $0[] constant(1.25)
    upper_broadcast = $1 broadcast(upper), dimensions={}
    ROOT clamp = $1 clamp(lower_broadcast, conv, upper_broadcast))")));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*module));
  EXPECT_THAT(Operations(compiled.graph),
              ElementsAre("ConvolutionFwdAttributes", "relu_fwd"));
  const Json::Value& clamp = compiled.graph["nodes"][1];
  EXPECT_EQ(clamp["inputs"]["relu_lower_clip"].asFloat(), -0.5f);
  EXPECT_EQ(clamp["inputs"]["relu_upper_clip"].asFloat(), 1.25f);
  // The clamp reads the result of the convolution, which is a float tensor.
  EXPECT_EQ(Tensor(compiled.graph, "conv")["data_type"].asString(), "float");
  EXPECT_EQ(Tensor(compiled.graph, "clamp")["data_type"].asString(),
            "bfloat16");
}

TEST_F(HipDnnFusionCompilerTest, FusionWithoutAConvolutionIsUnimplemented) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  fused_dot {
    p0 = f32[3,28,32] parameter(0)
    p1 = f32[3,28,32] parameter(1)
    ROOT d = f32[3,32,32] dot(p0, p1),
      lhs_batch_dims={0}, rhs_batch_dims={0},
      lhs_contracting_dims={1}, rhs_contracting_dims={1}
  }

  ENTRY e {
    p0 = f32[3,28,32] parameter(0)
    p1 = f32[3,28,32] parameter(1)
    ROOT fusion = f32[3,32,32] fusion(p0, p1), kind=kCustom, calls=fused_dot,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })"));
  EXPECT_THAT(Compile(*module),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("without a convolution"),
                             HasSubstr("Failed to process hipDNN fusion"))));
}

// The engines of hipDNN run no operation that reads a constant. hipDNN does
// not say why it declines a graph, so the compiler does.
TEST_F(HipDnnFusionCompilerTest, OperationWithAConstantOperandIsRejected) {
  for (absl::string_view epilogue :
       {// A maximum that is not a ReLU.
        R"(
    one = $0[] constant(1)
    ones = $1 broadcast(one), dimensions={}
    ROOT max = $1 maximum(conv, ones))",
        // The addition of a constant, with a ReLU of the sum.
        R"(
    one = $0[] constant(1)
    ones = $1 broadcast(one), dimensions={}
    result = $1 add(conv, ones)
    zero = $0[] constant(0)
    zeros = $1 broadcast(zero), dimensions={}
    ROOT relu = $1 maximum(result, zeros))",
        // Another operation.
        R"(
    two = $0[] constant(2)
    twos = $1 broadcast(two), dimensions={}
    ROOT product = $1 multiply(conv, twos))",
        // The minimum of a ReLU6 that is written as two operations.
        R"(
    zero = $0[] constant(0)
    zeros = $1 broadcast(zero), dimensions={}
    relu = $1 maximum(conv, zeros)
    six = $0[] constant(6)
    sixes = $1 broadcast(six), dimensions={}
    ROOT relu6 = $1 minimum(relu, sixes))"}) {
    SCOPED_TRACE(epilogue);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(FusedConvolutionModule(
            "f32", /*nhwc=*/false, /*has_bias=*/false, epilogue)));
    EXPECT_THAT(Compile(*module),
                StatusIs(absl::StatusCode::kUnimplemented,
                         HasSubstr("with a constant operand")));
  }
}

// Where the bounds of a clamp are not ordered, hipDNN's clipping differs from
// XLA's clamp. ConvFusionRewriter leaves such a clamp out of a fusion.
TEST_F(HipDnnFusionCompilerTest, ClampWithUnorderedBoundsIsRejected) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(FusedConvolutionModule(
                           "f32", /*nhwc=*/false, /*has_bias=*/false, R"(
    lower = $0[] constant(1)
    upper = $0[] constant(0.5)
    ROOT clamp = $1 clamp(lower, conv, upper))")));
  EXPECT_THAT(Compile(*module),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("hipDNN runs a clamp only")));
}

// hipDNN needs the padding that ConvPaddingLegalization gives every
// convolution with a kind.
TEST_F(HipDnnFusionCompilerTest, ConvolutionThatIsNotLegalizedIsAnError) {
  for (const auto& [window, result_shape] :
       {std::pair<absl::string_view, absl::string_view>{"size=3x3 pad=0_1x1_1",
                                                        "f32[2,6,6,10]"},
        std::pair<absl::string_view, absl::string_view>{
            "size=3x3 pad=-1_-1x1_1", "f32[2,6,3,10]"},
        std::pair<absl::string_view, absl::string_view>{
            "size=3x3 pad=1_1x1_1 lhs_dilate=2x1", "f32[2,6,13,10]"}}) {
    SCOPED_TRACE(window);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(absl::Substitute(R"(
  fused_conv {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    ROOT conv = $1 convolution(p0, p1),
      window={$0}, dim_labels=bf01_oi01->bf01, convolution_kind=fprop
  }

  ENTRY e {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    ROOT fusion = $1 fusion(p0, p1), kind=kCustom, calls=fused_conv,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$$fusion"}}
  })",
                                                      window, result_shape)));
    EXPECT_THAT(Compile(*module),
                StatusIs(absl::StatusCode::kInternal,
                         HasSubstr("symmetric, non-negative padding")));
  }
}

// hipDNN has one message for every graph that its engines do not run. The
// error of the compiler names the fusion and its convolution, and says how to
// get the reason out of hipDNN.
TEST_F(HipDnnFusionCompilerTest, ErrorForADeclinedGraphNamesTheFusion) {
  // hipDNN has no engine for a bias without an activation.
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(FusedConvolutionModule(
                           "f32", /*nhwc=*/false, /*has_bias=*/true, R"(
    bias_broadcast = $1 broadcast(bias), dimensions={$2}
    ROOT sum = $1 add(conv, bias_broadcast))")));
  const absl::StatusOr<CompiledFusion> compiled = Compile(*module);
  EXPECT_THAT(
      compiled,
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("GRAPH_NOT_SUPPORTED"),
                     HasSubstr("HIPDNN_LOG_LEVEL=info"),
                     HasSubstr("hipDNN has no execution plan for the fusion "
                               "fusion of the convolution: "),
                     HasSubstr("convolution_kind=fprop"),
                     HasSubstr("Failed to process hipDNN fusion"))));
  // The graph that hipDNN declined is dumped all the same.
  ASSERT_OK_AND_ASSIGN(const Json::Value graph, ReadGraphDump());
  EXPECT_THAT(Operations(graph),
              ElementsAre("ConvolutionFwdAttributes", "add"));
}

// The convolution fusions that the tests which hipDNN shares with cuDNN are
// skipped for on ROCm (conv_fusion_compiler_test.cc), with what the compiler
// makes of each: hipDNN runs none of them, and the error says so.

// An operation after the convolution that is neither the addition of a bias
// nor a ReLU or a clamp, here the multiplication with a vector that has an
// element for each batch element. No operand is a constant, so that the graph
// gets to hipDNN, whose engines decline it.
TEST_F(HipDnnFusionCompilerTest, OtherOperationAfterTheConvolutionIsDeclined) {
  for (absl::string_view hlo : {R"(
  fusion_batch_bcast {
    p0 = f32[2,16,16,32] parameter(0)
    p1 = f32[32,3,3,32] parameter(1)
    conv = f32[2,16,16,32] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1},
      dim_labels=b01f_o01i->b01f,
      convolution_kind=fprop
    batch_vec = f32[2] parameter(2)
    bcast = f32[2,16,16,32] broadcast(batch_vec), dimensions={0}
    ROOT mul = f32[2,16,16,32] multiply(conv, bcast)
  }

  ENTRY e {
    p0 = f32[2,16,16,32] parameter(0)
    p1 = f32[32,3,3,32] parameter(1)
    p2 = f32[2] parameter(2)
    ROOT fusion = f32[2,16,16,32] fusion(p0, p1, p2), kind=kCustom,
      calls=fusion_batch_bcast,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })",
                                R"(
  fusion_1d_bcast {
    p0 = f32[2,16,32] parameter(0)
    p1 = f32[32,3,32] parameter(1)
    conv = f32[2,16,32] convolution(p0, p1),
      window={size=3 pad=1_1},
      dim_labels=b0f_o0i->b0f,
      convolution_kind=fprop
    batch_vec = f32[2] parameter(2)
    bcast = f32[2,16,32] broadcast(batch_vec), dimensions={0}
    ROOT mul = f32[2,16,32] multiply(conv, bcast)
  }

  ENTRY e {
    p0 = f32[2,16,32] parameter(0)
    p1 = f32[32,3,32] parameter(1)
    p2 = f32[2] parameter(2)
    ROOT fusion = f32[2,16,32] fusion(p0, p1, p2), kind=kCustom,
      calls=fusion_1d_bcast,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })"}) {
    SCOPED_TRACE(hlo);
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                         ParseAndReturnVerifiedModule(hlo));
    const auto is_declined =
        StatusIs(absl::StatusCode::kInternal,
                 AllOf(HasSubstr("GRAPH_NOT_SUPPORTED"),
                       HasSubstr("hipDNN has no execution plan for the fusion "
                                 "fusion of the convolution: ")));
    EXPECT_THAT(HipDnnFusionCompiler::GetAvailablePlanCount(
                    stream_executor()->AsDnn(), device_description(),
                    *Cast<HloFusionInstruction>(FindFusion(*module))),
                is_declined);
    EXPECT_THAT(Compile(*module), is_declined);
    // What hipDNN declined is the convolution and the multiplication.
    ASSERT_OK_AND_ASSIGN(const Json::Value graph, ReadGraphDump());
    EXPECT_THAT(Operations(graph),
                ElementsAre("ConvolutionFwdAttributes", "mul"));
  }
}

// A convolution of a type that hipDNN does not convolve. ConvKindAssignment
// gives such a convolution no kind on ROCm, so that only a fusion that is
// written by hand has one.
TEST_F(HipDnnFusionCompilerTest, ConvolutionOfAnotherTypeIsDeclined) {
  for (absl::string_view type_name : {"f64", "s8", "s32"}) {
    for (ConvolutionKind kind : {CONVOLUTION_KIND_FPROP, CONVOLUTION_KIND_DGRAD,
                                 CONVOLUTION_KIND_WGRAD}) {
      SCOPED_TRACE(absl::StrCat(type_name, " ", ConvolutionKind_Name(kind)));
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                           ParseAndReturnVerifiedModule(
                               PlainConvolutionModule(kind, type_name)));
      const auto is_declined =
          StatusIs(absl::StatusCode::kInternal,
                   AllOf(HasSubstr("GRAPH_NOT_SUPPORTED"),
                         HasSubstr("hipDNN has no execution plan for the "
                                   "fusion fusion of the convolution: ")));
      EXPECT_THAT(HipDnnFusionCompiler::GetAvailablePlanCount(
                      stream_executor()->AsDnn(), device_description(),
                      *Cast<HloFusionInstruction>(FindFusion(*module))),
                  is_declined);
      EXPECT_THAT(Compile(*module), is_declined);
    }
  }
}

// The compiler has no constants of the type s8, which the cuDNN compiler has
// for the convolutions of that type.
TEST_F(HipDnnFusionCompilerTest, ConstantOfAnIntegerTypeIsUnimplemented) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(FusedConvolutionModule(
                           "s8", /*nhwc=*/true, /*has_bias=*/false, kRelu)));
  EXPECT_THAT(Compile(*module),
              StatusIs(absl::StatusCode::kUnimplemented,
                       AllOf(HasSubstr("Unsupported constant type: S8"),
                             HasSubstr("Failed to process hipDNN fusion"))));
}

// A convolution without spatial dimensions is not one that the passes hand
// over to hipDNN (IsConvSupportedByHipDnn): MIOpen runs it. The compiler does
// build the graph of a fusion that is written by hand, as a convolution with a
// 1x1 window over tensors with two spatial dimensions of size 1, as the cuDNN
// compiler does, and the engines of hipDNN have their two plans for it.
TEST_F(HipDnnFusionCompilerTest,
       ConvolutionWithoutSpatialDimensionsIsAOneByOneConvolution) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  fusion0d {
    p0 = f32[10,5] parameter(0)
    p1 = f32[7,5] parameter(1)
    ROOT conv = f32[10,7] convolution(p0, p1),
      window={},
      dim_labels=bf_oi->bf,
      convolution_kind=fprop
  }

  ENTRY e {
    p0 = f32[10,5] parameter(0)
    p1 = f32[7,5] parameter(1)
    ROOT fusion = f32[10,7] fusion(p0, p1), kind=kCustom, calls=fusion0d,
      backend_config={"fusion_backend_config": {"kind": "__cudnn$fusion"}}
  })"));
  EXPECT_THAT(HipDnnFusionCompiler::GetAvailablePlanCount(
                  stream_executor()->AsDnn(), device_description(),
                  *Cast<HloFusionInstruction>(FindFusion(*module))),
              IsOkAndHolds(2));
  ASSERT_OK_AND_ASSIGN(const CompiledFusion compiled, Compile(*module));
  EXPECT_EQ(compiled.serialized.engine_id(), kMIOpenEngine);
  EXPECT_THAT(Operations(compiled.graph),
              ElementsAre("ConvolutionFwdAttributes"));
  const Json::Value& parameters = compiled.graph["nodes"][0]["parameters"];
  EXPECT_THAT(Int64s(parameters["pre_padding"]), ElementsAre(0, 0));
  EXPECT_THAT(Int64s(parameters["post_padding"]), ElementsAre(0, 0));
  EXPECT_THAT(Int64s(parameters["stride"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(parameters["dilation"]), ElementsAre(1, 1));
  EXPECT_THAT(Int64s(Tensor(compiled.graph, "p0")["dims"]),
              ElementsAre(10, 5, 1, 1));
  EXPECT_THAT(Int64s(Tensor(compiled.graph, "p0")["strides"]),
              ElementsAre(5, 1, 1, 1));
  EXPECT_THAT(Int64s(Tensor(compiled.graph, "p1")["dims"]),
              ElementsAre(7, 5, 1, 1));
  EXPECT_THAT(Int64s(Tensor(compiled.graph, "p1")["strides"]),
              ElementsAre(5, 1, 1, 1));
  EXPECT_THAT(Int64s(Tensor(compiled.graph, "conv")["dims"]),
              ElementsAre(10, 7, 1, 1));
  EXPECT_THAT(Int64s(Tensor(compiled.graph, "conv")["strides"]),
              ElementsAre(7, 1, 1, 1));
}

// hipDNN has no deviceless compilation.
TEST_F(HipDnnFusionCompilerTest, CompilingWithoutADeviceIsUnimplemented) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(PlainConvolutionModule(
                           CONVOLUTION_KIND_FPROP, "f32")));
  EXPECT_THAT(
      CompileWithExecutor(/*executor=*/nullptr, *module),
      StatusIs(absl::StatusCode::kUnimplemented,
               AllOf(HasSubstr("hipDNN cannot be used without a device"),
                     HasSubstr("failed to resolve hipDNN support"))));
  EXPECT_THAT(HipDnnFusionCompiler::GetAvailablePlanCount(
                  /*dnn_support=*/nullptr, device_description(),
                  *Cast<HloFusionInstruction>(FindFusion(*module))),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("without a device")));
  EXPECT_THAT(HipDnnFusionCompiler::CheckAvailable(/*stream_exec=*/nullptr),
              StatusIs(absl::StatusCode::kUnimplemented,
                       HasSubstr("without a device")));
}

TEST_F(HipDnnFusionCompilerTest, ReportsThatHipDnnIsAvailable) {
  EXPECT_OK(HipDnnFusionCompiler::CheckAvailable(stream_executor()));
  EXPECT_THAT(
      HipDnnFusionCompiler::GetLoadedVersion(),
      IsOkAndHolds(::testing::MatchesRegex("[0-9]+\\.[0-9]+\\.[0-9]+.*")));
}

// A convolution has a kind where hipDNN was to run it. If its fusion is not a
// hipDNN fusion any more, an emitter of XLA would compile the convolution as a
// loop nest: where the autotuner does not choose, that is what becomes of a
// fusion that hipDNN has no plan for.
TEST_F(HipDnnFusionCompilerTest, ReportsAConvolutionThatLeftItsHipDnnFusion) {
  constexpr absl::string_view kModule = R"(
  fused_conv {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    ROOT conv = f32[2,6,7,10] convolution(p0, p1),
      window={size=3x3 pad=1_1x1_1$0}, dim_labels=bf01_oi01->bf01$1
  }

  ENTRY e {
    p0 = f32[2,4,7,10] parameter(0)
    p1 = f32[6,4,3,3] parameter(1)
    ROOT fusion = f32[2,6,7,10] fusion(p0, p1), kind=kLoop, calls=fused_conv
  })";
  const auto compile = [&](absl::string_view window,
                           absl::string_view kind) -> absl::StatusOr<bool> {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(absl::Substitute(kModule, window, kind)));
    BinaryMap compilation_results;
    HipDnnFusionCompiler compiler(stream_executor(), device_description(),
                                  compilation_results);
    return compiler.Run(module.get());
  };

  // hipDNN has no engine for a convolution whose filter is reversed.
  EXPECT_THAT(
      compile(" rhs_reversal=1x1", ", convolution_kind=fprop"),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("--xla_gpu_enable_hipdnn is set, but hipDNN "
                               "does not run the convolution %conv = "),
                     HasSubstr("of the fusion fusion"),
                     HasSubstr("GRAPH_NOT_SUPPORTED"),
                     HasSubstr("HIPDNN_LOG_LEVEL=info"),
                     HasSubstr("Without the flag"))));
  // A convolution that hipDNN has a plan for.
  EXPECT_THAT(compile("", ", convolution_kind=fprop"),
              StatusIs(absl::StatusCode::kFailedPrecondition,
                       HasSubstr("hipDNN has an execution plan for the fusion, "
                                 "which was not chosen for it")));
  // A convolution without a kind is not one that hipDNN was to run.
  EXPECT_THAT(compile(" rhs_reversal=1x1", ""), IsOkAndHolds(false));
}

// A module without a hipDNN fusion is left alone.
TEST_F(HipDnnFusionCompilerTest, IgnoresOtherFusions) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(R"(
  fused_add {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    ROOT sum = f32[4] add(p0, p1)
  }

  ENTRY e {
    p0 = f32[4] parameter(0)
    p1 = f32[4] parameter(1)
    ROOT fusion = f32[4] fusion(p0, p1), kind=kLoop, calls=fused_add
  })"));
  BinaryMap compilation_results;
  HipDnnFusionCompiler compiler(stream_executor(), device_description(),
                                compilation_results);
  EXPECT_THAT(compiler.Run(module.get()), IsOkAndHolds(false));
  EXPECT_TRUE(compilation_results.empty());
}

}  // namespace
}  // namespace gpu
}  // namespace xla
