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

// Tests that compile convolution fusions and run them, which are the same for
// the libraries that run these fusions: cuDNN on CUDA devices and hipDNN on
// ROCm devices. The library of the device under test is behind
// dnn_conv_fusion_test_util.h.
//
// What is specific to a library is tested elsewhere: cudnn_test.cc for cuDNN,
// amdgpu_compiler_test.cc and hipdnn_fusion_compiler_test.cc for hipDNN.

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/dnn_conv_fusion_test_util.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/hlo.pb.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner_interface.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// Compiles and runs modules whose convolutions are fusions already, written
// by hand, with the first execution plan of the library.
//
// Where another library could run a convolution (MIOpen on ROCm), a test that
// passes says nothing about the library unless the library is what ran the
// convolution. Every module that a test of this fixture has run on the GPU is
// therefore compiled once more when the test is over, and checked: all its
// convolutions have to be convolution fusions of the library.
class ConvFusionExecutionTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 public:
  DebugOptions GetDebugOptionsForTest() const override {
    DebugOptions debug_options = HloPjRtGpuTestBase::GetDebugOptionsForTest();
    SetDnnConvFusionExecutionDebugOptions(debug_options);
    return debug_options;
  }
  se::CudaComputeCapability get_cuda_cc() const {
    return device_description().cuda_compute_capability();
  }

 protected:
  void SetUp() override {
    if (std::optional<std::string> reason =
            DnnConvFusionSkipReason(device_description())) {
      GTEST_SKIP() << *reason;
    }
  }

  void TearDown() override {
    if (ShouldCheckConvolutionsAreDnnConvFusions() && !HasFailure() &&
        !IsSkipped()) {
      for (std::unique_ptr<HloModule>& module : modules_run_) {
        ExpectConvolutionsAreDnnConvFusions(std::move(module));
      }
    }
    modules_run_.clear();
    HloInterpreterReferenceMixin<HloPjRtGpuTestBase>::TearDown();
  }

  // Called with every module that a test is about to run on the GPU.
  absl::Status PreprocessModuleForTestRunner(HloModule* module) const override {
    if (ShouldCheckConvolutionsAreDnnConvFusions()) {
      modules_run_.push_back(module->Clone());
    }
    return absl::OkStatus();
  }

  // Compiles `module` and expects that the library runs all its convolutions.
  void ExpectConvolutionsAreDnnConvFusions(
      std::unique_ptr<HloModule> module,
      const std::optional<std::vector<ConvolutionKind>>& expected_kinds =
          std::nullopt) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<OpaqueExecutable> executable,
        CreateExecutable(std::move(module), /*run_hlo_passes=*/true));
    ASSERT_OK_AND_ASSIGN(const HloModule* optimized_module,
                         test_runner().HloModuleFromWrapped(executable.get()));
    EXPECT_OK(
        CheckConvolutionsAreDnnConvFusions(*optimized_module, expected_kinds));
  }

 private:
  // The modules that the test has run on the GPU, as they were handed over.
  mutable std::vector<std::unique_ptr<HloModule>> modules_run_;
};

TEST_F(ConvFusionExecutionTest, ConvFpropWithNHWCLayoutExecutesCorrectly) {
  EXPECT_TRUE(RunAndCompare(R"(
fusion {
  zero = f32[] constant(0)
  zeros = f32[2,9,9,32] broadcast(zero), dimensions={}
  input = f32[2,9,9,17] parameter(0)
  filter = f32[32,3,3,17] parameter(1)
  conv = f32[2,9,9,32] convolution(input, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_o01i->b01f, feature_group_count=1, convolution_kind=fprop
  ROOT relu = f32[2,9,9,32] maximum(zeros, conv)
}

ENTRY Test {
  input = f32[2,9,9,17] parameter(0)
  filter = f32[32,3,3,17] parameter(1)
  ROOT conv = f32[2,9,9,32] fusion(input, filter), kind=kCustom, calls=fusion, backend_config={"fusion_backend_config": {kind: "__cudnn$fusion"}}
})",
                            ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-5}));
}

TEST_F(ConvFusionExecutionTest, ConvWgradWithNHWCLayoutExecutesCorrectly) {
  if (get_cuda_cc().IsAtLeastBlackwell()) {
    // TODO(b/445172709): Re-enable once fixed.
    GTEST_SKIP();
  }
  EXPECT_TRUE(RunAndCompare(R"(
fusion {
  zero = f32[] constant(0)
  zeros = f32[32,3,3,17] broadcast(zero), dimensions={}
  input = f32[2,9,9,17] parameter(0)
  dout = f32[2,9,9,32] parameter(1)
  conv = f32[32,3,3,17] convolution(input, dout), window={size=9x9 pad=1_1x1_1}, dim_labels=f01b_i01o->f01b, feature_group_count=1, convolution_kind=wgrad
  ROOT relu = f32[32,3,3,17] maximum(zeros, conv)
}

ENTRY Test {
  input = f32[2,9,9,17] parameter(0)
  dout = f32[2,9,9,32] parameter(1)
  ROOT conv = f32[32,3,3,17] fusion(input, dout), kind=kCustom, calls=fusion, backend_config={"fusion_backend_config": {kind: "__cudnn$fusion"}}
})",
                            ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-5}));
}

TEST_F(ConvFusionExecutionTest, ConvDgradWithNHWCLayoutExecutesCorrectly) {
  const std::string kHloReference = R"(
ENTRY main {
  zero = f32[] constant(0)
  zeros = f32[2,9,9,17] broadcast(zero), dimensions={}
  dout = f32[2,9,9,32] parameter(0)
  filter = f32[32,3,3,17] parameter(1)
  reverse = f32[32,3,3,17] reverse(filter), dimensions={1,2}
  conv = f32[2,9,9,17] convolution(dout, reverse), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_i01o->b01f, feature_group_count=1
  ROOT relu = f32[2,9,9,17] maximum(zeros, conv)
})";

  const std::string kHlo = R"(
fusion {
  zero = f32[] constant(0)
  zeros = f32[2,9,9,17] broadcast(zero), dimensions={}
  dout = f32[2,9,9,32] parameter(0)
  filter = f32[32,3,3,17] parameter(1)
  conv = f32[2,9,9,17] convolution(dout, filter), window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_i01o->b01f, feature_group_count=1, convolution_kind=dgrad
  ROOT relu = f32[2,9,9,17] maximum(zeros, conv)
}

ENTRY Test {
  dout = f32[2,9,9,32] parameter(0)
  filter = f32[32,3,3,17] parameter(1)
  ROOT conv = f32[2,9,9,17] fusion(dout, filter), kind=kCustom, calls=fusion, backend_config={"fusion_backend_config": {kind: "__cudnn$fusion"}}
})";

  EXPECT_TRUE(RunAndCompareTwoModules(kHlo, kHloReference,
                                      ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-5}));
}

// The convolutions that the tests below run are those of a model before the
// GPU compiler optimizes it: they have no kind and are in no fusion. The
// compiler has to make the convolution fusion of each, which takes all of its
// passes for convolutions: the kind of the convolution, a window that the
// library accepts, the layout, the fusion with what follows the convolution,
// the execution plan, the graph of the library and its execution.

// The geometry of a forward convolution. A test runs it or one of the two
// convolutions that compute its gradients.
struct ConvGeometry {
  // By spatial dimension: the size of the input and of the window, the stride,
  // the padding at the low and at the high end, and the dilation of the window
  // and of the input.
  std::vector<int64_t> spatial;
  std::vector<int64_t> kernel;
  std::vector<int64_t> stride;
  std::vector<std::pair<int64_t, int64_t>> padding;
  std::vector<int64_t> window_dilation;
  std::vector<int64_t> base_dilation;
  int64_t batch = 2;
  int64_t in_features = 8;
  int64_t out_features = 16;
  int64_t feature_groups = 1;
  int64_t batch_groups = 1;

  int rank() const { return spatial.size(); }

  // The size of the result in the spatial dimension `i`.
  int64_t out(int i) const {
    const int64_t dilated_input = (spatial[i] - 1) * base_dilation[i] + 1;
    const int64_t dilated_window = (kernel[i] - 1) * window_dilation[i] + 1;
    return (dilated_input + padding[i].first + padding[i].second -
            dilated_window) /
               stride[i] +
           1;
  }
  std::vector<int64_t> out() const {
    std::vector<int64_t> sizes;
    for (int i = 0; i < rank(); ++i) {
      sizes.push_back(out(i));
    }
    return sizes;
  }
};

// A convolution with a 3x3 window (in two dimensions) and a padding of 1,
// which keeps the size of its input.
ConvGeometry BaseGeometry(int rank) {
  ConvGeometry geometry;
  geometry.spatial = rank == 1   ? std::vector<int64_t>{16}
                     : rank == 2 ? std::vector<int64_t>{12, 14}
                                 : std::vector<int64_t>{6, 7, 8};
  geometry.kernel.assign(rank, 3);
  geometry.stride.assign(rank, 1);
  geometry.padding.assign(rank, {1, 1});
  geometry.window_dilation.assign(rank, 1);
  geometry.base_dilation.assign(rank, 1);
  return geometry;
}

// What follows a forward convolution in a module.
enum class Epilogue {
  kNone,
  kRelu,
  kBiasRelu,
  kClamp,
  kBiasClamp,
};

// A clamp of the results of a convolution.
struct Clamp {
  // The bounds. Every element type of the tests has them exactly.
  float lower = 0;
  float upper = 0;
  // What the clamp does to the results of the convolution of its test: it
  // replaces some by its lower bound, some by its upper bound, and leaves some
  // as they are. A test checks that its data is such
  // (ExpectActivationIsExercised).
  bool cuts_low = true;
  bool cuts_high = true;
  bool keeps_some = true;
};

// A convolution of a test.
struct ConvCase {
  std::string name;
  // What the convolution computes: the forward convolution of `geometry`
  // (FPROP), its gradient with respect to its input (DGRAD) or to its filter
  // (WGRAD).
  ConvolutionKind kind;
  ConvGeometry geometry;
  // For a forward convolution.
  Epilogue epilogue = Epilogue::kNone;
  Clamp clamp;
};

// For the values of the parameters of a test.
void PrintTo(const ConvCase& conv_case, std::ostream* os) {
  *os << conv_case.name;
}

// The HLO of the dimensions and of the window of a convolution.
std::string ShapeString(absl::string_view type,
                        const std::vector<int64_t>& dimensions) {
  return absl::StrCat(type, "[", absl::StrJoin(dimensions, ","), "]");
}

std::string WindowString(
    const std::vector<int64_t>& size, const std::vector<int64_t>& stride,
    const std::vector<std::pair<int64_t, int64_t>>& padding,
    const std::vector<int64_t>& lhs_dilate,
    const std::vector<int64_t>& rhs_dilate) {
  const auto is_not_one = [](int64_t value) { return value != 1; };
  std::string window = absl::StrCat("size=", absl::StrJoin(size, "x"));
  if (absl::c_any_of(stride, is_not_one)) {
    absl::StrAppend(&window, " stride=", absl::StrJoin(stride, "x"));
  }
  if (absl::c_any_of(padding, [](const std::pair<int64_t, int64_t>& pad) {
        return pad.first != 0 || pad.second != 0;
      })) {
    absl::StrAppend(
        &window, " pad=",
        absl::StrJoin(
            padding, "x",
            [](std::string* out, const std::pair<int64_t, int64_t>& pad) {
              absl::StrAppend(out, pad.first, "_", pad.second);
            }));
  }
  if (absl::c_any_of(lhs_dilate, is_not_one)) {
    absl::StrAppend(&window, " lhs_dilate=", absl::StrJoin(lhs_dilate, "x"));
  }
  if (absl::c_any_of(rhs_dilate, is_not_one)) {
    absl::StrAppend(&window, " rhs_dilate=", absl::StrJoin(rhs_dilate, "x"));
  }
  return absl::StrCat("window={", window, "}");
}

// Writes the modules of the tests, in one of two notations: with the feature
// dimension of the data after the batch dimension and the filter as
// [output features, input features, window] ("NCHW"), or with the feature
// dimension last and the filter as [window, input features, output features]
// ("NHWC").
class ConvModuleWriter {
 public:
  ConvModuleWriter(const ConvGeometry& geometry, absl::string_view type,
                   bool nhwc)
      : geometry_(geometry), type_(type), nhwc_(nhwc) {
    for (int i = 0; i < geometry.rank(); ++i) {
      absl::StrAppend(&spatial_labels_, i);
    }
  }

  // The forward convolution, and what follows it in `conv_case`.
  std::string Forward(const ConvCase& conv_case) const {
    const ConvGeometry& g = geometry_;
    const std::string result =
        ShapeString(type_, Data(g.batch, g.out_features, g.out()));
    std::string attributes;
    if (g.feature_groups > 1) {
      absl::StrAppend(&attributes, ", feature_group_count=", g.feature_groups);
    }
    if (g.batch_groups > 1) {
      absl::StrAppend(&attributes, ", batch_group_count=", g.batch_groups);
    }
    const bool has_bias = conv_case.epilogue == Epilogue::kBiasRelu ||
                          conv_case.epilogue == Epilogue::kBiasClamp;
    std::vector<std::string> lines = {
        "ENTRY main {",
        absl::StrCat("  input = ",
                     ShapeString(type_, Data(g.batch * g.batch_groups,
                                             g.in_features, g.spatial)),
                     " parameter(0)"),
        absl::StrCat("  filter = ", ShapeString(type_, Filter()),
                     " parameter(1)"),
        absl::StrCat(
            conv_case.epilogue == Epilogue::kNone ? "  ROOT " : "  ",
            "conv = ", result, " convolution(input, filter), ",
            WindowString(g.kernel, g.stride, g.padding, g.base_dilation,
                         g.window_dilation),
            ", dim_labels=",
            nhwc_ ? absl::StrCat("b", spatial_labels_, "f_", spatial_labels_,
                                 "io->b", spatial_labels_, "f")
                  : absl::StrCat("bf", spatial_labels_, "_oi", spatial_labels_,
                                 "->bf", spatial_labels_),
            attributes),
    };
    std::string activated = "conv";
    if (has_bias) {
      lines.push_back(absl::StrCat("  bias = ", type_, "[", g.out_features,
                                   "] parameter(2)"));
      lines.push_back(absl::StrCat("  bias_broadcast = ", result,
                                   " broadcast(bias), dimensions={",
                                   nhwc_ ? g.rank() + 1 : 1, "}"));
      lines.push_back(
          absl::StrCat("  sum = ", result, " add(conv, bias_broadcast)"));
      activated = "sum";
    }
    switch (conv_case.epilogue) {
      case Epilogue::kNone:
        break;
      case Epilogue::kRelu:
      case Epilogue::kBiasRelu:
        lines.push_back(absl::StrCat("  zero = ", type_, "[] constant(0)"));
        lines.push_back(absl::StrCat("  zeros = ", result,
                                     " broadcast(zero), dimensions={}"));
        lines.push_back(absl::StrCat("  ROOT relu = ", result, " maximum(",
                                     activated, ", zeros)"));
        break;
      case Epilogue::kClamp:
      case Epilogue::kBiasClamp:
        lines.push_back(absl::StrCat("  lower = ", type_, "[] constant(",
                                     conv_case.clamp.lower, ")"));
        lines.push_back(absl::StrCat("  upper = ", type_, "[] constant(",
                                     conv_case.clamp.upper, ")"));
        lines.push_back(absl::StrCat("  ROOT clamped = ", result,
                                     " clamp(lower, ", activated, ", upper)"));
        break;
    }
    lines.push_back("}");
    return absl::StrJoin(lines, "\n");
  }

  // The gradient of the forward convolution with respect to its input, from
  // the gradients of its result: they are convolved with the reversed filter,
  // dilated by the stride of the forward convolution.
  std::string BackwardInput() const {
    const ConvGeometry& g = geometry_;
    std::vector<std::pair<int64_t, int64_t>> padding;
    std::vector<int64_t> filter_spatial_dimensions;
    for (int i = 0; i < g.rank(); ++i) {
      const int64_t dilated_window =
          (g.kernel[i] - 1) * g.window_dilation[i] + 1;
      padding.push_back({dilated_window - 1 - g.padding[i].first,
                         g.spatial[i] - (g.out(i) - 1) * g.stride[i] - 1 +
                             g.padding[i].first});
      filter_spatial_dimensions.push_back(nhwc_ ? i : i + 2);
    }
    const std::string filter = ShapeString(type_, Filter());
    return absl::StrJoin(
        std::vector<std::string>{
            "ENTRY main {",
            absl::StrCat(
                "  gradients = ",
                ShapeString(type_, Data(g.batch, g.out_features, g.out())),
                " parameter(0)"),
            absl::StrCat("  filter = ", filter, " parameter(1)"),
            absl::StrCat("  reverse = ", filter,
                         " reverse(filter), dimensions={",
                         absl::StrJoin(filter_spatial_dimensions, ","), "}"),
            absl::StrCat(
                "  ROOT conv = ",
                ShapeString(type_, Data(g.batch, g.in_features, g.spatial)),
                " convolution(gradients, reverse), ",
                WindowString(g.kernel, /*stride=*/{}, padding,
                             /*lhs_dilate=*/g.stride,
                             /*rhs_dilate=*/g.window_dilation),
                ", dim_labels=",
                nhwc_
                    ? absl::StrCat("b", spatial_labels_, "f_", spatial_labels_,
                                   "oi->b", spatial_labels_, "f")
                    : absl::StrCat("bf", spatial_labels_, "_io",
                                   spatial_labels_, "->bf", spatial_labels_)),
            "}",
        },
        "\n");
  }

  // The gradient of the forward convolution with respect to its filter: its
  // input is convolved with the gradients of its result, dilated by the stride
  // of the forward convolution. The batch dimension of the two is what the
  // convolution sums over, and its groups are the feature groups of the
  // forward convolution.
  std::string BackwardFilter() const {
    const ConvGeometry& g = geometry_;
    std::vector<std::pair<int64_t, int64_t>> padding;
    for (int i = 0; i < g.rank(); ++i) {
      padding.push_back({g.padding[i].first, g.kernel[i] - g.spatial[i] +
                                                 (g.out(i) - 1) * g.stride[i] -
                                                 g.padding[i].first});
    }
    return absl::StrJoin(
        std::vector<std::string>{
            "ENTRY main {",
            absl::StrCat(
                "  activations = ",
                ShapeString(type_, Data(g.batch, g.in_features, g.spatial)),
                " parameter(0)"),
            absl::StrCat(
                "  gradients = ",
                ShapeString(type_, Data(g.batch, g.out_features, g.out())),
                " parameter(1)"),
            absl::StrCat(
                "  ROOT conv = ", ShapeString(type_, Filter()),
                " convolution(activations, gradients), ",
                WindowString(g.out(), /*stride=*/{}, padding,
                             /*lhs_dilate=*/{}, /*rhs_dilate=*/g.stride),
                ", dim_labels=",
                nhwc_
                    ? absl::StrCat("f", spatial_labels_, "b_i", spatial_labels_,
                                   "o->", spatial_labels_, "bf")
                    : absl::StrCat("fb", spatial_labels_, "_io",
                                   spatial_labels_, "->fb", spatial_labels_),
                g.feature_groups > 1
                    ? absl::StrCat(", batch_group_count=", g.feature_groups)
                    : ""),
            "}",
        },
        "\n");
  }

 private:
  // The dimensions of the input or of the result of the forward convolution.
  std::vector<int64_t> Data(int64_t batch, int64_t features,
                            const std::vector<int64_t>& spatial) const {
    std::vector<int64_t> dimensions = {batch};
    if (!nhwc_) {
      dimensions.push_back(features);
    }
    dimensions.insert(dimensions.end(), spatial.begin(), spatial.end());
    if (nhwc_) {
      dimensions.push_back(features);
    }
    return dimensions;
  }

  // The dimensions of the filter of the forward convolution.
  std::vector<int64_t> Filter() const {
    const ConvGeometry& g = geometry_;
    const int64_t in_features = g.in_features / g.feature_groups;
    std::vector<int64_t> dimensions;
    if (nhwc_) {
      dimensions = g.kernel;
      dimensions.push_back(in_features);
      dimensions.push_back(g.out_features);
    } else {
      dimensions = {g.out_features, in_features};
      dimensions.insert(dimensions.end(), g.kernel.begin(), g.kernel.end());
    }
    return dimensions;
  }

  const ConvGeometry& geometry_;
  const std::string type_;
  const bool nhwc_;
  std::string spatial_labels_;
};

// Returns the module of `conv_case` for the element type `type`.
std::string ConvModule(const ConvCase& conv_case, absl::string_view type,
                       bool nhwc) {
  const ConvModuleWriter writer(conv_case.geometry, type, nhwc);
  switch (conv_case.kind) {
    case CONVOLUTION_KIND_DGRAD:
      return writer.BackwardInput();
    case CONVOLUTION_KIND_WGRAD:
      return writer.BackwardFilter();
    default:
      return writer.Forward(conv_case);
  }
}

// Returns the kind that the GPU compiler gives the convolution of `conv_case`
// (ConvKindAssignment), which is the kind of the convolution of its fusion.
ConvolutionKind FusionKind(const ConvCase& conv_case) {
  const ConvGeometry& g = conv_case.geometry;
  const auto is_one = [](int64_t value) { return value == 1; };
  if (conv_case.kind == CONVOLUTION_KIND_DGRAD) {
    // The pattern of a gradient with respect to the input is the convolution
    // with a filter that is reversed, without a dilation of the window. A
    // filter with a 1x1 window is not reversed by anything; without a stride
    // of the forward convolution, which is the dilation of the input here, the
    // gradient is then a forward convolution like any other.
    if (!absl::c_all_of(g.window_dilation, is_one) ||
        (absl::c_all_of(g.kernel, is_one) &&
         absl::c_all_of(g.stride, is_one))) {
      return CONVOLUTION_KIND_FPROP;
    }
  }
  return conv_case.kind;
}

// Returns the convolutions of the tests: for one to three spatial dimensions,
// the forward convolution and the two gradients of each geometry that they
// exist for.
std::vector<ConvCase> ConvCases() {
  constexpr ConvolutionKind kForward = CONVOLUTION_KIND_FPROP;
  constexpr ConvolutionKind kBackwardInput = CONVOLUTION_KIND_DGRAD;
  constexpr ConvolutionKind kBackwardFilter = CONVOLUTION_KIND_WGRAD;
  const std::vector<std::pair<int64_t, int64_t>> kAsymmetricPadding = {
      {0, 1}, {2, 1}, {1, 0}};
  const std::vector<std::pair<int64_t, int64_t>> kNegativePadding = {
      {-1, -1}, {-1, 0}, {0, -2}};
  const std::vector<std::pair<int64_t, int64_t>> kMixedSignPadding = {
      {2, -1}, {0, 1}, {-1, 2}};

  std::vector<ConvCase> cases;
  for (int rank : {1, 2, 3}) {
    const auto add = [&](absl::string_view name, const ConvGeometry& geometry,
                         std::initializer_list<ConvolutionKind> kinds) {
      for (ConvolutionKind kind : kinds) {
        cases.push_back({absl::StrCat(kind == kForward         ? "fprop"
                                      : kind == kBackwardInput ? "dgrad"
                                                               : "wgrad",
                                      "_", rank, "d_", name),
                         kind, geometry});
      }
    };
    const auto first = [rank](const auto& values) {
      return std::decay_t<decltype(values)>(values.begin(),
                                            values.begin() + rank);
    };
    const ConvGeometry base = BaseGeometry(rank);
    ConvGeometry g;

    add("base", base, {kForward, kBackwardInput, kBackwardFilter});
    // A stride, with a remainder in the input.
    g = base;
    g.stride.assign(rank, 2);
    add("stride2", g, {kForward, kBackwardInput, kBackwardFilter});
    // The padding of a convolution with a stride of 2 that halves an even
    // size ("SAME"): none at the low end, 1 at the high end.
    g = base;
    g.stride.assign(rank, 2);
    g.padding.assign(rank, {0, 1});
    if (rank == 3) {
      g.spatial = {6, 8, 8};
    }
    add("stride2_same", g, {kForward, kBackwardInput, kBackwardFilter});
    g = base;
    g.padding.assign(rank, {0, 0});
    add("no_padding", g, {kForward, kBackwardInput, kBackwardFilter});
    g = base;
    g.padding = first(kAsymmetricPadding);
    add("asymmetric_padding", g, {kForward, kBackwardInput, kBackwardFilter});
    g = base;
    g.kernel.assign(rank, 1);
    g.padding.assign(rank, {0, 0});
    add("1x1", g, {kForward, kBackwardInput, kBackwardFilter});
    g = base;
    g.batch = 1;
    add("batch1", g, {kForward, kBackwardInput, kBackwardFilter});
    // Everything differs between the spatial dimensions.
    g = base;
    g.kernel = first(std::vector<int64_t>{3, 2, 1});
    g.stride = first(std::vector<int64_t>{2, 1, 2});
    g.padding =
        first(std::vector<std::pair<int64_t, int64_t>>{{1, 1}, {0, 1}, {0, 0}});
    add("mixed", g, {kForward, kBackwardInput, kBackwardFilter});
    // A dilation of the window. The pattern of a gradient with respect to the
    // filter has none.
    g = base;
    g.window_dilation.assign(rank, 2);
    g.padding.assign(rank, {2, 2});
    add("dilation2", g, {kForward, kBackwardInput});
    // Feature groups. The pattern of a gradient with respect to the input has
    // none.
    g = base;
    g.feature_groups = 2;
    add("groups2", g, {kForward, kBackwardFilter});
    g = base;
    g.in_features = 8;
    g.out_features = 8;
    g.feature_groups = 8;
    add("depthwise", g, {kForward, kBackwardFilter});
    g = base;
    g.in_features = 4;
    g.out_features = 8;
    g.feature_groups = 4;
    add("depthwise_multiplier2", g, {kForward, kBackwardFilter});
    // What only a forward convolution can have.
    g = base;
    g.padding = first(kNegativePadding);
    add("negative_padding", g, {kForward});
    g = base;
    g.padding = first(kMixedSignPadding);
    add("mixed_sign_padding", g, {kForward});
    g = base;
    g.base_dilation.assign(rank, 2);
    add("base_dilation2", g, {kForward});
    g = base;
    g.batch_groups = 2;
    add("batch_groups2", g, {kForward});

    // A forward convolution with what a library can run in one fusion with
    // it: a bias and a ReLU or a clamp.
    const auto add_fused = [&](absl::string_view name,
                               const ConvGeometry& geometry, Epilogue epilogue,
                               const Clamp& clamp = Clamp()) {
      cases.push_back({absl::StrCat("fprop_", rank, "d_", name), kForward,
                       geometry, epilogue, clamp});
    };
    add_fused("relu", base, Epilogue::kRelu);
    add_fused("bias_relu", base, Epilogue::kBiasRelu);
    // A clamp that cuts off results at either end. The operands of the tests
    // are spread evenly over [-0.1, 0.2] (MakeFakeArguments), so that the
    // results of the base convolution, sums of 8 * 3^rank products, lie around
    // 0.06, 0.18 and 0.54, and a bias adds 0.05 on average.
    const Clamp clamp = rank == 1   ? Clamp{0.0625, 0.125}
                        : rank == 2 ? Clamp{0.125, 0.25}
                                    : Clamp{0.5, 0.625};
    add_fused("clamp", base, Epilogue::kClamp, clamp);
    add_fused("bias_clamp", base, Epilogue::kBiasClamp, clamp);
    if (rank == 2) {
      // A lower bound below zero, which few results reach.
      add_fused("bias_clamp_m0p0625_0p125", base, Epilogue::kBiasClamp,
                Clamp{-0.0625, 0.125});
      // A clamp that only one of its bounds matters for.
      add_fused("bias_clamp_m0p5_0p25", base, Epilogue::kBiasClamp,
                Clamp{-0.5, 0.25, /*cuts_low=*/false});
      add_fused("bias_clamp_0p25_1p5", base, Epilogue::kBiasClamp,
                Clamp{0.25, 1.5, /*cuts_low=*/true, /*cuts_high=*/false});
      // Bounds that every result is above: the result of the module is the
      // upper bound everywhere, whatever the convolution computes.
      add_fused("bias_clamp_m2_m0p5", base, Epilogue::kBiasClamp,
                Clamp{-2, -0.5, /*cuts_low=*/false, /*cuts_high=*/true,
                      /*keeps_some=*/false});
      g = base;
      g.feature_groups = 2;
      add_fused("groups2_bias_relu", g, Epilogue::kBiasRelu);
      g = base;
      g.in_features = 8;
      g.out_features = 8;
      g.feature_groups = 8;
      add_fused("depthwise_bias_relu", g, Epilogue::kBiasRelu);
      g = base;
      g.stride.assign(rank, 2);
      g.padding.assign(rank, {0, 1});
      add_fused("stride2_same_bias_relu", g, Epilogue::kBiasRelu);
      g = base;
      g.padding = first(kAsymmetricPadding);
      add_fused("asymmetric_padding_bias_relu", g, Epilogue::kBiasRelu);
      g = base;
      g.window_dilation.assign(rank, 2);
      g.padding.assign(rank, {2, 2});
      add_fused("dilation2_bias_relu", g, Epilogue::kBiasRelu);
    }
  }
  return cases;
}

// The layout of the data of a convolution of a test.
enum class ConvLayout {
  // The module has the feature dimension after the batch dimension, and the
  // compiler chooses the layout that the library gets the convolution in. On
  // ROCm that is the layout of the module.
  kNCHW,
  // The module has the feature dimension last, and the library gets the
  // convolution in this layout (--xla_gpu_force_conv_nhwc).
  kNHWC,
  // The module has the feature dimension last, and the compiler chooses the
  // layout that the library gets the convolution in.
  kNHWCModule,
};

absl::string_view ConvLayoutName(ConvLayout layout) {
  switch (layout) {
    case ConvLayout::kNCHW:
      return "nchw";
    case ConvLayout::kNHWC:
      return "nhwc";
    case ConvLayout::kNHWCModule:
      return "nhwc_module";
  }
}

// The error that a result may have against the result of the interpreter,
// which sums the products of a convolution in double precision.
ErrorSpec ConvErrorSpec(PrimitiveType type) {
  switch (type) {
    case F16:
      // Two units in the last place of a value of the type, which has a
      // precision of 11 bits: one for the rounding of each of the results.
      return ErrorSpec{/*aabs=*/2e-3, /*arel=*/2e-3};
    case BF16:
      // The same for a precision of 8 bits.
      return ErrorSpec{/*aabs=*/1.6e-2, /*arel=*/1.6e-2};
    default:
      // As for the convolution fusions above.
      return ErrorSpec{/*aabs=*/1e-3, /*arel=*/1e-5};
  }
}

using ConvFusionPipelineTestParam =
    std::tuple<ConvCase, PrimitiveType, ConvLayout,
               DnnConvFusionCompilationMode>;

class ConvFusionPipelineTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase>,
      public ::testing::WithParamInterface<ConvFusionPipelineTestParam> {
 protected:
  void SetUp() override {
    if (std::optional<std::string> reason =
            DnnConvFusionSkipReason(device_description())) {
      GTEST_SKIP() << *reason;
    }
  }

  // The options of the module of the test: the compiler makes convolution
  // fusions of the convolutions that the library runs, in the layout and the
  // mode of the test.
  HloModuleConfig ModuleConfig() const {
    const ConvLayout layout = std::get<2>(GetParam());
    const DnnConvFusionCompilationMode& mode = std::get<3>(GetParam());
    HloModuleConfig config = GetModuleConfigForTest();
    DebugOptions& debug_options = config.mutable_debug_options();
    EnableDnnConvFusion(debug_options);
    mode.set_debug_options(debug_options);
    if (layout == ConvLayout::kNHWC) {
      debug_options.set_xla_gpu_force_conv_nhwc(true);
    }
    return config;
  }
};

// Returns the execution plans of the library that the convolution fusions of
// `module` have, for the record of a test: "1" for a fusion with the plan 1,
// "0,none" for one with the plan 0 and one without a plan.
std::string ConvFusionPlans(const HloModule& module) {
  std::vector<std::string> plans;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (!IsCudnnFusion(*instruction)) {
        continue;
      }
      const absl::StatusOr<GpuBackendConfig> config =
          instruction->backend_config<GpuBackendConfig>();
      if (config.ok() &&
          config->fusion_backend_config().cudnn_fusion_config().has_plan_id()) {
        plans.push_back(absl::StrCat(
            config->fusion_backend_config().cudnn_fusion_config().plan_id()));
      } else {
        plans.push_back("none");
      }
    }
  }
  return absl::StrJoin(plans, ",");
}

// Returns what the convolution fusions of `module` compute, for the record of
// a test: "convolution" for a convolution alone, "convolution+add+maximum"
// for one that the library runs with a bias and a ReLU.
std::string ConvFusionOperations(const HloModule& module) {
  std::vector<std::string> fusions;
  for (const HloComputation* computation : module.computations()) {
    for (const HloInstruction* instruction : computation->instructions()) {
      if (!IsCudnnFusion(*instruction)) {
        continue;
      }
      std::vector<std::string> operations;
      for (const HloInstruction* fused :
           instruction->fused_instructions_computation()
               ->MakeInstructionPostOrder()) {
        switch (fused->opcode()) {
          case HloOpcode::kParameter:
          case HloOpcode::kConstant:
          case HloOpcode::kBroadcast:
          case HloOpcode::kCustomCall:
          case HloOpcode::kTuple:
            break;
          default:
            operations.push_back(std::string(HloOpcodeString(fused->opcode())));
        }
      }
      fusions.push_back(absl::StrJoin(operations, "+"));
    }
  }
  return absl::StrJoin(fusions, ",");
}

// Checks that the data of a test exercises the ReLU or the clamp of
// `conv_case`: that it replaces results of the convolution and leaves others
// as they are, the way the case says. `result` is the result of the
// reference. A right result of a module whose activation leaves every result
// as it is, or replaces every one, would say little about the activation, and
// in the second case nothing about the convolution.
void ExpectActivationIsExercised(const ConvCase& conv_case,
                                 const Literal& result) {
  if (conv_case.epilogue == Epilogue::kNone) {
    return;
  }
  const bool is_relu = conv_case.epilogue == Epilogue::kRelu ||
                       conv_case.epilogue == Epilogue::kBiasRelu;
  const double lower = is_relu ? 0 : conv_case.clamp.lower;
  ASSERT_OK_AND_ASSIGN(const Literal values, result.Convert(F64));
  int64_t at_lower = 0;
  int64_t at_upper = 0;
  int64_t others = 0;
  for (const double value : values.data<double>()) {
    if (value == lower) {
      ++at_lower;
    } else if (!is_relu && value == conv_case.clamp.upper) {
      ++at_upper;
    } else {
      ++others;
    }
  }
  if (is_relu) {
    EXPECT_GT(at_lower, 0) << "The ReLU replaces no result.";
    EXPECT_GT(others, 0) << "The ReLU replaces every result.";
  } else {
    EXPECT_EQ(at_lower > 0, conv_case.clamp.cuts_low)
        << at_lower << " results are the lower bound of the clamp.";
    EXPECT_EQ(at_upper > 0, conv_case.clamp.cuts_high)
        << at_upper << " results are the upper bound of the clamp.";
    EXPECT_EQ(others > 0, conv_case.clamp.keeps_some)
        << others << " results are between the bounds of the clamp.";
  }
}

// The convolution is compiled once. What is checked to be a convolution fusion
// of the library is the module of the executable that computes the result
// which is compared.
TEST_P(ConvFusionPipelineTest, ConvolutionIsFusedAndExecutesCorrectly) {
  const ConvCase& conv_case = std::get<0>(GetParam());
  const PrimitiveType type = std::get<1>(GetParam());
  const ConvLayout layout = std::get<2>(GetParam());
  const std::string hlo =
      ConvModule(conv_case, primitive_util::LowercasePrimitiveTypeName(type),
                 /*nhwc=*/layout != ConvLayout::kNCHW);
  SCOPED_TRACE(hlo);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo, ModuleConfig()));
  ASSERT_OK_AND_ASSIGN(const std::vector<Literal> arguments,
                       MakeFakeArguments(module.get()));
  std::unique_ptr<HloModule> reference_module = module->Clone();
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OpaqueExecutable> executable,
      CreateExecutable(std::move(module), /*run_hlo_passes=*/true));
  ASSERT_OK_AND_ASSIGN(const HloModule* optimized_module,
                       test_runner().HloModuleFromWrapped(executable.get()));
  EXPECT_OK(CheckConvolutionsAreDnnConvFusions(
      *optimized_module, std::vector<ConvolutionKind>{FusionKind(conv_case)}));
  // Which plan of the library computes the result, and whether the library
  // runs what follows the convolution, is for the autotuner and the library
  // to decide. The result file of the test has it.
  RecordProperty("conv_fusion_plans", ConvFusionPlans(*optimized_module));
  RecordProperty("conv_fusion_operations",
                 ConvFusionOperations(*optimized_module));

  ASSERT_OK_AND_ASSIGN(
      const Literal result,
      test_runner().ExecuteWithExecutable(executable.get(), arguments));
  ASSERT_OK_AND_ASSIGN(
      const Literal reference,
      reference_runner().Execute(std::move(reference_module), arguments,
                                 /*run_hlo_passes=*/true));
  EXPECT_TRUE(
      LiteralTestUtil::NearOrEqual(reference, result, ConvErrorSpec(type)));
  ExpectActivationIsExercised(conv_case, reference);
}

std::string ConvFusionPipelineTestName(
    const ::testing::TestParamInfo<ConvFusionPipelineTestParam>& info) {
  return absl::StrCat(
      std::get<0>(info.param).name, "_",
      primitive_util::LowercasePrimitiveTypeName(std::get<1>(info.param)), "_",
      ConvLayoutName(std::get<2>(info.param)), "_",
      std::get<3>(info.param).name);
}

// Every convolution, of each of the types that the libraries convolve, in each
// of the modes that the library has, in the two layouts.
INSTANTIATE_TEST_SUITE_P(
    All, ConvFusionPipelineTest,
    ::testing::Combine(::testing::ValuesIn(ConvCases()),
                       ::testing::Values(F32, F16, BF16),
                       ::testing::Values(ConvLayout::kNCHW, ConvLayout::kNHWC),
                       ::testing::ValuesIn(DnnConvFusionCompilationModes())),
    ConvFusionPipelineTestName);

// The same convolutions as a model has them that keeps the feature dimension
// last, in the layout that the compiler chooses for the library. Where that is
// not the layout of the module, as on ROCm, the compiler transposes the
// operands and the result of the convolution, and the fusion that the library
// gets is one of those above: the modes make no difference to it. These tests
// run in the last mode of the library. On ROCm that is the one in which the
// compiler neither takes a plan from the autotune cache of the process nor
// leaves one there for the same fusion of a test above.
INSTANTIATE_TEST_SUITE_P(
    NHWCModule, ConvFusionPipelineTest,
    ::testing::Combine(
        ::testing::ValuesIn(ConvCases()), ::testing::Values(F32, F16, BF16),
        ::testing::Values(ConvLayout::kNHWCModule),
        ::testing::Values(DnnConvFusionCompilationModes().back())),
    ConvFusionPipelineTestName);

}  // namespace
}  // namespace xla::gpu
