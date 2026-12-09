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

// Makes a test of convolutions that knows nothing of hipDNN a test of hipDNN.
//
// The convolution tests of //xla/tests compile modules for the GPU and compare
// their results with a reference. With --xla_gpu_enable_hipdnn on a ROCm
// device, the convolutions that hipDNN supports are run by hipDNN and the
// others by MIOpen, and a test passes either way: that it passes says nothing
// about hipDNN unless hipDNN is what ran its convolutions.
//
// A test that links this library checks that for each of its test cases. The
// library registers a listener that reads the modules which the test case had
// the GPU compiler optimize, from the files that the compiler dumps them to,
// and fails the test case if
//   - MIOpen ran a convolution that hipDNN supports, or a convolution that was
//     handed over to hipDNN is not in a cuDNN fusion, which is what hipDNN
//     compiles and runs, or
//   - hipDNN ran none of its convolutions, unless the test case is one of
//     those that the test names as having no convolution for hipDNN, or
//   - the test case is one of those and hipDNN did run a convolution of it.
//
// The test has to run with these XLA flags (XLA_FLAGS, or its command line):
//   --xla_gpu_enable_hipdnn=true --xla_dump_to=sponge --xla_dump_hlo_as_text
// and can name the test cases without a convolution for hipDNN in the
// environment variable XLA_HIPDNN_NO_FUSION_TESTS, as a filter of the form
// that --gtest_filter takes: patterns with '*' and '?', separated by ':'.

#include <cstdlib>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "xla/debug_options_flags.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/parser/hlo_parser.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/path.h"

namespace xla {
namespace gpu {
namespace {

constexpr char kNoFusionTestsVariable[] = "XLA_HIPDNN_NO_FUSION_TESTS";

// Returns true if `name` matches `pattern`, in which '*' stands for any
// characters and '?' for one.
bool Matches(absl::string_view pattern, absl::string_view name) {
  if (pattern.empty()) {
    return name.empty();
  }
  if (pattern[0] == '*') {
    return Matches(pattern.substr(1), name) ||
           (!name.empty() && Matches(pattern, name.substr(1)));
  }
  return !name.empty() && (pattern[0] == '?' || pattern[0] == name[0]) &&
         Matches(pattern.substr(1), name.substr(1));
}

// Returns true if hipDNN supports the convolution of `custom_call`, a custom
// call that MIOpen runs: the rules of IsConvSupportedByHipDnn()
// (xla/service/gpu/hipdnn_support_utils.h), written down once more for what a
// convolution is after ConvRewriter. With the flag, no such custom call
// should exist.
bool HipDnnSupportsConvolutionOf(const HloInstruction& custom_call) {
  if (custom_call.operand_count() < 2 || !custom_call.shape().IsTuple() ||
      custom_call.shape().tuple_shapes().empty()) {
    return false;
  }
  const Shape& result = custom_call.shape().tuple_shapes(0);
  const PrimitiveType type = result.element_type();
  if (type != F16 && type != BF16 && type != F32) {
    return false;
  }
  for (const Shape* shape : {&result, &custom_call.operand(0)->shape(),
                             &custom_call.operand(1)->shape()}) {
    if (shape->element_type() != type ||
        ShapeUtil::IsZeroElementArray(*shape)) {
      return false;
    }
  }
  const int spatial_dimensions = custom_call.convolution_dimension_numbers()
                                     .input_spatial_dimensions_size();
  if (spatial_dimensions < 1 || spatial_dimensions > 3) {
    return false;
  }
  for (const WindowDimension& dimension : custom_call.window().dimensions()) {
    if (dimension.window_reversal()) {
      return false;
    }
  }
  return true;
}

// The convolutions of the optimized modules of a test case.
struct Convolutions {
  int modules = 0;
  // The convolutions that hipDNN ran, by kind.
  int fprop = 0;
  int dgrad = 0;
  int wgrad = 0;
  // The convolutions that MIOpen ran, which hipDNN does not support.
  int miopen = 0;
  // The convolutions that XLA compiled itself, which were not handed over to
  // hipDNN.
  int xla = 0;
  // What should not be.
  std::vector<std::string> errors;

  int hipdnn() const { return fprop + dgrad + wgrad; }

  void Add(const Convolutions& other) {
    modules += other.modules;
    fprop += other.fprop;
    dgrad += other.dgrad;
    wgrad += other.wgrad;
    miopen += other.miopen;
    xla += other.xla;
  }

  std::string ToString() const {
    return absl::StrCat(modules, " optimized modules, ", hipdnn(),
                        " convolutions run by hipDNN (", fprop, " forward, ",
                        dgrad, " backward input, ", wgrad,
                        " backward filter), ", miopen,
                        " run by MIOpen that hipDNN does not support, ", xla,
                        " compiled by XLA");
  }
};

void AddConvolutionsOf(const HloModule& module, Convolutions& convolutions) {
  ++convolutions.modules;
  for (const HloComputation* computation : module.computations()) {
    // The cuDNN fusions of a ROCm device are the ones that hipDNN runs.
    const bool in_hipdnn_fusion =
        computation->IsFusionComputation() &&
        IsCudnnFusion(*computation->FusionInstruction());
    for (const HloInstruction* instruction : computation->instructions()) {
      if (IsCudnnFusion(*instruction)) {
        const HloInstruction* conv = hlo_query::GetFirstInstructionWithOpcode(
            *instruction->fused_instructions_computation(),
            HloOpcode::kConvolution);
        if (conv == nullptr) {
          convolutions.errors.push_back(absl::StrCat(
              "a hipDNN fusion has no convolution: ", instruction->ToString()));
          continue;
        }
        switch (Cast<HloConvolutionInstruction>(conv)->convolution_kind()) {
          case CONVOLUTION_KIND_FPROP:
            ++convolutions.fprop;
            break;
          case CONVOLUTION_KIND_DGRAD:
            ++convolutions.dgrad;
            break;
          case CONVOLUTION_KIND_WGRAD:
            ++convolutions.wgrad;
            break;
          default:
            convolutions.errors.push_back(
                absl::StrCat("the convolution of a hipDNN fusion has no kind: ",
                             conv->ToString()));
        }
      } else if (IsCustomCallToDnnConvolution(*instruction)) {
        if (HipDnnSupportsConvolutionOf(*instruction)) {
          convolutions.errors.push_back(
              absl::StrCat("MIOpen ran a convolution that hipDNN supports: ",
                           instruction->ToString()));
        } else {
          ++convolutions.miopen;
        }
      } else if (instruction->opcode() == HloOpcode::kConvolution &&
                 !in_hipdnn_fusion) {
        if (Cast<HloConvolutionInstruction>(instruction)->convolution_kind() !=
            CONVOLUTION_KIND_UNSET) {
          convolutions.errors.push_back(absl::StrCat(
              "a convolution that was handed over to hipDNN is not in a "
              "hipDNN fusion: ",
              instruction->ToString()));
        } else {
          ++convolutions.xla;
        }
      }
    }
  }
}

class HipDnnConvolutionListener : public ::testing::EmptyTestEventListener {
 public:
  HipDnnConvolutionListener(std::string dump_directory,
                            std::vector<std::string> no_fusion_tests)
      : dump_directory_(std::move(dump_directory)),
        no_fusion_tests_(std::move(no_fusion_tests)) {}

  void OnTestStart(const ::testing::TestInfo& test_info) override {
    // The modules that an earlier test case had optimized.
    for (const std::string& file : OptimizedModuleFiles()) {
      seen_files_.insert(file);
    }
  }

  void OnTestEnd(const ::testing::TestInfo& test_info) override {
    const ::testing::TestResult& result = *test_info.result();
    if (result.Failed() || result.Skipped()) {
      return;
    }
    const std::string name =
        absl::StrCat(test_info.test_suite_name(), ".", test_info.name());
    Convolutions convolutions;
    for (const std::string& file : OptimizedModuleFiles()) {
      if (!seen_files_.insert(file).second) {
        continue;
      }
      std::string text;
      absl::Status status =
          tsl::ReadFileToString(tsl::Env::Default(), file, &text);
      absl::StatusOr<std::unique_ptr<HloModule>> module =
          status.ok() ? ParseAndReturnUnverifiedModule(text) : status;
      if (!module.ok()) {
        ADD_FAILURE() << "The optimized module " << file
                      << " cannot be read: " << module.status();
        continue;
      }
      AddConvolutionsOf(**module, convolutions);
    }
    for (const std::string& error : convolutions.errors) {
      ADD_FAILURE() << "hipDNN did not run a convolution of this test that "
                       "it was to run: "
                    << error;
    }
    const bool expects_no_fusion = ExpectsNoFusion(name);
    if (!expects_no_fusion && convolutions.hipdnn() == 0) {
      ADD_FAILURE()
          << "hipDNN ran no convolution of this test, which says nothing "
             "about hipDNN therefore: "
          << convolutions.ToString()
          << ". If the test has no convolution that hipDNN supports, name it "
             "in "
          << kNoFusionTestsVariable << ".";
    }
    if (expects_no_fusion && convolutions.hipdnn() != 0) {
      ADD_FAILURE() << "hipDNN ran a convolution of this test, which "
                    << kNoFusionTestsVariable
                    << " names as a test without one: "
                    << convolutions.ToString() << ".";
    }
    total_.Add(convolutions);
    ++(convolutions.hipdnn() != 0 ? tests_with_fusion_ : tests_without_fusion_);
  }

  void OnTestProgramEnd(const ::testing::UnitTest& unit_test) override {
    LOG(INFO) << "hipDNN convolution check: " << tests_with_fusion_
              << " tests with a convolution run by hipDNN, "
              << tests_without_fusion_ << " tests without one; "
              << total_.ToString() << ".";
  }

 private:
  // Returns the files that the GPU compiler has dumped optimized modules to.
  std::vector<std::string> OptimizedModuleFiles() const {
    std::vector<std::string> files;
    absl::Status status = tsl::Env::Default()->GetMatchingPaths(
        tsl::io::JoinPath(dump_directory_, "*gpu_after_optimizations.txt"),
        &files);
    if (!status.ok()) {
      ADD_FAILURE() << "Cannot list the modules in " << dump_directory_ << ": "
                    << status;
    }
    return files;
  }

  bool ExpectsNoFusion(absl::string_view name) const {
    for (const std::string& pattern : no_fusion_tests_) {
      if (Matches(pattern, name)) {
        return true;
      }
    }
    return false;
  }

  const std::string dump_directory_;
  const std::vector<std::string> no_fusion_tests_;
  std::set<std::string> seen_files_;
  Convolutions total_;
  int tests_with_fusion_ = 0;
  int tests_without_fusion_ = 0;
};

// Registers the listener, once the flags of the test are known.
class HipDnnConvolutionEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    const DebugOptions debug_options = GetDebugOptionsFromFlags();
    ASSERT_TRUE(debug_options.xla_gpu_enable_hipdnn())
        << "This is a test of hipDNN: it has to run with "
           "--xla_gpu_enable_hipdnn=true.";
    ASSERT_TRUE(debug_options.xla_dump_hlo_as_text())
        << "The convolutions that hipDNN runs are read from the modules that "
           "the compiler dumps: the test has to run with --xla_dump_to=sponge "
           "--xla_dump_hlo_as_text.";
    std::string dump_directory = debug_options.xla_dump_to();
    if (dump_directory == "sponge" ||
        dump_directory == "test_undeclared_outputs_dir") {
      ASSERT_TRUE(tsl::io::GetTestUndeclaredOutputsDir(&dump_directory))
          << "--xla_dump_to=sponge needs TEST_UNDECLARED_OUTPUTS_DIR.";
    }
    ASSERT_FALSE(dump_directory.empty() || dump_directory == "-")
        << "The convolutions that hipDNN runs are read from the modules that "
           "the compiler dumps: the test has to run with --xla_dump_to=sponge "
           "--xla_dump_hlo_as_text.";

    std::vector<std::string> no_fusion_tests;
    if (const char* filter = std::getenv(kNoFusionTestsVariable)) {
      no_fusion_tests = absl::StrSplit(filter, ':', absl::SkipEmpty());
    }
    // The end of a test is reported to the listeners in the reverse of the
    // order that they were added in: this one hears of it before the one that
    // prints the result of the test, which then has what this one found.
    ::testing::UnitTest::GetInstance()->listeners().Append(
        new HipDnnConvolutionListener(std::move(dump_directory),
                                      std::move(no_fusion_tests)));
  }
};

const ::testing::Environment* const kHipDnnConvolutionEnvironment =
    ::testing::AddGlobalTestEnvironment(new HipDnnConvolutionEnvironment);

}  // namespace
}  // namespace gpu
}  // namespace xla
