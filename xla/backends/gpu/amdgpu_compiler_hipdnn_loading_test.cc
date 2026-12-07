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

// Tests of what the compiler for AMD GPUs does about hipDNN as a library:
// that it is not loaded unless --xla_gpu_enable_hipdnn asks for it, and that
// a hipDNN which cannot be used is an error of the compilation.
//
// hipDNN is loaded once in a process, and that cannot be undone or repeated.
// Every test of this file therefore needs a process of its own, in which
// hipDNN has not been used: the BUILD file has one test target for each. A
// test that finds hipDNN loaded skips itself.

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/hlo_module_config.h"
#include "xla/tests/hlo_interpreter_reference_mixin.h"
#include "xla/xla.pb.h"

namespace xla {
namespace gpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

constexpr absl::string_view kConvolution = R"(
  ENTRY main {
    input = f32[2,8,12,14] parameter(0)
    filter = f32[16,8,3,3] parameter(1)
    ROOT conv = f32[2,16,12,14] convolution(input, filter),
      window={size=3x3 pad=1_1x1_1}, dim_labels=bf01_oi01->bf01
  })";

// Returns the shared objects of hipDNN that are loaded into this process: its
// backend library and its engine plugins.
std::vector<std::string> LoadedHipDnnLibraries() {
  std::vector<std::string> libraries;
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t size, void* data) {
        const absl::string_view name = info->dlpi_name;
        if (absl::EndsWith(name, "/libhipdnn_backend.so") ||
            absl::StrContains(name, "/hipdnn_plugins/")) {
          static_cast<std::vector<std::string>*>(data)->emplace_back(name);
        }
        return 0;
      },
      &libraries);
  return libraries;
}

// Returns the path of a shared library that has nothing to do with hipDNN.
absl::StatusOr<std::string> PathOfLibm() {
  void* libm = dlopen("libm.so.6", RTLD_NOW);
  link_map* map = nullptr;
  if (libm == nullptr || dlinfo(libm, RTLD_DI_LINKMAP, &map) != 0 ||
      map == nullptr || map->l_name[0] != '/') {
    return absl::NotFoundError("Could not find the path of libm.so.6");
  }
  return std::string(map->l_name);
}

// Creates a directory of the test and returns its path.
absl::StatusOr<std::string> MakeDirectory(absl::string_view name) {
  const std::string path = absl::StrCat(::testing::TempDir(), "/", name);
  if (mkdir(path.c_str(), 0700) != 0) {
    return absl::InternalError(absl::StrCat("Could not create ", path));
  }
  return path;
}

class AMDGPUCompilerHipDnnLoadingTest
    : public HloInterpreterReferenceMixin<HloPjRtGpuTestBase> {
 protected:
  void SetUp() override {
    if (!LoadedHipDnnLibraries().empty()) {
      GTEST_SKIP() << "hipDNN is loaded: this test needs a process of its own";
    }
  }

  HloModuleConfig ConfigWithHipDnn(bool enable_hipdnn) const {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_enable_hipdnn(enable_hipdnn);
    return config;
  }

  // Compiles the convolution with or without hipDNN.
  absl::Status Compile(bool enable_hipdnn) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(
                              kConvolution, ConfigWithHipDnn(enable_hipdnn)));
    return CreateExecutable(std::move(module), /*run_hlo_passes=*/true)
        .status();
  }

  // Runs the convolution without hipDNN, on MIOpen, and expects the result of
  // the interpreter.
  void ExpectMIOpenConvolutionRuns() {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> optimized_module,
        GetOptimizedModule(kConvolution, ConfigWithHipDnn(false)));
    int miopen_custom_calls = 0;
    for (const HloInstruction* instruction :
         optimized_module->entry_computation()->instructions()) {
      EXPECT_FALSE(IsCudnnFusion(*instruction));
      miopen_custom_calls += IsCustomCallToDnnConvolution(*instruction);
    }
    EXPECT_EQ(miopen_custom_calls, 1);
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<HloModule> module,
        ParseAndReturnVerifiedModule(kConvolution, ConfigWithHipDnn(false)));
    EXPECT_TRUE(RunAndCompare(std::move(module),
                              ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-4}));
  }
};

TEST_F(AMDGPUCompilerHipDnnLoadingTest, LoadsHipDnnOnlyWithTheFlag) {
  // Compiling and running a convolution without the flag uses nothing of
  // hipDNN.
  ExpectMIOpenConvolutionRuns();
  EXPECT_THAT(LoadedHipDnnLibraries(), IsEmpty());

  // With the flag, the compiler loads hipDNN before it does anything else.
  EXPECT_OK(Compile(/*enable_hipdnn=*/true));
  EXPECT_THAT(LoadedHipDnnLibraries(),
              AllOf(Contains(EndsWith("/libhipdnn_backend.so")),
                    Contains(EndsWith("/libmiopen_plugin.so"))));
}

// --xla_gpu_experimental_disable_binary_libraries takes the libraries out of
// the compiler. With it the flag has no effect: hipDNN is not asked whether it
// can be used, and is not loaded.
TEST_F(AMDGPUCompilerHipDnnLoadingTest, DoesNotLoadHipDnnWithoutLibraries) {
  HloModuleConfig config = ConfigWithHipDnn(true);
  config.mutable_debug_options()
      .set_xla_gpu_experimental_disable_binary_libraries(true);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kConvolution, config));
  EXPECT_TRUE(RunAndCompare(std::move(module),
                            ErrorSpec{/*aabs=*/1e-4, /*arel=*/1e-4}));
  EXPECT_THAT(LoadedHipDnnLibraries(), IsEmpty());
}

TEST_F(AMDGPUCompilerHipDnnLoadingTest, ReportsMissingMIOpenEngines) {
  // hipDNN loads the engine plugins that it finds in the directory that the
  // user names, instead of its own. There is none in there.
  ASSERT_OK_AND_ASSIGN(const std::string directory,
                       MakeDirectory("no_engine_plugins"));
  ASSERT_EQ(setenv("HIPDNN_PLUGIN_DIR", directory.c_str(), 1), 0);

  const auto is_unusable = StatusIs(
      absl::StatusCode::kFailedPrecondition,
      AllOf(HasSubstr("--xla_gpu_enable_hipdnn is set, but hipDNN cannot be "
                      "used to compile convolutions"),
            HasSubstr("not usable for convolutions"),
            HasSubstr("libmiopen_plugin.so"), HasSubstr("HIPDNN_PLUGIN_DIR"),
            HasSubstr("Without the flag, convolutions are compiled for "
                      "MIOpen")));
  EXPECT_THAT(Compile(/*enable_hipdnn=*/true), is_unusable);
  // Every later compilation gets the same answer.
  EXPECT_THAT(Compile(/*enable_hipdnn=*/true), is_unusable);

  // Without the flag nothing is wrong.
  ExpectMIOpenConvolutionRuns();
}

TEST_F(AMDGPUCompilerHipDnnLoadingTest, ReportsABackendLibraryThatIsNotUsable) {
  // hipDNN takes its backend library from the directory that the user names
  // before it looks anywhere else. The library of that name in there is not
  // hipDNN's.
  ASSERT_OK_AND_ASSIGN(const std::string libm, PathOfLibm());
  ASSERT_OK_AND_ASSIGN(const std::string directory,
                       MakeDirectory("not_the_hipdnn_backend"));
  ASSERT_EQ(symlink(libm.c_str(),
                    absl::StrCat(directory, "/libhipdnn_backend.so").c_str()),
            0);
  ASSERT_EQ(setenv("HIPDNN_BACKEND_LIBRARY_PATH", directory.c_str(), 1), 0);

  const auto is_unusable = StatusIs(
      absl::StatusCode::kFailedPrecondition,
      AllOf(HasSubstr("--xla_gpu_enable_hipdnn is set, but hipDNN cannot be "
                      "used to compile convolutions"),
            HasSubstr("hipDNN is not usable"),
            HasSubstr("HIPDNN_BACKEND_LIBRARY_PATH"),
            HasSubstr("Without the flag, convolutions are compiled for "
                      "MIOpen")));
  EXPECT_THAT(Compile(/*enable_hipdnn=*/true), is_unusable);
  EXPECT_THAT(Compile(/*enable_hipdnn=*/true), is_unusable);

  ExpectMIOpenConvolutionRuns();
}

}  // namespace
}  // namespace gpu
}  // namespace xla
