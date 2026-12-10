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

// Tests of when and how hipDNN is loaded.
//
// hipDNN is loaded once in a process, and that cannot be undone or repeated.
// Every test of this file therefore needs a process of its own, in which
// hipDNN has not been used: the BUILD file has one test target for each. A
// test that finds hipDNN loaded skips itself.
//
// Nothing here uses the hipDNN frontend: what loads hipDNN is the hipDNN
// plugin, as in a program that uses XLA.

#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/hip_dnn.h"
#include "xla/stream_executor/rocm/hip_dnn_graph.pb.h"
#include "xla/stream_executor/rocm/hipdnn_api_wrappers.h"
#include "xla/stream_executor/rocm/rocm_dnn.h"
#include "xla/stream_executor/scratch_allocator.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/stream_executor/stream_executor_address_allocator.h"

namespace stream_executor::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAreArray;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;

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

// A graph in the form that DeserializeGraph() takes, with a graph in it that
// hipDNN cannot make sense of.
std::string SerializedGraphThatHipDnnCannotRead() {
  HipDnnGraphProto proto;
  proto.set_format_version(1);
  proto.set_graph("not a hipDNN graph");
  proto.set_plan_name("MIOPEN_ENGINE");
  proto.set_workspace_size(0);
  proto.set_require_determinism(false);
  return proto.SerializeAsString();
}

class HipDnnLoadingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!LoadedHipDnnLibraries().empty()) {
      GTEST_SKIP() << "hipDNN is loaded: this test needs a process of its own";
    }
    ASSERT_OK_AND_ASSIGN(Platform * platform,
                         PlatformManager::PlatformWithName("ROCM"));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    dnn_ = executor_->AsDnn();
    ASSERT_NE(dnn_, nullptr);
  }

  // Runs a convolution the way XLA runs one without hipDNN, on MIOpen: a
  // [1, 1, 4, 4] input with a 1x1 filter that doubles it.
  absl::Status RunMIOpenConvolution() {
    constexpr int64_t kSize = 4;
    const std::vector<float> input = {0, 1, 2,  3,  4,  5,  6,  7,
                                      8, 9, 10, 11, 12, 13, 14, 15};
    const std::vector<float> filter = {2};
    std::vector<float> expected;
    for (float value : input) {
      expected.push_back(2 * value);
    }

    dnn::BatchDescriptor data_descriptor(2);
    data_descriptor.set_layout(dnn::DataLayout::kBatchDepthYX)
        .set_count(1)
        .set_feature_map_count(1)
        .set_spatial_dim(dnn::DimIndex::Y, kSize)
        .set_spatial_dim(dnn::DimIndex::X, kSize);
    dnn::FilterDescriptor filter_descriptor(2);
    filter_descriptor.set_layout(dnn::FilterLayout::kOutputInputYX)
        .set_output_feature_map_count(1)
        .set_input_feature_map_count(1)
        .set_spatial_dim(dnn::DimIndex::Y, 1)
        .set_spatial_dim(dnn::DimIndex::X, 1);
    dnn::ConvolutionDescriptor convolution_descriptor(2);

    auto allocate = [&](size_t size) {
      buffers_.emplace_back(executor_, executor_->Allocate(size));
      return buffers_.back().address();
    };
    DeviceAddressBase input_buffer = allocate(input.size() * sizeof(float));
    DeviceAddressBase filter_buffer = allocate(filter.size() * sizeof(float));
    DeviceAddressBase output_buffer = allocate(expected.size() * sizeof(float));
    ABSL_RETURN_IF_ERROR(stream_->Memcpy(&input_buffer, input.data(),
                                         input.size() * sizeof(float)));
    ABSL_RETURN_IF_ERROR(stream_->Memcpy(&filter_buffer, filter.data(),
                                         filter.size() * sizeof(float)));

    StreamExecutorAddressAllocator allocator(executor_);
    OwningScratchAllocator<> scratch_allocator(executor_->device_ordinal(),
                                               &allocator);
    std::vector<std::unique_ptr<const dnn::ConvRunner>> runners;
    ABSL_RETURN_IF_ERROR(dnn_->GetConvolveRunners(
        dnn::ConvolutionKind::FORWARD, dnn::DataType::kFloat,
        dnn::DataType::kFloat, stream_.get(), data_descriptor, input_buffer,
        filter_descriptor, filter_buffer, data_descriptor, output_buffer,
        convolution_descriptor, /*use_fallback=*/false, &scratch_allocator,
        EngineOptions(), &runners));
    if (runners.empty()) {
      return absl::NotFoundError("MIOpen has no algorithm for the convolution");
    }
    const dnn::ConvRunner& runner = *runners.front();
    DeviceAddressBase scratch;
    if (runner.GetWorkspaceSize() > 0) {
      scratch = allocate(runner.GetWorkspaceSize());
    }
    ABSL_RETURN_IF_ERROR(runner(stream_.get(), /*profile_result=*/nullptr,
                                scratch, input_buffer, filter_buffer,
                                output_buffer));

    std::vector<float> output(expected.size());
    ABSL_RETURN_IF_ERROR(stream_->Memcpy(output.data(), output_buffer,
                                         output.size() * sizeof(float)));
    ABSL_RETURN_IF_ERROR(stream_->BlockHostUntilDone());
    if (output != expected) {
      return absl::InternalError("The convolution has a wrong result");
    }
    return absl::OkStatus();
  }

  absl::StatusOr<std::unique_ptr<dnn::DnnGraph>> DeserializeGraph() {
    return dnn_->DeserializeGraph(*stream_,
                                  SerializedGraphThatHipDnnCannotRead(),
                                  /*target_device=*/std::nullopt);
  }

  StreamExecutor* executor_ = nullptr;
  std::unique_ptr<Stream> stream_;
  dnn::DnnSupport* dnn_ = nullptr;
  std::vector<DeviceAddressHandle> buffers_;
};

TEST_F(HipDnnLoadingTest, LoadsHipDnnAtTheFirstGraphCall) {
  // The DNN support of the device is the one with hipDNN, which is MIOpen's
  // with graphs added, and it runs what MIOpen runs without loading hipDNN.
  EXPECT_NE(dynamic_cast<HipDnnSupport*>(dnn_), nullptr);
  EXPECT_NE(dynamic_cast<MIOpenSupport*>(dnn_), nullptr);
  EXPECT_OK(RunMIOpenConvolution());
  EXPECT_THAT(LoadedHipDnnLibraries(), IsEmpty());

  // The first call that is about a hipDNN graph loads hipDNN: its backend
  // library, and with the first handle its engines.
  EXPECT_THAT(DeserializeGraph(),
              StatusIs(absl::StatusCode::kInternal, HasSubstr("deserialize(")));
  EXPECT_THAT(LoadedHipDnnLibraries(),
              AllOf(Contains(EndsWith("/libhipdnn_backend.so")),
                    Contains(EndsWith("/libmiopen_plugin.so"))));
  EXPECT_OK(CheckHipDnnAvailable(dnn_));
  EXPECT_THAT(rocm::GetLoadedHipDnnVersionString(),
              IsOkAndHolds(Not(IsEmpty())));

  // MIOpen and hipDNN work side by side.
  EXPECT_OK(RunMIOpenConvolution());
}

TEST_F(HipDnnLoadingTest, ReportsABackendLibraryThatHipDnnCannotUse) {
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

  const auto is_unusable =
      StatusIs(absl::StatusCode::kFailedPrecondition,
               AllOf(HasSubstr("hipDNN is not usable"), HasSubstr(directory),
                     HasSubstr("not a hipDNN backend library"),
                     HasSubstr("HIPDNN_BACKEND_LIBRARY_PATH")));
  EXPECT_THAT(CheckHipDnnAvailable(dnn_), is_unusable);
  // Every later call gets the same answer.
  EXPECT_THAT(CheckHipDnnAvailable(dnn_), is_unusable);
  EXPECT_THAT(DeserializeGraph(), is_unusable);
  EXPECT_THAT(rocm::GetLoadedHipDnnVersionString(), is_unusable);
  EXPECT_THAT(rocm::LoadHipDnn(), is_unusable);

  // MIOpen is not affected.
  EXPECT_OK(RunMIOpenConvolution());
}

TEST_F(HipDnnLoadingTest, ReportsAMissingBackendLibrary) {
  // The directory that the user names has no backend library.
  ASSERT_OK_AND_ASSIGN(const std::string directory,
                       MakeDirectory("no_hipdnn_backend"));
  ASSERT_EQ(setenv("HIPDNN_BACKEND_LIBRARY_PATH", directory.c_str(), 1), 0);

  const auto is_missing = StatusIs(
      absl::StatusCode::kFailedPrecondition,
      AllOf(HasSubstr("hipDNN is not usable"), HasSubstr("could not be loaded"),
            HasSubstr(directory), HasSubstr("--xla_gpu_enable_hipdnn")));
  EXPECT_THAT(CheckHipDnnAvailable(dnn_), is_missing);
  EXPECT_THAT(DeserializeGraph(), is_missing);
  EXPECT_THAT(LoadedHipDnnLibraries(), IsEmpty());

  // MIOpen is not affected.
  EXPECT_OK(RunMIOpenConvolution());
}

TEST_F(HipDnnLoadingTest, ReportsMissingMIOpenEngines) {
  // hipDNN loads the engine plugins that it finds in the directory that the
  // user names, instead of its own. There is none in there.
  ASSERT_OK_AND_ASSIGN(const std::string directory,
                       MakeDirectory("no_engine_plugins"));
  ASSERT_EQ(setenv("HIPDNN_PLUGIN_DIR", directory.c_str(), 1), 0);

  const auto has_no_miopen_engines = StatusIs(
      absl::StatusCode::kFailedPrecondition,
      AllOf(HasSubstr("hipDNN is not usable"),
            HasSubstr("MIOpen engine plugin"), HasSubstr("libmiopen_plugin.so"),
            HasSubstr("HIPDNN_PLUGIN_DIR")));
  EXPECT_THAT(CheckHipDnnAvailable(dnn_), has_no_miopen_engines);
  EXPECT_THAT(DeserializeGraph(), has_no_miopen_engines);
  // The backend library itself is loaded, and is one that XLA can use.
  EXPECT_THAT(LoadedHipDnnLibraries(),
              ElementsAreArray({EndsWith("/libhipdnn_backend.so")}));
  EXPECT_OK(rocm::LoadHipDnn());
  EXPECT_THAT(rocm::GetLoadedHipDnnVersionString(),
              IsOkAndHolds(Not(IsEmpty())));

  // MIOpen is not affected.
  EXPECT_OK(RunMIOpenConvolution());
}

}  // namespace
}  // namespace stream_executor::gpu
