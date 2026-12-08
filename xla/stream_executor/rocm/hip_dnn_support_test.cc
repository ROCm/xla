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

// Tests that HipDnnSupport forwards all of DnnSupport to the DNN support that
// it wraps. They need no device and do not load hipDNN.

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/debugging/symbolize.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "xla/stream_executor/data_type.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/engine_options.h"
#include "xla/stream_executor/mock_stream.h"
#include "xla/stream_executor/rocm/hip_dnn.h"
#include "xla/stream_executor/rocm/rocm_dnn.h"
#include "xla/stream_executor/scratch_allocator.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "tsl/platform/ml_dtypes.h"

namespace stream_executor::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::Return;

// A DnnSupport that overrides nothing but what DnnSupport leaves pure.
class MinimalDnnSupport : public dnn::DnnSupport {
 public:
  absl::Status Init() override { return absl::OkStatus(); }

  absl::Status DoPoolForward(dnn::DataType element_type, Stream* stream,
                             const dnn::PoolingDescriptor& pooling_dimensions,
                             const dnn::BatchDescriptor& input_dimensions,
                             DeviceAddressBase input_data,
                             const dnn::BatchDescriptor& output_dimensions,
                             DeviceAddressBase output_data,
                             ScratchAllocator* workspace_allocator) override {
    return absl::UnimplementedError("DoPoolForward");
  }

  absl::Status DoPoolBackward(dnn::DataType element_type, Stream* stream,
                              const dnn::PoolingDescriptor& pooling_dimensions,
                              const dnn::BatchDescriptor& input_dimensions,
                              DeviceAddressBase input_data,
                              const dnn::BatchDescriptor& output_dimensions,
                              DeviceAddressBase output_data,
                              DeviceAddressBase input_diff_data,
                              DeviceAddressBase output_diff_data,
                              ScratchAllocator* workspace_allocator) override {
    return absl::UnimplementedError("DoPoolBackward");
  }

  // The virtual table has this function behind those of DnnSupport.
  virtual void AfterTheVirtualFunctionsOfDnnSupport() {}
};

// The virtual table of the class of `object`. In the Itanium C++ ABI, which
// every platform with ROCm uses, an object of a class like these starts with
// a pointer to it, and the table has the addresses of the two variants of the
// destructor, followed by those of the virtual member functions in the order
// of their declaration.
const void* const* VirtualTableOf(const dnn::DnnSupport& object) {
  const void* const* table = nullptr;
  std::memcpy(&table, static_cast<const void*>(&object), sizeof(table));
  return table;
}

constexpr size_t kFirstVirtualFunction = 2;

// The place of a virtual member function in the virtual table of its class.
// In the Itanium C++ ABI, a pointer to a virtual member function holds the
// offset of the function in the virtual table, with the lowest bit set on
// most platforms.
template <typename MemberFunction>
size_t VirtualTableIndexOf(MemberFunction function) {
  struct {
    ptrdiff_t ptr;
    ptrdiff_t adj;
  } pointer;
  static_assert(sizeof(function) == sizeof(pointer));
  std::memcpy(&pointer, &function, sizeof(pointer));
  return static_cast<size_t>(pointer.ptr & ~ptrdiff_t{1}) / sizeof(void*);
}

// Returns the places in the virtual table of the virtual member functions of
// DnnSupport that the class of `object` does not override: those where its
// virtual table has the function that the table of MinimalDnnSupport has.
std::vector<size_t> InheritedVirtualFunctions(const dnn::DnnSupport& object) {
  const MinimalDnnSupport minimal;
  const size_t end = VirtualTableIndexOf(
      &MinimalDnnSupport::AfterTheVirtualFunctionsOfDnnSupport);
  std::vector<size_t> inherited;
  for (size_t i = kFirstVirtualFunction; i < end; ++i) {
    if (VirtualTableOf(object)[i] == VirtualTableOf(minimal)[i]) {
      inherited.push_back(i);
    }
  }
  return inherited;
}

// Returns the names of the functions that `object` has at `indices` of its
// virtual table.
std::vector<std::string> NamesOfVirtualFunctions(
    const dnn::DnnSupport& object, const std::vector<size_t>& indices) {
  std::vector<std::string> names;
  for (const size_t index : indices) {
    char name[1024];
    names.push_back(
        absl::Symbolize(VirtualTableOf(object)[index], name, sizeof(name))
            ? std::string(name)
            : absl::StrCat("virtual function ", index, " of DnnSupport"));
  }
  return names;
}

// A DnnSupport to wrap, which records the calls that the tests are about.
class FakeDnnSupport : public MinimalDnnSupport {
 public:
  struct PrepareForCtcLossCall {
    Stream* stream = nullptr;
    dnn::DataType element_type = dnn::DataType::kFloat;
    const dnn::RnnStateTensorDescriptor* probs_desc = nullptr;
    const dnn::RnnStateTensorDescriptor* grads_desc = nullptr;
    absl::Span<const int> labels_data;
    absl::Span<const int> labels_lengths_data;
    absl::Span<const int> input_lengths_data;
    const EngineOptions* engine_options = nullptr;
    ScratchAllocator* scratch_allocator = nullptr;
    DeviceAddress<uint8_t>* scratch_memory = nullptr;
    int* ctc_loss_algo_id = nullptr;
  };

  static constexpr int kCtcLossAlgoId = 7;

  absl::Status Init() override { return absl::AbortedError("Init"); }

  absl::StatusOr<dnn::VersionInfo> GetVersion() override {
    return dnn::VersionInfo(4, 5, 6);
  }

  void NotifyStreamDestroyed(Stream* stream) override {
    destroyed_streams.push_back(stream);
  }

  std::vector<PrepareForCtcLossCall> prepare_for_ctc_loss_calls;
  std::vector<Stream*> destroyed_streams;

 private:
  absl::Status DoPrepareForCtcLoss(
      Stream* stream, dnn::DataType element_type,
      const dnn::RnnStateTensorDescriptor& probs_desc,
      const dnn::RnnStateTensorDescriptor& grads_desc,
      absl::Span<const int> labels_data,
      absl::Span<const int> labels_lengths_data,
      absl::Span<const int> input_lengths_data,
      const EngineOptions& engine_options, ScratchAllocator* scratch_allocator,
      DeviceAddress<uint8_t>* scratch_memory, int* ctc_loss_algo_id) override {
    prepare_for_ctc_loss_calls.push_back(
        {stream, element_type, &probs_desc, &grads_desc, labels_data,
         labels_lengths_data, input_lengths_data, &engine_options,
         scratch_allocator, scratch_memory, ctc_loss_algo_id});
    *ctc_loss_algo_id = kCtcLossAlgoId;
    return absl::AbortedError("DoPrepareForCtcLoss");
  }
};

class NoScratchAllocator : public ScratchAllocator {
 public:
  int64_t GetMemoryLimitInBytes() override { return 0; }
  absl::StatusOr<DeviceAddress<uint8_t>> AllocateBytes(
      int64_t byte_size) override {
    return absl::UnimplementedError("AllocateBytes");
  }
};

TEST(HipDnnSupportTest, OverridesEveryVirtualFunctionOfDnnSupport) {
  // The comparison of virtual tables tells an inherited function from an
  // overridden one, also for a class whose virtual table comes from another
  // translation unit: MIOpen's DNN support has DeserializeGraph and
  // NotifyStreamDestroyed of DnnSupport, and its own GetVersion.
  ASSERT_EQ(VirtualTableIndexOf(&dnn::DnnSupport::Init), kFirstVirtualFunction);
  const std::unique_ptr<dnn::DnnSupport> miopen(
      new MIOpenSupport(/*parent=*/nullptr));
  EXPECT_THAT(
      InheritedVirtualFunctions(*miopen),
      AllOf(Contains(VirtualTableIndexOf(&dnn::DnnSupport::DeserializeGraph)),
            Contains(
                VirtualTableIndexOf(&dnn::DnnSupport::NotifyStreamDestroyed)),
            Not(Contains(VirtualTableIndexOf(&dnn::DnnSupport::GetVersion)))));

  // A virtual member function of DnnSupport that HipDnnSupport does not
  // override is one that it does not forward to MIOpen.
  const HipDnnSupport hipdnn(/*parent=*/nullptr,
                             std::make_unique<FakeDnnSupport>());
  EXPECT_THAT(
      NamesOfVirtualFunctions(hipdnn, InheritedVirtualFunctions(hipdnn)),
      IsEmpty());
}

TEST(HipDnnSupportTest, ReturnsWhatTheWrappedSupportReturns) {
  HipDnnSupport hipdnn(/*parent=*/nullptr, std::make_unique<FakeDnnSupport>());
  EXPECT_THAT(hipdnn.Init(), StatusIs(absl::StatusCode::kAborted, "Init"));
  EXPECT_THAT(hipdnn.GetVersion(), IsOkAndHolds(dnn::VersionInfo(4, 5, 6)));
}

TEST(HipDnnSupportTest, ForwardsNotifyStreamDestroyed) {
  auto fake = std::make_unique<FakeDnnSupport>();
  const FakeDnnSupport& miopen = *fake;
  HipDnnSupport hipdnn(/*parent=*/nullptr, std::move(fake));

  MockStream stream;
  EXPECT_CALL(stream, platform_specific_handle())
      .WillRepeatedly(Return(Stream::PlatformSpecificHandle()));
  hipdnn.NotifyStreamDestroyed(&stream);
  EXPECT_THAT(miopen.destroyed_streams, ElementsAre(&stream));
}

// DnnSupport::DoPrepareForCtcLoss is private, and HipDnnSupport forwards it
// by way of DnnSupport::PrepareForCtcLoss<ElementType>(), for each of the
// element types that dnn::ToDataType (data_type.h) gives a data type for.
template <typename ElementType>
class HipDnnSupportCtcLossTest : public ::testing::Test {};

using ElementTypes =
    ::testing::Types<tsl::float4_e2m1fn, tsl::float8_e3m4, tsl::float8_e4m3,
                     tsl::float8_e4m3fn, tsl::float8_e4m3fnuz, tsl::float8_e5m2,
                     tsl::float8_e5m2fnuz, tsl::float8_e8m0fnu, float, double,
                     Eigen::half, Eigen::bfloat16, int8_t, int32_t, int64_t,
                     std::complex<float>, std::complex<double>>;
TYPED_TEST_SUITE(HipDnnSupportCtcLossTest, ElementTypes);

TYPED_TEST(HipDnnSupportCtcLossTest, ForwardsPrepareForCtcLoss) {
  auto fake = std::make_unique<FakeDnnSupport>();
  const FakeDnnSupport& miopen = *fake;
  HipDnnSupport hipdnn(/*parent=*/nullptr, std::move(fake));

  MockStream stream;
  const dnn::RnnStateTensorDescriptor probs_desc;
  const dnn::RnnStateTensorDescriptor grads_desc;
  const std::vector<int> labels = {1, 2, 3};
  const std::vector<int> labels_lengths = {3};
  const std::vector<int> input_lengths = {5, 5};
  const EngineOptions engine_options;
  NoScratchAllocator scratch_allocator;
  DeviceAddress<uint8_t> scratch_memory;
  int ctc_loss_algo_id = 0;
  EXPECT_THAT(hipdnn.PrepareForCtcLoss(
                  &stream, probs_desc, DeviceAddress<TypeParam>(), grads_desc,
                  labels, labels_lengths, input_lengths, engine_options,
                  &scratch_allocator, &scratch_memory, &ctc_loss_algo_id),
              StatusIs(absl::StatusCode::kAborted, "DoPrepareForCtcLoss"));
  EXPECT_EQ(ctc_loss_algo_id, FakeDnnSupport::kCtcLossAlgoId);

  ASSERT_EQ(miopen.prepare_for_ctc_loss_calls.size(), 1);
  const FakeDnnSupport::PrepareForCtcLossCall& call =
      miopen.prepare_for_ctc_loss_calls.front();
  EXPECT_EQ(call.stream, &stream);
  EXPECT_EQ(call.element_type, dnn::ToDataType<TypeParam>::value);
  EXPECT_EQ(call.probs_desc, &probs_desc);
  EXPECT_EQ(call.grads_desc, &grads_desc);
  EXPECT_EQ(call.labels_data.data(), labels.data());
  EXPECT_EQ(call.labels_data.size(), labels.size());
  EXPECT_EQ(call.labels_lengths_data.data(), labels_lengths.data());
  EXPECT_EQ(call.labels_lengths_data.size(), labels_lengths.size());
  EXPECT_EQ(call.input_lengths_data.data(), input_lengths.data());
  EXPECT_EQ(call.input_lengths_data.size(), input_lengths.size());
  EXPECT_EQ(call.engine_options, &engine_options);
  EXPECT_EQ(call.scratch_allocator, &scratch_allocator);
  EXPECT_EQ(call.scratch_memory, &scratch_memory);
  EXPECT_EQ(call.ctc_loss_algo_id, &ctc_loss_algo_id);
}

}  // namespace
}  // namespace stream_executor::gpu
