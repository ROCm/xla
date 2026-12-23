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

// End-to-end tests of valid-prefix extents: each module is compiled and run
// with and without them and must produce the same bits.

#include "xla/service/gpu/valid_prefix_extent.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "xla/backends/gpu/ffi.h"
#include "xla/backends/gpu/tests/hlo_pjrt_gpu_test_base.h"
#include "xla/ffi/ffi.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/test.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream.h"
#include "xla/tests/literal_test_util.h"
#include "xla/tests/test_utils.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// The values of `skip_tail_fill` that the handler below was called with.
class HandlerCalls {
 public:
  void Record(bool skip_tail_fill) {
    absl::MutexLock lock(&mutex_);
    skip_tail_fill_.push_back(skip_tail_fill);
  }
  std::vector<bool> Take() {
    absl::MutexLock lock(&mutex_);
    return std::exchange(skip_tail_fill_, {});
  }

 private:
  absl::Mutex mutex_;
  std::vector<bool> skip_tail_fill_ ABSL_GUARDED_BY(mutex_);
};

HandlerCalls& GetHandlerCalls() {
  static auto* calls = new HandlerCalls;
  return *calls;
}

// Stand-in for a library routine over padded rows, such as a grouped GEMM:
// copies the rows of `data` below sum(sizes) to the result and zero-fills the
// rest of the result, unless `skip_tail_fill` says not to. It reads `data`
// only in the rows below sum(sizes). `skip_tail_fill` is an attribute that the
// handler declares; the library's lowering always passes false. `tag` and
// `scale` stand for the other attributes of a call, which must reach the
// handler unchanged when the compiler sets `skip_tail_fill`.
absl::Status CopyRowsBelowCount(se::Stream* stream, ffi::AnyBuffer data,
                                ffi::BufferR1<S32> sizes,
                                ffi::Result<ffi::AnyBuffer> result,
                                bool skip_tail_fill, int32_t tag, float scale) {
  if (tag != 7 || scale != 1.5f) {
    return absl::InvalidArgumentError("unexpected attribute values");
  }
  GetHandlerCalls().Record(skip_tail_fill);

  std::vector<int32_t> host_sizes(sizes.element_count());
  se::DeviceAddressBase sizes_memory = sizes.device_memory();
  ABSL_RETURN_IF_ERROR(
      stream->Memcpy(host_sizes.data(), sizes_memory, sizes_memory.size()));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  const int64_t rows = data.dimensions().front();
  const int64_t count = std::clamp<int64_t>(
      std::accumulate(host_sizes.begin(), host_sizes.end(), int64_t{0}), 0,
      rows);

  se::DeviceAddressBase source = data.device_memory();
  se::DeviceAddressBase destination = result->device_memory();
  const uint64_t live_bytes = source.size() / rows * count;
  if (live_bytes > 0) {
    se::DeviceAddressBase live = destination.GetByteSlice(0, live_bytes);
    ABSL_RETURN_IF_ERROR(
        stream->Memcpy(&live, source.GetByteSlice(0, live_bytes), live_bytes));
  }
  if (!skip_tail_fill && live_bytes < destination.size()) {
    se::DeviceAddressBase tail =
        destination.GetByteSlice(live_bytes, destination.size() - live_bytes);
    ABSL_RETURN_IF_ERROR(stream->Memset32(&tail, 0, tail.size()));
  }
  return absl::OkStatus();
}

XLA_FFI_DEFINE_HANDLER(kCopyRowsBelowCount, CopyRowsBelowCount,
                       ffi::Ffi::Bind()
                           .Ctx<ffi::Stream>()
                           .Arg<ffi::AnyBuffer>()
                           .Arg<ffi::BufferR1<S32>>()
                           .Ret<ffi::AnyBuffer>()
                           .Attr<bool>("skip_tail_fill")
                           .Attr<int32_t>("tag")
                           .Attr<float>("scale"));

XLA_FFI_REGISTER_HANDLER(ffi::GetXlaFfiApi(),
                         "__xla_test$$copy_rows_below_count", "gpu",
                         kCopyRowsBelowCount);

class ValidPrefixExtentTest : public HloPjRtGpuTestBase {
 protected:
  HloModuleConfig Config(bool enabled) {
    HloModuleConfig config = GetModuleConfigForTest();
    config.mutable_debug_options().set_xla_gpu_enable_valid_prefix_extent(
        enabled);
    return config;
  }

  // Returns the number of fusions that the compiler bounded in `hlo`.
  int CountBoundedFusions(absl::string_view hlo, bool enabled) {
    absl::StatusOr<std::unique_ptr<HloModule>> module =
        GetOptimizedModule(hlo, Config(enabled));
    EXPECT_TRUE(module.ok()) << module.status();
    if (!module.ok()) {
      return -1;
    }
    int bounded = 0;
    for (const HloComputation* computation :
         (*module)->MakeNonfusionComputations()) {
      for (const HloInstruction* instruction : computation->instructions()) {
        bounded += GetValidPrefixExtent(*instruction).has_value();
      }
    }
    return bounded;
  }

  absl::StatusOr<Literal> Run(absl::string_view hlo, bool enabled,
                              const std::vector<const Literal*>& arguments) {
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<VerifiedHloModule> module,
                          ParseAndReturnVerifiedModule(hlo, Config(enabled)));
    return Execute(std::move(module), arguments);
  }
};

// An activation, a library call that reads it below sum(sizes) and writes its
// result below sum(sizes), and a reader of that result under the mask.
constexpr absl::string_view kLibraryCallUnderMask = R"(
HloModule LibraryCallUnderMask

add_s32 {
  lhs = s32[] parameter(0)
  rhs = s32[] parameter(1)
  ROOT sum = s32[] add(lhs, rhs)
}

ENTRY main {
  x = f32[64,16] parameter(0)
  sizes = s32[4] parameter(1)
  zero_s32 = s32[] constant(0)
  n = s32[] reduce(sizes, zero_s32), dimensions={0}, to_apply=add_s32
  rows = s32[64,16] iota(), iota_dimension=0
  broadcast_n = s32[64,16] broadcast(n), dimensions={}
  is_live = pred[64,16] compare(rows, broadcast_n), direction=LT
  zero = f32[] constant(0)
  zeros = f32[64,16] broadcast(zero), dimensions={}
  act = f32[64,16] tanh(x)
  call = f32[64,16] custom-call(act, sizes),
    custom_call_target="__xla_test$$copy_rows_below_count",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:1",valid_prefix_fill="0:1:skip_tail_fill"},
    backend_config="{scale = 1.5 : f32, skip_tail_fill = false, tag = 7 : i32}"
  twice = f32[64,16] add(call, call)
  ROOT out = f32[64,16] select(is_live, twice, zeros)
}
)";

// The same call with its result returned to the caller, who sees every row.
constexpr absl::string_view kLibraryCallReturned = R"(
HloModule LibraryCallReturned

ENTRY main {
  x = f32[64,16] parameter(0)
  sizes = s32[4] parameter(1)
  act = f32[64,16] tanh(x)
  ROOT call = f32[64,16] custom-call(act, sizes),
    custom_call_target="__xla_test$$copy_rows_below_count",
    api_version=API_VERSION_TYPED_FFI,
    frontend_attributes={valid_prefix_reads="0:1",valid_prefix_fill="0:1:skip_tail_fill"},
    backend_config="{scale = 1.5 : f32, skip_tail_fill = false, tag = 7 : i32}"
}
)";

TEST_F(ValidPrefixExtentTest, LibraryCallBoundsItsOperandAndSkipsItsFill) {
  // The activation that the call reads.
  EXPECT_GE(CountBoundedFusions(kLibraryCallUnderMask, /*enabled=*/true), 1);
  EXPECT_EQ(CountBoundedFusions(kLibraryCallUnderMask, /*enabled=*/false), 0);

  Literal x = MakeFakeLiteral(ShapeUtil::MakeShape(F32, {64, 16})).value();
  for (const std::vector<int32_t>& group_sizes :
       {std::vector<int32_t>{3, 0, 10, 7}, std::vector<int32_t>{0, 0, 0, 0},
        std::vector<int32_t>{16, 16, 16, 16}}) {
    Literal sizes = LiteralUtil::CreateR1<int32_t>(group_sizes);
    GetHandlerCalls().Take();
    ASSERT_OK_AND_ASSIGN(Literal unbounded,
                         Run(kLibraryCallUnderMask, false, {&x, &sizes}));
    // Without the pass the handler is called as the library lowered it.
    EXPECT_EQ(GetHandlerCalls().Take(), std::vector<bool>{false});
    ASSERT_OK_AND_ASSIGN(Literal bounded,
                         Run(kLibraryCallUnderMask, true, {&x, &sizes}));
    // With it the handler is told that nobody reads the rows it would fill.
    EXPECT_EQ(GetHandlerCalls().Take(), std::vector<bool>{true});
    EXPECT_TRUE(LiteralTestUtil::Equal(unbounded, bounded));
  }
}

TEST_F(ValidPrefixExtentTest, LibraryCallKeepsItsFillWhenTheResultIsReturned) {
  Literal x = MakeFakeLiteral(ShapeUtil::MakeShape(F32, {64, 16})).value();
  Literal sizes = LiteralUtil::CreateR1<int32_t>({3, 0, 10, 7});
  GetHandlerCalls().Take();
  ASSERT_OK_AND_ASSIGN(Literal unbounded,
                       Run(kLibraryCallReturned, false, {&x, &sizes}));
  ASSERT_OK_AND_ASSIGN(Literal bounded,
                       Run(kLibraryCallReturned, true, {&x, &sizes}));
  EXPECT_EQ(GetHandlerCalls().Take(), (std::vector<bool>{false, false}));
  EXPECT_TRUE(LiteralTestUtil::Equal(unbounded, bounded));
  // The rows at or past the count hold the handler's fill.
  for (int64_t row = 20; row < 64; ++row) {
    for (int64_t column = 0; column < 16; ++column) {
      ASSERT_EQ(bounded.Get<float>({row, column}), 0.0f);
    }
  }
}

}  // namespace
}  // namespace xla::gpu
