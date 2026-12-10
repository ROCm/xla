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

#include "xla/backends/gpu/codegen/flydsl/fly_ir_compiler.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/backends/gpu/codegen/flydsl/compilation_pipeline.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_args.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/types.h"

namespace xla::gpu {
namespace {

namespace se = ::stream_executor;

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

// c[i] = a[i] + b[i], with i = block * 64 + thread. The block size is a
// constant of the kernel: reading it at run time (gpu.block_dim) lowers to a
// call into the ROCm device library, which nothing links in here.
constexpr absl::string_view kAddKernel = R"(
    gpu.func @add_f32(%a: !fly.ptr<f32, global>, %b: !fly.ptr<f32, global>,
                      %c: !fly.ptr<f32, global>) kernel {
      %thread = gpu.thread_id x
      %block = gpu.block_id x
      %block_size = arith.constant 64 : index
      %block_start = arith.muli %block, %block_size : index
      %index = arith.addi %block_start, %thread : index
      %i = arith.index_cast %index : index to i32
      %offset = fly.make_int_tuple(%i) : (i32) -> !fly.int_tuple<?>
      %a_i = fly.add_offset(%a, %offset) : (!fly.ptr<f32, global>, !fly.int_tuple<?>) -> !fly.ptr<f32, global>
      %b_i = fly.add_offset(%b, %offset) : (!fly.ptr<f32, global>, !fly.int_tuple<?>) -> !fly.ptr<f32, global>
      %c_i = fly.add_offset(%c, %offset) : (!fly.ptr<f32, global>, !fly.int_tuple<?>) -> !fly.ptr<f32, global>
      %lhs = fly.ptr.load(%a_i) : (!fly.ptr<f32, global>) -> f32
      %rhs = fly.ptr.load(%b_i) : (!fly.ptr<f32, global>) -> f32
      %sum = arith.addf %lhs, %rhs : f32
      fly.ptr.store(%sum, %c_i) : (f32, !fly.ptr<f32, global>) -> ()
      gpu.return
    }
)";

// One 16x16 matrix product, C = A * B, with a single MFMA instruction
// (v_mfma_f32_16x16x16_f16: f16 inputs, f32 result). It is run by one wave of
// 64 threads. Each thread holds four elements of each matrix in registers,
// which it loads from and stores to its own four consecutive elements of the
// buffers.
constexpr absl::string_view kMfmaKernel = R"(
    gpu.func @mfma_16x16(%a: !fly.ptr<f16, global>, %b: !fly.ptr<f16, global>,
                         %c: !fly.ptr<f32, global>) kernel {
      %thread = gpu.thread_id x
      %lane = arith.index_cast %thread : index to i32
      %four = arith.constant 4 : i32
      %first = arith.muli %lane, %four : i32
      %offset = fly.make_int_tuple(%first) : (i32) -> !fly.int_tuple<?>
      %a_lane = fly.add_offset(%a, %offset) : (!fly.ptr<f16, global>, !fly.int_tuple<?>) -> !fly.ptr<f16, global>
      %b_lane = fly.add_offset(%b, %offset) : (!fly.ptr<f16, global>, !fly.int_tuple<?>) -> !fly.ptr<f16, global>
      %c_lane = fly.add_offset(%c, %offset) : (!fly.ptr<f32, global>, !fly.int_tuple<?>) -> !fly.ptr<f32, global>
      %a_value = fly.ptr.load(%a_lane) : (!fly.ptr<f16, global>) -> vector<4xf16>
      %b_value = fly.ptr.load(%b_lane) : (!fly.ptr<f16, global>) -> vector<4xf16>
      %zero = arith.constant dense<0.000000e+00> : vector<4xf32>

      %shape4 = fly.make_int_tuple() : () -> !fly.int_tuple<4>
      %stride1 = fly.make_int_tuple() : () -> !fly.int_tuple<1>
      %vec4 = fly.make_layout(%shape4, %stride1) : (!fly.int_tuple<4>, !fly.int_tuple<1>) -> !fly.layout<4:1>
      %acc_shape = fly.make_int_tuple() : () -> !fly.int_tuple<(4,1)>
      %acc_stride = fly.make_int_tuple() : () -> !fly.int_tuple<(1,0)>
      %acc_layout = fly.make_layout(%acc_shape, %acc_stride) : (!fly.int_tuple<(4,1)>, !fly.int_tuple<(1,0)>) -> !fly.layout<(4,1):(1,0)>

      %a_reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f16, register>
      %b_reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f16, register>
      %acc_reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f32, register>
      fly.ptr.store(%a_value, %a_reg) : (vector<4xf16>, !fly.ptr<f16, register>) -> ()
      fly.ptr.store(%b_value, %b_reg) : (vector<4xf16>, !fly.ptr<f16, register>) -> ()
      fly.ptr.store(%zero, %acc_reg) : (vector<4xf32>, !fly.ptr<f32, register>) -> ()

      %a_view = fly.make_view(%a_reg, %vec4) : (!fly.ptr<f16, register>, !fly.layout<4:1>) -> !fly.memref<f16, register, 4:1>
      %b_view = fly.make_view(%b_reg, %vec4) : (!fly.ptr<f16, register>, !fly.layout<4:1>) -> !fly.memref<f16, register, 4:1>
      %acc_view = fly.make_view(%acc_reg, %acc_layout) : (!fly.ptr<f32, register>, !fly.layout<(4,1):(1,0)>) -> !fly.memref<f32, register, (4,1):(1,0)>
      %atom = fly.make_mma_atom : !fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>
      fly.mma_atom_call(%atom, %acc_view, %a_view, %b_view, %acc_view) : (!fly.mma_atom<!fly_rocdl.cdna3.mfma<16x16x16, (f16, f16) -> f32>>, !fly.memref<f32, register, (4,1):(1,0)>, !fly.memref<f16, register, 4:1>, !fly.memref<f16, register, 4:1>, !fly.memref<f32, register, (4,1):(1,0)>) -> ()

      %c_value = fly.ptr.load(%acc_reg) : (!fly.ptr<f32, register>) -> vector<4xf32>
      fly.ptr.store(%c_value, %c_lane) : (vector<4xf32>, !fly.ptr<f32, global>) -> ()
      gpu.return
    }
)";

// Reads eight elements of a register allocation that holds four, which
// FlyDSL's fly-promote-regmem-to-vectorssa pass rejects.
constexpr absl::string_view kInvalidKernel = R"(
    gpu.func @out_of_bounds(%out: !fly.ptr<f32, global>) kernel {
      %two = fly.static : !fly.int_tuple<2>
      %reg = fly.make_ptr() {dictAttrs = {allocSize = 4 : i64}} : () -> !fly.ptr<f32, register>
      %slot = fly.add_offset(%reg, %two) : (!fly.ptr<f32, register>, !fly.int_tuple<2>) -> !fly.ptr<f32, register>
      %value = fly.ptr.load(%slot) : (!fly.ptr<f32, register>) -> vector<4xf32>
      fly.ptr.store(%value, %out) : (vector<4xf32>, !fly.ptr<f32, global>) -> ()
      gpu.return
    }
)";

// Device memory holding an array of `T`, freed with the object.
template <typename T>
class DeviceArray {
 public:
  DeviceArray(se::StreamExecutor* executor, size_t size)
      : executor_(executor),
        size_(size),
        address_(executor->AllocateArray<T>(size)) {}
  ~DeviceArray() { executor_->Deallocate(&address_); }

  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  const se::DeviceAddress<T>& address() const { return address_; }

  absl::Status CopyFromHost(se::Stream* stream, const std::vector<T>& host) {
    return stream->Memcpy(&address_, host.data(), size_ * sizeof(T));
  }

  absl::StatusOr<std::vector<T>> CopyToHost(se::Stream* stream) const {
    std::vector<T> host(size_);
    ABSL_RETURN_IF_ERROR(
        stream->Memcpy(host.data(), address_, size_ * sizeof(T)));
    return host;
  }

 private:
  se::StreamExecutor* executor_;
  size_t size_;
  se::DeviceAddress<T> address_;
};

class FlyIrCompilerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(se::Platform * platform,
                         se::PlatformManager::PlatformWithName("ROCM"));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    rocm_cc_ = executor_->GetDeviceDescription().rocm_compute_capability();

    mlir::DialectRegistry registry;
    RegisterFlyDslDialects(registry);
    context_.appendDialectRegistry(registry);
  }

  // Wraps `kernels` into a module that targets `target_cc` and compiles it
  // for the device.
  absl::StatusOr<FlyDslBinary> Compile(
      absl::string_view kernels, const se::RocmComputeCapability& target_cc) {
    ABSL_ASSIGN_OR_RETURN(mlir::ROCDL::ROCDLTargetAttr target,
                          GetFlyDslTarget(&context_, target_cc));
    std::string target_text;
    llvm::raw_string_ostream target_stream(target_text);
    mlir::Attribute(target).print(target_stream);

    const std::string module_text = absl::StrCat(
        "module attributes {gpu.container_module} {\n",
        "  gpu.module @kernels [", target_text, "] {", kernels, "  }\n}\n");
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::parseSourceString<mlir::ModuleOp>(module_text,
                                                mlir::ParserConfig(&context_));
    if (!module) {
      return absl::InvalidArgumentError("The test module does not parse");
    }
    return CompileFlyIr(*module, rocm_cc_);
  }

  absl::StatusOr<FlyDslBinary> Compile(absl::string_view kernels) {
    return Compile(kernels, rocm_cc_);
  }

  // Loads `kernel_name` of `binary` through the same loader that XLA's
  // kernel thunks use.
  absl::StatusOr<std::unique_ptr<se::Kernel>> LoadKernel(
      FlyDslBinary binary, const std::string& kernel_name, size_t arity) {
    // The executor identifies a loaded module by the address of its bytes,
    // so they stay alive as long as the test.
    hsaco_ = std::make_shared<const std::vector<uint8_t>>(
        std::move(binary.hsaco));
    return executor_->LoadKernel(
        se::KernelLoaderSpec::CreateSharedCudaCubinInMemorySpec(
            hsaco_, kernel_name, arity));
  }

  bool HasCdna3Mfma() const {
    return rocm_cc_.gfx_version() == "gfx942" ||
           rocm_cc_.gfx_version() == "gfx950";
  }

  se::StreamExecutor* executor_ = nullptr;
  std::unique_ptr<se::Stream> stream_;
  se::RocmComputeCapability rocm_cc_;
  mlir::MLIRContext context_;
  std::shared_ptr<const std::vector<uint8_t>> hsaco_;
};

TEST_F(FlyIrCompilerTest, TargetNamesTheChipInItsTriple) {
  struct Case {
    std::string gfx_version;
    std::string triple;
  };
  for (const Case& test_case : std::vector<Case>{
           {"gfx950", "amdgpu9.50-amd-amdhsa"},
           {"gfx90a", "amdgpu9.0a-amd-amdhsa"},
           {"gfx1250-strict", "amdgpu12.50s-amd-amdhsa"},
           // The feature flags of the device's full name are not the chip.
           {"gfx942:sramecc+:xnack-", "amdgpu9.42-amd-amdhsa"},
       }) {
    SCOPED_TRACE(test_case.gfx_version);
    se::RocmComputeCapability rocm_cc(test_case.gfx_version);
    ASSERT_OK_AND_ASSIGN(mlir::ROCDL::ROCDLTargetAttr target,
                         GetFlyDslTarget(&context_, rocm_cc));
    EXPECT_EQ(target.getTriple().str(), test_case.triple);
    EXPECT_EQ(target.getChip().str(), rocm_cc.gfx_version());
  }

  EXPECT_THAT(GetFlyDslTarget(&context_, se::RocmComputeCapability("unknown")),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(FlyIrCompilerTest, ElementwiseKernelRunsOnDevice) {
  ASSERT_OK_AND_ASSIGN(FlyDslBinary binary, Compile(kAddKernel));
  EXPECT_THAT(binary.kernel_names, ElementsAre("add_f32"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<se::Kernel> kernel,
                       LoadKernel(std::move(binary), "add_f32", /*arity=*/3));

  constexpr int kBlocks = 4;
  constexpr int kThreads = 64;  // The block size the kernel was written for.
  constexpr int kSize = kBlocks * kThreads;
  std::vector<float> a_host(kSize), b_host(kSize), expected(kSize);
  for (int i = 0; i < kSize; ++i) {
    a_host[i] = static_cast<float>(i);
    b_host[i] = 1000.0f - 0.5f * static_cast<float>(i);
    expected[i] = a_host[i] + b_host[i];
  }

  DeviceArray<float> a(executor_, kSize), b(executor_, kSize),
      c(executor_, kSize);
  ASSERT_OK(a.CopyFromHost(stream_.get(), a_host));
  ASSERT_OK(b.CopyFromHost(stream_.get(), b_host));
  ASSERT_OK(c.CopyFromHost(stream_.get(), std::vector<float>(kSize, -1.0f)));

  std::vector<se::DeviceAddressBase> args = {a.address(), b.address(),
                                             c.address()};
  ASSERT_OK(kernel->Launch(se::ThreadDim(kThreads), se::BlockDim(kBlocks),
                           /*cluster_dims=*/std::nullopt, stream_.get(),
                           *se::PackKernelArgs(args, /*shmem_bytes=*/0)));
  ASSERT_OK(stream_->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(std::vector<float> c_host,
                       c.CopyToHost(stream_.get()));
  EXPECT_EQ(c_host, expected);
}

TEST_F(FlyIrCompilerTest, MfmaKernelMultipliesMatricesOnDevice) {
  if (!HasCdna3Mfma()) {
    GTEST_SKIP() << "The kernel uses FlyDSL's CDNA3 MFMA instruction, which "
                 << rocm_cc_.gfx_version() << " does not have";
  }
  ASSERT_OK_AND_ASSIGN(FlyDslBinary binary, Compile(kMfmaKernel));
  EXPECT_THAT(binary.kernel_names, ElementsAre("mfma_16x16"));
  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<se::Kernel> kernel,
      LoadKernel(std::move(binary), "mfma_16x16", /*arity=*/3));

  // Small integers, so every product and sum is exact in f16 and f32. Neither
  // matrix is symmetric, so a transposed operand gives another result.
  constexpr int kDim = 16;
  int a_matrix[kDim][kDim], b_matrix[kDim][kDim], c_matrix[kDim][kDim];
  for (int i = 0; i < kDim; ++i) {
    for (int j = 0; j < kDim; ++j) {
      a_matrix[i][j] = (3 * i + 5 * j) % 7 - 3;
      b_matrix[i][j] = (i + 3 * j) % 5 - 2;
    }
  }
  for (int i = 0; i < kDim; ++i) {
    for (int j = 0; j < kDim; ++j) {
      c_matrix[i][j] = 0;
      for (int k = 0; k < kDim; ++k) {
        c_matrix[i][j] += a_matrix[i][k] * b_matrix[k][j];
      }
    }
  }

  // Where v_mfma_f32_16x16x16_f16 expects each element: thread `lane` of the
  // wave holds, as its `element`-th value,
  //   A[lane % 16][4 * (lane / 16) + element],
  //   B[4 * (lane / 16) + element][lane % 16], and
  //   C[4 * (lane / 16) + element][lane % 16].
  constexpr int kLanes = 64;
  constexpr int kElements = 4;
  constexpr int kSize = kLanes * kElements;
  std::vector<half> a_host(kSize), b_host(kSize);
  std::vector<float> expected(kSize);
  for (int lane = 0; lane < kLanes; ++lane) {
    for (int element = 0; element < kElements; ++element) {
      const int index = lane * kElements + element;
      const int along_lanes = lane % kDim;
      const int along_elements = kElements * (lane / kDim) + element;
      a_host[index] =
          half(static_cast<float>(a_matrix[along_lanes][along_elements]));
      b_host[index] =
          half(static_cast<float>(b_matrix[along_elements][along_lanes]));
      expected[index] =
          static_cast<float>(c_matrix[along_elements][along_lanes]);
    }
  }

  DeviceArray<half> a(executor_, kSize), b(executor_, kSize);
  DeviceArray<float> c(executor_, kSize);
  ASSERT_OK(a.CopyFromHost(stream_.get(), a_host));
  ASSERT_OK(b.CopyFromHost(stream_.get(), b_host));
  ASSERT_OK(c.CopyFromHost(stream_.get(), std::vector<float>(kSize, -1.0f)));

  std::vector<se::DeviceAddressBase> args = {a.address(), b.address(),
                                             c.address()};
  ASSERT_OK(kernel->Launch(se::ThreadDim(kLanes), se::BlockDim(1),
                           /*cluster_dims=*/std::nullopt, stream_.get(),
                           *se::PackKernelArgs(args, /*shmem_bytes=*/0)));
  ASSERT_OK(stream_->BlockHostUntilDone());

  ASSERT_OK_AND_ASSIGN(std::vector<float> c_host,
                       c.CopyToHost(stream_.get()));
  EXPECT_EQ(c_host, expected);
}

TEST_F(FlyIrCompilerTest, ReturnsFlyDslDiagnosticsOnFailure) {
  EXPECT_THAT(Compile(kInvalidKernel),
              StatusIs(absl::StatusCode::kInternal,
                       HasSubstr("out-of-bounds register access")));
}

TEST_F(FlyIrCompilerTest, RejectsKernelsBuiltForAnotherChip) {
  const se::RocmComputeCapability other_cc(
      rocm_cc_.gfx_version() == "gfx942" ? "gfx950" : "gfx942");
  EXPECT_THAT(Compile(kAddKernel, other_cc),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr(other_cc.gfx_version())));
}

}  // namespace
}  // namespace xla::gpu
