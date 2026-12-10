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

#ifndef XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FLY_IR_TEST_BASE_H_
#define XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FLY_IR_TEST_BASE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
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
#include "xla/backends/gpu/codegen/flydsl/fly_ir_compiler.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/kernel.h"
#include "xla/stream_executor/kernel_spec.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla::gpu {

// Device memory holding an array of `T`, freed with the object.
template <typename T>
class DeviceArray {
 public:
  DeviceArray(stream_executor::StreamExecutor* executor, size_t size)
      : executor_(executor),
        size_(size),
        address_(executor->AllocateArray<T>(size)) {}
  ~DeviceArray() { executor_->Deallocate(&address_); }

  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  const stream_executor::DeviceAddress<T>& address() const { return address_; }

  absl::Status CopyFromHost(stream_executor::Stream* stream,
                            const std::vector<T>& host) {
    return stream->Memcpy(&address_, host.data(), size_ * sizeof(T));
  }

  absl::StatusOr<std::vector<T>> CopyToHost(
      stream_executor::Stream* stream) const {
    std::vector<T> host(size_);
    ABSL_RETURN_IF_ERROR(
        stream->Memcpy(host.data(), address_, size_ * sizeof(T)));
    return host;
  }

 private:
  stream_executor::StreamExecutor* executor_;
  size_t size_;
  stream_executor::DeviceAddress<T> address_;
};

// Base of tests that compile Fly IR and run the kernels on the first AMD GPU.
class FlyIrDeviceTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(
        stream_executor::Platform * platform,
        stream_executor::PlatformManager::PlatformWithName("ROCM"));
    ASSERT_OK_AND_ASSIGN(executor_, platform->ExecutorForDevice(0));
    ASSERT_OK_AND_ASSIGN(stream_, executor_->CreateStream());
    rocm_cc_ = executor_->GetDeviceDescription().rocm_compute_capability();

    mlir::DialectRegistry registry;
    RegisterFlyDslDialects(registry);
    context_.appendDialectRegistry(registry);
  }

  // Parses `kernels`, the text of one or more `gpu.func`, into a module whose
  // `gpu.module` targets `target_cc`.
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> ParseKernels(
      absl::string_view kernels,
      const stream_executor::RocmComputeCapability& target_cc) {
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
    return module;
  }

  // Loads `kernel_name` of `binary` through the same loader that XLA's
  // kernel thunks use.
  absl::StatusOr<std::unique_ptr<stream_executor::Kernel>> LoadKernel(
      FlyDslBinary binary, const std::string& kernel_name, size_t arity) {
    // The executor identifies a loaded module by the address of its bytes,
    // so they stay alive as long as the test.
    hsaco_ =
        std::make_shared<const std::vector<uint8_t>>(std::move(binary.hsaco));
    return executor_->LoadKernel(
        stream_executor::KernelLoaderSpec::CreateSharedCudaCubinInMemorySpec(
            hsaco_, kernel_name, arity));
  }

  // FlyDSL's CDNA3 MFMA instructions exist on these chips.
  bool HasCdna3Mfma() const {
    return rocm_cc_.gfx_version() == "gfx942" ||
           rocm_cc_.gfx_version() == "gfx950";
  }

  stream_executor::StreamExecutor* executor_ = nullptr;
  std::unique_ptr<stream_executor::Stream> stream_;
  stream_executor::RocmComputeCapability rocm_cc_;
  mlir::MLIRContext context_;
  std::shared_ptr<const std::vector<uint8_t>> hsaco_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_FLYDSL_FLY_IR_TEST_BASE_H_
