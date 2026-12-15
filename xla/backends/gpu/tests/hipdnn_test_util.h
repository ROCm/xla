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

#ifndef XLA_BACKENDS_GPU_TESTS_HIPDNN_TEST_UTIL_H_
#define XLA_BACKENDS_GPU_TESTS_HIPDNN_TEST_UTIL_H_

#include <optional>
#include <string>

#include "absl/strings/string_view.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

// Returns the hipDNN backend of the first device of the platform a GPU test
// runs on, or nullptr if the platform is not ROCm or has no hipDNN. This is
// the object the compiler and the runtime of that device use, so its counters
// tell a test whether hipDNN did the work.
stream_executor::gpu::HipDnn* HipDnnForTest(
    stream_executor::Platform::Id platform_id);

// Returns why `hipdnn` cannot run graphs of the provider whose engine plugin
// has `provider_plugin` in its file name ("miopen" for convolutions,
// "hip_kernel_provider" for attention and layer norm), or nullopt if it can.
// `hipdnn` may be null.
std::optional<std::string> HipDnnUnavailableReason(
    stream_executor::gpu::HipDnn* hipdnn, absl::string_view provider_plugin);

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_TESTS_HIPDNN_TEST_UTIL_H_
