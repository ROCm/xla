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

#include "absl/status/statusor.h"
#include "xla/backends/gpu/tests/hipdnn_test_util.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/rocm_dnn_hipdnn.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/stream_executor/rocm/rocm_platform_id.h"
#include "xla/stream_executor/stream_executor.h"

namespace xla {
namespace gpu {

stream_executor::gpu::HipDnn* HipDnnForTest(
    stream_executor::Platform::Id platform_id) {
  if (platform_id != stream_executor::rocm::kROCmPlatformId) {
    return nullptr;
  }
  absl::StatusOr<stream_executor::Platform*> platform =
      stream_executor::PlatformManager::PlatformWithId(platform_id);
  if (!platform.ok()) {
    return nullptr;
  }
  absl::StatusOr<stream_executor::StreamExecutor*> executor =
      (*platform)->ExecutorForDevice(0);
  if (!executor.ok()) {
    return nullptr;
  }
  absl::StatusOr<stream_executor::gpu::HipDnn*> hipdnn =
      stream_executor::gpu::GetHipDnn(*executor);
  return hipdnn.ok() ? *hipdnn : nullptr;
}

}  // namespace gpu
}  // namespace xla
