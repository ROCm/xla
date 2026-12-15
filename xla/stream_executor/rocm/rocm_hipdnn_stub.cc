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

// The HipDnn interface for builds without hipDNN: either ROCm is not
// configured, or its toolkit does not ship a hipDNN frontend XLA can use.

#include <memory>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor {
namespace gpu {

bool IsHipDnnCompiledIn() { return false; }

absl::StatusOr<std::unique_ptr<HipDnn>> CreateHipDnn(StreamExecutor* executor) {
  return absl::UnimplementedError(
      "XLA was built without hipDNN support, so --xla_gpu_enable_hipdnn has "
      "no hipDNN to use. Rebuild XLA against a ROCm toolkit that ships the "
      "hipDNN frontend 0.6.0 or later (ROCm 10.3).");
}

}  // namespace gpu
}  // namespace stream_executor
