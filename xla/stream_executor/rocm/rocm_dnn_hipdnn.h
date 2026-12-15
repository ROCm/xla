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

#ifndef XLA_STREAM_EXECUTOR_ROCM_ROCM_DNN_HIPDNN_H_
#define XLA_STREAM_EXECUTOR_ROCM_ROCM_DNN_HIPDNN_H_

// Access to the hipDNN backend that the ROCm DNN support (rocm_dnn.h) owns,
// for code that must not include ROCm headers, such as the compiler.

#include "absl/status/statusor.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/stream_executor/stream_executor.h"

namespace stream_executor {
namespace gpu {

// Returns the hipDNN Graph API backend of `executor`, which must be a ROCm
// executor. The backend is created on first use and lives as long as the
// executor's DNN support; hipDNN itself is not loaded until the backend is
// used. Fails if XLA was built without hipDNN support.
absl::StatusOr<HipDnn*> GetHipDnn(StreamExecutor* executor);

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_ROCM_DNN_HIPDNN_H_
