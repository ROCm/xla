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

#ifndef XLA_STREAM_EXECUTOR_GPU_BLAS_LT_MATMUL_ALGORITHM_H_
#define XLA_STREAM_EXECUTOR_GPU_BLAS_LT_MATMUL_ALGORITHM_H_

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include "absl/status/statusor.h"
#include "xla/stream_executor/cuda/cublas_lt_matmul_algorithm.h"
#include "xla/stream_executor/gpu/blas_lt_matmul_algorithm.pb.h"

namespace stream_executor::gpu {

// ROCm-specific serializable description of a `BlasLtMatmulAlgorithm`: the
// index of a hipBLASLt solution in the loaded library plus an optional StreamK
// tile scheduling mode (`streamk_tile_scheduling_mode`).
struct HipblasLtMatmulAlgorithm {
  int32_t solution_index = 0;
  int32_t streamk_tile_scheduling_mode = 0;

  friend bool operator==(const HipblasLtMatmulAlgorithm&,
                         const HipblasLtMatmulAlgorithm&) = default;

  template <typename H>
  friend H AbslHashValue(H h, const HipblasLtMatmulAlgorithm& a) {
    return H::combine(std::move(h), a.solution_index,
                      a.streamk_tile_scheduling_mode);
  }
};

// Platform-agnostic, serializable representation of a BlasLt matmul algorithm
// (paired with the backend library version) for autotuning persistence and AOT
// compilation.
struct BlasLtMatmulAlgorithm {
  using Algorithm =
      std::variant<cuda::CublasLtMatmulAlgorithm, HipblasLtMatmulAlgorithm>;

  int64_t library_version = 0;
  Algorithm algorithm;

  friend bool operator==(const BlasLtMatmulAlgorithm&,
                         const BlasLtMatmulAlgorithm&) = default;

  // Returns std::nullopt if `proto` holds no algorithm this build knows: none
  // is set, or it is a kind added by a newer XLA. Callers then use the
  // heuristic algorithm index, or fail if
  // `xla_gpu_require_exact_blas_lt_algorithm` is set.
  static absl::StatusOr<std::optional<BlasLtMatmulAlgorithm>> FromProto(
      const BlasLtMatmulAlgorithmProto& proto);
  BlasLtMatmulAlgorithmProto ToProto() const;
};

}  // namespace stream_executor::gpu

#endif  // XLA_STREAM_EXECUTOR_GPU_BLAS_LT_MATMUL_ALGORITHM_H_
