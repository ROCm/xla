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

#include "xla/backends/gpu/core/autotuner/flydsl.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "xla/backends/core/autotuner/codegen_backend.h"
#include "xla/backends/core/mlir_context_pool.h"
#include "xla/backends/gpu/codegen/flydsl/fusion_compiler.h"
#include "xla/backends/gpu/codegen/flydsl/transforms/passes.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/codegen/xtile/xtile_config.pb.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/service/matmul_indexing_utils.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {

namespace {

// The largest tiles that are offered: of the output, along M and along N, and
// of K. This bounds how many kernels the autotuner has to compile and time for
// one product: at most 3 * 3 * 4 where the smallest tile is 32x32 and takes 4
// of K. It is not a limit of the lowering: larger tiles compile and compute
// the product too, but none of them was the fastest where it was tried (f32
// 1024x1024x1024 on an MI355X, with tiles of the output up to 256 and of K up
// to 128).
constexpr int64_t kMaxOutputTileSize = 128;
constexpr int64_t kMaxKTileSize = 32;

// The matrix product C[M,N] = A * B over K that a fusion computes, and what
// its tiles have to be a multiple of on the device.
struct Gemm {
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  FlyGemmTileUnit unit;
};

// Returns the product that `instr` computes if it is one that may be offered
// to FlyDSL on `device_info`: a fusion made for the Triton GEMM emitter whose
// result is the dot itself, of f32 matrices, on a chip that the lowering to
// Fly IR has a rule for.
//
// This reads what choosing a tiling needs and nothing more. Whether the fusion
// can be lowered (for example what else is in it, or how the matrices are laid
// out) is the lowering's to say, see CanLowerFlyDslFusion().
std::optional<Gemm> MatchGemm(
    const HloInstruction& instr,
    const stream_executor::DeviceDescription& device_info) {
  if (instr.opcode() != HloOpcode::kFusion) {
    return std::nullopt;
  }
  absl::StatusOr<GpuBackendConfig> gpu_config =
      instr.backend_config<GpuBackendConfig>();
  if (!gpu_config.ok() ||
      gpu_config->fusion_backend_config().kind() != kTritonGemmFusionKind) {
    return std::nullopt;
  }

  // The tiling is of the output of the fusion, so that has to be C.
  const HloInstruction* dot = instr.fused_expression_root();
  if (dot->opcode() != HloOpcode::kDot || dot->shape().element_type() != F32 ||
      dot->operand(0)->shape().element_type() != F32 ||
      dot->operand(1)->shape().element_type() != F32) {
    return std::nullopt;
  }
  absl::StatusOr<std::array<DotOperandDims, 2>> dims =
      DotOperandDims::FromDot(dot);
  if (!dims.ok()) {
    return std::nullopt;
  }
  const DotOperandDims& lhs = (*dims)[0];
  const DotOperandDims& rhs = (*dims)[1];
  for (const DotOperandDims& operand : *dims) {
    if (operand.Rank(DotOperandDims::kBatch) != 0 ||
        operand.Rank(DotOperandDims::kNonContracting) != 1 ||
        operand.Rank(DotOperandDims::kContracting) != 1) {
      return std::nullopt;
    }
  }

  const stream_executor::RocmComputeCapability* rocm_cc =
      device_info.gpu_compute_capability().rocm_compute_capability();
  if (rocm_cc == nullptr) {
    return std::nullopt;
  }
  std::optional<FlyGemmTileUnit> unit = GetF32GemmTileUnit(*rocm_cc);
  if (!unit.has_value()) {
    return std::nullopt;
  }

  Gemm gemm;
  gemm.m = lhs.Sizes(DotOperandDims::kNonContracting)[0];
  gemm.n = rhs.Sizes(DotOperandDims::kNonContracting)[0];
  gemm.k = lhs.Sizes(DotOperandDims::kContracting)[0];
  gemm.unit = *unit;
  return gemm;
}

// The tile sizes to try for a dimension of `size`: `unit` times a power of
// two, up to `max_tile_size`.
//
// The lowering refuses a tile that sticks out of its matrix, and some tile
// does unless the tile size divides the dimension. Such sizes are left out
// here only to save asking; the lowering has the say on all the others.
std::vector<int64_t> TileSizes(int64_t size, int64_t unit,
                               int64_t max_tile_size) {
  std::vector<int64_t> tile_sizes;
  for (int64_t tile_size = unit; tile_size <= max_tile_size; tile_size *= 2) {
    if (size % tile_size == 0) {
      tile_sizes.push_back(tile_size);
    }
  }
  return tile_sizes;
}

std::string ToString(const FlyDslGemmConfig& tiling) {
  return absl::StrCat("tile_m=", tiling.tile_m(), " tile_n=", tiling.tile_n(),
                      " tile_k=", tiling.tile_k());
}

// How a FlyDSL fusion stores `tiling`. Only the fields that describe the
// tiling are set; the FlyDSL emitter reads no others.
xtile::BlockLevelFusionConfig ToBlockLevelFusionConfig(
    const FlyDslGemmConfig& tiling) {
  xtile::BlockLevelFusionConfig config;
  xtile::Tile* output_tile = config.add_output_tiles();
  output_tile->add_sizes(tiling.tile_m());
  output_tile->add_sizes(tiling.tile_n());
  config.add_sequential_tile_sizes(tiling.tile_k());
  return config;
}

// Asks the lowering whether it takes `fusion` with `tiling`.
absl::Status CanLower(MlirContextPool& mlir_context_pool,
                      const stream_executor::DeviceDescription& device_info,
                      const HloFusionInstruction& fusion,
                      const FlyDslGemmConfig& tiling) {
  if (tiling.tile_m() <= 0 || tiling.tile_n() <= 0 || tiling.tile_k() <= 0) {
    return absl::InvalidArgumentError("the tile sizes must be positive");
  }
  ABSL_ASSIGN_OR_RETURN(MlirContextPool::BorrowedObject mlir_context,
                        mlir_context_pool.GetOrCreate());
  // The same conversion as the emitter makes, so that it is asked about
  // exactly what it would compile.
  return CanLowerFlyDslFusion(
      *mlir_context->get(), device_info, fusion,
      xtile::BlockLevelParameters::FromBlockLevelFusionConfig(
          ToBlockLevelFusionConfig(tiling)));
}

}  // namespace

bool FlyDslBackend::IsSupported(const HloInstruction& instr) {
  return MatchGemm(instr, target_config().device_description).has_value();
}

absl::StatusOr<std::vector<std::unique_ptr<BackendConfig>>>
FlyDslBackend::GetSupportedConfigs(const HloInstruction& instr) {
  std::vector<std::unique_ptr<BackendConfig>> configs;
  const stream_executor::DeviceDescription& device_info =
      target_config().device_description;
  std::optional<Gemm> gemm = MatchGemm(instr, device_info);
  if (!gemm.has_value()) {
    return configs;
  }
  const HloFusionInstruction& fusion = *Cast<HloFusionInstruction>(&instr);

  for (int64_t tile_m : TileSizes(gemm->m, gemm->unit.m, kMaxOutputTileSize)) {
    for (int64_t tile_n :
         TileSizes(gemm->n, gemm->unit.n, kMaxOutputTileSize)) {
      for (int64_t tile_k : TileSizes(gemm->k, gemm->unit.k, kMaxKTileSize)) {
        auto config = std::make_unique<BackendConfig>();
        FlyDslGemmConfig& tiling = *config->mutable_flydsl_gemm();
        tiling.set_tile_m(tile_m);
        tiling.set_tile_n(tile_n);
        tiling.set_tile_k(tile_k);
        // A fusion that the lowering does not take is not an error: it is
        // left to the other backends.
        if (absl::Status status =
                CanLower(*mlir_context_pool_, device_info, fusion, tiling);
            !status.ok()) {
          VLOG(2) << "FlyDSL is not offered " << instr.name()
                  << " with the tiling {" << ToString(tiling)
                  << "}: " << status;
          continue;
        }
        configs.push_back(std::move(config));
      }
    }
  }
  return configs;
}

absl::Status FlyDslBackend::ApplyConfig(HloInstruction& instr,
                                        const BackendConfig& config) {
  if (!config.has_flydsl_gemm()) {
    return absl::InvalidArgumentError(
        "Expected FlyDslGemmConfig for FlyDslBackend.");
  }
  if (!IsSupported(instr)) {
    return absl::InvalidArgumentError(
        "FlyDslBackend does not support this instruction.");
  }
  // A config may also come from a cache or from a flag. Whatever its origin,
  // the fusion only changes kind if FlyDSL can generate its kernel, so that a
  // tiling it cannot take is reported here and not when the kernel is emitted.
  const FlyDslGemmConfig& tiling = config.flydsl_gemm();
  if (absl::Status status =
          CanLower(*mlir_context_pool_, target_config().device_description,
                   *Cast<HloFusionInstruction>(&instr), tiling);
      !status.ok()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "FlyDslBackend cannot apply the tiling {", ToString(tiling), "} to ",
        instr.name(), ": ", status.message()));
  }

  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                        instr.backend_config<GpuBackendConfig>());
  FusionBackendConfig& backend_config =
      *gpu_config.mutable_fusion_backend_config();
  backend_config.set_kind(kFlyDslFusionKind);
  backend_config.clear_triton_gemm_config();
  *backend_config.mutable_block_level_fusion_config() =
      ToBlockLevelFusionConfig(tiling);
  ABSL_RETURN_IF_ERROR(instr.set_backend_config(std::move(gpu_config)));
  instr.set_fusion_kind(HloInstruction::FusionKind::kCustom);
  return absl::OkStatus();
}

}  // namespace gpu
}  // namespace xla
