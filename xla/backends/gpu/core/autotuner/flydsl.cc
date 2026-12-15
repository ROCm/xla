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

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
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
// one product: 4 * 4 * 5 tilings where the smallest tile is 32x32 and takes 4
// of K, each with up to three load paths, and the few tilings more of
// OutputTiles(). It is not a limit of the lowering: larger tiles compile and
// compute the product too. Where they were tried (f32 on an MI355X), tiles of K
// of 128 were the fastest on no product from 512x1024x512 to 2048x1024x2048.
// Tiles of the output of 256 are the fastest once the output is larger than
// about 2048x2048, which then needs fewer blocks than the device has SIMDs.
constexpr int64_t kMaxOutputTileSize = 256;
constexpr int64_t kMaxKTileSize = 64;

// The matrix product C[M,N] = A * B over K that a fusion computes, and what
// its tiles have to be a multiple of on the device.
struct Gemm {
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  FlyGemmTileUnit unit;
};

// Returns the product that `instr` computes if it is one that may be offered
// to FlyDSL on `device_info`: a fusion made for the Triton GEMM emitter with
// one dot of f32 matrices, whose result has the shape of the dot's, on a chip
// that the lowering to Fly IR has a rule for.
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

  // The tiling is of the output of the fusion, and the kernel multiplies
  // tiles of the product. They are the same tiles if the output has the shape
  // of the product, which it has where the fusion computes it from the
  // product element by element.
  const HloInstruction* dot = nullptr;
  for (const HloInstruction* fused : instr.fused_instructions()) {
    if (fused->opcode() != HloOpcode::kDot) {
      continue;
    }
    if (dot != nullptr) {
      return std::nullopt;
    }
    dot = fused;
  }
  const HloInstruction* root = instr.fused_expression_root();
  if (dot == nullptr || dot->shape().element_type() != F32 ||
      dot->operand(0)->shape().element_type() != F32 ||
      dot->operand(1)->shape().element_type() != F32 ||
      !root->shape().IsArray() || root->shape().element_type() != F32 ||
      root->shape().dimensions() != dot->shape().dimensions()) {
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
// two, up to `max_tile_size` and to the dimension. Along M and N,
// OutputTiles() may add others.
//
// A tile size need not divide the dimension. Along M and N the lowering moves
// a tile that sticks out of its matrix back inside, which it can do unless
// the tile is larger than the dimension. Along K it multiplies what is left
// after the whole tiles on its own. The sizes that it would refuse are left
// out here only to save asking; the lowering has the say on all the others.
std::vector<int64_t> TileSizes(int64_t size, int64_t unit,
                               int64_t max_tile_size) {
  std::vector<int64_t> tile_sizes;
  for (int64_t tile_size = unit; tile_size <= std::min(size, max_tile_size);
       tile_size *= 2) {
    tile_sizes.push_back(tile_size);
  }
  return tile_sizes;
}

// The tiles of K to try for `gemm`. A K that is smaller than the unit, which
// no tile fits in, gets the unit: the lowering takes a tile along K that is
// larger than K, and multiplies the part of it that exists.
std::vector<int64_t> KTileSizes(const Gemm& gemm) {
  std::vector<int64_t> tile_sizes =
      TileSizes(gemm.k, gemm.unit.k, kMaxKTileSize);
  if (tile_sizes.empty()) {
    tile_sizes.push_back(gemm.unit.k);
  }
  return tile_sizes;
}

// A tile of the output.
struct OutputTile {
  int64_t m = 0;
  int64_t n = 0;

  int64_t area() const { return m * n; }
};

// The tiles of the output to try for `gemm` on a device with `compute_units`:
// the ones of TileSizes() along M and along N, and after them the tiles that
// fit the device more closely than any of those, if there are such.
//
// A block runs on one compute unit. As long as there are no more blocks than
// compute units, every block has a compute unit to itself, and the kernel
// takes about as long as one block does, which grows with the area of its
// tile. More blocks than that share compute units and take turns. So the
// fastest tile is about the smallest one whose blocks are no more than the
// compute units, and for some outputs no tile of powers of two is near it:
// 1056x1056 on 256 compute units takes 153 blocks of 64x128, which leaves 40%
// of the compute units idle, or 297 of 32x128, which is too many. It takes
// 231 blocks of 160x32 (f32 on an MI355X: 33.8 us where the fastest tile of
// powers of two takes 37.3).
//
// The tiles that are added are the ones of the smallest area among all tiles
// of multiples of the unit whose blocks are no more than the compute units,
// if that area is smaller than that of every such tile of powers of two.
// There are none for an output that tiles of powers of two fit, 1024x1024 for
// example, nor for one of fewer tiles than the device has compute units.
std::vector<OutputTile> OutputTiles(const Gemm& gemm, int64_t compute_units) {
  std::vector<OutputTile> tiles;
  for (int64_t tile_m : TileSizes(gemm.m, gemm.unit.m, kMaxOutputTileSize)) {
    for (int64_t tile_n : TileSizes(gemm.n, gemm.unit.n, kMaxOutputTileSize)) {
      tiles.push_back({tile_m, tile_n});
    }
  }

  // A tile that sticks out of the output is moved back inside, so the last
  // tile along a dimension counts as a whole one.
  auto fits_compute_units = [&](const OutputTile& tile) {
    const int64_t blocks =
        ((gemm.m + tile.m - 1) / tile.m) * ((gemm.n + tile.n - 1) / tile.n);
    return blocks <= compute_units;
  };
  int64_t smallest_area = std::numeric_limits<int64_t>::max();
  for (const OutputTile& tile : tiles) {
    if (fits_compute_units(tile)) {
      smallest_area = std::min(smallest_area, tile.area());
    }
  }
  std::vector<OutputTile> closer;
  for (int64_t tile_m = gemm.unit.m;
       tile_m <= std::min(gemm.m, kMaxOutputTileSize); tile_m += gemm.unit.m) {
    for (int64_t tile_n = gemm.unit.n;
         tile_n <= std::min(gemm.n, kMaxOutputTileSize);
         tile_n += gemm.unit.n) {
      const OutputTile tile = {tile_m, tile_n};
      if (!fits_compute_units(tile) || tile.area() >= smallest_area) {
        continue;
      }
      if (!closer.empty() && tile.area() < closer.front().area()) {
        closer.clear();
      }
      if (closer.empty() || tile.area() == closer.front().area()) {
        closer.push_back(tile);
      }
    }
  }
  tiles.insert(tiles.end(), closer.begin(), closer.end());
  return tiles;
}

// The ways to load the tiles that are offered for every tiling. The lowering
// refuses the ones through shared memory for a tiling that it cannot stage,
// so a tiling comes with one to three kernels.
constexpr FlyDslGemmConfig::LoadPath kLoadPaths[] = {
    FlyDslGemmConfig::LOAD_PATH_DIRECT,
    FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY,
    FlyDslGemmConfig::LOAD_PATH_SHARED_MEMORY_INTERLEAVED,
};

std::string ToString(const FlyDslGemmConfig& tiling) {
  return absl::StrCat("tile_m=", tiling.tile_m(), " tile_n=", tiling.tile_n(),
                      " tile_k=", tiling.tile_k(), " load_path=",
                      FlyDslGemmConfig::LoadPath_Name(tiling.load_path()));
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
          ToBlockLevelFusionConfig(tiling)),
      tiling.load_path());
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

  // Most fusions that the lowering refuses, it refuses for what is in them,
  // which no tiling changes. So it is asked once before it is asked about
  // every kernel: about the smallest tiles with the direct load path, which
  // is the kernel that it takes whenever it takes any. Its tiles fit every
  // product that a larger tile fits, and the direct load path needs nothing
  // of them.
  {
    FlyDslGemmConfig smallest;
    smallest.set_tile_m(gemm->unit.m);
    smallest.set_tile_n(gemm->unit.n);
    smallest.set_tile_k(KTileSizes(*gemm).front());
    smallest.set_load_path(FlyDslGemmConfig::LOAD_PATH_DIRECT);
    if (absl::Status status =
            CanLower(*mlir_context_pool_, device_info, fusion, smallest);
        !status.ok()) {
      VLOG(2) << "FlyDSL is not offered " << instr.name() << ": " << status;
      return configs;
    }
  }

  for (const OutputTile& tile : OutputTiles(*gemm, device_info.core_count())) {
    for (int64_t tile_k : KTileSizes(*gemm)) {
      for (FlyDslGemmConfig::LoadPath load_path : kLoadPaths) {
        auto config = std::make_unique<BackendConfig>();
        FlyDslGemmConfig& tiling = *config->mutable_flydsl_gemm();
        tiling.set_tile_m(tile.m);
        tiling.set_tile_n(tile.n);
        tiling.set_tile_k(tile_k);
        tiling.set_load_path(load_path);
        // A fusion that the lowering does not take is not an error: it is
        // left to the other backends.
        if (absl::Status status =
                CanLower(*mlir_context_pool_, device_info, fusion, tiling);
            !status.ok()) {
          VLOG(2) << "FlyDSL is not offered " << instr.name()
                  << " with the kernel {" << ToString(tiling)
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
        "FlyDslBackend cannot apply the kernel {", ToString(tiling), "} to ",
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
  *backend_config.mutable_flydsl_gemm_config() = tiling;
  ABSL_RETURN_IF_ERROR(instr.set_backend_config(std::move(gpu_config)));
  instr.set_fusion_kind(HloInstruction::FusionKind::kCustom);
  return absl::OkStatus();
}

}  // namespace gpu
}  // namespace xla
