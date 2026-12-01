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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "origami/gemm.hpp"
#include "origami/hardware.hpp"
#include "origami/origami.hpp"
#include "origami/types.hpp"
#include "xla/backends/gpu/autotuner/triton/origami_cost_model.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/layout_util.h"
#include "xla/primitive_util.h"
#include "xla/service/gpu/matmul_utils.h"
#include "xla/shape.h"
#include "xla/stream_executor/device_description.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::origami::config_t;
using ::origami::data_type_t;
using ::origami::dim3_t;
using ::origami::hardware_t;
using ::origami::problem_t;
using ::origami::transpose_t;

// What Origami actually consumes: tile shape, MFMA size, occupancy and the
// wave group it derives from num_warps.
using OrigamiKey = std::tuple<int, int, int, int, int, int, int>;

OrigamiKey KeyOfOrigamiConfig(const config_t& c) {
  const auto& t = c.tensile();
  return {static_cast<int>(c.mt.m),
          static_cast<int>(c.mt.n),
          static_cast<int>(c.mt.k),
          static_cast<int>(c.mi.m),
          c.occupancy,
          t.wave_group_m,
          t.wave_group_n};
}

// Separates Origami's rank within a tie; well below any real estimate.
constexpr absl::Duration kRankEpsilon = absl::Nanoseconds(1);

struct MatrixInstruction {
  int64_t m;
  int64_t n;
  int64_t k;
};

// gfx950 inserts PADDING elements after every INTERVAL for 16-bit operands on
// the async-copy path (Triton's composePaddedLayoutForAsyncCopyCDNA4).
constexpr int64_t kGfx950PadInterval = 512;
constexpr int64_t kGfx950PadElems = 16;
constexpr int kMaxOccupancy = 8;

std::optional<data_type_t> ToOrigamiDtype(PrimitiveType type) {
  switch (type) {
    case F32:
      return data_type_t::Float;
    case BF16:
      return data_type_t::BFloat16;
    case F16:
      return data_type_t::Half;
    case F8E4M3FNUZ:
      return data_type_t::Float8_fnuz;
    case F8E5M2FNUZ:
      return data_type_t::BFloat8_fnuz;
    case F8E4M3FN:
      return data_type_t::Float8;
    case F8E5M2:
      return data_type_t::BFloat8;
    case S8:
      return data_type_t::Int8;
    case F4E2M1FN:
      return data_type_t::Float4;
    default:
      return std::nullopt;
  }
}

// mfma_size gives MI's M and N; K comes from this table.
std::optional<MatrixInstruction> GetMatrixInstruction(absl::string_view gfx,
                                                      int64_t operand_bits,
                                                      int64_t mfma_size) {
  const int64_t mn = mfma_size > 0 ? mfma_size : 16;
  std::optional<int64_t> k;
  if (gfx == "gfx950") {
    if (operand_bits == 32) k = 4;
    if (operand_bits == 16) k = 32;
    if (operand_bits <= 8) k = 128;
  } else if (gfx == "gfx942") {
    if (operand_bits == 32) k = 4;
    if (operand_bits == 16) k = 16;
    if (operand_bits == 8) k = 32;
  } else if (gfx == "gfx90a") {
    if (operand_bits == 32) k = 4;
    if (operand_bits == 16) k = 16;
  }
  if (!k.has_value()) return std::nullopt;
  return MatrixInstruction{mn, mn, *k};
}

// Triton's num_warps as a 2D wave group, split to follow the tile's aspect
// ratio the way Triton lays warps out. Origami reads it for SIMD occupancy
// and for sizing each wave's LDS reads; without it every config is modelled
// at the 2x2 default regardless of its num_warps.
//
// Capped at one MFMA tile per wave in each dimension: a wave cannot own less
// than an instruction, so warps past the cap are idle rather than useful, and
// tie with the largest group that fits. Uncapped, narrow tiles were given wave
// groups that measured far slower than Origami predicted.
std::pair<int, int> WaveGroup(int num_warps, const dim3_t& mt,
                              const MatrixInstruction& mi) {
  const int warps = num_warps > 0 ? num_warps : 4;
  const int max_m = std::max<int>(1, mt.m / mi.m);
  const int max_n = std::max<int>(1, mt.n / mi.n);
  std::pair<int, int> best{1, 1};
  double best_skew = std::numeric_limits<double>::max();
  for (int wg_m = 1; wg_m <= std::min(warps, max_m); wg_m *= 2) {
    const int wg_n = std::min(warps / wg_m, max_n);
    if (wg_n < 1) continue;
    const double m = static_cast<double>(mt.m) / wg_m;
    const double n = static_cast<double>(mt.n) / wg_n;
    const double skew = m > n ? m / n : n / m;
    if (skew < best_skew) {
      best_skew = skew;
      best = {wg_m, wg_n};
    }
  }
  return best;
}

int64_t PaddedElems(int64_t n) {
  return n + ((n - 1) / kGfx950PadInterval) * kGfx950PadElems;
}

// Triton's shared-memory allocation, which differs from Origami's raw-tile
// assumption.
int64_t TritonSharedMemoryBytes(const TritonGemmConfig& config,
                                int64_t lhs_bits, int64_t rhs_bits,
                                bool async_copy) {
  const int64_t a_bytes =
      CeilOfRatio<int64_t>(config.block_m * config.block_k * lhs_bits, 8);
  const int64_t b_bytes =
      CeilOfRatio<int64_t>(config.block_k * config.block_n * rhs_bits, 8);
  if (config.num_stages <= 1) return std::max(a_bytes, b_bytes);
  if (async_copy) {
    int64_t a_elems = config.num_stages * config.block_m * config.block_k;
    int64_t b_elems = config.num_stages * config.block_k * config.block_n;
    if (lhs_bits == 16) a_elems = PaddedElems(a_elems);
    if (rhs_bits == 16) b_elems = PaddedElems(b_elems);
    return CeilOfRatio<int64_t>(a_elems * lhs_bits, 8) +
           CeilOfRatio<int64_t>(b_elems * rhs_bits, 8);
  }
  return (config.num_stages - 1) * (a_bytes + b_bytes);
}

// Workgroups resident per CU, bounded by LDS alone. Origami has no view of
// Triton's allocation, so it cannot derive this itself.
int LdsOccupancy(int64_t lds_bytes, int64_t lds_capacity) {
  if (lds_bytes <= 0) return 1;
  return std::clamp<int>(lds_capacity / lds_bytes, 1, kMaxOccupancy);
}

// Tensile calls an operand transposed when its contracting dimension is
// minor-most. Row-major A[M,K] is T, row-major B[K,N] is N.
transpose_t ContractingIsMinor(const Shape& shape, int64_t contracting_dim) {
  if (!shape.has_layout() || shape.dimensions().size() < 2) {
    return transpose_t::N;
  }
  return shape.layout().minor_to_major(0) == contracting_dim ? transpose_t::T
                                                             : transpose_t::N;
}

struct DotShape {
  int64_t b, m, n, k;
  int64_t lhs_contracting, rhs_contracting;
  PrimitiveType lhs_type, rhs_type, out_type;
};

absl::StatusOr<DotShape> GetDotShape(const HloDotInstruction* dot) {
  const Shape& lhs = dot->operand(0)->shape();
  const Shape& rhs = dot->operand(1)->shape();
  const DotDimensionNumbers& dnums = dot->dot_dimension_numbers();

  if (dnums.lhs_contracting_dimensions_size() != 1 ||
      dnums.rhs_contracting_dimensions_size() != 1) {
    return absl::UnimplementedError("expected exactly one contracting dim");
  }
  DimensionVector lhs_nc = GetNonContractingDims(
      lhs.dimensions().size(), dnums.lhs_contracting_dimensions(),
      dnums.lhs_batch_dimensions());
  DimensionVector rhs_nc = GetNonContractingDims(
      rhs.dimensions().size(), dnums.rhs_contracting_dimensions(),
      dnums.rhs_batch_dimensions());
  if (lhs_nc.size() != 1 || rhs_nc.size() != 1) {
    return absl::UnimplementedError("expected exactly one non-contracting dim");
  }

  DotShape s;
  s.b = 1;
  for (int64_t d : dnums.lhs_batch_dimensions()) s.b *= lhs.dimensions(d);
  s.lhs_contracting = dnums.lhs_contracting_dimensions(0);
  s.rhs_contracting = dnums.rhs_contracting_dimensions(0);
  s.m = lhs.dimensions(lhs_nc[0]);
  s.n = rhs.dimensions(rhs_nc[0]);
  s.k = lhs.dimensions(s.lhs_contracting);
  s.lhs_type = lhs.element_type();
  s.rhs_type = rhs.element_type();
  s.out_type = dot->shape().element_type();
  return s;
}

}  // namespace

class OrigamiDotCostModel::Impl {
 public:
  Impl(hardware_t hardware, std::string gfx, int64_t shared_memory_limit,
       double clock_ghz)
      : hardware_(std::move(hardware)),
        gfx_(std::move(gfx)),
        shared_memory_limit_(shared_memory_limit),
        clock_ghz_(clock_ghz),
        async_copy_(gfx_ == "gfx950") {}

  // Downstream keys on absl::Duration alone, so rank_configs' tie-break order
  // is folded in as a nanosecond offset. Ties are the normal case: num_warps
  // and num_stages never reach the model.
  absl::StatusOr<absl::flat_hash_map<TritonGemmConfig, absl::Duration>>
  EstimateRunTimes(const HloDotInstruction* dot,
                   absl::Span<const TritonGemmConfig> configs) const {
    ABSL_ASSIGN_OR_RETURN(DotShape shape, GetDotShape(dot));
    ABSL_ASSIGN_OR_RETURN(problem_t problem, MakeProblem(dot, shape));

    const int64_t lhs_bits = primitive_util::BitWidth(shape.lhs_type);
    const int64_t rhs_bits = primitive_util::BitWidth(shape.rhs_type);
    const int64_t operand_bits = std::max(lhs_bits, rhs_bits);
    absl::flat_hash_map<OrigamiKey, config_t> by_key;
    std::vector<std::pair<TritonGemmConfig, OrigamiKey>> runnable;
    runnable.reserve(configs.size());
    for (const TritonGemmConfig& config : configs) {
      std::optional<config_t> c =
          MakeOrigamiConfig(config, lhs_bits, rhs_bits, operand_bits);
      if (!c.has_value()) continue;
      OrigamiKey key = KeyOfOrigamiConfig(*c);
      by_key.try_emplace(key, *c);
      runnable.push_back({config, key});
    }
    absl::flat_hash_map<TritonGemmConfig, absl::Duration> estimates;
    if (runnable.empty()) return estimates;

    std::vector<config_t> unique;
    unique.reserve(by_key.size());
    for (const auto& [key, c] : by_key) unique.push_back(c);
    // Origami signals errors by throwing; XLA does not use exceptions.
    std::vector<origami::prediction_result_t> ranked;
    try {
      ranked = origami::rank_configs(problem, hardware_, unique);
    } catch (const std::exception& e) {
      return absl::InternalError(
          absl::StrCat("Origami rank_configs failed: ", e.what()));
    }

    absl::flat_hash_map<OrigamiKey, absl::Duration> priced;
    priced.reserve(by_key.size());
    int64_t rank = 0;
    for (const origami::prediction_result_t& r : ranked) {
      if (!std::isfinite(r.latency) || r.latency <= 0.0 || r.latency > 1e300) {
        continue;
      }
      priced.emplace(
          KeyOfOrigamiConfig(r.config),
          absl::Nanoseconds(r.latency / clock_ghz_) + rank++ * kRankEpsilon);
    }

    // Origami's LDS check assumes single buffering, so it rejects large tiles
    // at num_stages=1 that Triton allocates as max(A, B) and can really run.
    int64_t recovered = 0;
    for (const auto& [key, c] : by_key) {
      if (priced.contains(key)) continue;
      const double cycles =
          origami::gemm::compute_total_latency(problem, hardware_, c);
      if (!std::isfinite(cycles) || cycles <= 0.0 || cycles > 1e300) continue;
      priced.emplace(key, absl::Nanoseconds(cycles / clock_ghz_) +
                              (rank + recovered++) * kRankEpsilon);
    }

    estimates.reserve(runnable.size());
    for (const auto& [config, key] : runnable) {
      auto it = priced.find(key);
      if (it != priced.end()) estimates.emplace(config, it->second);
    }
    VLOG(2) << "Origami priced " << priced.size() << " distinct inputs ("
            << recovered << " recovered) for " << configs.size() << " configs";
    return estimates;
  }

 private:
  absl::StatusOr<problem_t> MakeProblem(const HloDotInstruction* dot,
                                        const DotShape& shape) const {
    std::optional<data_type_t> lhs = ToOrigamiDtype(shape.lhs_type);
    std::optional<data_type_t> rhs = ToOrigamiDtype(shape.rhs_type);
    std::optional<data_type_t> out = ToOrigamiDtype(shape.out_type);
    if (!lhs.has_value() || !rhs.has_value() || !out.has_value()) {
      return absl::UnimplementedError(
          absl::StrCat("Origami does not model element types ",
                       PrimitiveType_Name(shape.lhs_type), "x",
                       PrimitiveType_Name(shape.rhs_type), "->",
                       PrimitiveType_Name(shape.out_type)));
    }

    problem_t problem;
    problem.size = dim3_t(shape.m, shape.n, shape.k);
    problem.batch = std::max<int64_t>(shape.b, 1);
    problem.a_transpose =
        ContractingIsMinor(dot->operand(0)->shape(), shape.lhs_contracting);
    problem.b_transpose =
        ContractingIsMinor(dot->operand(1)->shape(), shape.rhs_contracting);
    problem.a_dtype = *lhs;
    problem.b_dtype = *rhs;
    problem.c_dtype = *out;
    problem.d_dtype = *out;
    // The MFMA type follows the inputs, not the output.
    problem.mi_dtype = primitive_util::BitWidth(shape.lhs_type) <=
                               primitive_util::BitWidth(shape.rhs_type)
                           ? *lhs
                           : *rhs;
    problem.a_mx_block_size = 0;
    problem.b_mx_block_size = 0;
    problem.num_cus = 0;
    return problem;
  }

  std::optional<config_t> MakeOrigamiConfig(const TritonGemmConfig& config,
                                            int64_t lhs_bits, int64_t rhs_bits,
                                            int64_t operand_bits) const {
    if (config.block_m <= 0 || config.block_n <= 0 || config.block_k <= 0) {
      return std::nullopt;
    }
    const int64_t lds_bytes =
        TritonSharedMemoryBytes(config, lhs_bits, rhs_bits, async_copy_);
    if (lds_bytes > shared_memory_limit_) return std::nullopt;
    const int mfma_size = config.mfma_size > 0 ? config.mfma_size : 16;
    std::optional<MatrixInstruction> mi =
        GetMatrixInstruction(gfx_, operand_bits, mfma_size);
    if (!mi.has_value()) return std::nullopt;

    config_t c;
    // Tiles narrower than the MFMA are passed through: Origami ceil-divides mt
    // by mi, and rounding here would instead shrink the modelled grid, which
    // is derived from mt.
    c.mt = dim3_t(config.block_m, config.block_n, config.block_k);
    c.mi = dim3_t(mi->m, mi->n, mi->k);
    c.occupancy = LdsOccupancy(lds_bytes, shared_memory_limit_);
    c.stream_k = 0;
    c.grid_selection = origami::grid_selection_t::data_parallel;
    auto [wg_m, wg_n] = WaveGroup(config.num_warps, c.mt, *mi);
    origami::tensile_params_t& t = c.tensile();
    t.wave_group_m = wg_m;
    t.wave_group_n = wg_n;
    t.wave_num = static_cast<std::size_t>(wg_m) * wg_n;
    return c;
  }

  hardware_t hardware_;
  std::string gfx_;
  int64_t shared_memory_limit_;
  double clock_ghz_;
  bool async_copy_;
};

OrigamiDotCostModel::OrigamiDotCostModel(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

OrigamiDotCostModel::~OrigamiDotCostModel() = default;

absl::StatusOr<std::unique_ptr<OrigamiDotCostModel>>
OrigamiDotCostModel::Create(const se::DeviceDescription& device_description) {
  const se::GpuComputeCapability& cc =
      device_description.gpu_compute_capability();
  if (!cc.IsRocm()) {
    return absl::UnimplementedError(
        "Origami cost model requires a ROCm target");
  }
  const std::string gfx = cc.rocm_compute_capability()->gfx_version();
  const auto arch = hardware_t::arch_name_to_enum(gfx);
  if (arch == hardware_t::architecture_t::Count) {
    return absl::UnimplementedError(
        absl::StrCat("Origami does not know architecture ", gfx));
  }

  const int64_t cus = device_description.core_count();
  const int64_t lds = device_description.shared_memory_per_core();
  const int64_t regs = device_description.registers_per_core_limit();
  const int64_t l2 = device_description.l2_cache_size();
  const float clock_ghz = device_description.clock_rate_ghz();
  if (cus <= 0 || lds <= 0 || regs <= 0 || l2 <= 0 || clock_ghz <= 0.f) {
    return absl::FailedPreconditionError(absl::StrCat(
        "incomplete device description for Origami: core_count=", cus,
        " shared_memory_per_core=", lds, " registers_per_core_limit=", regs,
        " l2_cache_size=", l2, " clock_rate_ghz=", clock_ghz));
  }

  hardware_t hardware = hardware_t::get_hardware_for_arch(
      arch, cus, lds, regs, l2, static_cast<int>(clock_ghz * 1e6));

  return absl::WrapUnique(new OrigamiDotCostModel(std::make_unique<Impl>(
      std::move(hardware), gfx, lds, static_cast<double>(clock_ghz))));
}

absl::StatusOr<absl::flat_hash_map<TritonGemmConfig, absl::Duration>>
OrigamiDotCostModel::EstimateRunTimes(
    const HloDotInstruction* dot,
    absl::Span<const TritonGemmConfig> configs) const {
  return impl_->EstimateRunTimes(dot, configs);
}

absl::Status IsSupportedByOrigami(
    const HloDotInstruction* dot,
    const se::DeviceDescription& device_description) {
  const se::GpuComputeCapability& cc =
      device_description.gpu_compute_capability();
  if (!cc.IsRocm()) {
    return absl::UnimplementedError("not a ROCm target");
  }
  if (hardware_t::arch_name_to_enum(
          cc.rocm_compute_capability()->gfx_version()) ==
      hardware_t::architecture_t::Count) {
    return absl::UnimplementedError(absl::StrCat(
        "unknown architecture ", cc.rocm_compute_capability()->gfx_version()));
  }
  ABSL_ASSIGN_OR_RETURN(DotShape shape, GetDotShape(dot));
  if (!ToOrigamiDtype(shape.lhs_type).has_value() ||
      !ToOrigamiDtype(shape.rhs_type).has_value() ||
      !ToOrigamiDtype(shape.out_type).has_value()) {
    return absl::UnimplementedError("unmodelled element type");
  }
  if (!GetMatrixInstruction(cc.rocm_compute_capability()->gfx_version(),
                            std::max(primitive_util::BitWidth(shape.lhs_type),
                                     primitive_util::BitWidth(shape.rhs_type)),
                            0)
           .has_value()) {
    return absl::UnimplementedError("no MFMA instruction for this dtype/arch");
  }
  return absl::OkStatus();
}

}  // namespace xla::gpu
