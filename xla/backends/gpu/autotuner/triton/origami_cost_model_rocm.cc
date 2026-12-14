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
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "rocm/rocm_config.h"

#if TF_ROCM_VERSION < 100200
#error "The Origami cost model needs the headers ROCm ships from 10.2"
#endif

#include "origami/gemm.hpp"
#include "origami/hardware.hpp"
#include "origami/origami.hpp"
#include "origami/types.hpp"
#include "xla/backends/gpu/autotuner/triton/origami_cost_model.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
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
  // tensile() throws when unset, which no_tensile_params leaves it.
  const int wg_m = c.has_tensile_params() ? c.tensile().wave_group_m : 0;
  const int wg_n = c.has_tensile_params() ? c.tensile().wave_group_n : 0;
  return {static_cast<int>(c.mt.m),
          static_cast<int>(c.mt.n),
          static_cast<int>(c.mt.k),
          static_cast<int>(c.mi.m),
          c.occupancy,
          wg_m,
          wg_n};
}

// Configs sharing an OrigamiKey differ only in knobs the model cannot see
// (num_ctas, TMA, warp specialization, group_size, and the mfma_size spelling
// 0 vs 16). Offering every combination spends the autotuner's budget on a
// choice Origami did not make, so keep a few and drop the rest. Three, so the
// slots can span three num_stages: two reached only {1, 2} while the measured
// best on llama3 wants 3 or more on 15 of 43 dots. Under top=N this is free,
// since N caps the configs either way and Origami picks the tile well.
constexpr int kMaxConfigsPerOrigamiKey = 3;

// Separates Origami's rank, and within one rank the knob preference below.
// Both are far below any real estimate, and the penalty stays inside a rank.
constexpr int64_t kRankEpsilonNs = 4;
constexpr int64_t kKnobPenaltyNs = 1;
static_assert(kMaxConfigsPerOrigamiKey * kKnobPenaltyNs < kRankEpsilonNs);
// How many ranks later a tile's next config is offered.
constexpr int kSlotRankSpread = 3;
constexpr absl::Duration kRankEpsilon = absl::Nanoseconds(kRankEpsilonNs);
constexpr absl::Duration kKnobPenalty = absl::Nanoseconds(kKnobPenaltyNs);

// Origami cannot separate configs that share a tile, occupancy and wave group,
// so something has to order them. tritonBLAS pins these knobs rather than
// searching them, so configs are ordered by how far they are from that pin:
// the pin itself first, then the nearest misses. group_size is excluded --
// tritonBLAS picks it per problem rather than fixing it.
//
// Two alternatives measured worse on llama3 and were reverted: dropping the
// num_warps term (top20 oracle regret 1.23% -> 1.85%) and predicting both
// knobs from the tile, num_stages ~ 128/block_k and num_warps from the
// output-tile area (-> 1.98%). Both matched the population of winning knobs
// better yet lost per dot, and under mixin the default list already covers
// the s1/w2 region, so the pin's value there is being complementary to it.
int KnobDistance(const TritonGemmConfig& c) {
  return (c.num_stages != 2) + (c.num_warps != 8) + (c.waves_per_eu != 0) +
         (c.num_ctas > 1) + c.is_tma_allowed + c.is_warp_specialization_allowed;
}

// A config kept for an Origami input, and its slot among that input's configs.
struct RunnableConfig {
  TritonGemmConfig config;
  OrigamiKey key;
  int slot;
};

// The emitter builds no tile with a dimension past this.
// GetContractingSizeLimitToFitSharedMemory sizes a single buffer and so
// ignores num_stages. Ranking a config that cannot be built only costs the
// autotuner a slot, and Origami favours exactly these on narrow dots.
constexpr int kMaxTritonTileDim = 256;

// Accumulator VGPRs per lane, block_m * block_n / (num_warps * 64), past
// which the kernel spills.
constexpr int64_t kMaxAccumVgprsPerLane = 256;

// Why MakeOrigamiConfig turned a config down, aggregated per dot.
struct RejectionCounts {
  int64_t bad_dims = 0;
  int64_t over_tile_limit = 0;
  int64_t would_spill = 0;
  int64_t over_lds = 0;
  int64_t no_mfma = 0;
  int64_t untabulated_mfma = 0;

  int64_t total() const {
    return bad_dims + over_tile_limit + would_spill + over_lds + no_mfma +
           untabulated_mfma;
  }
  std::string ToString() const {
    return absl::StrCat(total(), " (", bad_dims, " bad dims, ", over_tile_limit,
                        " tile dim > ", kMaxTritonTileDim, ", ", would_spill,
                        " over ", kMaxAccumVgprsPerLane, " accum VGPRs, ",
                        over_lds, " over LDS, ", no_mfma, " no MFMA, ",
                        untabulated_mfma, " MFMA not in Origami's table)");
  }
};

using MatrixInstructionSet =
    absl::flat_hash_set<std::tuple<int64_t, int64_t, int64_t>>;

struct MatrixInstruction {
  int64_t m;
  int64_t n;
  int64_t k;
};

// gfx950 inserts PADDING elements after every INTERVAL for 16-bit operands on
// the async-copy path (Triton's composePaddedLayoutForAsyncCopyCDNA4).
constexpr int64_t kGfx950PadInterval = 512;
constexpr int64_t kGfx950PadElems = 16;
// CDNA only, which is all GetMatrixInstruction knows.
constexpr int64_t kVgprsPerLane = 512;
constexpr int64_t kWaveSlotsPerSimd = 8;
constexpr int64_t kWavefrontSize = 64;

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

// num_warps as a 2D wave group, split to follow the tile's aspect ratio.
// Without it Origami prices every config at its 2x2 default. Capped at one
// MFMA tile per wave: past that, warps are idle rather than useful.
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

// Workgroups resident per CU: Origami takes this as an input. Bounded by
// shared memory, accumulator VGPRs and SIMD wave slots, whichever binds.
int Occupancy(const TritonGemmConfig& config, int64_t lds_bytes,
              int64_t lds_capacity, int64_t simds_per_cu) {
  const int64_t warps = std::max(1, config.num_warps);
  const int64_t lanes = warps * kWavefrontSize;

  int64_t by_lds = lds_bytes > 0 ? lds_capacity / lds_bytes : kWaveSlotsPerSimd;

  const int64_t accum_vgprs =
      CeilOfRatio<int64_t>(config.block_m * config.block_n, lanes);
  int64_t waves_per_simd =
      accum_vgprs > 0 ? kVgprsPerLane / accum_vgprs : kWaveSlotsPerSimd;
  waves_per_simd = std::min<int64_t>(waves_per_simd, kWaveSlotsPerSimd);
  if (config.waves_per_eu > 0) {
    waves_per_simd = std::min<int64_t>(waves_per_simd, config.waves_per_eu);
  }
  const int64_t simds = std::max<int64_t>(simds_per_cu, 1);
  const int64_t by_waves = waves_per_simd * simds / warps;
  const int64_t hw_limit = kWaveSlotsPerSimd * simds / warps;

  return static_cast<int>(
      std::clamp<int64_t>(std::min({by_lds, by_waves, hw_limit}), 1,
                          std::max<int64_t>(hw_limit, 1)));
}

// Tensile calls an operand transposed when its contracting dimension is
// minor-most. Row-major A[M,K] is T, row-major B[K,N] is N, a vector A[K] is T.
transpose_t ContractingIsMinor(const Shape& shape, int64_t contracting_dim) {
  if (!shape.has_layout() || shape.dimensions().empty()) {
    return transpose_t::N;
  }
  return shape.layout().minor_to_major(0) == contracting_dim ? transpose_t::T
                                                             : transpose_t::N;
}

struct DotShape {
  int64_t b, m, n, k;
  int64_t lhs_contracting, rhs_contracting;
  // What the MFMA consumes, after any fused convert.
  PrimitiveType lhs_type, rhs_type, out_type;
  // What the kernel reads from memory, and how it is laid out there. Equal to
  // the dot's view unless a convert, transpose or bitcast is fused in.
  PrimitiveType lhs_mem_type, rhs_mem_type;
  transpose_t a_transpose, b_transpose;
};

// Follows an operand back to the value the kernel actually loads, through the
// elementwise and layout ops a GEMM fusion folds in. Returns the dot's own
// operand when the chain is anything else, which is always safe: it is what
// the model saw before.
struct MemoryOperand {
  const HloInstruction* instr;
  int64_t contracting;
};

MemoryOperand ResolveMemoryOperand(const HloInstruction* operand,
                                   int64_t contracting) {
  while (true) {
    switch (operand->opcode()) {
      case HloOpcode::kConvert:
      case HloOpcode::kCopy:
        // Same logical shape, so the contracting dimension is unchanged.
        operand = operand->operand(0);
        break;
      case HloOpcode::kBitcast: {
        // Only follow a pure layout change; a reshaping bitcast would need the
        // dimension remapped and is not worth the risk.
        const Shape& in = operand->operand(0)->shape();
        if (in.dimensions() != operand->shape().dimensions()) {
          return {operand, contracting};
        }
        operand = operand->operand(0);
        break;
      }
      case HloOpcode::kTranspose: {
        // dimensions(i) says which input dim becomes output dim i, so the
        // contracting dim maps straight through.
        if (contracting >= operand->dimensions().size()) {
          return {operand, contracting};
        }
        const int64_t mapped = operand->dimensions(contracting);
        operand = operand->operand(0);
        contracting = mapped;
        break;
      }
      default:
        return {operand, contracting};
    }
  }
}

// TODO: these are the dot's types and layouts, not the fusion parameter's.
// A fused convert changes the DRAM width, a fused transpose which dimension
// is minor. Walk to the parameter for a_dtype/b_dtype and the transposes;
// mi_dtype and the Triton LDS footprint stay on the dot's type.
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
  // A vector operand has no non-contracting dim: a decode-step GEMV is
  // dot(bf16[K], bf16[K,N]) -> bf16[N], which is M = 1.
  if (lhs_nc.size() > 1 || rhs_nc.size() > 1) {
    return absl::UnimplementedError("expected at most one non-contracting dim");
  }

  DotShape s;
  s.b = 1;
  for (int64_t d : dnums.lhs_batch_dimensions()) s.b *= lhs.dimensions(d);
  s.lhs_contracting = dnums.lhs_contracting_dimensions(0);
  s.rhs_contracting = dnums.rhs_contracting_dimensions(0);
  s.m = lhs_nc.empty() ? 1 : lhs.dimensions(lhs_nc[0]);
  s.n = rhs_nc.empty() ? 1 : rhs.dimensions(rhs_nc[0]);
  s.k = lhs.dimensions(s.lhs_contracting);
  s.lhs_type = lhs.element_type();
  s.rhs_type = rhs.element_type();
  s.out_type = dot->shape().element_type();

  const MemoryOperand a =
      ResolveMemoryOperand(dot->operand(0), s.lhs_contracting);
  const MemoryOperand b =
      ResolveMemoryOperand(dot->operand(1), s.rhs_contracting);
  s.lhs_mem_type = a.instr->shape().element_type();
  s.rhs_mem_type = b.instr->shape().element_type();
  s.a_transpose = ContractingIsMinor(a.instr->shape(), a.contracting);
  s.b_transpose = ContractingIsMinor(b.instr->shape(), b.contracting);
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

  // Durations carry Origami's ranking, not just its latencies.
  absl::StatusOr<absl::flat_hash_map<TritonGemmConfig, absl::Duration>>
  EstimateRunTimes(const HloDotInstruction* dot,
                   absl::Span<const TritonGemmConfig> configs,
                   const OrigamiEstimateOptions& options) const {
    if (configs.empty()) return absl::flat_hash_map<TritonGemmConfig,
                                                    absl::Duration>();
    ABSL_ASSIGN_OR_RETURN(DotShape shape, GetDotShape(dot));
    ABSL_ASSIGN_OR_RETURN(problem_t problem, MakeProblem(dot, shape));

    const int64_t lhs_bits = primitive_util::BitWidth(shape.lhs_type);
    const int64_t rhs_bits = primitive_util::BitWidth(shape.rhs_type);
    const int64_t operand_bits = std::max(lhs_bits, rhs_bits);
    MatrixInstructionSet valid_mi;
    for (const dim3_t& d :
         hardware_.get_valid_matrix_instructions(problem.mi_dtype)) {
      valid_mi.insert({static_cast<int64_t>(d.m), static_cast<int64_t>(d.n),
                       static_cast<int64_t>(d.k)});
    }

    absl::flat_hash_map<OrigamiKey, config_t> by_key;
    std::vector<std::pair<TritonGemmConfig, OrigamiKey>> modellable;
    RejectionCounts rejected;
    modellable.reserve(configs.size());
    for (const TritonGemmConfig& config : configs) {
      std::optional<config_t> c =
          MakeOrigamiConfig(config, lhs_bits, rhs_bits, operand_bits, valid_mi,
                            options, rejected);
      if (!c.has_value()) continue;
      OrigamiKey key = KeyOfOrigamiConfig(*c);
      by_key.try_emplace(key, *c);
      modellable.push_back({config, key});
    }
    if (modellable.empty()) {
      return absl::NotFoundError("Origami could model none of the configs");
    }

    // Hand out each input's slots nearest the tritonBLAS pin first, so the
    // pinned config is always offered when it is in the set and the closest
    // miss is offered when it is not. Stable, so input order breaks ties.
    std::vector<int> order(modellable.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return KnobDistance(modellable[a].first) <
             KnobDistance(modellable[b].first);
    });
    // Spend a key's slots on different num_stages before spending them on
    // near-duplicates. Origami reaches that knob only through occupancy,
    // which pin_occupancy fixes at 1, so it cannot rank it -- yet it is what
    // the emitter is most sensitive to: on llama3 the measured best differs
    // from the pinned num_stages on 34 of 43 dots. The first pass takes a
    // num_stages the key has not seen, the second fills whatever is left.
    // (Giving the third slot to a different num_warps instead measured worse.)
    absl::flat_hash_map<OrigamiKey, std::vector<int>> stages_per_key;
    std::vector<RunnableConfig> runnable;
    std::vector<bool> taken(modellable.size(), false);
    runnable.reserve(modellable.size());
    for (const bool want_new_stage : {true, false}) {
      for (const int i : order) {
        if (taken[i]) continue;
        const auto& [config, key] = modellable[i];
        std::vector<int>& seen = stages_per_key[key];
        if (seen.size() >= kMaxConfigsPerOrigamiKey) continue;
        const bool is_new = std::find(seen.begin(), seen.end(),
                                      config.num_stages) == seen.end();
        if (is_new != want_new_stage) continue;
        runnable.push_back({config, key, static_cast<int>(seen.size())});
        seen.push_back(config.num_stages);
        taken[i] = true;
      }
    }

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

    if (VLOG_IS_ON(2)) {
      for (int i = 0; i < std::min<int>(5, ranked.size()); ++i) {
        const config_t& r = ranked[i].config;
        VLOG(2) << "  Origami rank #" << i << ": " << r.mt.m << "x" << r.mt.n
                << "x" << r.mt.k << " mi " << r.mi.m << "x" << r.mi.n << "x"
                << r.mi.k << " occ " << r.occupancy << " wg "
                << (r.has_tensile_params() ? r.tensile().wave_group_m : 0)
                << "x"
                << (r.has_tensile_params() ? r.tensile().wave_group_n : 0)
                << " -> " << ranked[i].latency / clock_ghz_ / 1e3 << " us";
      }
    }

    // rank_configs reorders a whole latency band, so raw latencies do not
    // reproduce its order but a non-decreasing sequence does. Keep the ranks
    // in a vector so a later slot can be placed at a later rank.
    absl::flat_hash_map<OrigamiKey, int> rank_of;
    std::vector<absl::Duration> rank_floor;
    rank_of.reserve(by_key.size());
    rank_floor.reserve(by_key.size());
    auto emit = [&](const OrigamiKey& key, double cycles) {
      const absl::Duration d = absl::Nanoseconds(cycles / clock_ghz_);
      const absl::Duration floor =
          rank_floor.empty() ? d
                             : std::max(d, rank_floor.back() + kRankEpsilon);
      if (rank_of.emplace(key, rank_floor.size()).second) {
        rank_floor.push_back(floor);
      }
    };

    for (const origami::prediction_result_t& r : ranked) {
      if (!std::isfinite(r.latency) || r.latency <= 0.0 || r.latency > 1e300) {
        continue;
      }
      emit(KeyOfOrigamiConfig(r.config), r.latency);
    }

    // Origami's LDS check assumes single buffering, so it rejects large
    // num_stages=1 tiles that Triton allocates as max(A, B) and can run.
    int64_t recovered = 0;
    try {
      for (const auto& [key, c] : by_key) {
        if (rank_of.contains(key)) continue;
        const double cycles =
            origami::gemm::compute_total_latency(problem, hardware_, c);
        if (!std::isfinite(cycles) || cycles <= 0.0 || cycles > 1e300) continue;
        emit(key, cycles);
        ++recovered;
      }
    } catch (const std::exception& e) {
      return absl::InternalError(
          absl::StrCat("Origami compute_total_latency failed: ", e.what()));
    }

    // A tile's extra configs are placed kSlotRankSpread ranks later, so a
    // small budget buys breadth across tiles and only a large one pays for
    // depth on knobs. Depth-first spent all of top=10 on three tiles, and
    // Origami still gets block_k wrong on 19 of 43 dots, so breadth matters.
    absl::flat_hash_map<TritonGemmConfig, absl::Duration> estimates;
    estimates.reserve(runnable.size());
    for (const RunnableConfig& r : runnable) {
      auto it = rank_of.find(r.key);
      if (it == rank_of.end()) continue;
      const size_t at = std::min(it->second + r.slot * kSlotRankSpread,
                                 static_cast<int>(rank_floor.size()) - 1);
      estimates.emplace(r.config, rank_floor[at] + r.slot * kKnobPenalty);
    }
    if (estimates.empty()) {
      return absl::NotFoundError("Origami priced none of the configs");
    }
    VLOG(2) << "Origami priced " << rank_of.size() << " distinct inputs ("
            << recovered << " recovered) for " << runnable.size() << " of "
            << configs.size() << " configs; rejected " << rejected.ToString()
            << ", capped " << modellable.size() - runnable.size() << " beyond "
            << kMaxConfigsPerOrigamiKey << " per input";
    return estimates;
  }

 private:
  absl::StatusOr<problem_t> MakeProblem(const HloDotInstruction* dot,
                                        const DotShape& shape) const {
    std::optional<data_type_t> lhs = ToOrigamiDtype(shape.lhs_mem_type);
    std::optional<data_type_t> rhs = ToOrigamiDtype(shape.rhs_mem_type);
    std::optional<data_type_t> out = ToOrigamiDtype(shape.out_type);
    std::optional<data_type_t> mi_lhs = ToOrigamiDtype(shape.lhs_type);
    std::optional<data_type_t> mi_rhs = ToOrigamiDtype(shape.rhs_type);
    if (!lhs.has_value() || !rhs.has_value() || !out.has_value() ||
        !mi_lhs.has_value() || !mi_rhs.has_value()) {
      return absl::UnimplementedError(
          absl::StrCat("Origami does not model element types ",
                       PrimitiveType_Name(shape.lhs_type), "x",
                       PrimitiveType_Name(shape.rhs_type), "->",
                       PrimitiveType_Name(shape.out_type)));
    }

    problem_t problem;
    problem.size = dim3_t(shape.m, shape.n, shape.k);
    problem.batch = std::max<int64_t>(shape.b, 1);
    // Origami's compute_total_latency short-circuits a small batched problem
    // to tiles covering it whole: anything smaller is priced infinite, so
    // they are the only tiles left to offer. Measured 34-66% slower than a
    // 32x32 tile on llama3's decode dots, where 256 workgroups beat 8. Folding
    // the batch into M keeps the grid and traffic and sidesteps the check.
    // Mirrors the predicate in origami/src/origami/gemm.cpp.
    if (shape.m <= 256 && shape.n <= 256 && shape.k < 1024 &&
        problem.batch > 1) {
      problem.size.m = shape.m * problem.batch;
      problem.batch = 1;
    }
    // Traffic and coalescing follow what memory holds; a fused convert makes
    // these wider than the dot's own operand types.
    problem.a_transpose = shape.a_transpose;
    problem.b_transpose = shape.b_transpose;
    problem.a_dtype = *lhs;
    problem.b_dtype = *rhs;
    problem.c_dtype = *out;
    problem.d_dtype = *out;
    // The MFMA runs on the converted values, so it keeps the dot's types.
    problem.mi_dtype = primitive_util::BitWidth(shape.lhs_type) <=
                               primitive_util::BitWidth(shape.rhs_type)
                           ? *mi_lhs
                           : *mi_rhs;
    problem.a_mx_block_size = 0;
    problem.b_mx_block_size = 0;
    problem.num_cus = 0;
    VLOG(2) << "Origami problem " << problem.size.m << "x" << problem.size.n
            << "x" << problem.size.k << " batch " << problem.batch
            << ", memory "
            << primitive_util::LowercasePrimitiveTypeName(shape.lhs_mem_type)
            << "/"
            << primitive_util::LowercasePrimitiveTypeName(shape.rhs_mem_type)
            << ", MFMA "
            << primitive_util::LowercasePrimitiveTypeName(shape.lhs_type) << "/"
            << primitive_util::LowercasePrimitiveTypeName(shape.rhs_type)
            << ", out "
            << primitive_util::LowercasePrimitiveTypeName(shape.out_type)
            << ", transpose "
            << (problem.a_transpose == transpose_t::T ? "T" : "N")
            << (problem.b_transpose == transpose_t::T ? "T" : "N");
    return problem;
  }

  std::optional<config_t> MakeOrigamiConfig(
      const TritonGemmConfig& config, int64_t lhs_bits, int64_t rhs_bits,
      int64_t operand_bits, const MatrixInstructionSet& valid_mi,
      const OrigamiEstimateOptions& options, RejectionCounts& rejected) const {
    if (config.block_m <= 0 || config.block_n <= 0 || config.block_k <= 0) {
      ++rejected.bad_dims;
      return std::nullopt;
    }
    if (config.block_m > kMaxTritonTileDim ||
        config.block_n > kMaxTritonTileDim ||
        config.block_k > kMaxTritonTileDim) {
      ++rejected.over_tile_limit;
      return std::nullopt;
    }
    const int64_t lanes = std::max(config.num_warps, 1) * kWavefrontSize;
    if (CeilOfRatio<int64_t>(static_cast<int64_t>(config.block_m) *
                                 config.block_n,
                             lanes) >= kMaxAccumVgprsPerLane) {
      ++rejected.would_spill;
      return std::nullopt;
    }
    const int64_t lds_bytes =
        TritonSharedMemoryBytes(config, lhs_bits, rhs_bits, async_copy_);
    if (lds_bytes > shared_memory_limit_) {
      ++rejected.over_lds;
      VLOG(3) << "Origami rejected " << config.block_m << "x" << config.block_n
              << "x" << config.block_k << "_s" << config.num_stages << "_w"
              << config.num_warps << ": " << lds_bytes << " B > "
              << shared_memory_limit_ << " B of LDS";
      return std::nullopt;
    }
    const int mfma_size = config.mfma_size > 0 ? config.mfma_size : 16;
    std::optional<MatrixInstruction> mi =
        GetMatrixInstruction(gfx_, operand_bits, mfma_size);
    if (!mi.has_value()) {
      ++rejected.no_mfma;
      return std::nullopt;
    }
    // get_mi_latency falls back to 32 cycles for an unknown shape.
    if (!valid_mi.contains({mi->m, mi->n, mi->k})) {
      ++rejected.untabulated_mfma;
      VLOG(3) << "Origami rejected mfma " << mi->m << "x" << mi->n << "x"
              << mi->k << ": not in its latency table";
      return std::nullopt;
    }

    config_t c;
    // Passed through narrower than the MFMA: Origami ceil-divides mt by mi,
    // and rounding up here would shrink the grid, which derives from mt.
    c.mt = dim3_t(config.block_m, config.block_n, config.block_k);
    c.mi = dim3_t(mi->m, mi->n, mi->k);
    c.occupancy = options.pin_occupancy
                      ? 1
                      : Occupancy(config, lds_bytes, shared_memory_limit_,
                                  hardware_.simds_per_cu());
    // Compare against xtile_compiler's "Shared memory usage" at --vmodule=2;
    // a Triton upgrade can move the real allocation silently.
    VLOG(3) << "Origami LDS estimate " << lds_bytes << " B for "
            << config.block_m << "x" << config.block_n << "x" << config.block_k
            << "_s" << config.num_stages << "_w" << config.num_warps
            << " -> occupancy " << c.occupancy;
    c.stream_k = 0;
    c.grid_selection = origami::grid_selection_t::data_parallel;
    // XLA's emitter walks tiles flat, with no swizzle and no XCD remap.
    // TODO: honoured only on Origami's CDNA5 path; gfx942/950 still predicts
    // Tensile's swizzle, crediting reuse the kernel does not get.
    c.workgroup_mapping = 1;
    if (!options.no_tensile_params) {
      auto [wg_m, wg_n] = WaveGroup(config.num_warps, c.mt, *mi);
      origami::tensile_params_t& t = c.tensile();
      t.wave_group_m = wg_m;
      t.wave_group_n = wg_n;
      t.wave_num = static_cast<std::size_t>(wg_m) * wg_n;
    }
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

  // ANALYTICAL_GEMM_* would otherwise leak into compilation, and autotune
  // cache keys do not cover the environment.
  origami::runtime_options& opts = origami::runtime_options::get();
  opts.debug_enabled = false;
  opts.heuristics_enabled = true;
  opts.heuristics_variance = 0.0;
  opts.gemm_pick = dim3_t(0, 0, 0);

  // get_hardware_for_arch hardcodes this per architecture, which is wrong
  // for MI300A and for every partition mode.
  const int xcds = device_description.num_accelerator_complex_dies();
  // TODO: Origami keys the MI350-class memory constants on the PCI chip id,
  // which DeviceDescription does not carry. The two rows differ about 2x.
  const auto constants =
      hardware_t::get_arch_constants(arch, std::nullopt);
  hardware_t hardware(
      arch, cus, lds, regs, constants,
      xcds > 0 ? static_cast<size_t>(xcds)
               : hardware_t::get_default_num_xcds(arch),
      l2, static_cast<double>(clock_ghz),
      static_cast<double>(clock_ghz) / constants.mem_clock_ratio);

  return absl::WrapUnique(new OrigamiDotCostModel(std::make_unique<Impl>(
      std::move(hardware), gfx, lds, static_cast<double>(clock_ghz))));
}

absl::StatusOr<absl::flat_hash_map<TritonGemmConfig, absl::Duration>>
OrigamiDotCostModel::EstimateRunTimes(
    const HloDotInstruction* dot, absl::Span<const TritonGemmConfig> configs,
    const OrigamiEstimateOptions& options) const {
  return impl_->EstimateRunTimes(dot, configs, options);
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
