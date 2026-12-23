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

#include "xla/backends/gpu/transforms/valid_prefix_extent_rewriter.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/literal_util.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/service/gpu/hlo_fusion_analysis.h"
#include "xla/service/gpu/valid_prefix_extent.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

// Number of rows of `shape`: the size of dimension 0, or -1 if `shape` is not
// an array with at least one dimension.
int64_t RowCount(const Shape& shape) {
  return shape.IsArray() && !shape.dimensions().empty() ? shape.dimensions(0)
                                                        : -1;
}

// True if the rows of `shape` are contiguous in memory, in order.
bool HasRowsInMemoryOrder(const Shape& shape) {
  return RowCount(shape) >= 0 && shape.has_layout() &&
         LayoutUtil::IsMonotonicWithDim0Major(shape.layout());
}

bool IsS32Scalar(const Shape& shape) {
  return shape.IsArray() && shape.dimensions().empty() &&
         shape.element_type() == S32;
}

bool IsS32Vector(const Shape& shape) {
  return shape.IsArray() && shape.dimensions().size() == 1 &&
         shape.element_type() == S32;
}

// True if row i of the result of `user` depends on its operand `index` only
// through row i of that operand, for every i.
bool PreservesRows(const HloInstruction* user, int64_t index) {
  const Shape& operand_shape = user->operand(index)->shape();
  const int64_t rows = RowCount(operand_shape);
  if (rows < 0 || rows != RowCount(user->shape())) {
    return false;
  }
  if (user->IsElementwise()) {
    return operand_shape.dimensions() == user->shape().dimensions();
  }
  switch (user->opcode()) {
    case HloOpcode::kReshape:
      return true;
    case HloOpcode::kBitcast:
      return HasRowsInMemoryOrder(operand_shape) &&
             HasRowsInMemoryOrder(user->shape());
    case HloOpcode::kBroadcast:
      return !user->dimensions().empty() && user->dimensions(0) == 0;
    case HloOpcode::kTranspose:
      return user->dimensions(0) == 0;
    case HloOpcode::kReverse:
      return !absl::c_linear_search(user->dimensions(), 0);
    case HloOpcode::kSlice:
      return user->slice_starts(0) == 0 && user->slice_limits(0) == rows &&
             user->slice_strides(0) == 1;
    case HloOpcode::kReduce:
      return index == 0 && user->operand_count() == 2 &&
             !absl::c_linear_search(user->dimensions(), 0);
    case HloOpcode::kConcatenate:
      return user->concatenate_dimension() != 0;
    default:
      return false;
  }
}

// Looks through reshapes and broadcasts that preserve rows and values.
const HloInstruction* SkipRowPreservingReshapes(
    const HloInstruction* instruction) {
  while ((instruction->opcode() == HloOpcode::kBroadcast ||
          instruction->opcode() == HloOpcode::kReshape ||
          instruction->opcode() == HloOpcode::kBitcast) &&
         instruction->shape().element_type() ==
             instruction->operand(0)->shape().element_type() &&
         PreservesRows(instruction, 0)) {
    instruction = instruction->operand(0);
  }
  return instruction;
}

// If `predicate` is true exactly in the rows below a count, i.e. it is
// `iota(dimension 0) < broadcast(n)` for an s32 scalar fusion parameter n,
// returns the parameter number of n. Comparisons that are not strict, or
// negated, or against anything but the row index, are not matched.
std::optional<int64_t> MatchRowsBelowCount(const HloInstruction* predicate) {
  predicate = SkipRowPreservingReshapes(predicate);
  if (predicate->opcode() != HloOpcode::kCompare) {
    return std::nullopt;
  }
  const HloInstruction* row;
  const HloInstruction* bound;
  switch (predicate->comparison_direction()) {
    case ComparisonDirection::kLt:
      row = predicate->operand(0);
      bound = predicate->operand(1);
      break;
    case ComparisonDirection::kGt:
      row = predicate->operand(1);
      bound = predicate->operand(0);
      break;
    default:
      return std::nullopt;
  }
  row = SkipRowPreservingReshapes(row);
  if (row->opcode() != HloOpcode::kIota ||
      Cast<HloIotaInstruction>(row)->iota_dimension() != 0 ||
      row->shape().element_type() != S32) {
    return std::nullopt;
  }
  if (bound->opcode() != HloOpcode::kBroadcast) {
    return std::nullopt;
  }
  const HloInstruction* count = bound->operand(0);
  if (count->opcode() != HloOpcode::kParameter ||
      !IsS32Scalar(count->shape())) {
    return std::nullopt;
  }
  return count->parameter_number();
}

// How a fusion reads one of its operands.
struct FusionReads {
  // Some result row may depend on any row of the operand.
  bool all_rows = false;
  // Fusion parameters holding the counts of the masks that cut off paths from
  // the operand.
  absl::flat_hash_set<int64_t> mask_counts;
  // A path that preserves rows leads from the operand to a fusion result, so
  // row i of the result depends on row i of the operand.
  bool reaches_result = false;
};

FusionReads AnalyzeFusionReads(const HloInstruction* fusion,
                               int64_t operand_index) {
  FusionReads reads;
  const HloInstruction* root = fusion->fused_expression_root();
  const HloInstruction* parameter = fusion->fused_parameter(operand_index);
  absl::flat_hash_set<const HloInstruction*> visited = {parameter};
  std::vector<const HloInstruction*> worklist = {parameter};
  while (!worklist.empty()) {
    const HloInstruction* value = worklist.back();
    worklist.pop_back();
    if (value == root) {
      reads.reaches_result = true;
    }
    for (const HloInstruction* user : value->users()) {
      if (user == root && root->opcode() == HloOpcode::kTuple) {
        reads.reaches_result = true;
        continue;
      }
      for (int64_t i = 0; i < user->operand_count(); ++i) {
        if (user->operand(i) != value) {
          continue;
        }
        if (user->opcode() == HloOpcode::kSelect && i == 1 &&
            PreservesRows(user, 1)) {
          if (std::optional<int64_t> count =
                  MatchRowsBelowCount(user->operand(0))) {
            // Rows at or past the count come from the on-false operand.
            reads.mask_counts.insert(*count);
            continue;
          }
        }
        // A marker that this pass placed at the root is the identity on its
        // data operand.
        const bool is_marker_data = i == 0 && IsValidPrefixMarker(*user);
        if (!is_marker_data && !PreservesRows(user, i)) {
          reads.all_rows = true;
          return reads;
        }
        if (visited.insert(user).second) {
          worklist.push_back(user);
        }
      }
    }
  }
  return reads;
}

// A row count, in the form in which two counts can be recognized as equal.
struct Count {
  // An s32 scalar instruction, or
  HloInstruction* scalar = nullptr;
  // an s32 vector whose sum is the count.
  HloInstruction* sizes = nullptr;

  bool operator==(const Count& other) const {
    return scalar == other.scalar && sizes == other.sizes;
  }
  std::string ToString() const {
    return sizes != nullptr ? absl::StrCat("sum(", sizes->name(), ")")
                            : std::string(scalar->name());
  }
};

// True if `instruction` is `reduce(vector, 0), dimensions={0}, to_apply=add`
// on s32.
bool IsSumOfS32Vector(const HloInstruction* instruction) {
  if (instruction->opcode() != HloOpcode::kReduce ||
      instruction->operand_count() != 2 ||
      !IsS32Vector(instruction->operand(0)->shape()) ||
      !IsS32Scalar(instruction->shape())) {
    return false;
  }
  const HloInstruction* init = instruction->operand(1);
  if (!init->IsConstant() || !init->literal().IsAll(0)) {
    return false;
  }
  const HloInstruction* add = instruction->to_apply()->root_instruction();
  return add->opcode() == HloOpcode::kAdd &&
         add->operand(0)->opcode() == HloOpcode::kParameter &&
         add->operand(1)->opcode() == HloOpcode::kParameter &&
         add->operand(0) != add->operand(1);
}

// Returns the count that the s32 scalar `scalar` holds. A sum of a vector,
// bare or wrapped in a fusion of its own, is identified by the vector, so that
// two sums of the same vector are the same count.
Count CanonicalCount(HloInstruction* scalar) {
  if (IsSumOfS32Vector(scalar)) {
    return Count{nullptr, scalar->mutable_operand(0)};
  }
  if (scalar->opcode() == HloOpcode::kFusion) {
    const HloInstruction* root = scalar->fused_expression_root();
    if (IsSumOfS32Vector(root) &&
        root->operand(0)->opcode() == HloOpcode::kParameter) {
      return Count{nullptr, scalar->mutable_operand(
                                root->operand(0)->parameter_number())};
    }
  }
  return Count{scalar, nullptr};
}

// The rows of a value that its readers can observe.
struct Readers {
  // Some reader may observe any row.
  bool all_rows = false;
  // Why, for logging.
  std::string reason;
  // The distinct counts below which the readers read.
  std::vector<Count> counts;

  void ReadBelow(const Count& count) {
    if (!absl::c_linear_search(counts, count)) {
      counts.push_back(count);
    }
  }
  void ReadAllRows(std::string why) {
    if (!all_rows) {
      reason = std::move(why);
    }
    all_rows = true;
  }
  // The single count below which every reader reads, if there is one.
  std::optional<Count> CommonCount() const {
    if (all_rows || counts.size() != 1) {
      return std::nullopt;
    }
    return counts.front();
  }
  std::string ToString() const {
    if (all_rows) {
      return absl::StrCat("all rows are read: ", reason);
    }
    if (counts.empty()) {
      return "no reader gives a count";
    }
    std::string result = "readers use different counts:";
    for (const Count& count : counts) {
      absl::StrAppend(&result, " ", count.ToString());
    }
    return result;
  }
};

// True if the grouped GEMM `gemm` reads its operand `index` only in the rows
// below the sum of its group sizes. That holds for an operand whose dimension
// 0 is the ragged dimension: the groups partition the first
// sum(group_sizes) indices of that dimension and nothing else is part of any
// group. (Group sizes must be non-negative and sum to at most the dimension
// size for the operation to be defined at all.)
bool GemmReadsRowsBelowGroupSum(const HloInstruction* gemm, int64_t index) {
  if (index > 1 || gemm->operand_count() < 3 ||
      !IsS32Vector(gemm->operand(2)->shape())) {
    return false;
  }
  absl::StatusOr<GpuBackendConfig> config =
      gemm->backend_config<GpuBackendConfig>();
  if (!config.ok() || !config->has_grouped_gemm_backend_config()) {
    return false;
  }
  const RaggedDotDimensionNumbers& ragged =
      config->grouped_gemm_backend_config().ragged_dot_dimension_numbers();
  if (ragged.lhs_ragged_dimensions_size() != 1 ||
      ragged.lhs_ragged_dimensions(0) != 0) {
    return false;
  }
  if (index == 0) {
    return true;
  }
  // The second operand has the ragged dimension only if that dimension is
  // contracted or batched, and then at the position paired with dimension 0
  // of the first operand.
  const DotDimensionNumbers& dot = ragged.dot_dimension_numbers();
  for (int i = 0; i < dot.lhs_contracting_dimensions_size(); ++i) {
    if (dot.lhs_contracting_dimensions(i) == 0) {
      return dot.rhs_contracting_dimensions(i) == 0;
    }
  }
  for (int i = 0; i < dot.lhs_batch_dimensions_size(); ++i) {
    if (dot.lhs_batch_dimensions(i) == 0) {
      return dot.rhs_batch_dimensions(i) == 0;
    }
  }
  return false;
}

// A custom call as it appears in a non-fusion computation: on its own, or as
// the only custom call of a kCustom fusion (DynamicSliceFusionRewriter wraps
// calls whose operands are slices).
struct CallSite {
  // The instruction in the non-fusion computation.
  HloInstruction* outer = nullptr;
  HloInstruction* call = nullptr;

  // The instruction of the non-fusion computation that is operand `index` of
  // the call, or nullptr if that operand is computed inside the fusion.
  HloInstruction* Operand(int64_t index) const {
    HloInstruction* operand = call->mutable_operand(index);
    if (outer == call) {
      return operand;
    }
    if (operand->opcode() == HloOpcode::kParameter) {
      return outer->mutable_operand(operand->parameter_number());
    }
    return nullptr;
  }
};

std::optional<CallSite> AsCallSite(HloInstruction* instruction) {
  if (instruction->opcode() == HloOpcode::kCustomCall) {
    return CallSite{instruction, instruction};
  }
  if (instruction->opcode() != HloOpcode::kFusion ||
      instruction->fusion_kind() != HloInstruction::FusionKind::kCustom) {
    return std::nullopt;
  }
  HloInstruction* call = nullptr;
  for (HloInstruction* fused :
       instruction->fused_instructions_computation()->instructions()) {
    if (fused->opcode() != HloOpcode::kCustomCall) {
      continue;
    }
    if (call != nullptr) {
      return std::nullopt;
    }
    call = fused;
  }
  if (call == nullptr) {
    return std::nullopt;
  }
  return CallSite{instruction, call};
}

std::optional<absl::string_view> FrontendAttribute(const HloInstruction* call,
                                                   absl::string_view name) {
  const auto& attributes = call->frontend_attributes().map();
  auto it = attributes.find(std::string(name));
  if (it == attributes.end()) {
    return std::nullopt;
  }
  return it->second;
}

// Parses "operand:count,operand:count". Returns nullopt if the text is
// malformed, so that a declaration XLA does not understand is never acted on.
std::optional<std::vector<std::pair<int64_t, int64_t>>> ParseReadsDeclaration(
    absl::string_view text) {
  std::vector<std::pair<int64_t, int64_t>> pairs;
  for (absl::string_view item : absl::StrSplit(text, ',')) {
    std::vector<absl::string_view> fields = absl::StrSplit(item, ':');
    int64_t operand;
    int64_t count;
    if (fields.size() != 2 || !absl::SimpleAtoi(fields[0], &operand) ||
        !absl::SimpleAtoi(fields[1], &count)) {
      return std::nullopt;
    }
    pairs.emplace_back(operand, count);
  }
  return pairs;
}

// The count that operand `count_index` of the call holds for the row buffer
// `buffer`, or nullopt if the operand cannot serve as a count.
std::optional<Count> CallCount(const CallSite& site, const Shape& buffer,
                               int64_t count_index) {
  if (count_index < 0 || count_index >= site.call->operand_count() ||
      !HasRowsInMemoryOrder(buffer)) {
    return std::nullopt;
  }
  HloInstruction* count = site.Operand(count_index);
  if (count == nullptr) {
    return std::nullopt;
  }
  if (IsS32Scalar(count->shape())) {
    return CanonicalCount(count);
  }
  if (IsS32Vector(count->shape())) {
    return Count{nullptr, count};
  }
  return std::nullopt;
}

// True if the call at `site` names `value`, an instruction of the non-fusion
// computation, as a count in `valid_prefix_reads` or `valid_prefix_fill`. A
// declaration that cannot be parsed counts as naming every operand.
bool IsDeclaredCount(const CallSite& site, const HloInstruction* value) {
  for (absl::string_view name :
       {kValidPrefixReadsAttribute, kValidPrefixFillAttribute}) {
    std::optional<absl::string_view> text = FrontendAttribute(site.call, name);
    if (!text.has_value()) {
      continue;
    }
    for (absl::string_view item : absl::StrSplit(*text, ',')) {
      std::vector<absl::string_view> fields = absl::StrSplit(item, ':');
      int64_t count_index;
      if (fields.size() < 2 || !absl::SimpleAtoi(fields[1], &count_index) ||
          count_index < 0 || count_index >= site.call->operand_count()) {
        return true;
      }
      if (site.Operand(count_index) == value) {
        return true;
      }
    }
  }
  return false;
}

// If the call at `site` has declared that it reads operand `outer_index` of
// `site.outer` only in the rows below a count, returns that count.
std::optional<Count> CallReadsRowsBelow(const CallSite& site,
                                        int64_t outer_index) {
  const HloInstruction* call = site.call;
  std::optional<absl::string_view> text =
      FrontendAttribute(call, kValidPrefixReadsAttribute);
  if (!text.has_value()) {
    return std::nullopt;
  }
  std::optional<std::vector<std::pair<int64_t, int64_t>>> declared =
      ParseReadsDeclaration(*text);
  if (!declared.has_value()) {
    return std::nullopt;
  }

  // The positions at which the call takes the value.
  std::vector<int64_t> positions;
  if (site.outer == call) {
    positions.push_back(outer_index);
  } else {
    const HloInstruction* parameter = site.outer->fused_parameter(outer_index);
    for (const HloInstruction* user : parameter->users()) {
      if (user != call) {
        // The wrapping fusion reads the value itself.
        return std::nullopt;
      }
    }
    for (int64_t i = 0; i < call->operand_count(); ++i) {
      if (call->operand(i) == parameter) {
        positions.push_back(i);
      }
    }
  }
  if (positions.empty()) {
    return std::nullopt;
  }
  // The handler adds up every entry of a vector that it takes as a count, so
  // it reads that operand in all rows whatever else is declared for it.
  if (IsDeclaredCount(site, site.outer->operand(outer_index))) {
    return std::nullopt;
  }

  std::optional<Count> result;
  for (int64_t position : positions) {
    // A handler that writes a result into the operand's buffer would see the
    // rows that the producer no longer writes.
    for (const auto& aliasing : call->output_operand_aliasing()) {
      if (aliasing.second.first == position) {
        return std::nullopt;
      }
    }
    std::optional<Count> count;
    for (const auto& [operand, count_index] : *declared) {
      if (operand != position) {
        continue;
      }
      std::optional<Count> declared_count =
          CallCount(site, call->operand(position)->shape(), count_index);
      if (!declared_count.has_value() ||
          (count.has_value() && !(*count == *declared_count))) {
        return std::nullopt;
      }
      count = declared_count;
    }
    if (!count.has_value() || (result.has_value() && !(*result == *count))) {
      return std::nullopt;
    }
    result = count;
  }
  return result;
}

// Sets the boolean attribute `name` in the attribute dictionary of the typed
// FFI call `call` to true. Returns false, and changes nothing, unless the
// dictionary already holds `name` as a boolean that is false: the handler
// checks the attributes it is called with against the ones it declared, so an
// attribute must never be added.
bool SetDeclaredBoolAttribute(HloInstruction* call, absl::string_view name) {
  absl::StatusOr<GpuBackendConfig> config =
      call->backend_config<GpuBackendConfig>();
  const std::string& text =
      config.ok() ? config->custom_call_backend_config().attributes()
                  : call->raw_backend_config_string();
  if (text.empty() || text.front() != '{') {
    return false;
  }
  mlir::MLIRContext context;
  auto dictionary = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
      mlir::parseAttribute(text, &context));
  if (!dictionary) {
    return false;
  }
  llvm::StringRef key(name.data(), name.size());
  auto value = mlir::dyn_cast_or_null<mlir::BoolAttr>(dictionary.get(key));
  if (!value || value.getValue()) {
    return false;
  }
  mlir::NamedAttrList attributes(dictionary);
  attributes.set(key, mlir::BoolAttr::get(&context, true));
  std::string updated;
  llvm::raw_string_ostream stream(updated);
  attributes.getDictionary(&context).print(stream);
  if (config.ok()) {
    config->mutable_custom_call_backend_config()->set_attributes(updated);
    return call->set_backend_config(*config).ok();
  }
  call->set_raw_backend_config_string(updated);
  return true;
}

// True if `instruction` transitively depends on `target` through operands or
// control predecessors.
bool DependsOn(const HloInstruction* instruction,
               const HloInstruction* target) {
  absl::flat_hash_set<const HloInstruction*> visited = {instruction};
  std::vector<const HloInstruction*> worklist = {instruction};
  while (!worklist.empty()) {
    const HloInstruction* current = worklist.back();
    worklist.pop_back();
    if (current == target) {
      return true;
    }
    for (const HloInstruction* operand : current->operands()) {
      if (visited.insert(operand).second) {
        worklist.push_back(operand);
      }
    }
    for (const HloInstruction* predecessor : current->control_predecessors()) {
      if (visited.insert(predecessor).second) {
        worklist.push_back(predecessor);
      }
    }
  }
  return false;
}

class Rewriter {
 public:
  Rewriter(HloModule* module, const se::DeviceDescription& device_description)
      : module_(module), device_description_(device_description) {}

  absl::StatusOr<bool> Run(
      const absl::flat_hash_set<absl::string_view>& execution_threads) {
    ABSL_RETURN_IF_ERROR(RemoveMarkers());
    for (HloComputation* computation :
         module_->MakeNonfusionComputations(execution_threads)) {
      // Readers are visited before the fusions they read, so that a reader
      // that has been bounded is known to read only the rows below its own
      // count.
      std::vector<HloInstruction*> order =
          computation->MakeInstructionPostOrder();
      sums_.clear();
      for (HloInstruction* instruction : order) {
        if (IsS32Scalar(instruction->shape())) {
          Count count = CanonicalCount(instruction);
          if (count.sizes != nullptr) {
            sums_.emplace(count.sizes, instruction);
          }
        }
      }
      for (auto it = order.rbegin(); it != order.rend(); ++it) {
        HloInstruction* instruction = *it;
        if (instruction->opcode() == HloOpcode::kFusion &&
            instruction->fusion_kind() == HloInstruction::FusionKind::kLoop) {
          ABSL_RETURN_IF_ERROR(BoundFusion(instruction));
        } else if (std::optional<CallSite> site = AsCallSite(instruction)) {
          SkipTailFill(*site);
        }
      }
    }
    return changed_;
  }

 private:
  // Only this pass places markers, so one that is already in the module is
  // not trusted: it is replaced by its data operand, and the count that only
  // it used is removed from its fusion. That also makes the pass give the
  // same result when it runs again on its own output.
  absl::Status RemoveMarkers() {
    const HloInstruction* previous = nullptr;
    while (HloInstruction* marker = FindMarker()) {
      HloInstruction* data = marker->mutable_operand(0);
      if (marker == previous || !IsValidPrefixMarker(*marker) ||
          !ShapeUtil::Equal(marker->shape(), data->shape())) {
        return absl::InvalidArgumentError(
            absl::StrCat("Cannot remove ", kValidPrefixCallTarget,
                         " call: ", marker->ToString()));
      }
      ABSL_RETURN_IF_ERROR(marker->ReplaceAllUsesWith(data));
      // Also removes a fusion parameter that only the marker used, together
      // with the operand of the fusion instruction.
      ABSL_RETURN_IF_ERROR(
          marker->parent()->RemoveInstructionAndUnusedOperands(marker));
      previous = marker;
      changed_ = true;
    }
    return absl::OkStatus();
  }

  HloInstruction* FindMarker() {
    for (HloComputation* computation : module_->computations()) {
      for (HloInstruction* instruction : computation->instructions()) {
        if (instruction->IsCustomCall(kValidPrefixCallTarget)) {
          return instruction;
        }
      }
    }
    return nullptr;
  }

  // Collects how the readers of `value`, an instruction of a non-fusion
  // computation, read it.
  Readers ReadersOf(const HloInstruction* value) {
    Readers readers;
    if (value->user_count() == 0 ||
        value == value->parent()->root_instruction()) {
      readers.ReadAllRows("it is a result of its computation or is unused");
      return readers;
    }
    for (HloInstruction* user : value->users()) {
      for (int64_t i = 0; i < user->operand_count() && !readers.all_rows; ++i) {
        if (user->operand(i) == value) {
          AddReader(user, i, &readers);
        }
      }
    }
    return readers;
  }

  void AddReader(HloInstruction* user, int64_t index, Readers* readers) {
    if (user->IsCustomCall(kCublasLtGroupedMatmulCallTarget)) {
      if (GemmReadsRowsBelowGroupSum(user, index)) {
        readers->ReadBelow(Count{nullptr, user->mutable_operand(2)});
      } else {
        readers->ReadAllRows(
            absl::StrCat(user->name(), " does not take it as a row operand"));
      }
      return;
    }
    if (std::optional<CallSite> site = AsCallSite(user);
        site.has_value() &&
        FrontendAttribute(site->call, kValidPrefixReadsAttribute)) {
      if (std::optional<Count> count = CallReadsRowsBelow(*site, index)) {
        readers->ReadBelow(*count);
      } else {
        readers->ReadAllRows(absl::StrCat(
            user->name(), " does not declare how it reads operand ", index));
      }
      return;
    }
    if (user->opcode() != HloOpcode::kFusion) {
      readers->ReadAllRows(
          absl::StrCat(user->name(), " is not a reader that reads a prefix"));
      return;
    }
    FusionReads reads = AnalyzeFusionReads(user, index);
    if (reads.all_rows) {
      readers->ReadAllRows(absl::StrCat(
          user->name(), " reads it through an operation that mixes rows"));
      return;
    }
    for (int64_t parameter : reads.mask_counts) {
      readers->ReadBelow(CanonicalCount(user->mutable_operand(parameter)));
    }
    if (reads.reaches_result) {
      // Row i of the reader's result depends on row i of the value, so the
      // reader reads below a count only if it computes only those rows.
      auto it = bounded_.find(user);
      if (it != bounded_.end()) {
        readers->ReadBelow(it->second);
      } else {
        readers->ReadAllRows(absl::StrCat(
            user->name(), " passes its rows on and is not bounded"));
      }
    }
  }

  // True if the generic loop emitter compiles `fusion`. Other emitters do not
  // know the marker, and some recognize a fusion by the instruction at its
  // root. A marker at the root does not change the choice: it is neither a
  // copy nor one of the operations that select another emitter.
  bool IsCompiledByLoopEmitter(const HloInstruction* fusion) {
    const HloInstruction* root = fusion->fused_expression_root();
    bool copies_parameters = true;
    auto visit_result = [&](const HloInstruction* result) {
      copies_parameters &=
          result->opcode() == HloOpcode::kCopy &&
          result->operand(0)->opcode() == HloOpcode::kParameter;
    };
    if (root->opcode() == HloOpcode::kTuple) {
      for (const HloInstruction* element : root->operands()) {
        visit_result(element);
      }
    } else {
      visit_result(root);
    }
    if (copies_parameters) {
      // Emitted as a memcpy.
      return false;
    }
    for (const HloInstruction* fused :
         fusion->fused_instructions_computation()->instructions()) {
      if (fused->opcode() == HloOpcode::kDynamicUpdateSlice) {
        // May be emitted in place, writing only the updated region.
        return false;
      }
    }
    return HloFusionAnalysis::Create(*fusion, device_description_)
               .emitter_fusion_kind() ==
           HloFusionAnalysis::EmitterFusionKind::kLoop;
  }

  // False if this pass has stopped the producer of `value` from writing all
  // of its rows. The sum that CountInstruction creates reads all of them.
  bool IsWrittenInAllRows(const HloInstruction* value) const {
    if (value->opcode() == HloOpcode::kGetTupleElement) {
      value = value->operand(0);
    }
    return !bounded_.contains(value) && !unfilled_.contains(value);
  }

  // Returns the s32 scalar instruction of `computation` that holds `count`
  // and that `fusion` can take as an operand, creating the sum of the group
  // sizes if needed. Returns nullptr if the count depends on `fusion`.
  HloInstruction* CountInstruction(HloComputation* computation,
                                   const Count& count,
                                   const HloInstruction* fusion) {
    if (count.scalar != nullptr) {
      return DependsOn(count.scalar, fusion) ? nullptr : count.scalar;
    }
    auto it = sums_.find(count.sizes);
    if (it != sums_.end() && !DependsOn(it->second, fusion)) {
      return it->second;
    }
    if (DependsOn(count.sizes, fusion) || !IsWrittenInAllRows(count.sizes)) {
      return nullptr;
    }
    if (add_ == nullptr) {
      HloComputation::Builder builder("valid_prefix_count_add");
      const Shape scalar = ShapeUtil::MakeShape(S32, {});
      HloInstruction* lhs = builder.AddInstruction(
          HloInstruction::CreateParameter(0, scalar, "lhs"));
      HloInstruction* rhs = builder.AddInstruction(
          HloInstruction::CreateParameter(1, scalar, "rhs"));
      builder.AddInstruction(
          HloInstruction::CreateBinary(scalar, HloOpcode::kAdd, lhs, rhs));
      add_ = module_->AddEmbeddedComputation(builder.Build());
    }
    HloInstruction* zero = computation->AddInstruction(
        HloInstruction::CreateConstant(LiteralUtil::CreateR0<int32_t>(0)));
    HloInstruction* sum = computation->AddInstruction(
        HloInstruction::CreateReduce(ShapeUtil::MakeShape(S32, {}), count.sizes,
                                     zero, {0}, add_),
        "valid_prefix_count");
    sums_[count.sizes] = sum;
    changed_ = true;
    return sum;
  }

  // Roots `fusion` at markers with the count `count`.
  void PlaceMarkers(HloInstruction* fusion, HloInstruction* count) {
    HloInstruction* parameter = nullptr;
    for (int64_t i = 0; i < fusion->operand_count(); ++i) {
      if (fusion->operand(i) == count) {
        parameter = fusion->fused_parameter(i);
        break;
      }
    }
    if (parameter == nullptr) {
      parameter = fusion->AddFusionOperand(count);
    }
    HloComputation* body = fusion->fused_instructions_computation();
    auto mark = [&](HloInstruction* data) {
      return body->AddInstruction(HloInstruction::CreateCustomCall(
          data->shape(), {data, parameter}, kValidPrefixCallTarget));
    };
    HloInstruction* root = body->root_instruction();
    if (root->opcode() != HloOpcode::kTuple) {
      body->set_root_instruction(mark(root));
    } else {
      std::vector<HloInstruction*> elements;
      for (HloInstruction* element : root->operands()) {
        elements.push_back(mark(element));
      }
      body->set_root_instruction(
          body->AddInstruction(HloInstruction::CreateTuple(elements)));
      if (root->user_count() == 0) {
        CHECK_OK(body->RemoveInstruction(root));
      }
    }
    changed_ = true;
  }

  // Bounds the loop fusion `fusion` if all of its readers read every one of
  // its results only in the rows below one count.
  absl::Status BoundFusion(HloInstruction* fusion) {
    HloComputation* computation = fusion->parent();
    const Shape& shape = fusion->shape();
    const HloInstruction* root = fusion->fused_expression_root();
    Readers readers;
    if (shape.IsTuple()) {
      // The loop emitter derives the position of every result element from
      // the first result, so all results must have the same dimensions.
      if (root->opcode() != HloOpcode::kTuple || shape.tuple_shapes().empty() ||
          fusion == computation->root_instruction()) {
        return absl::OkStatus();
      }
      for (const Shape& element : shape.tuple_shapes()) {
        if (!HasRowsInMemoryOrder(element) ||
            element.dimensions() != shape.tuple_shapes(0).dimensions()) {
          return absl::OkStatus();
        }
      }
      for (const HloInstruction* user : fusion->users()) {
        if (user->opcode() != HloOpcode::kGetTupleElement) {
          readers.ReadAllRows(
              absl::StrCat(user->name(), " takes the whole tuple"));
          break;
        }
        Readers element_readers = ReadersOf(user);
        if (element_readers.all_rows) {
          readers.ReadAllRows(std::move(element_readers.reason));
          break;
        }
        for (const Count& count : element_readers.counts) {
          readers.ReadBelow(count);
        }
      }
      if (fusion->user_count() == 0) {
        readers.ReadAllRows("it is unused");
      }
    } else {
      if (!HasRowsInMemoryOrder(shape)) {
        return absl::OkStatus();
      }
      readers = ReadersOf(fusion);
    }

    std::optional<Count> count = readers.CommonCount();
    if (!count.has_value()) {
      VLOG(2) << "Not bounding " << fusion->name() << ": "
              << readers.ToString();
      return absl::OkStatus();
    }
    if (!IsCompiledByLoopEmitter(fusion)) {
      VLOG(2) << "Not bounding " << fusion->name()
              << ": it is not compiled by the loop emitter";
      return absl::OkStatus();
    }
    HloInstruction* count_instruction =
        CountInstruction(computation, *count, fusion);
    if (count_instruction == nullptr) {
      VLOG(2) << "Not bounding " << fusion->name() << ": the count "
              << count->ToString() << " depends on it";
      return absl::OkStatus();
    }
    PlaceMarkers(fusion, count_instruction);
    bounded_.emplace(fusion, *count);
    VLOG(2) << "Bounding " << fusion->name() << " by "
            << count_instruction->name() << " = " << count->ToString();
    return absl::OkStatus();
  }

  // Tells the handler of the call at `site` not to fill the rows of a result
  // at or past a count if it declared that it can skip that and every reader
  // of the result reads only rows below the same count.
  void SkipTailFill(const CallSite& site) {
    std::optional<absl::string_view> text =
        FrontendAttribute(site.call, kValidPrefixFillAttribute);
    if (!text.has_value()) {
      return;
    }
    if (Cast<HloCustomCallInstruction>(site.call)->api_version() !=
            CustomCallApiVersion::API_VERSION_TYPED_FFI ||
        (site.outer != site.call &&
         site.outer->fused_expression_root() != site.call)) {
      // The attribute dictionary is that of a typed FFI call, and a wrapping
      // fusion must pass the result on unchanged.
      return;
    }
    // The value is one `result:count:attribute` triple: the attribute is one
    // switch for the whole call.
    std::vector<absl::string_view> fields = absl::StrSplit(*text, ':');
    int64_t result_index;
    int64_t count_index;
    if (fields.size() != 3 || !absl::SimpleAtoi(fields[0], &result_index) ||
        !absl::SimpleAtoi(fields[1], &count_index) || fields[2].empty()) {
      return;
    }
    const Shape& shape = site.outer->shape();
    const bool is_tuple = shape.IsTuple();
    const int64_t result_count =
        is_tuple ? static_cast<int64_t>(shape.tuple_shapes().size()) : 1;
    if (result_index < 0 || result_index >= result_count) {
      return;
    }
    std::optional<Count> written = CallCount(
        site, is_tuple ? shape.tuple_shapes(result_index) : shape, count_index);
    if (!written.has_value()) {
      return;
    }
    Readers readers;
    if (!is_tuple) {
      readers = ReadersOf(site.outer);
    } else if (site.outer == site.outer->parent()->root_instruction()) {
      readers.ReadAllRows("the call is a result of its computation");
    } else {
      bool is_read = false;
      for (const HloInstruction* user : site.outer->users()) {
        if (user->opcode() != HloOpcode::kGetTupleElement) {
          readers.ReadAllRows(
              absl::StrCat(user->name(), " takes the whole tuple"));
          break;
        }
        if (user->tuple_index() != result_index) {
          continue;
        }
        is_read = true;
        Readers element_readers = ReadersOf(user);
        if (element_readers.all_rows) {
          readers.ReadAllRows(std::move(element_readers.reason));
          break;
        }
        for (const Count& count : element_readers.counts) {
          readers.ReadBelow(count);
        }
      }
      if (!is_read) {
        readers.ReadAllRows("the result is unused");
      }
    }
    std::optional<Count> read = readers.CommonCount();
    if (!read.has_value() || !(*read == *written)) {
      VLOG(2) << "Keeping the fill of result " << result_index << " of "
              << site.outer->name() << ": " << readers.ToString();
      return;
    }
    if (SetDeclaredBoolAttribute(site.call, fields[2])) {
      VLOG(2) << "Skipping the fill of result " << result_index << " of "
              << site.outer->name() << " at or past " << written->ToString();
      unfilled_.insert(site.outer);
      changed_ = true;
    }
  }

  HloModule* module_;
  const se::DeviceDescription& device_description_;
  // The fusions bounded so far, with their counts.
  absl::flat_hash_map<const HloInstruction*, Count> bounded_;
  // The calls that were told to skip a fill.
  absl::flat_hash_set<const HloInstruction*> unfilled_;
  // For the computation being processed: an s32 scalar that holds the sum of
  // each s32 vector.
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> sums_;
  // The computation `add(s32, s32)`, created on first use.
  HloComputation* add_ = nullptr;
  bool changed_ = false;
};

}  // namespace

absl::StatusOr<bool> ValidPrefixExtentRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  return Rewriter(module, device_description_).Run(execution_threads);
}

}  // namespace gpu
}  // namespace xla
