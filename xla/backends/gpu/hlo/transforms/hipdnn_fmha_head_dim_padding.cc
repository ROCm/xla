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

#include "xla/backends/gpu/hlo/transforms/hipdnn_fmha_head_dim_padding.h"

#include <algorithm>
#include <cstdint>
#include <memory>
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
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/hlo/transforms/hipdnn_custom_call_compiler.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/literal_util.h"
#include "xla/service/gpu/cublas_cudnn.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

using se::gpu::HipDnnGraphSpec;
using se::gpu::HipDnnPlanRequest;
using se::gpu::HipDnnSdpaSpec;
using se::gpu::HipDnnTensorSpec;

// The head dim is the last dimension of every tensor of a fused attention call
// that has one, in both layouts the call can have ([batch, sequence, heads,
// head dim] and [batch, heads, sequence, head dim]).
constexpr int kHeadDimension = 3;

constexpr int64_t kLargestPaddedHeadDim = 1024;

// The operands and the results of a fused attention call that have a head
// dim.
struct HeadDimTensors {
  int64_t head_dim = 0;
  std::vector<int> operands;
  // Indices into the tuple of the results.
  std::vector<int> results;
};

// Returns the tensors of `call` that have a head dim, or nullopt for a call
// this pass does not pad: one that packs sequences, whose tensors do not all
// have one head dim, or which is not shaped as expected.
std::optional<HeadDimTensors> FindHeadDimTensors(
    const HloCustomCallInstruction& call, const HipDnnGraphSpec& spec) {
  if (spec.nodes_size() != 1 || !spec.nodes(0).has_sdpa() ||
      !call.shape().IsTuple()) {
    return std::nullopt;
  }
  const HipDnnSdpaSpec& sdpa = spec.nodes(0).sdpa();
  std::vector<int> tensors = {sdpa.q(), sdpa.k(), sdpa.v()};
  if (sdpa.backward()) {
    if (!sdpa.has_o() || !sdpa.has_d_o() || !sdpa.has_result_dq() ||
        !sdpa.has_result_dk() || !sdpa.has_result_dv()) {
      return std::nullopt;
    }
    tensors.insert(tensors.end(), {sdpa.o(), sdpa.d_o(), sdpa.result_dq(),
                                   sdpa.result_dk(), sdpa.result_dv()});
  } else {
    if (!sdpa.has_result_o()) {
      return std::nullopt;
    }
    tensors.push_back(sdpa.result_o());
  }

  const int operand_count = call.operand_count();
  const int result_count = ShapeUtil::TupleElementCount(call.shape());
  HeadDimTensors found;
  for (const int index : tensors) {
    if (index < 0 || index >= spec.tensors_size()) {
      return std::nullopt;
    }
    const HipDnnTensorSpec& tensor = spec.tensors(index);
    // The operands of the graph are the operands of the call followed by its
    // results.
    const int operand = tensor.operand_index();
    if (tensor.kind() != HipDnnTensorSpec::OPERAND ||
        tensor.has_ragged_offset() || tensor.dims_size() != 4 || operand < 0 ||
        operand >= operand_count + result_count) {
      return std::nullopt;
    }
    const bool is_result = operand >= operand_count;
    const Shape& shape =
        is_result ? call.shape().tuple_shapes(operand - operand_count)
                  : call.operand(operand)->shape();
    const int64_t head_dim = tensor.dims(kHeadDimension);
    if (shape.dimensions().size() != 4 ||
        shape.dimensions(kHeadDimension) != head_dim ||
        (found.head_dim != 0 && found.head_dim != head_dim)) {
      return std::nullopt;
    }
    found.head_dim = head_dim;
    if (is_result) {
      found.results.push_back(operand - operand_count);
    } else {
      found.operands.push_back(operand);
    }
  }
  // An instruction may be more than one operand of a call.
  absl::c_sort(found.operands);
  found.operands.erase(
      std::unique(found.operands.begin(), found.operands.end()),
      found.operands.end());
  return found;
}

Shape WithHeadDim(const Shape& shape, int64_t head_dim) {
  Shape padded = shape;
  padded.set_dimensions(kHeadDimension, head_dim);
  return padded;
}

// The shape of the results of `call` with the head dim `head_dim`.
Shape PaddedResultShape(const HloCustomCallInstruction& call,
                        const HeadDimTensors& tensors, int64_t head_dim) {
  Shape shape = call.shape();
  for (const int result : tensors.results) {
    shape.mutable_tuple_shapes(result)->set_dimensions(kHeadDimension,
                                                       head_dim);
  }
  return shape;
}

// `call` with `operands` and the head dim `head_dim`.
std::unique_ptr<HloInstruction> PaddedCall(
    const HloCustomCallInstruction& call, const HeadDimTensors& tensors,
    int64_t head_dim, absl::Span<HloInstruction* const> operands) {
  std::unique_ptr<HloInstruction> padded = call.CloneWithNewOperands(
      PaddedResultShape(call, tensors, head_dim), operands);
  if (call.layout_constrained()) {
    std::vector<Shape> operand_shapes = call.operand_shapes_with_layout();
    for (const int operand : tensors.operands) {
      operand_shapes[operand] = WithHeadDim(operand_shapes[operand], head_dim);
    }
    Cast<HloCustomCallInstruction>(padded.get())
        ->set_operand_shapes_with_layout(std::move(operand_shapes));
  }
  return padded;
}

// Whether hipDNN has an engine for `call` once its head dim is `head_dim`.
bool HasEngineWithHeadDim(se::gpu::HipDnn& hipdnn,
                          const HipDnnPlanRequest& request,
                          const HloCustomCallInstruction& call,
                          const HeadDimTensors& tensors, int64_t head_dim) {
  // What the call would look like, on operands that only have a shape. The
  // module is not touched before a head dim is found.
  std::vector<std::unique_ptr<HloInstruction>> stand_ins;
  std::vector<HloInstruction*> operands;
  for (int i = 0; i < call.operand_count(); ++i) {
    const Shape& shape = call.operand(i)->shape();
    stand_ins.push_back(HloInstruction::CreateParameter(
        i,
        absl::c_binary_search(tensors.operands, i)
            ? WithHeadDim(shape, head_dim)
            : shape,
        absl::StrCat("operand_", i)));
    operands.push_back(stand_ins.back().get());
  }
  const std::unique_ptr<HloInstruction> padded =
      PaddedCall(call, tensors, head_dim, operands);
  const absl::StatusOr<HipDnnGraphSpec> spec =
      HipDnnFmhaSpec(*Cast<HloCustomCallInstruction>(padded.get()));
  return spec.ok() && hipdnn.Probe(*spec, request).ok();
}

// Replaces `call` by the same call on operands whose head dim is padded with
// zeros to `head_dim`, and by slices of its results.
absl::Status PadHeadDim(HloCustomCallInstruction* call,
                        const HeadDimTensors& tensors, int64_t head_dim) {
  HloComputation* computation = call->parent();
  std::vector<HloInstruction*> operands(call->operands().begin(),
                                        call->operands().end());
  for (const int index : tensors.operands) {
    HloInstruction* operand = operands[index];
    HloInstruction* zero =
        computation->AddInstruction(HloInstruction::CreateConstant(
            LiteralUtil::Zero(operand->shape().element_type())));
    PaddingConfig padding =
        MakeNoPaddingConfig(operand->shape().dimensions().size());
    padding.mutable_dimensions(kHeadDimension)
        ->set_edge_padding_high(head_dim - tensors.head_dim);
    // The pad keeps the layout of the operand, which is the one the call
    // asks for.
    operands[index] = computation->AddInstruction(
        HloInstruction::CreatePad(WithHeadDim(operand->shape(), head_dim),
                                  operand, zero, padding),
        &operand->metadata());
  }
  HloInstruction* padded_call = computation->AddInstruction(
      PaddedCall(*call, tensors, head_dim, operands));

  // The results are read with get-tuple-elements (RunImpl checked that).
  const std::vector<HloInstruction*> users = call->users();
  for (HloInstruction* user : users) {
    const int index = user->tuple_index();
    HloInstruction* result = computation->AddInstruction(
        HloInstruction::CreateGetTupleElement(padded_call, index),
        &user->metadata());
    if (absl::c_linear_search(tensors.results, index)) {
      const Shape& shape = user->shape();
      const std::vector<int64_t> starts(shape.dimensions().size(), 0);
      const std::vector<int64_t> strides(shape.dimensions().size(), 1);
      result = computation->AddInstruction(
          HloInstruction::CreateSlice(shape, result, starts, shape.dimensions(),
                                      strides),
          &user->metadata());
    }
    // Replacing the last one removes the call they read as well.
    ABSL_RETURN_IF_ERROR(computation->ReplaceInstruction(user, result));
  }
  return absl::OkStatus();
}

}  // namespace

std::vector<int64_t> HipDnnFmhaPaddedHeadDims(int64_t head_dim) {
  std::vector<int64_t> padded;
  if (head_dim <= 0) {
    return padded;
  }
  if (head_dim % 8 != 0) {
    padded.push_back(head_dim + 8 - head_dim % 8);
  }
  for (int64_t power_of_two = 1; power_of_two <= kLargestPaddedHeadDim;
       power_of_two *= 2) {
    if (power_of_two > head_dim &&
        (padded.empty() || power_of_two > padded.back())) {
      padded.push_back(power_of_two);
    }
  }
  return padded;
}

absl::StatusOr<bool> HipDnnFmhaHeadDimPadding::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HipDnnPlanRequest request;
  request.require_determinism = require_determinism_;
  // The head dim a graph is padded to, if any. The layers of a model are the
  // same graph: hipDNN is asked about it once.
  absl::flat_hash_map<std::string, std::optional<int64_t>> padded_head_dims;
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      // The results of the calls JAX emits are read with get-tuple-elements,
      // which is where the slices go.
      if (computation->IsMarkedAsDead(instruction) ||
          !IsCustomCallTofMHA(*instruction) || instruction->users().empty() ||
          instruction == computation->root_instruction() ||
          !absl::c_all_of(instruction->users(), [](const HloInstruction* user) {
            return user->opcode() == HloOpcode::kGetTupleElement;
          })) {
        continue;
      }
      HloCustomCallInstruction* call =
          Cast<HloCustomCallInstruction>(instruction);
      // A call without a graph is the compiler's to report.
      const absl::StatusOr<HipDnnGraphSpec> spec = HipDnnFmhaSpec(*call);
      if (!spec.ok()) {
        continue;
      }
      const std::optional<HeadDimTensors> tensors =
          FindHeadDimTensors(*call, *spec);
      std::string key;
      if (!tensors.has_value() ||
          !tsl::SerializeToStringDeterministic(*spec, &key)) {
        continue;
      }
      auto [it, is_new] = padded_head_dims.try_emplace(std::move(key));
      if (is_new) {
        // Anything but "no engine takes the graph" does not depend on the
        // head dim: hipDNN cannot be used, or the graph is wrong.
        if (absl::IsUnimplemented(hipdnn_->Probe(*spec, request).status())) {
          for (const int64_t head_dim :
               HipDnnFmhaPaddedHeadDims(tensors->head_dim)) {
            if (HasEngineWithHeadDim(*hipdnn_, request, *call, *tensors,
                                     head_dim)) {
              it->second = head_dim;
              break;
            }
          }
        }
      }
      if (!it->second.has_value()) {
        continue;
      }
      VLOG(1) << "hipDNN has no"
              << (require_determinism_ ? " deterministic" : "")
              << " engine for " << call->name() << " with head dim "
              << tensors->head_dim << ": padding the head dim to "
              << *it->second;
      ABSL_RETURN_IF_ERROR(PadHeadDim(call, *tensors, *it->second));
      changed = true;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
