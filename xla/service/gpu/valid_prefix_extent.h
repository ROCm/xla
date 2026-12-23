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

#ifndef XLA_SERVICE_GPU_VALID_PREFIX_EXTENT_H_
#define XLA_SERVICE_GPU_VALID_PREFIX_EXTENT_H_

#include <cstdint>
#include <optional>

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla::gpu {

// Custom-call target of the valid-prefix marker,
//
//   marked = custom-call(data, n), custom_call_target="xla.valid_prefix"
//
// `marked` has the shape and element type of `data`, and `n` is an s32 scalar.
// Rows [0, n) of `marked` (indices along dimension 0) equal those of `data`;
// rows at or past n are unspecified. The marker is internal to the GPU
// compiler: ValidPrefixExtentRewriter places it at the root of a loop fusion
// after proving that no reader of the fusion result observes a row at or past
// n, and the loop emitter then skips the loads, computation and stores for
// those rows. Treating the marker as the identity on `data` is always correct.
inline constexpr absl::string_view kValidPrefixCallTarget = "xla.valid_prefix";

// Frontend attribute by which the library that lowers a custom call declares
// which of the call's operands it reads only as a prefix of rows. The value is
// a comma-separated list of `operand:count` pairs of operand indices, e.g.
// "0:5,2:7": the handler reads operand 0 only in rows below the count held by
// operand 5, and operand 2 only in rows below the count held by operand 7. A
// count operand is an s32 scalar, or an s32 vector whose sum is the count; the
// handler reads a count operand in full. The handler must not write into a
// declared operand. XLA cannot check the
// declaration; it is a promise made by the library. The attribute is not
// passed to the handler.
inline constexpr absl::string_view kValidPrefixReadsAttribute =
    "valid_prefix_reads";

// Frontend attribute by which the library declares that the handler fills the
// tail of a result and can be told not to. The value is one
// `result:count:attribute` triple, e.g. "0:9:skip_tail_fill": the handler
// writes result 0 (the tuple element index, 0 for an array result) in rows
// below the count held by operand 9 and fills the rows at or past it, unless
// the boolean call attribute `skip_tail_fill`, which the handler declares and
// the library lowers as false, is true. ValidPrefixExtentRewriter sets that
// attribute to true when every reader of the result reads only rows below the
// same count.
inline constexpr absl::string_view kValidPrefixFillAttribute =
    "valid_prefix_fill";

// The valid prefix of a fusion result.
struct ValidPrefixExtent {
  // Fusion operand that holds the s32 scalar row count n.
  int64_t operand_index;
  // Size of dimension 0 of every fusion result.
  int64_t capacity;
};

// Returns true if `instruction` is a well-formed valid-prefix marker: a
// two-operand custom call whose result has the shape of its non-scalar array
// data operand and whose second operand is an s32 scalar.
bool IsValidPrefixMarker(const HloInstruction& instruction);

// Returns the valid prefix of `fusion`, if it has one.
//
// A fusion has a valid prefix when its root is a marker whose count is a
// fusion parameter, or a tuple whose elements are all such markers, name the
// same parameter and have the same dimensions. A marker anywhere else in the
// fused computation is the identity on its data operand and does not give the
// fusion a valid prefix, so no fact about rows is ever derived through the
// instructions of a fusion.
std::optional<ValidPrefixExtent> GetValidPrefixExtent(
    const HloInstruction& fusion);

}  // namespace xla::gpu

#endif  // XLA_SERVICE_GPU_VALID_PREFIX_EXTENT_H_
