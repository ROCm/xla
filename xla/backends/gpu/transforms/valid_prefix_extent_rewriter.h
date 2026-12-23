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

#ifndef XLA_BACKENDS_GPU_TRANSFORMS_VALID_PREFIX_EXTENT_REWRITER_H_
#define XLA_BACKENDS_GPU_TRANSFORMS_VALID_PREFIX_EXTENT_REWRITER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/device_description.h"

namespace xla {
namespace gpu {

// Bounds loop fusions to the rows that are read.
//
// Some values are padded: they have a static number of rows N (the size of
// dimension 0) of which only the first n, a run-time count, carry data. This
// pass finds loop fusions whose result is read by nobody at or past row n and
// roots them at the marker `xla.valid_prefix(result, n)` (see
// valid_prefix_extent.h), which makes the loop emitter skip those rows.
//
// The pass runs after every instruction has been wrapped in a fusion and
// decides each fusion from its readers. A reader reads a value only in rows
// below a count when it is
//
//  * a hipBLASLt grouped GEMM whose ragged dimension is dimension 0 and that
//    takes the value as a row operand; the count is the sum of its group
//    sizes;
//  * a custom call that declares so with the frontend attribute
//    `valid_prefix_reads`, bare or wrapped in a dynamic-slice fusion; the
//    count is the operand that the attribute names;
//  * a fusion in which every path from the value to the fusion result
//    preserves rows and either ends at the on-true operand of
//    `select(iota(dimension 0) < broadcast(n), value, fill)`, with the count
//    n, or reaches the result of a fusion that this pass has itself bounded,
//    with that fusion's count.
//
// A fusion is bounded only if all of its readers read it below the same
// count: one s32 scalar instruction, or sums of one group-size vector. Any
// other reader, or readers that disagree, leave the fusion computing all N
// rows. The pass adds the count as a fusion operand, and creates the sum of
// the group sizes when the computation does not have it yet (run
// FusionWrapper afterwards to wrap it).
//
// A custom call may also declare, with the frontend attribute
// `valid_prefix_fill`, that it fills the rows of a result at or past a count
// and can be told not to. The pass sets the named boolean attribute of the
// call when every reader of that result reads it below the same count.
//
// Only this pass places markers. One that is already in the module is not
// trusted: it is replaced by its data operand before anything else, so the
// pass gives the same result when it runs again on its own output.
class ValidPrefixExtentRewriter : public HloModulePass {
 public:
  explicit ValidPrefixExtentRewriter(
      const se::DeviceDescription& device_description)
      : device_description_(device_description) {}

  absl::string_view name() const override {
    return "valid-prefix-extent-rewriter";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  const se::DeviceDescription& device_description_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_VALID_PREFIX_EXTENT_REWRITER_H_
