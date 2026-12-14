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

#ifndef XLA_STREAM_EXECUTOR_ROCM_HIPDNN_MEASUREMENT_CACHE_H_
#define XLA_STREAM_EXECUTOR_ROCM_HIPDNN_MEASUREMENT_CACHE_H_

#include <optional>
#include <string>

#include "absl/strings/string_view.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"

// The files in which HipDnn keeps what its measurements found, so that a
// later process does not have to run a graph again to know which engine runs
// it fastest (see HipDnnMeasurementCache in rocm_hipdnn.h). Nothing in here
// needs hipDNN or a device.
//
// An entry is a text proto of its own in the subdirectory "hipdnn" of the
// cache directory, named after a hash of what was measured. Entries are
// written to a temporary file and renamed, so processes that share a
// directory never read half an entry; the last one to measure a graph wins.
//
// The cache is an optimization, and nothing here returns an error: an entry
// that is missing, unreadable or about something else is no entry, and an
// entry that cannot be written is logged and dropped.

namespace stream_executor {
namespace gpu {

// Returns the entry for the graph `measured` identifies (by its spec,
// require_determinism, measured_with and device; the other fields are
// ignored), or nullopt if `directory` has none.
std::optional<HipDnnMeasuredGraph> LoadHipDnnMeasuredGraph(
    absl::string_view directory, const HipDnnMeasuredGraph& measured);

// Keeps `measured` in `directory`, replacing an entry for the same graph.
void StoreHipDnnMeasuredGraph(absl::string_view directory,
                              const HipDnnMeasuredGraph& measured);

// The same for the copy `measured` identifies by its device and byte_size.
std::optional<HipDnnMeasuredCopy> LoadHipDnnMeasuredCopy(
    absl::string_view directory, const HipDnnMeasuredCopy& measured);

void StoreHipDnnMeasuredCopy(absl::string_view directory,
                             const HipDnnMeasuredCopy& measured);

// The file an entry is kept in. Exposed for tests.
std::string HipDnnMeasuredGraphPath(absl::string_view directory,
                                    const HipDnnMeasuredGraph& measured);
std::string HipDnnMeasuredCopyPath(absl::string_view directory,
                                   const HipDnnMeasuredCopy& measured);

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_HIPDNN_MEASUREMENT_CACHE_H_
