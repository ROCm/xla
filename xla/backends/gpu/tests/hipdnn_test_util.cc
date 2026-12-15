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

#include "xla/backends/gpu/tests/hipdnn_test_util.h"

#include <algorithm>
#include <optional>
#include <string>

#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"

namespace xla {
namespace gpu {

std::optional<std::string> HipDnnUnavailableReason(
    stream_executor::gpu::HipDnn* hipdnn, absl::string_view provider_plugin) {
  if (!stream_executor::gpu::IsHipDnnCompiledIn()) {
    return "XLA was built without hipDNN support (the ROCm toolkit has no "
           "hipDNN frontend 0.6.0 or later).";
  }
  if (hipdnn == nullptr) {
    return "The test device has no hipDNN backend.";
  }
  const absl::StatusOr<stream_executor::gpu::HipDnnInfo> info = hipdnn->Info();
  if (!info.ok()) {
    return absl::StrCat("hipDNN cannot be used on this machine: ",
                        info.status().ToString());
  }
  if (!std::any_of(info->engine_plugins.begin(), info->engine_plugins.end(),
                   [&](const std::string& plugin) {
                     return absl::StrContains(plugin, provider_plugin);
                   })) {
    return absl::StrCat("hipDNN has no '", provider_plugin,
                        "' engine plugin: ", info->Identity());
  }
  return std::nullopt;
}

}  // namespace gpu
}  // namespace xla
