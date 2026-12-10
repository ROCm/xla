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

// Wrappers around hipDNN that do not need a device: loading the library,
// asking for its version, and turning its errors into statuses. The counterpart
// of xla/stream_executor/cuda/cudnn_api_wrappers.h.
//
// hipDNN is used through the cuDNN compatibility layer of its frontend, which
// is why the hipDNN types here have cuDNN names.

#ifndef XLA_STREAM_EXECUTOR_ROCM_HIPDNN_API_WRAPPERS_H_
#define XLA_STREAM_EXECUTOR_ROCM_HIPDNN_API_WRAPPERS_H_

#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "third_party/cudnn_frontend/include/cudnn_frontend.h"
#include "xla/stream_executor/semantic_version.h"

namespace stream_executor {
namespace rocm {

// Loads hipDNN at the first call, and returns whether it is usable: OK, or
// why not, in a way that tells a user what to do about it. Every later call
// returns the outcome of the first.
//
// hipDNN is an optional part of a ROCm installation, and XLA does not link it:
// the frontend of hipDNN, which is header-only, loads the backend library when
// it is first called. This function has to return OK before any other call
// into the frontend. It loads the backend library from the ROCm installation
// that the loaded MIOpen library is part of, unless the environment variable
// HIPDNN_BACKEND_LIBRARY_PATH names another directory, and has the frontend
// use that one.
absl::Status LoadHipDnn();

// Returns the version of the loaded hipDNN backend library as the library
// states it ("MAJOR.MINOR.PATCH.TWEAK"), or an error if hipDNN cannot be
// loaded. Loads it if it is not loaded.
absl::StatusOr<std::string> GetLoadedHipDnnVersionString();

// Returns the version of the loaded hipDNN backend library, or an error if
// hipDNN cannot be loaded. Loads it if it is not loaded.
absl::StatusOr<SemanticVersion> GetLoadedHipDnnVersion();

// Returns the version of the hipDNN frontend that XLA is built with.
SemanticVersion GetHipDnnFrontendVersion();

// Returns the file names of the engine plugins that hipDNN loaded for
// `handle`. hipDNN loads its engines as plugins when a handle is created, and
// skips the ones it cannot load without an error.
absl::StatusOr<std::vector<std::string>> GetLoadedHipDnnEnginePlugins(
    cudnnHandle_t handle);

// What to tell a user who asked for hipDNN where it cannot be used.
std::string HipDnnInstallationHint();

// Converts a status of hipDNN's cuDNN C API to an absl::Status of type
// absl::StatusCode::kInternal. If `detail` is non-empty, it is appended to the
// error message.
absl::Status ToStatus(cudnnStatus_t status, absl::string_view detail = "");

// Calls `fn`, which calls into the frontend of hipDNN, and returns what it
// returns: an absl::Status or an absl::StatusOr.
//
// The frontend of hipDNN is built with exceptions, the other XLA sources are
// not built to have exceptions pass through them. The frontend reports its
// errors as values, but the libraries below it may throw. Every call into the
// frontend is made from within a call of this function, which returns an
// exception as a status.
template <typename Fn>
auto CatchHipDnnExceptions(Fn&& fn) -> decltype(std::forward<Fn>(fn)()) {
  try {
    return std::forward<Fn>(fn)();
  } catch (const std::exception& e) {
    return absl::InternalError(
        absl::StrCat("hipDNN threw an exception: ", e.what()));
  } catch (...) {
    return absl::InternalError("hipDNN threw an exception of unknown type.");
  }
}

}  // namespace rocm
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_HIPDNN_API_WRAPPERS_H_
