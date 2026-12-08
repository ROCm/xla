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

#include "xla/stream_executor/rocm/hipdnn_frontend_helpers.h"

#include <exception>
#include <string>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "hipdnn_frontend.hpp"

namespace stream_executor {
namespace gpu {
namespace hipdnn_internal {

namespace {

std::string Location(absl::string_view expr, absl::string_view file, int line) {
  return absl::StrCat("\nin ", file, "(", line, "): '", expr, "'");
}

std::string Describe(const hipdnn_frontend::error_t& error) {
  std::string description = absl::StrCat(
      hipdnn_frontend::to_string(error.get_code()), ": ", error.get_message());
  if (error.get_code() == hipdnn_frontend::error_code_t::GRAPH_NOT_SUPPORTED) {
    // hipDNN has a single message for a graph that none of its engines
    // accepts. The engines log why they declined it, but only on request.
    absl::StrAppend(&description,
                    " hipDNN does not report why its engines declined the "
                    "graph; run with HIPDNN_LOG_LEVEL=info to have them log "
                    "the reason.");
  }
  return description;
}

}  // namespace

absl::Status ErrorToStatus(const hipdnn_frontend::error_t& error,
                           absl::string_view expr, absl::string_view file,
                           int line) {
  if (error.is_good()) {
    return absl::OkStatus();
  }
  return absl::InternalError(absl::StrCat("hipDNN error ", Describe(error),
                                          Location(expr, file, line)));
}

absl::Status CurrentExceptionToStatus(absl::string_view expr,
                                      absl::string_view file, int line) {
  try {
    throw;
  } catch (const hipdnn_frontend::error_t& error) {
    return absl::InternalError(
        absl::StrCat("hipDNN threw hipdnn_frontend::Error ", Describe(error),
                     Location(expr, file, line)));
  } catch (const std::exception& exception) {
    return absl::InternalError(
        absl::StrCat("hipDNN threw an exception: ", exception.what(),
                     Location(expr, file, line)));
  } catch (...) {
    return absl::InternalError(
        absl::StrCat("hipDNN threw an exception of an unknown type",
                     Location(expr, file, line)));
  }
}

}  // namespace hipdnn_internal
}  // namespace gpu
}  // namespace stream_executor
