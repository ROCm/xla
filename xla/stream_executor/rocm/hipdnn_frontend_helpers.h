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

// The hipDNN counterpart of xla/stream_executor/cuda/cudnn_frontend_helpers.h.
//
// hipDNN's frontend reports failures as error objects, as cuDNN's does, but
// unlike cuDNN's it can also throw: it is header-only code that cannot be built
// without exceptions, and it throws hipdnn_frontend::Error, which does not
// derive from std::exception, as well as standard exceptions. XLA is not
// exception safe, so every expression that calls into hipDNN goes through one
// of the macros below, which turn an error object and an exception alike into
// an absl::Status that names the expression.
//
// Code that uses the macros must be compiled with -fexceptions.

#ifndef XLA_STREAM_EXECUTOR_ROCM_HIPDNN_FRONTEND_HELPERS_H_
#define XLA_STREAM_EXECUTOR_ROCM_HIPDNN_FRONTEND_HELPERS_H_

// The C library defines major() and minor() as macros in <sys/types.h> before
// glibc 2.28, and the hipDNN frontend has a struct with members of these names.
#include <sys/types.h>
#undef major
#undef minor

#include <type_traits>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/string_view.h"
#include "hipdnn_frontend.hpp"

namespace stream_executor {
namespace gpu {

// Evaluates to the absl::Status of `expr`, an expression that calls into
// hipDNN. The status is an error if `expr` is a hipDNN error object that
// reports a failure, or if evaluating `expr` throws. A value of any other
// type is discarded: assign it to a variable inside `expr` to keep it.
#define HIPDNN_FRONTEND_STATUS(expr)                     \
  ::stream_executor::gpu::hipdnn_internal::CallFrontend( \
      [&]() -> decltype(auto) { return (expr); }, #expr, __FILE__, __LINE__)

#define RETURN_IF_HIPDNN_FRONTEND_ERROR(expr) \
  ABSL_RETURN_IF_ERROR(HIPDNN_FRONTEND_STATUS(expr))

#define RETURN_HIPDNN_FRONTEND_STATUS(expr) return HIPDNN_FRONTEND_STATUS(expr)

namespace hipdnn_internal {

// Converts a hipDNN error object to a status that names `expr`, the expression
// that produced it.
absl::Status ErrorToStatus(const hipdnn_frontend::error_t& error,
                           absl::string_view expr, absl::string_view file,
                           int line);

// Converts the exception that is being handled to a status that names `expr`,
// the expression that threw it. Must be called from a catch clause.
absl::Status CurrentExceptionToStatus(absl::string_view expr,
                                      absl::string_view file, int line);

template <typename Call>
absl::Status CallFrontend(Call&& call, absl::string_view expr,
                          absl::string_view file, int line) {
  try {
    if constexpr (std::is_convertible_v<std::invoke_result_t<Call>,
                                        const hipdnn_frontend::error_t&>) {
      return ErrorToStatus(std::forward<Call>(call)(), expr, file, line);
    } else {
      static_cast<void>(std::forward<Call>(call)());
      return absl::OkStatus();
    }
  } catch (...) {
    return CurrentExceptionToStatus(expr, file, line);
  }
}

}  // namespace hipdnn_internal

}  // namespace gpu
}  // namespace stream_executor

#endif  // XLA_STREAM_EXECUTOR_ROCM_HIPDNN_FRONTEND_HELPERS_H_
