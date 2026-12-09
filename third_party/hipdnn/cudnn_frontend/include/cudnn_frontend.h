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

#ifndef THIRD_PARTY_HIPDNN_CUDNN_FRONTEND_INCLUDE_CUDNN_FRONTEND_H_
#define THIRD_PARTY_HIPDNN_CUDNN_FRONTEND_INCLUDE_CUDNN_FRONTEND_H_

// The cuDNN frontend API as hipDNN provides it.
//
// In a ROCm build this header takes the place of cudnn_frontend.h of NVIDIA's
// cuDNN frontend: it is included by the same path
// (third_party/cudnn_frontend/include/cudnn_frontend.h), and declares the same
// API, which hipDNN implements in the cuDNN compatibility layer of its
// frontend. The sources of XLA that are written against the cuDNN frontend are
// built against it unchanged.

// Older versions of the C library define major() and minor() as macros in
// <sys/types.h> (<sys/sysmacros.h>). hipDNN has members of these names.
#include <sys/sysmacros.h>
#include <sys/types.h>
#undef major
#undef minor

#include <hipdnn_compatibility/cudnn/cudnn_frontend.h>

// The compatibility layer declares the API in a namespace of hipDNN and leaves
// it to its user to give it the name that the cuDNN frontend has.
namespace cudnn_frontend = hipdnn_frontend::compatibility::cudnn_frontend;

// NVIDIA's cudnn_frontend.h includes the CUDA headers that declare the scalar
// types of 16-bit floating point numbers, and code that passes such a scalar to
// the cuDNN frontend names them. For hipDNN's frontend they are these types.
//
// NOLINTBEGIN(bugprone-reserved-identifier)
using __half = ::hipdnn_frontend::half;
using __nv_bfloat16 = ::hipdnn_frontend::bfloat16;
// NOLINTEND(bugprone-reserved-identifier)

#endif  // THIRD_PARTY_HIPDNN_CUDNN_FRONTEND_INCLUDE_CUDNN_FRONTEND_H_
