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

#ifndef THIRD_PARTY_HIPDNN_CUDNN_CUDNN_VERSION_H_
#define THIRD_PARTY_HIPDNN_CUDNN_CUDNN_VERSION_H_

// cudnn_version.h as hipDNN provides it.
//
// In a ROCm build this header takes the place of cudnn_version.h of cuDNN: it
// is included by the same path (third_party/gpus/cudnn/cudnn_version.h).
// CUDNN_VERSION, CUDNN_MAJOR, CUDNN_MINOR and CUDNN_PATCHLEVEL are the version
// of cuDNN that the cuDNN compatibility layer of hipDNN is compatible with. It
// is not the version of hipDNN.

#include <hipdnn_compatibility/cudnn/cudnn_runtime_version.h>

#endif  // THIRD_PARTY_HIPDNN_CUDNN_CUDNN_VERSION_H_
