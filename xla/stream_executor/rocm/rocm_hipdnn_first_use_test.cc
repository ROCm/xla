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

// hipDNN's frontend resolves its backend library once per process, on its
// first call of any kind. The compiler's first call describes a graph: it asks
// hipDNN whether it has an engine for a convolution before anything asks what
// hipDNN is. This test makes that call the first one of its process, which is
// why it is a test binary of its own. The test target ships the hipDNN runtime
// XLA was built against, in a runfiles tree the loader only finds through a
// relative rpath, so the backend only loads if XLA told hipDNN where it is
// before that first call.

#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/stream_executor/rocm/rocm_dnn_hipdnn.h"
#include "xla/stream_executor/rocm/rocm_hipdnn.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/util/proto/parse_text_proto.h"

namespace stream_executor::gpu {
namespace {

using ::tsl::proto_testing::ParseTextProtoOrDie;

TEST(RocmHipDnnFirstUseTest, TheFirstCallMayDescribeAGraph) {
  if (!IsHipDnnCompiledIn()) {
    GTEST_SKIP() << "XLA was built without hipDNN support.";
  }
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("ROCM"));
  ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                       platform->ExecutorForDevice(0));
  ASSERT_OK_AND_ASSIGN(HipDnn * hipdnn, GetHipDnn(executor));

  // A 3x3 convolution of a [2,3,6,5] input with four filters.
  const HipDnnGraphSpec spec = ParseTextProtoOrDie<HipDnnGraphSpec>(R"pb(
    name: "conv_fprop"
    io_data_type: kFloat
    tensors {
      kind: OPERAND
      name: "x"
      data_type: kFloat
      dims: [ 2, 3, 6, 5 ]
      strides: [ 90, 30, 5, 1 ]
      operand_index: 0
    }
    tensors {
      kind: OPERAND
      name: "w"
      data_type: kFloat
      dims: [ 4, 3, 3, 3 ]
      strides: [ 27, 9, 3, 1 ]
      operand_index: 1
    }
    tensors {
      kind: OPERAND
      name: "y"
      data_type: kFloat
      dims: [ 2, 4, 6, 5 ]
      strides: [ 120, 30, 5, 1 ]
      operand_index: 2
    }
    nodes {
      name: "conv"
      conv {
        kind: FPROP
        lhs: 0
        rhs: 1
        result: 2
        pre_padding: [ 1, 1 ]
        post_padding: [ 1, 1 ]
        stride: [ 1, 1 ]
        dilation: [ 1, 1 ]
      }
    }
  )pb");
  const absl::StatusOr<HipDnnPlanInfo> plan =
      hipdnn->Probe(spec, HipDnnPlanRequest());

  // Whatever the probe found, hipDNN itself must have loaded.
  ASSERT_OK_AND_ASSIGN(const HipDnnInfo info, hipdnn->Info());
  if (info.engine_plugins.empty()) {
    GTEST_SKIP() << "hipDNN " << info.backend_version
                 << " loaded no engine plugins, so it cannot run any graph.";
  }
  ASSERT_OK(plan);
  EXPECT_NE(plan->engine_id, 0);
  EXPECT_EQ(hipdnn->stats().plans_built, 1);
}

}  // namespace
}  // namespace stream_executor::gpu
