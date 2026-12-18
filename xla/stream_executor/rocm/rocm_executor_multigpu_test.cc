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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <vector>

#include "rocm/include/hip/hip_runtime.h"
#include "xla/stream_executor/platform.h"
#include "xla/stream_executor/platform_manager.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/platform/statusor.h"

namespace stream_executor::gpu {
namespace {

TEST(RocmExecutorMultiGpuTest, EnablePeerAccessLeavesNoHipLastError) {
  ASSERT_OK_AND_ASSIGN(Platform * platform,
                       PlatformManager::PlatformWithName("ROCM"));
  ASSERT_GE(platform->VisibleDeviceCount(), 2);
  std::vector<StreamExecutor*> executors;
  for (int i = 0; i < platform->VisibleDeviceCount(); ++i) {
    ASSERT_OK_AND_ASSIGN(StreamExecutor * executor,
                         platform->ExecutorForDevice(i));
    executors.push_back(executor);
  }

  for (StreamExecutor* from : executors) {
    for (StreamExecutor* to : executors) {
      if (from == to) {
        continue;
      }
      const bool can_access = from->CanEnablePeerAccessTo(to);
      // The second call finds peer access already enabled.
      for (int attempt = 0; attempt < 2; ++attempt) {
        (void)hipGetLastError();
        EXPECT_EQ(from->EnablePeerAccessTo(to).ok(), can_access);
        EXPECT_EQ(hipPeekAtLastError(), hipSuccess);
      }
    }
  }
}

}  // namespace
}  // namespace stream_executor::gpu
