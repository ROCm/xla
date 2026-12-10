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

#include "xla/stream_executor/plugin_registry.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "xla/stream_executor/blas.h"
#include "xla/stream_executor/dnn.h"
#include "xla/stream_executor/platform_id.h"

namespace stream_executor {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;

// The registry is a singleton and has no way to remove a factory, so every
// test registers with a platform of its own.
PLATFORM_DEFINE_ID(kRegisterPlatformId, PluginRegistryTestRegister);
PLATFORM_DEFINE_ID(kRegisterOrReplacePlatformId,
                   PluginRegistryTestRegisterOrReplace);
PLATFORM_DEFINE_ID(kReplacePlatformId, PluginRegistryTestReplace);
PLATFORM_DEFINE_ID(kOtherKindPlatformId, PluginRegistryTestOtherKind);

dnn::DnnSupport* FirstDnnFactory(StreamExecutor*) { return nullptr; }
dnn::DnnSupport* SecondDnnFactory(StreamExecutor*) { return nullptr; }
blas::BlasSupport* BlasFactory(StreamExecutor*) { return nullptr; }

TEST(PluginRegistryTest, RegisterFactoryKeepsTheFirstFactory) {
  PluginRegistry* registry = PluginRegistry::Instance();
  EXPECT_FALSE(registry->HasFactory(kRegisterPlatformId, PluginKind::kDnn));
  EXPECT_THAT(
      registry->GetFactory<PluginRegistry::DnnFactory>(kRegisterPlatformId),
      StatusIs(absl::StatusCode::kFailedPrecondition));

  EXPECT_OK(registry->RegisterFactory<PluginRegistry::DnnFactory>(
      kRegisterPlatformId, "first", &FirstDnnFactory));
  EXPECT_THAT(registry->RegisterFactory<PluginRegistry::DnnFactory>(
                  kRegisterPlatformId, "second", &SecondDnnFactory),
              StatusIs(absl::StatusCode::kAlreadyExists));

  EXPECT_TRUE(registry->HasFactory(kRegisterPlatformId, PluginKind::kDnn));
  EXPECT_THAT(
      registry->GetFactory<PluginRegistry::DnnFactory>(kRegisterPlatformId),
      IsOkAndHolds(&FirstDnnFactory));
}

TEST(PluginRegistryTest, RegisterOrReplaceFactoryRegistersWithoutAFactory) {
  PluginRegistry* registry = PluginRegistry::Instance();
  EXPECT_FALSE(
      registry->HasFactory(kRegisterOrReplacePlatformId, PluginKind::kDnn));

  registry->RegisterOrReplaceFactory<PluginRegistry::DnnFactory>(
      kRegisterOrReplacePlatformId, "first", &FirstDnnFactory);

  EXPECT_TRUE(
      registry->HasFactory(kRegisterOrReplacePlatformId, PluginKind::kDnn));
  EXPECT_THAT(registry->GetFactory<PluginRegistry::DnnFactory>(
                  kRegisterOrReplacePlatformId),
              IsOkAndHolds(&FirstDnnFactory));
}

TEST(PluginRegistryTest, RegisterOrReplaceFactoryReplacesTheFactory) {
  PluginRegistry* registry = PluginRegistry::Instance();
  EXPECT_OK(registry->RegisterFactory<PluginRegistry::DnnFactory>(
      kReplacePlatformId, "first", &FirstDnnFactory));

  registry->RegisterOrReplaceFactory<PluginRegistry::DnnFactory>(
      kReplacePlatformId, "second", &SecondDnnFactory);

  EXPECT_THAT(
      registry->GetFactory<PluginRegistry::DnnFactory>(kReplacePlatformId),
      IsOkAndHolds(&SecondDnnFactory));

  // A plugin that registers later the usual way does not take the place back.
  EXPECT_THAT(registry->RegisterFactory<PluginRegistry::DnnFactory>(
                  kReplacePlatformId, "first", &FirstDnnFactory),
              StatusIs(absl::StatusCode::kAlreadyExists));
  EXPECT_THAT(
      registry->GetFactory<PluginRegistry::DnnFactory>(kReplacePlatformId),
      IsOkAndHolds(&SecondDnnFactory));
}

TEST(PluginRegistryTest, RegisterOrReplaceFactoryLeavesOtherKindsAlone) {
  PluginRegistry* registry = PluginRegistry::Instance();
  EXPECT_OK(registry->RegisterFactory<PluginRegistry::BlasFactory>(
      kOtherKindPlatformId, "blas", &BlasFactory));
  EXPECT_OK(registry->RegisterFactory<PluginRegistry::DnnFactory>(
      kOtherKindPlatformId, "first", &FirstDnnFactory));

  registry->RegisterOrReplaceFactory<PluginRegistry::DnnFactory>(
      kOtherKindPlatformId, "second", &SecondDnnFactory);

  EXPECT_THAT(
      registry->GetFactory<PluginRegistry::BlasFactory>(kOtherKindPlatformId),
      IsOkAndHolds(&BlasFactory));
  EXPECT_THAT(
      registry->GetFactory<PluginRegistry::DnnFactory>(kOtherKindPlatformId),
      IsOkAndHolds(&SecondDnnFactory));
}

}  // namespace
}  // namespace stream_executor
