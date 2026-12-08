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

#include <stdexcept>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "hipdnn_frontend.hpp"

namespace stream_executor::gpu {
namespace {

namespace fe = hipdnn_frontend;

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;
using ::testing::Not;

// Stand-ins for calls into the hipDNN frontend.
fe::error_t Succeed() { return {}; }

fe::error_t Fail(fe::error_code_t code) {
  return {code, "the message of hipDNN"};
}

fe::error_t ThrowError() {
  throw fe::error_t(fe::error_code_t::INVALID_VALUE, "the message of hipDNN");
}

fe::error_t ThrowStandardException() {
  throw std::runtime_error("what the exception says");
}

int ThrowSomethingElse() { throw 42; }

TEST(HipDnnFrontendHelpersTest, ConvertsAnErrorObject) {
  EXPECT_THAT(HIPDNN_FRONTEND_STATUS(Succeed()), IsOk());
  EXPECT_THAT(
      HIPDNN_FRONTEND_STATUS(Fail(fe::error_code_t::HIPDNN_BACKEND_ERROR)),
      StatusIs(
          absl::StatusCode::kInternal,
          AllOf(HasSubstr("HIPDNN_BACKEND_ERROR: the message of hipDNN"),
                HasSubstr("hipdnn_frontend_helpers_test.cc"),
                HasSubstr("'Fail(fe::error_code_t::HIPDNN_BACKEND_ERROR)'"),
                Not(HasSubstr("HIPDNN_LOG_LEVEL")))));
}

TEST(HipDnnFrontendHelpersTest, SaysHowToFindOutWhyAGraphIsNotSupported) {
  EXPECT_THAT(
      HIPDNN_FRONTEND_STATUS(Fail(fe::error_code_t::GRAPH_NOT_SUPPORTED)),
      StatusIs(absl::StatusCode::kInternal,
               AllOf(HasSubstr("GRAPH_NOT_SUPPORTED: the message of hipDNN"),
                     HasSubstr("HIPDNN_LOG_LEVEL=info"))));
}

TEST(HipDnnFrontendHelpersTest, ConvertsAnException) {
  EXPECT_THAT(HIPDNN_FRONTEND_STATUS(ThrowError()),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("INVALID_VALUE: the message of hipDNN"),
                             HasSubstr("'ThrowError()'"))));
  EXPECT_THAT(HIPDNN_FRONTEND_STATUS(ThrowStandardException()),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("what the exception says"),
                             HasSubstr("'ThrowStandardException()'"))));
  EXPECT_THAT(HIPDNN_FRONTEND_STATUS(ThrowSomethingElse()),
              StatusIs(absl::StatusCode::kInternal,
                       AllOf(HasSubstr("unknown type"),
                             HasSubstr("'ThrowSomethingElse()'"))));
}

TEST(HipDnnFrontendHelpersTest, EvaluatesAnExpressionThatIsNotAnError) {
  int value = 0;
  EXPECT_THAT(HIPDNN_FRONTEND_STATUS(value = 7), IsOk());
  EXPECT_EQ(value, 7);

  EXPECT_THAT(HIPDNN_FRONTEND_STATUS(value = ThrowSomethingElse()),
              StatusIs(absl::StatusCode::kInternal));
  EXPECT_EQ(value, 7);
}

TEST(HipDnnFrontendHelpersTest, ReturnsFromTheFunctionOnAnError) {
  bool reached_the_end = false;
  auto succeed = [&]() -> absl::Status {
    RETURN_IF_HIPDNN_FRONTEND_ERROR(Succeed());
    reached_the_end = true;
    RETURN_HIPDNN_FRONTEND_STATUS(Succeed());
  };
  EXPECT_THAT(succeed(), IsOk());
  EXPECT_TRUE(reached_the_end);

  reached_the_end = false;
  auto fail = [&]() -> absl::Status {
    RETURN_IF_HIPDNN_FRONTEND_ERROR(ThrowError());
    reached_the_end = true;
    return absl::OkStatus();
  };
  EXPECT_THAT(fail(), StatusIs(absl::StatusCode::kInternal));
  EXPECT_FALSE(reached_the_end);

  auto return_failure = [&]() -> absl::Status {
    RETURN_HIPDNN_FRONTEND_STATUS(Fail(fe::error_code_t::INVALID_VALUE));
  };
  EXPECT_THAT(return_failure(), StatusIs(absl::StatusCode::kInternal,
                                         HasSubstr("INVALID_VALUE")));
}

}  // namespace
}  // namespace stream_executor::gpu
