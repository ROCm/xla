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

#include "xla/stream_executor/rocm/hipdnn_measurement_cache.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "tsl/platform/path.h"
#include "xla/stream_executor/rocm/hipdnn_graph_spec.pb.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/protobuf/dnn.pb.h"
#include "xla/tsl/testing/temporary_directory.h"
#include "xla/tsl/util/proto/proto_matchers.h"

namespace stream_executor::gpu {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::EndsWith;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Optional;
using ::testing::StartsWith;
using ::tsl::proto_testing::EqualsProto;

// What a measurement is about: a graph, a hipDNN and a device.
HipDnnMeasuredGraph Graph(int64_t batch = 2) {
  HipDnnMeasuredGraph graph;
  HipDnnGraphSpec* spec = graph.mutable_spec();
  spec->set_name("conv_fprop");
  spec->set_io_data_type(dnn::DataType::kFloat);
  HipDnnTensorSpec* tensor = spec->add_tensors();
  tensor->set_name("x");
  tensor->set_kind(HipDnnTensorSpec::OPERAND);
  tensor->set_data_type(dnn::DataType::kFloat);
  for (int64_t dim : {batch, int64_t{3}, int64_t{8}, int64_t{8}}) {
    tensor->add_dims(dim);
  }
  graph.set_measured_with("hipdnn-0.7.0/0.6.0[libmiopen_plugin.so]");
  graph.set_device("AMD Instinct MI355X, AMDGPU ISA version: gfx950");
  return graph;
}

// The same with what a measurement found.
HipDnnMeasuredGraph Measured(HipDnnMeasuredGraph graph, int64_t engine_id,
                             double execution_ms) {
  graph.set_engine_id(engine_id);
  graph.set_engine_name(absl::StrCat("ENGINE_", engine_id));
  graph.set_execution_ms(execution_ms);
  graph.set_candidates(absl::StrCat("ENGINE_", engine_id, " ", execution_ms,
                                    " ms (first run 81.5 ms)"));
  graph.set_workspace_size(822673408);
  return graph;
}

HipDnnMeasuredCopy Copy(int64_t byte_size) {
  HipDnnMeasuredCopy copy;
  copy.set_device("AMD Instinct MI355X, AMDGPU ISA version: gfx950");
  copy.set_byte_size(byte_size);
  return copy;
}

class HipDnnMeasurementCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_OK_AND_ASSIGN(
        directory_,
        tsl::testing::TemporaryDirectory::CreateForCurrentTestcase());
  }

  const std::string& directory() const { return directory_->path(); }

  // The files of the cache, without their directory.
  std::vector<std::string> Files() const {
    std::vector<std::string> files;
    tsl::Env::Default()
        ->GetChildren(tsl::io::JoinPath(directory(), "hipdnn"), &files)
        .IgnoreError();
    return files;
  }

  void Write(const std::string& path, const std::string& text) const {
    ASSERT_OK(tsl::WriteStringToFile(tsl::Env::Default(), path, text));
  }

  std::string Read(const std::string& path) const {
    std::string text;
    EXPECT_OK(tsl::ReadFileToString(tsl::Env::Default(), path, &text));
    return text;
  }

  std::optional<tsl::testing::TemporaryDirectory> directory_;
};

TEST_F(HipDnnMeasurementCacheTest, AMeasurementIsFoundByWhatItIsAbout) {
  // A time that takes all the digits of a double.
  const HipDnnMeasuredGraph measured =
      Measured(Graph(), /*engine_id=*/-6748551569128940061, 0.1 + 0.2);
  EXPECT_FALSE(LoadHipDnnMeasuredGraph(directory(), Graph()).has_value());
  StoreHipDnnMeasuredGraph(directory(), measured);

  // Asked for with the graph alone, and with the entry itself.
  EXPECT_THAT(LoadHipDnnMeasuredGraph(directory(), Graph()),
              Optional(EqualsProto(measured)));
  EXPECT_THAT(LoadHipDnnMeasuredGraph(directory(), measured),
              Optional(EqualsProto(measured)));
  const std::optional<HipDnnMeasuredGraph> kept =
      LoadHipDnnMeasuredGraph(directory(), Graph());
  ASSERT_TRUE(kept.has_value());
  EXPECT_EQ(kept->execution_ms(), 0.1 + 0.2);
  EXPECT_EQ(kept->engine_id(), -6748551569128940061);

  // One file, named after the graph, that a person can read.
  ASSERT_THAT(Files(), ElementsAre(AllOf(StartsWith("conv_fprop_"),
                                         EndsWith(".textproto"))));
  EXPECT_EQ(tsl::io::JoinPath(directory(), "hipdnn", Files()[0]),
            HipDnnMeasuredGraphPath(directory(), Graph()));
  EXPECT_THAT(Read(HipDnnMeasuredGraphPath(directory(), Graph())),
              AllOf(HasSubstr("engine_name: \"ENGINE_"),
                    HasSubstr("first run 81.5 ms")));
}

TEST_F(HipDnnMeasurementCacheTest, AMeasurementIsAboutOneGraphDeviceAndStack) {
  StoreHipDnnMeasuredGraph(directory(), Measured(Graph(), 1, 2.5));

  HipDnnMeasuredGraph other_shape = Graph(/*batch=*/4);
  HipDnnMeasuredGraph deterministic = Graph();
  deterministic.set_require_determinism(true);
  HipDnnMeasuredGraph other_stack = Graph();
  other_stack.set_measured_with("hipdnn-0.7.0/0.7.0[libmiopen_plugin.so]");
  HipDnnMeasuredGraph other_device = Graph();
  other_device.set_device("AMD Instinct MI300X, AMDGPU ISA version: gfx942");
  for (const HipDnnMeasuredGraph& other :
       {other_shape, deterministic, other_stack, other_device}) {
    EXPECT_FALSE(LoadHipDnnMeasuredGraph(directory(), other).has_value());
    EXPECT_NE(HipDnnMeasuredGraphPath(directory(), other),
              HipDnnMeasuredGraphPath(directory(), Graph()));
  }

  // Each of them has an entry of its own.
  StoreHipDnnMeasuredGraph(directory(), Measured(deterministic, 2, 3.5));
  EXPECT_THAT(LoadHipDnnMeasuredGraph(directory(), deterministic),
              Optional(EqualsProto(Measured(deterministic, 2, 3.5))));
  EXPECT_THAT(LoadHipDnnMeasuredGraph(directory(), Graph()),
              Optional(EqualsProto(Measured(Graph(), 1, 2.5))));
  EXPECT_THAT(Files(), ::testing::SizeIs(2));
}

TEST_F(HipDnnMeasurementCacheTest, TheLastMeasurementReplacesTheOneBefore) {
  StoreHipDnnMeasuredGraph(directory(), Measured(Graph(), 1, 2.5));
  StoreHipDnnMeasuredGraph(directory(), Measured(Graph(), 2, 1.5));
  EXPECT_THAT(LoadHipDnnMeasuredGraph(directory(), Graph()),
              Optional(EqualsProto(Measured(Graph(), 2, 1.5))));
  // Nothing but the entry is left behind.
  EXPECT_THAT(Files(), ElementsAre(EndsWith(".textproto")));
}

TEST_F(HipDnnMeasurementCacheTest, WhatCannotBeUsedIsNoEntry) {
  const std::string path = HipDnnMeasuredGraphPath(directory(), Graph());
  StoreHipDnnMeasuredGraph(directory(), Measured(Graph(), 1, 2.5));
  const std::string good = Read(path);

  // Not a text proto.
  Write(path, "engine_id: {");
  EXPECT_FALSE(LoadHipDnnMeasuredGraph(directory(), Graph()).has_value());
  // Nothing at all.
  Write(path, "");
  EXPECT_FALSE(LoadHipDnnMeasuredGraph(directory(), Graph()).has_value());
  // The entry of another graph under this name.
  StoreHipDnnMeasuredGraph(directory(), Measured(Graph(/*batch=*/4), 1, 2.5));
  Write(path, Read(HipDnnMeasuredGraphPath(directory(), Graph(/*batch=*/4))));
  EXPECT_FALSE(LoadHipDnnMeasuredGraph(directory(), Graph()).has_value());
  // An entry that does not say what the engine took.
  StoreHipDnnMeasuredGraph(directory(), Measured(Graph(), 1, 0.0));
  EXPECT_FALSE(LoadHipDnnMeasuredGraph(directory(), Graph()).has_value());

  // The entry as it was written is one.
  Write(path, good);
  EXPECT_THAT(LoadHipDnnMeasuredGraph(directory(), Graph()),
              Optional(EqualsProto(Measured(Graph(), 1, 2.5))));
}

TEST_F(HipDnnMeasurementCacheTest, CopiesAreKeptByDeviceAndSize) {
  HipDnnMeasuredCopy measured = Copy(/*byte_size=*/8192);
  measured.set_copy_ms(0.1 + 0.2);
  EXPECT_FALSE(LoadHipDnnMeasuredCopy(directory(), Copy(8192)).has_value());
  StoreHipDnnMeasuredCopy(directory(), measured);
  EXPECT_THAT(LoadHipDnnMeasuredCopy(directory(), Copy(8192)),
              Optional(EqualsProto(measured)));
  EXPECT_EQ(LoadHipDnnMeasuredCopy(directory(), Copy(8192))->copy_ms(),
            0.1 + 0.2);

  EXPECT_FALSE(LoadHipDnnMeasuredCopy(directory(), Copy(4096)).has_value());
  HipDnnMeasuredCopy other_device = Copy(8192);
  other_device.set_device("AMD Instinct MI300X, AMDGPU ISA version: gfx942");
  EXPECT_FALSE(LoadHipDnnMeasuredCopy(directory(), other_device).has_value());
  EXPECT_THAT(Files(), ElementsAre(AllOf(StartsWith("copy_8192_"),
                                         EndsWith(".textproto"))));

  // A copy that took no time was not measured.
  StoreHipDnnMeasuredCopy(directory(), Copy(8192));
  EXPECT_FALSE(LoadHipDnnMeasuredCopy(directory(), Copy(8192)).has_value());
}

TEST_F(HipDnnMeasurementCacheTest, TheDirectoryIsCreatedWhenItIsWrittenTo) {
  const std::string nested = tsl::io::JoinPath(directory(), "not", "there");
  EXPECT_FALSE(LoadHipDnnMeasuredGraph(nested, Graph()).has_value());
  // Looking for an entry creates nothing.
  EXPECT_FALSE(tsl::Env::Default()->FileExists(nested).ok());
  StoreHipDnnMeasuredGraph(nested, Measured(Graph(), 1, 2.5));
  EXPECT_THAT(LoadHipDnnMeasuredGraph(nested, Graph()),
              Optional(EqualsProto(Measured(Graph(), 1, 2.5))));
}

TEST_F(HipDnnMeasurementCacheTest, ADirectoryThatCannotBeWrittenIsNotAnError) {
  // A file where the directory should be.
  const std::string not_a_directory = tsl::io::JoinPath(directory(), "file");
  Write(not_a_directory, "in the way");
  StoreHipDnnMeasuredGraph(not_a_directory, Measured(Graph(), 1, 2.5));
  StoreHipDnnMeasuredCopy(not_a_directory, Copy(8192));
  EXPECT_FALSE(LoadHipDnnMeasuredGraph(not_a_directory, Graph()).has_value());
  EXPECT_FALSE(LoadHipDnnMeasuredCopy(not_a_directory, Copy(8192)).has_value());
  EXPECT_EQ(Read(not_a_directory), "in the way");
  EXPECT_THAT(Files(), IsEmpty());
}

}  // namespace
}  // namespace stream_executor::gpu
