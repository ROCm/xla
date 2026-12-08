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

#include "xla/codegen/xtile/codegen/tile_order.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <set>
#include <vector>

#include "absl/strings/str_cat.h"

namespace xla::xtile {
namespace {

std::vector<int64_t> RemapAll(const TileOrderParams& p) {
  std::vector<int64_t> out;
  out.reserve(p.num_tiles());
  for (int64_t id = 0; id < p.num_tiles(); ++id) {
    out.push_back(RemapTileId(p, id));
  }
  return out;
}

void ExpectIsPermutation(const TileOrderParams& p,
                         const std::vector<int64_t>& remapped) {
  std::vector<bool> seen(p.num_tiles(), false);
  for (int64_t id = 0; id < p.num_tiles(); ++id) {
    const int64_t r = remapped[id];
    ASSERT_GE(r, 0);
    ASSERT_LT(r, p.num_tiles());
    ASSERT_FALSE(seen[r]) << "duplicate " << r;
    seen[r] = true;
  }
}

TEST(TileOrderTest, InactiveCasesAreTheIdentity) {
  for (const TileOrderParams& p : {
           TileOrderParams{8, 8, 8, 1},   // group_size <= 1.
           TileOrderParams{8, 8, 0, 8},   // Unknown XCD count.
           TileOrderParams{1, 64, 8, 8},  // rows <= 1.
       }) {
    EXPECT_FALSE(TileOrderIsActive(p));
    for (int64_t id = 0; id < p.num_tiles(); ++id) {
      EXPECT_EQ(RemapTileId(p, id), id);
    }
  }
}

// The ragged-dot order relies on this: it does not guard against n_tiles == 1.
TEST(TileOrderTest, SingleColumnIsTheIdentity) {
  TileOrderParams p{37, 1, 1, 8};
  ASSERT_TRUE(TileOrderIsActive(p));
  for (int64_t id = 0; id < p.num_tiles(); ++id) {
    EXPECT_EQ(RemapTileId(p, id), id);
  }
}

TEST(TileOrderTest, IsAPermutationOverTheSweep) {
  for (int64_t rows : {2, 3, 7, 8, 9, 16, 37}) {
    for (int64_t n_tiles : {2, 3, 8, 13}) {
      for (int64_t num_xcds : {1, 2, 8}) {
        for (int64_t group_size : {4, 8, 16}) {
          TileOrderParams p{rows, n_tiles, num_xcds, group_size};
          SCOPED_TRACE(absl::StrCat("rows=", rows, " n_tiles=", n_tiles,
                                    " X=", num_xcds, " G=", group_size));
          ASSERT_TRUE(TileOrderIsActive(p));
          ExpectIsPermutation(p, RemapAll(p));
        }
      }
    }
  }
}

TEST(TileOrderTest, EachXcdTouchesFewRows) {
  // rows * n_tiles is divisible by neither the XCD count nor group_size.
  constexpr int64_t kNumXcds = 8;
  constexpr int64_t kGroupSize = 8;
  constexpr int64_t kRows = 37;
  constexpr int64_t kNTiles = 13;
  TileOrderParams p{kRows, kNTiles, kNumXcds, kGroupSize};

  // An XCD owns a contiguous range of ids after the XCD remap, so after the
  // swizzle it spans at most ceil(count / (G * n_tiles)) + 1 row groups.
  const int64_t per_xcd = p.num_tiles() / kNumXcds + 1;
  const int64_t max_rows =
      ((per_xcd + kGroupSize * kNTiles - 1) / (kGroupSize * kNTiles) + 1) *
      kGroupSize;
  ASSERT_LT(max_rows, kRows);

  std::vector<std::set<int64_t>> rows_per_xcd(kNumXcds);
  for (int64_t id = 0; id < p.num_tiles(); ++id) {
    rows_per_xcd[id % kNumXcds].insert(RemapTileId(p, id) / kNTiles);
  }
  for (int64_t xcd = 0; xcd < kNumXcds; ++xcd) {
    EXPECT_LE(static_cast<int64_t>(rows_per_xcd[xcd].size()), max_rows)
        << "xcd " << xcd;
  }
}

TEST(TileOrderTest, GroupedSwizzleWithoutXcdRemapMatchesTriton) {
  // rows=4, n_tiles=3, G=2: two groups of two rows, column-major within a
  // group.
  TileOrderParams p{4, 3, 1, 2};
  EXPECT_THAT(RemapAll(p),
              ::testing::ElementsAre(0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11));
}

TEST(TileOrderTest, ShortLastGroup) {
  // rows=3, n_tiles=2, G=2: the second group holds a single row.
  TileOrderParams p{3, 2, 1, 2};
  EXPECT_THAT(RemapAll(p), ::testing::ElementsAre(0, 2, 1, 3, 4, 5));
}

}  // namespace
}  // namespace xla::xtile
