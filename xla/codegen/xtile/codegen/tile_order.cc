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

#include <algorithm>
#include <cstdint>
#include <limits>

#include "absl/log/check.h"

namespace xla::xtile {

bool TileOrderIsActive(const TileOrderParams& p) {
  // The emitted arithmetic is i32; `group_size * n_tiles` is the only
  // intermediate that can exceed the grid size.
  constexpr int64_t kMax = std::numeric_limits<int32_t>::max();
  return p.group_size > 1 && p.num_xcds >= 1 && p.rows > 1 && p.n_tiles >= 1 &&
         p.num_tiles() <= kMax && p.group_size * p.n_tiles <= kMax;
}

int64_t RemapTileId(const TileOrderParams& p, int64_t id) {
  CHECK_GE(id, 0);
  CHECK_LT(id, p.num_tiles());
  if (!TileOrderIsActive(p)) {
    return id;
  }

  if (p.num_xcds > 1) {
    // XCD `id % num_xcds` owns `per_xcd + (xcd < extra)` ids; the offsets tile
    // [0, num_tiles) exactly.
    const int64_t per_xcd = p.num_tiles() / p.num_xcds;
    const int64_t extra = p.num_tiles() % p.num_xcds;
    const int64_t xcd = id % p.num_xcds;
    id = xcd * per_xcd + std::min(xcd, extra) + id / p.num_xcds;
  }

  // Visit `group_size` consecutive rows per column, then move on.
  const int64_t width = p.group_size * p.n_tiles;
  const int64_t first_row = id / width * p.group_size;
  // The last group is short when rows % group_size != 0.
  const int64_t gs = std::min(p.rows - first_row, p.group_size);
  const int64_t rem = id % width;
  return (first_row + rem % gs) * p.n_tiles + rem / gs;
}

}  // namespace xla::xtile
