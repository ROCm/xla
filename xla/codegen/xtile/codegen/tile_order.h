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

#ifndef XLA_CODEGEN_XTILE_CODEGEN_TILE_ORDER_H_
#define XLA_CODEGEN_XTILE_CODEGEN_TILE_ORDER_H_

#include <cstdint>

namespace xla::xtile {

// L2-aware tile order for a flat `[0, rows * n_tiles)` grid that is
// delinearized row-major over `(rows, n_tiles)`.
//
// Two stages, see `RemapTileId`:
//  1. XCD remap: undoes the round-robin dispatch of workgroup `i` to XCD
//     `i % num_xcds`, so that each XCD gets a contiguous range of tile ids.
//  2. Grouped swizzle: visits `group_size` consecutive rows per column, the
//     Triton GROUP_SIZE_M pattern.
//
// Callers choose what `rows` and `n_tiles` mean: the generic dot order folds
// all leading dimensions into `rows`, while the kRaggedContracting order folds
// the trailing (K_tiles, N_tiles) pair into `n_tiles`.
struct TileOrderParams {
  int64_t rows = 0;        // Slow-varying block count.
  int64_t n_tiles = 0;     // Fastest-varying block count.
  int64_t num_xcds = 0;    // 0 = unknown, disables the reordering entirely.
  int64_t group_size = 1;  // <= 1 disables the reordering entirely.

  int64_t num_tiles() const { return rows * n_tiles; }
};

// Whether `RemapTileId` is anything but the identity for these parameters.
bool TileOrderIsActive(const TileOrderParams& p);

// Host-side reference for the emitted arithmetic. A permutation of
// `[0, p.num_tiles())`. `id` must be in that range.
int64_t RemapTileId(const TileOrderParams& p, int64_t id);

}  // namespace xla::xtile

#endif  // XLA_CODEGEN_XTILE_CODEGEN_TILE_ORDER_H_
