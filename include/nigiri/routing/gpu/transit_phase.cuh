#pragma once

#include <cstdint>

#include "nigiri/routing/gpu/device_bitvec.cuh"
#include "nigiri/routing/gpu/device_timetable.cuh"
#include "nigiri/routing/gpu/stride.cuh"

// The transit phase's preparation, shared by GPU raptor (raptor_impl.cuh) and
// McRAPTOR (mcraptor_impl.cuh).
namespace nigiri::routing::gpu {

// The routes / rt transports (lists) at the stations improved last round into
// marks: a warp per mark word, long lists by the whole warp. any_marked: set
// once a marked station has any (none: the search converged, as CPU raptor).
template <typename Lists>
__device__ void mark_from_locations(
    device_bitvec<std::uint32_t> const& stations,
    Lists const& lists,
    device_bitvec<std::uint32_t>& marks,
    std::uint32_t* const any_marked) {
  constexpr auto const kInline = 8U;
  auto const lane = get_global_thread_id() % kWarpSize;
  auto const n_warps = get_global_stride() / kWarpSize;
  auto const n_blocks = stations.blocks_.size();
  for (auto w = get_global_thread_id() / kWarpSize; w < n_blocks;
       w += n_warps) {
    auto const bits = stations.blocks_[w];
    if (bits == 0U) {  // uniform: all lanes read the same word
      continue;
    }
    auto const my_i = w * kWarpSize + lane;
    auto n = 0U;
    if (((bits >> lane) & 1U) != 0U && my_i < lists.size()) {
      auto const list = lists[location_idx_t{my_i}];
      n = static_cast<unsigned>(list.size());
      if (n != 0U && !*any_marked) {
        atomicOr(any_marked, 1U);
      }
      if (n <= kInline) {
        for (auto j = 0U; j != n; ++j) {
          marks.mark(to_idx(list[j]));
        }
        n = 0U;  // done on this lane
      }
    }
    for_each_set_bit(__ballot_sync(kAllLanes, n != 0U), [&](unsigned const b) {
      auto const src_i = __shfl_sync(kAllLanes, my_i, static_cast<int>(b));
      auto const cnt = __shfl_sync(kAllLanes, n, static_cast<int>(b));
      auto const list = lists[location_idx_t{src_i}];
      for (auto j = lane; j < cnt; j += kWarpSize) {
        marks.mark(to_idx(list[j]));
      }
    });
  }
}

// et phase 1: transform sparse route mark bitset into list of marked routes
__device__ inline void list_marked_routes(
    device_bitvec<std::uint32_t> const& route_mark,
    cuda::std::span<std::uint32_t> const routes,
    std::uint32_t* const count,
    std::uint32_t* const any_marked) {
  auto const gid = get_global_thread_id();
  if (gid == 0U) {
    *any_marked = 0U;
  }
  for (auto w = gid; w < route_mark.blocks_.size(); w += get_global_stride()) {
    auto const word = route_mark.blocks_[w];
    if (word == 0U) {
      continue;
    }
    auto pos = atomicAdd(count, static_cast<unsigned>(__popc(word)));
    for_each_set_bit(word,
                     [&](unsigned const b) { routes[pos++] = w * 32U + b; });
  }
}

// et phase 2: a warp per listed route, a lane per stop. is_task(r, seq, s,
// route_stop) decides (and resets the stop's result), task(pos, route_stop)
// takes the pos-th task (pos counts on, past the task list's end):
// warp-aggregated, one atomicAdd on count per warp and chunk.
template <typename IsTask, typename Task>
__device__ void collect_route_stop_tasks(
    device_timetable const& tt,
    cuda::std::span<std::uint32_t const> const routes,
    std::uint32_t* const count,
    IsTask&& is_task,
    Task&& task) {
  auto const lane = get_global_thread_id() % kWarpSize;
  auto const n_warps = get_global_stride() / kWarpSize;
  for (auto idx = get_global_thread_id() / kWarpSize; idx < routes.size();
       idx += n_warps) {
    auto const r = route_idx_t{routes[idx]};
    auto const route_stop_offset = tt.route_stop_offset(r);
    auto const seq = tt.route_location_seq_[r];
    auto const n = static_cast<unsigned>(seq.size());
    for (auto chunk = 0U; chunk < n; chunk += kWarpSize) {
      auto const s = chunk + lane;
      auto const route_stop = route_stop_offset + s;
      auto const has_task = s < n && is_task(r, seq, s, route_stop);
      auto const task_lanes = __ballot_sync(kAllLanes, has_task);
      if (task_lanes == 0U) {
        continue;
      }
      auto const leader =
          static_cast<int>(__ffs(static_cast<int>(task_lanes))) - 1;
      auto base_pos = 0U;
      if (lane == static_cast<unsigned>(leader)) {
        base_pos = atomicAdd(count, static_cast<unsigned>(__popc(task_lanes)));
      }
      base_pos = __shfl_sync(kAllLanes, base_pos, leader);
      if (has_task) {
        task(base_pos + static_cast<unsigned>(
                            __popc(task_lanes & ((1U << lane) - 1U))),
             route_stop);
      }
    }
  }
}

}  // namespace nigiri::routing::gpu
