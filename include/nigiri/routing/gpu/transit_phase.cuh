#pragma once

#include <cstdint>

#include "nigiri/routing/gpu/device_bitvec.cuh"
#include "nigiri/routing/gpu/device_timetable.cuh"
#include "nigiri/routing/gpu/stride.cuh"

namespace nigiri::routing::gpu {

// fn(w, bits) is called by the whole warp (all lanes, same arguments)
template <typename Fn>
__device__ __forceinline__ void for_each_marked_word(
    cuda::std::span<std::uint32_t> const words, Fn&& fn) {
  auto const lane = get_lane_id();
  auto const n_warps = get_global_warp_stride();
  auto const n = static_cast<unsigned>(words.size());
  for (auto w0 = get_global_warp_id(); w0 < n; w0 += n_warps * kWarpSize) {
    auto const w = w0 + lane * n_warps;
    auto const bits = w < n ? words[w] : 0U;
    for_each_set_bit(
        __ballot_sync(kAllLanes, bits != 0U), [&](unsigned const j) {
          fn(w0 + j * n_warps, static_cast<std::uint32_t>(__shfl_sync(
                                   kAllLanes, bits, static_cast<int>(j))));
        });
  }
}

// f(i) for every set bit i of words (i = word * 32 + bit), a lane per bit of
// a marked word (for_each_marked_word); clear: zero the words
template <typename Fn>
__device__ __forceinline__ void for_each_marked_bit(
    cuda::std::span<std::uint32_t> const words, bool const clear, Fn&& f) {
  auto const lane = get_lane_id();
  for_each_marked_word(words, [&](unsigned const w, std::uint32_t const bits) {
    if (test_bit(&bits, lane)) {
      f(w * kWarpSize + lane);
    }
    if (clear && lane == 0U) {
      words[w] = 0U;
    }
  });
}

using nigiri::for_each_set_bit;

template <typename Fn>
__device__ __forceinline__ void for_each_set_bit(
    device_bitvec<std::uint32_t> const& v, Fn&& f) {
  for_each_marked_word(
      v.blocks_, [&](unsigned const w, std::uint32_t const bits) {
        for_each_set_bit(bits, [&](unsigned const b) { f(w * kWarpSize + b); });
      });
}

// convert station marks -> route / rt_transport marks
// keep(): skips marking if !keep(transport)
template <typename Lists>
__device__ void mark_from_locations(
    device_bitvec<std::uint32_t> const& station_mark,
    Lists const& location_transports,
    device_bitvec<std::uint32_t>& transport_marks,
    std::uint32_t* const any_marked,
    auto&& keep) {
  constexpr auto const kInline = 8U;
  auto const lane = get_lane_id();
  for_each_marked_word(station_mark.blocks_, [&](unsigned const w,
                                                 std::uint32_t const bits) {
    auto const my_i = w * kWarpSize + lane;
    auto n = 0U;
    if (test_bit(&bits, lane) && my_i < location_transports.size()) {
      auto const list = location_transports[location_idx_t{my_i}];
      n = static_cast<unsigned>(list.size());
      if (n != 0U && !*any_marked) {
        atomicOr(any_marked, 1U);
      }
      if (n <= kInline) {
        for (auto j = 0U; j != n; ++j) {
          if (keep(my_i, list[j])) {
            transport_marks.mark(to_idx(list[j]));
          }
        }
        n = 0U;  // done on this lane
      }
    }

    for_each_set_bit(__ballot_sync(kAllLanes, n != 0U), [&](unsigned const b) {
      auto const src_i = __shfl_sync(kAllLanes, my_i, static_cast<int>(b));
      auto const cnt = __shfl_sync(kAllLanes, n, static_cast<int>(b));
      auto const list = location_transports[location_idx_t{src_i}];
      for (auto j = lane; j < cnt; j += kWarpSize) {
        if (keep(src_i, list[j])) {
          transport_marks.mark(to_idx(list[j]));
        }
      }
    });
  });
}

template <typename Lists>
__device__ void mark_from_locations(
    device_bitvec<std::uint32_t> const& stations,
    Lists const& lists,
    device_bitvec<std::uint32_t>& marks,
    std::uint32_t* const any_marked) {
  mark_from_locations(stations, lists, marks, any_marked,
                      [](unsigned, auto) { return true; });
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

// et phase 2: a warp per listed route, a lane per stop.
//   * is_task(r, seq, s, route_stop, task) decides and fills the stop's task
//   * store_task(pos, task) write `task` to index `pos` in the global task buf
// A warp buffers its tasks in shared memory and flushes once the warp
// aggregation buffer is full.
template <typename Task>
__device__ void collect_route_stop_tasks(
    device_timetable const& tt,
    cuda::std::span<std::uint32_t const> const routes,
    std::uint32_t* const count,
    auto&& is_task,
    auto&& store_task) {
  // Aggregate tasks in intermediate buffer to prevent too many atomicAdd.
  constexpr auto kTaskBuf = 64U;
  constexpr auto kMaxWarps = 1024U / kWarpSize;
  __shared__ Task buf[kMaxWarps][kTaskBuf];  // per block - one buffer per warp

  auto const lane = get_lane_id();
  auto const wib = threadIdx.x / kWarpSize;

  // uniform over all lanes via ballot_sync
  auto buf_n = 0U;

  auto const flush = [&]() {
    __syncwarp();  // settle all buffer writes from all lanes
    auto base = 0U;
    if (lane == 0U) {
      // reserves space [base, base + buf_n[
      // for `buf_n` tasks on the global task list
      base = atomicAdd(count, buf_n);
    }
    base = __shfl_sync(kAllLanes, base, 0);  // distribute base to all lanes
    for (auto j = lane; j < buf_n; j += kWarpSize) {
      store_task(base + j, buf[wib][j]);
    }
    __syncwarp();  // don't start writing to buf again before all reads are done
    buf_n = 0U;
  };

  // 1x warp per marked route
  // 1x lane per stop
  for (auto idx = get_global_warp_id(); idx < routes.size();
       idx += get_global_warp_stride()) {
    auto const r = route_idx_t{routes[idx]};
    auto const route_stop_offset = tt.route_stop_offset(r);
    auto const seq = tt.route_location_seq_[r];
    auto const n = static_cast<unsigned>(seq.size());
    for (auto chunk = 0U; chunk < n; chunk += kWarpSize) {
      auto const s = chunk + lane;

      auto task = Task{};  // filled by is_task
      auto const has_task =
          s < n && is_task(r, seq, s, route_stop_offset + s, task);
      auto const task_lanes = __ballot_sync(kAllLanes, has_task);
      if (task_lanes == 0U) {
        continue;
      }

      // too many tasks -> flush
      auto const cnt = static_cast<unsigned>(__popc(task_lanes));
      if (buf_n + cnt > kTaskBuf) {
        flush();
      }

      if (has_task) {
        // number of task lanes before this one
        auto const nth_task_in_warp =
            static_cast<unsigned>(__popc(task_lanes & ((1U << lane) - 1U)));
        buf[wib][buf_n + nth_task_in_warp] = task;
      }

      buf_n += cnt;
    }
  }

  if (buf_n != 0U) {
    flush();
  }
}

}  // namespace nigiri::routing::gpu
