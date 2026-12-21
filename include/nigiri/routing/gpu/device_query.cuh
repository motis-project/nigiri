#pragma once

#include <cinttypes>
#include <algorithm>
#include <array>
#include <limits>
#include <ranges>
#include <span>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "nigiri/for_each_meta.h"
#include "nigiri/routing/dijkstra.h"
#include "nigiri/routing/gpu/device_bitvec.cuh"
#include "nigiri/routing/gpu/device_buffer.cuh"
#include "nigiri/routing/gpu/device_td.cuh"
#include "nigiri/routing/gpu/pinned_host_buffer.cuh"
#include "nigiri/routing/gpu/types.cuh"
#include "nigiri/routing/query.h"
#include "nigiri/routing/start_times.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/special_stations.h"
#include "nigiri/td_footpath.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace nigiri::routing::gpu {

template <typename T>
struct staged_buffer {
  template <typename Range>
  T* upload_async(Range const& src, cudaStream_t const stream) {
    return pin_.upload_async(dev_, src, stream);
  }

  template <typename Fill>
  void upload_async(std::size_t const n,
                    Fill&& fill,
                    cudaStream_t const stream) {
    auto* const d = dev_.ensure(n, stream);
    if (n != 0U) {
      auto* const p = pin_.ensure(n);
      fill(p);
      CUDA_CHECK(
          cudaMemcpyAsync(d, p, n * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
  }

  T* download_async(std::size_t const n, cudaStream_t const stream) {
    return pin_.download_async(dev_, n, stream);
  }

  void reserve(std::size_t const n, cudaStream_t const stream) {
    dev_.ensure(n, stream);
    dev_.clear();
    pin_.ensure(n);
  }

  device_buffer<T> dev_;
  pinned_host_buffer<T> pin_;
};

struct td_dest_buffers {
  void upload_async(hash_map<location_idx_t, std::vector<td_offset>> const& td,
                    cudaStream_t const stream) {
    if (td.empty()) {  // the state may have served a flex query before
      locs_.dev_.clear();
      ranges_.dev_.clear();
      data_.dev_.clear();
      return;
    }

    auto locs = std::vector<location_idx_t>{};
    locs.reserve(td.size());
    for (auto const& [l, _] : td) {
      locs.push_back(l);
    }
    utl::sort(locs);  // hash_map order is not deterministic

    auto ranges = std::vector<std::uint32_t>{0U};
    auto data = std::vector<td_offset>{};
    for (auto const l : locs) {
      auto const& v = td.at(l);
      data.insert(end(data), begin(v), end(v));
      ranges.push_back(static_cast<std::uint32_t>(data.size()));
    }

    locs_.upload_async(locs, stream);
    ranges_.upload_async(ranges, stream);
    data_.upload_async(data, stream);
  }

  cuda::std::span<location_idx_t const> locs() const {
    return to_view(locs_.dev_);
  }

  d_vecvec_view<td_dest_offsets_t> offsets() const {
    return {.data_ = to_view(data_.dev_),
            .bucket_starts_ = to_view(ranges_.dev_)};
  }

  staged_buffer<location_idx_t> locs_;
  staged_buffer<std::uint32_t> ranges_;
  staged_buffer<td_offset> data_;
};

struct device_query_view {
  device_bitvec<std::uint64_t const> is_dest_;
  d_vecmap_view<location_idx_t, std::uint16_t const> dist_to_dest_;
  cuda::std::span<location_idx_t const> dest_locs_;
  cuda::std::span<location_idx_t const> td_dest_locs_;
  d_vecvec_view<td_dest_offsets_t> td_dest_;
  d_vecmap_view<location_idx_t, std::uint16_t const> lb_;
};

// A search direction's query data on the device
struct device_query {
  device_query_view view() const {
    return {.is_dest_ = {to_view(is_dest_.dev_)},
            .dist_to_dest_ = {to_view(dist_to_dest_.dev_)},
            .dest_locs_ = to_view(dest_locs_.dev_),
            .td_dest_locs_ = td_dest_.locs(),
            .td_dest_ = td_dest_.offsets(),
            .lb_ = {to_view(lb_.dev_)}};
  }

  void set(timetable const& tt,
           rt_timetable const* rtt,
           query const& q,
           direction const dir,
           bool const with_lb,
           cudaStream_t const stream) {
    auto const n = rtt == nullptr ? tt.n_locations() : rtt->n_locations();
    is_intermodal_dest_ =
        q.dest_match_mode_ == location_match_mode::kIntermodal;

    if (is_intermodal_dest_) {
      dest_locs_.upload_async(
          std::array{get_special_station(special_station::kEnd)}, stream);
    } else {
      auto const dests =
          collect_destinations(tt, rtt, q.destination_, q.dest_match_mode_);
      dest_locs_.upload_async(dests | std::views::transform(&offset::target_),
                              stream);
    }

    auto const n_blocks = (n + 63U) / 64U;
    is_dest_.upload_async(
        n_blocks,
        [&](std::uint64_t* const blocks) {
          std::fill_n(blocks, n_blocks, std::uint64_t{0U});
          for (auto const l :
               std::span{dest_locs_.pin_.ptr_, dest_locs_.dev_.size()}) {
            blocks[to_idx(l) / 64U] |= std::uint64_t{1U} << (to_idx(l) % 64U);
          }
        },
        stream);

    dist_to_dest_.upload_async(
        is_intermodal_dest_ ? n : 0U,
        [&](std::uint16_t* const dist) {
          std::fill_n(dist, n, std::numeric_limits<std::uint16_t>::max());
          for (auto const& [_, d] : q.destination_) {
            auto const duration =
                static_cast<std::uint16_t>(d.duration_.count());
            for_each_meta(tt, rtt, location_match_mode::kIntermodal, d.target_,
                          [&](location_idx_t const l) {
                            dist[to_idx(l)] =
                                std::min(dist[to_idx(l)], duration);
                          });
          }
        },
        stream);

    td_dest_.upload_async(q.td_dest_, stream);

    lb_host_.clear();
    if (with_lb) {
      dijkstra(tt, rtt, q, dir, lb_host_);
    }
    lb_.upload_async(lb_host_, stream);  // empty: no lower bounds
  }

  bool is_intermodal_dest_{false};
  staged_buffer<std::uint64_t> is_dest_;
  staged_buffer<std::uint16_t> dist_to_dest_;
  staged_buffer<location_idx_t> dest_locs_;  // dense is_dest_
  staged_buffer<std::uint16_t> lb_;
  std::vector<std::uint16_t> lb_host_;
  td_dest_buffers td_dest_;  // no locations: no td offsets
};

}  // namespace nigiri::routing::gpu
