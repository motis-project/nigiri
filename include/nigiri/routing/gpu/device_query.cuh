#pragma once

#include <cinttypes>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "nigiri/routing/gpu/device_bitvec.cuh"
#include "nigiri/routing/gpu/device_buffer.cuh"
#include "nigiri/routing/gpu/device_td.cuh"
#include "nigiri/routing/gpu/pinned_host_buffer.cuh"
#include "nigiri/routing/gpu/types.cuh"
#include "nigiri/td_footpath.h"
#include "nigiri/types.h"

namespace nigiri::routing::gpu {

template <typename T>
struct staged_buffer {
  template <typename Range>
  void upload_async(Range const& src, cudaStream_t const stream) {
    pin_.upload_async(dev_, src, stream);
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

  void upload_async(
      bitvec const& is_dest,
      std::vector<std::uint16_t> const& dist_to_dest,
      hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
      std::vector<std::uint16_t> const& lb,
      cudaStream_t const stream) {
    is_intermodal_dest_ = !dist_to_dest.empty();
    td_dest_.upload_async(td_dist_to_dest, stream);
    is_dest_.upload_async(is_dest.blocks_, stream);
    dist_to_dest_.upload_async(dist_to_dest, stream);

    auto dest_locs = std::vector<location_idx_t>{};
    is_dest.for_each_set_bit([&](std::uint64_t const i) {
      dest_locs.push_back(location_idx_t{static_cast<std::uint32_t>(i)});
    });
    dest_locs_.upload_async(dest_locs, stream);

    if (lb.empty()) {  // no lower bounds: zeros
      lb_.dev_.ensure(is_dest.size(), stream);
      async_byte_fill(lb_.dev_, 0, stream);
    } else {
      lb_.upload_async(lb, stream);
    }
  }

  bool is_intermodal_dest_{false};
  staged_buffer<std::uint64_t> is_dest_;
  staged_buffer<std::uint16_t> dist_to_dest_;
  staged_buffer<location_idx_t> dest_locs_;  // dense is_dest_
  staged_buffer<std::uint16_t> lb_;
  td_dest_buffers td_dest_;  // no locations: no td offsets
};

}  // namespace nigiri::routing::gpu
