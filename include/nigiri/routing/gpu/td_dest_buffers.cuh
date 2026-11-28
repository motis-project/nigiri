#pragma once

#include <cstdint>
#include <vector>

#include "utl/helpers/algorithm.h"

#include "nigiri/td_footpath.h"
#include "nigiri/types.h"

#include "nigiri/routing/gpu/device_buffer.cuh"
#include "nigiri/routing/gpu/device_td.cuh"
#include "nigiri/routing/gpu/pinned_host_buffer.cuh"
#include "nigiri/routing/gpu/types.cuh"

namespace nigiri::routing::gpu {

// A search direction's td egress offsets (q.td_dest_) on the device, for both
// engines: the sorted locations and their offsets as groups.
struct td_dest_buffers {
  void upload(hash_map<location_idx_t, std::vector<td_offset>> const& td,
              cudaStream_t const stream) {
    if (td.empty()) {  // the state may have served a flex query before
      locs_.clear();
      ranges_.clear();
      data_.clear();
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
    locs_pin_.upload(locs_.ensure(locs.size(), stream), locs, stream);
    ranges_pin_.upload(ranges_.ensure(ranges.size(), stream), ranges, stream);
    data_pin_.upload(data_.ensure(data.size(), stream), data, stream);
  }

  cuda::std::span<location_idx_t const> locs() const {
    return {locs_.data(), locs_.size()};
  }
  d_vecvec_view<td_dest_offsets_t> offsets() const {
    return {.data_ = {data_.data(), data_.size()},
            .bucket_starts_ = {ranges_.data(), ranges_.size()}};
  }

  device_buffer<location_idx_t> locs_;
  device_buffer<std::uint32_t> ranges_;
  device_buffer<td_offset> data_;
  pinned_host_buffer<location_idx_t> locs_pin_;
  pinned_host_buffer<std::uint32_t> ranges_pin_;
  pinned_host_buffer<td_offset> data_pin_;
};

}  // namespace nigiri::routing::gpu
