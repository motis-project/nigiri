#pragma once

#include <cstddef>
#include <algorithm>
#include <memory>

#include "nigiri/routing/gpu/cccl.cuh"

#include "thrust/device_vector.h"

#include "utl/verify.h"

#include "nigiri/routing/gpu/device_buffer.cuh"
#include "nigiri/routing/gpu/device_query.cuh"
#include "nigiri/routing/gpu/device_timetable.cuh"
#include "nigiri/routing/gpu/earliest_transport.cuh"
#include "nigiri/routing/gpu/journey_pod.h"
#include "nigiri/routing/gpu/mcraptor_impl.cuh"
#include "nigiri/routing/gpu/pinned_host_buffer.cuh"
#include "nigiri/routing/gpu/raptor.h"
#include "nigiri/routing/gpu/timetable_impl.cuh"
#include "nigiri/routing/gpu/types.cuh"
#include "nigiri/routing/limits.h"

namespace nigiri::routing::gpu {

struct gpu_mc_impl;  // mcraptor.cuh

struct gpu_raptor_state::impl {
  // mc != nullptr: BM-RAPTOR state, its mc buffers live in the scalar ones
  impl(gpu_timetable const& gtt, gpu_mcraptor_limits const* mc)
      : gtt_{&gtt}, tt_{gtt.impl_->to_device_timetable()} {
    auto const n_locations = static_cast<std::size_t>(tt_.n_locations_);
    auto const n_route_stops = tt_.route_of_stop_.data_.size();
    if (mc != nullptr) {
      mc_n_tasks_ = std::min<std::size_t>(n_route_stops,
                                          mc->et_tasks_.value_or(kEtTaskMax));
      mc_arena_cap_ =
          mc->breadcrumbs_.has_value()
              ? std::size_t{*mc->breadcrumbs_}
              : std::clamp(n_locations * kArenaSizeLocationFactorHeuristic,
                           std::size_t{kArenaMin}, std::size_t{kArenaMax});
      mc_bag_pool_cap_ = mc->bag_pool_blocks_.value_or(
          std::clamp(tt_.n_locations_ / 2U, kBagPoolMin, kBagPoolMax));
      utl::verify(
          mc_arena_cap_ < mc_label::kDemoted,
          "gpu mcraptor: {} breadcrumbs exceed the label's {}-bit index",
          mc_arena_cap_, mc_label::kBreadcrumbBits);
    }
    cudaStreamCreate(&stream_);

    et_result_.resize(n_route_stops, kEtInvalid);  // all-invalid between rounds
    et_task_list_.resize(std::max(
        n_route_stops,
        (mc_et_task_bytes() + sizeof(et_task) - 1U) / sizeof(et_task)));
    et_task_count_.resize(1U);
    route_list_.resize(tt_.n_routes_);
    route_list_count_.resize(1U);

    // the state is bound to this timetable for its whole lifetime -> all
    // buffers are allocated once here; the selective-clear scheme requires an
    // all-invalid (0xFF) start
    time_at_dest_.resize(kMaxTransfers + 2);
    round_times_.resize(std::max(n_locations * (kMaxTransfers + 4U),
                                 mc == nullptr ? 0U : mc_round_time_words()),
                        ~std::uint64_t{0U});
    auto* const rows = ptr(round_times_) + n_locations * (kMaxTransfers + 2U);
    tmp_ = {rows, n_locations};
    best_ = {rows + n_locations, n_locations};
    auto const n_loc_words = n_bitvec_words(tt_.n_locations_);
    station_mark_.resize(n_loc_words);
    prev_station_mark_.resize(n_loc_words);
    route_mark_.resize(n_bitvec_words(tt_.n_routes_));
    round_touched_stride_ = n_loc_words;
    round_touched_.resize(static_cast<std::size_t>(round_touched_stride_) *
                          (kMaxTransfers + 2U));
    any_marked_.resize(1U);
    done_.resize(1U);
    bounds_dev_[0].ensure(n_locations * (kMaxTransfers + 2U), stream_);
  }

  // Work still queued on the stream (e.g. the selective clears at the end of
  // a query) would otherwise run on the buffers the members free below.
  ~impl();

  // mc buffers: breadcrumbs + task list in et_task_list_; bags, chain heads,
  // pool + chain links in round_times_
  std::size_t mc_et_task_bytes() const {
    return mc_arena_cap_ * sizeof(mc_breadcrumb) +
           mc_n_tasks_ * sizeof(route_stop_idx_t);
  }
  std::size_t mc_n_bags() const {
    return std::size_t{tt_.n_locations_} * kBagInlineSize;
  }
  std::size_t mc_pool_at() const {
    return mc_n_bags() + (tt_.n_locations_ + 1U) / 2U;
  }
  std::size_t mc_links_at() const {
    return mc_pool_at() + std::size_t{mc_bag_pool_cap_} * kBagPoolBlockSize;
  }
  std::size_t mc_round_time_words() const {
    return mc_links_at() + (mc_bag_pool_cap_ + 1U) / 2U;
  }

  // the only per-query sizing: the rt timetable may be absent or may have
  // grown (rt updates) since the last query on this state
  void resize_rt(unsigned const n_rt_transports) {
    rt_transport_mark_.ensure(n_bitvec_words(n_rt_transports), stream_);
  }

  gpu_timetable const* gtt_;
  // gpu_raptor_state(gtt, gpu_mcraptor_limits): GPU McRAPTOR / BM-RAPTOR
  std::unique_ptr<gpu_mc_impl> mc_;
  std::size_t mc_n_tasks_{0U};
  std::size_t mc_arena_cap_{0U};
  std::uint32_t mc_bag_pool_cap_{0U};

  thrust::device_vector<std::uint32_t> any_marked_;
  thrust::device_vector<std::uint32_t> done_;
  pinned_host_buffer<std::uint32_t> done_pin_;

  // 16bit time | 48bit breadcrumb
  thrust::device_vector<std::uint64_t> time_at_dest_;
  thrust::device_vector<std::uint64_t> round_times_;  // + tmp_, best_ rows
  cuda::std::span<std::uint64_t> tmp_;
  cuda::std::span<std::uint64_t> best_;

  thrust::device_vector<std::uint32_t> station_mark_;
  thrust::device_vector<std::uint32_t> prev_station_mark_;
  thrust::device_vector<std::uint32_t> route_mark_;
  device_buffer<std::uint32_t> rt_transport_mark_;  // zeroed by next_start_time
  thrust::device_vector<std::uint32_t> round_touched_;
  std::uint32_t round_touched_stride_{0U};
  bool has_reusable_round_times_{false};

  // per-direction query data: [0]=fwd, [1]=bwd
  device_query query_[2];
  device_query no_dest_;  // engines without destinations (bmrap's bounds)

  pinned_host_buffer<std::pair<location_idx_t, unixtime_t>> starts_;
  device_buffer<std::pair<location_idx_t, unixtime_t>> starts_dev_;

  // reusable reconstruction buffers
  device_buffer<gpu_journey> rec_out_;
  pinned_host_buffer<gpu_journey> rec_host_out_;

  device_timetable tt_;

  thrust::device_vector<packed_trip_t> et_result_;
  // et_result_ is all-invalid between rounds unless the mc phase used it
  bool et_result_dirty_{false};
  thrust::device_vector<et_task> et_task_list_;
  thrust::device_vector<std::uint32_t> et_task_count_;
  thrust::device_vector<std::uint32_t> route_list_;
  thrust::device_vector<std::uint32_t> route_list_count_;

  // fill_bounds() slots, n_locations x (kMaxTransfers + 2): 0 = the ping's
  // (pong, bmrap's tau_arr^->), 1 = bmrap's tau_dep^<- (BM-RAPTOR states only)
  device_buffer<delta_t> bounds_dev_[2];

  cudaStream_t stream_;
};

}  // namespace nigiri::routing::gpu
