#pragma once

#include <memory>

#include "nigiri/routing/gpu/cccl.cuh"

#include "thrust/device_vector.h"

#include "nigiri/routing/gpu/device_buffer.cuh"
#include "nigiri/routing/gpu/device_query.cuh"
#include "nigiri/routing/gpu/device_timetable.cuh"
#include "nigiri/routing/gpu/earliest_transport.cuh"
#include "nigiri/routing/gpu/journey_pod.h"
#include "nigiri/routing/gpu/pinned_host_buffer.cuh"
#include "nigiri/routing/gpu/raptor.h"
#include "nigiri/routing/gpu/timetable_impl.cuh"
#include "nigiri/routing/gpu/types.cuh"
#include "nigiri/routing/limits.h"

namespace nigiri::routing::gpu {

struct gpu_mc_impl;  // mcraptor.cuh

struct gpu_raptor_state::impl {
  explicit impl(gpu_timetable const& gtt)
      : gtt_{&gtt}, tt_{gtt.impl_->to_device_timetable()} {
    cudaStreamCreate(&stream_);

    auto const n_route_stops = tt_.route_of_stop_.data_.size();
    et_result_.resize(n_route_stops, kEtInvalid);  // all-invalid between rounds
    et_task_list_.resize(n_route_stops);
    et_task_count_.resize(1U);
    route_list_.resize(tt_.n_routes_);
    route_list_count_.resize(1U);

    // the state is bound to this timetable for its whole lifetime -> all
    // n_locations/n_routes-sized buffers are allocated once here; the
    // selective-clear scheme requires an all-invalid (0xFF) start
    time_at_dest_.resize(kMaxTransfers + 2);
    round_times(static_cast<std::size_t>(tt_.n_locations_) *
                (kMaxTransfers + 4U));  // + tmp_, best_
    auto const n_loc_words = n_bitvec_words(tt_.n_locations_);
    station_mark_.resize(n_loc_words);
    prev_station_mark_.resize(n_loc_words);
    route_mark_.resize(n_bitvec_words(tt_.n_routes_));
    round_touched_stride_ = n_loc_words;
    round_touched_.resize(static_cast<std::size_t>(round_touched_stride_) *
                          (kMaxTransfers + 2U));
    any_marked_.resize(1U);
    done_.resize(1U);
    bounds_dev_[0].ensure(
        static_cast<std::size_t>(tt_.n_locations_) * (kMaxTransfers + 2U),
        stream_);
  }

  // Work still queued on the stream (e.g. the selective clears at the end of
  // a query) would otherwise run on the buffers the members free below.
  ~impl();

  // The storage of round_times_, tmp_ and best_ (the mc buffers share it),
  // grown to at least n words: all-invalid.
  std::uint64_t* round_times(std::size_t const n) {
    if (round_times_.size() < n) {
      round_times_.resize(n);
      async_byte_fill(round_times_, 0xFF, stream_);
      auto const n_locations = static_cast<std::size_t>(tt_.n_locations_);
      auto* const rows = ptr(round_times_) + n_locations * (kMaxTransfers + 2U);
      tmp_ = {rows, n_locations};
      best_ = {rows + n_locations, n_locations};
    }
    return ptr(round_times_);
  }

  // the only per-query sizing: the rt timetable may be absent or may have
  // grown (rt updates) since the last query on this state
  void resize_rt(unsigned const n_rt_transports) {
    rt_transport_mark_.ensure(n_bitvec_words(n_rt_transports), stream_);
  }

  gpu_timetable const* gtt_;
  // gpu_raptor_state(gtt, gpu_mcraptor_limits): GPU McRAPTOR / BM-RAPTOR
  std::unique_ptr<gpu_mc_impl> mc_;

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
