#pragma once

#include <algorithm>
#include <array>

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

inline constexpr auto kInitialStarts = 1U << 18U;
inline constexpr auto kInitialDestLocations = 64U;
inline constexpr auto kInitialGuideTargets = 64U;

struct gpu_raptor_state::impl {
  // mc != nullptr: also allocate McRAPTOR buffers
  impl(gpu_timetable const& gtt, gpu_mcraptor_limits const* mc)
      : device_{gtt.impl_->device_},
        gtt_{&gtt},
        tt_{gtt.impl_->to_device_timetable()} {
    CUDA_CHECK(cudaSetDevice(device_));

    auto const n_locations = static_cast<std::size_t>(tt_.n_locations_);
    auto const n_route_stops = tt_.route_of_stop_.data_.size();

    cudaStreamCreate(&stream_);

    // ==== SHARED: RAPTOR + McRAPTOR ====

    // McRAPTOR requirements for buffers shared between RAPTOR and McRAPTOR
    auto mc_n_tasks = std::size_t{0U};
    auto mc_arena_cap = std::size_t{0U};
    auto mc_bag_pool_cap = std::size_t{0U};
    if (mc != nullptr) {
      mc_n_tasks = std::min<std::size_t>(n_route_stops,
                                         mc->et_tasks_.value_or(kEtTaskMax));
      mc_bag_pool_cap = mc->bag_pool_blocks_.value_or(
          std::clamp(tt_.n_locations_ / 2U, kBagPoolMin, kBagPoolMax));
      mc_arena_cap = mc->breadcrumbs_.value_or(
          std::clamp(tt_.n_locations_ * kArenaSizeLocationFactorHeuristic,
                     kArenaMin, kArenaMax));
      utl::verify(
          mc_arena_cap < mc_label::kDemoted,
          "gpu mcraptor: {} breadcrumbs exceed the label's {}-bit index",
          mc_arena_cap, mc_label::kBreadcrumbBits);
    }

    // ----
    //   in RAPTOR: et tasks
    // in McRAPTOR: breadcrumbs + mc et tasks
    auto const mc_et_task_bytes = mc_arena_cap * sizeof(mc_breadcrumb) +
                                  mc_n_tasks * sizeof(route_stop_idx_t);
    et_tasks_.ensure(
        std::max(n_route_stops,
                 (mc_et_task_bytes + sizeof(et_task) - 1U) / sizeof(et_task)),
        stream_);
    et_result_.resize(n_route_stops, kEtInvalid);  // all-invalid between rounds
    breadcrumbs_ = {reinterpret_cast<mc_breadcrumb*>(ptr(et_tasks_)),
                    mc_arena_cap};
    mc_et_tasks_ = {reinterpret_cast<route_stop_idx_t*>(breadcrumbs_.data() +
                                                        breadcrumbs_.size()),
                    mc_n_tasks};

    board_ref_ = {reinterpret_cast<board_ref*>(ptr(et_result_)), n_route_stops};
    et_task_count_.resize(1U);
    route_list_.resize(tt_.n_routes_);
    route_list_count_.resize(1U);

    // ----
    //   in RAPTOR: round_times | tmp | best
    // in McRAPTOR: bags | bag pool | chain heads | chain links
    auto const mc_round_time_words =
        mc == nullptr ? 0U
                      : (n_locations * kBagInlineSize) +
                            (mc_bag_pool_cap * kBagPoolBlockSize) +
                            (n_locations + mc_bag_pool_cap + 1U) / 2U;
    round_times_.resize(
        std::max(n_locations * (kNRounds + 2U /* rounds, tmp, best */),
                 mc_round_time_words),
        ~std::uint64_t{0U} /* init with kInvalid 0xFF */);

    auto* const rows = ptr(round_times_) + n_locations * kNRounds;
    tmp_ = {rows, n_locations};
    best_ = {rows + n_locations, n_locations};
    bags_ = {ptr(round_times_), n_locations * kBagInlineSize};
    bag_pool_ = {bags_.data() + bags_.size(),
                 mc_bag_pool_cap * kBagPoolBlockSize};
    bag_chain_head_ = {
        reinterpret_cast<std::uint32_t*>(bag_pool_.data() + bag_pool_.size()),
        n_locations};
    bag_chain_next_ = {bag_chain_head_.data() + bag_chain_head_.size(),
                       mc_bag_pool_cap};

    // Shared mark bits:
    auto const n_loc_words = n_bitvec_words(tt_.n_locations_);
    station_mark_.resize(n_loc_words);
    prev_station_mark_.resize(n_loc_words);
    route_mark_.resize(n_bitvec_words(tt_.n_routes_));
    rt_transport_mark_.ensure(n_bitvec_words(kRtTransportCapacity), stream_);
    any_marked_.resize(1U);
    done_.resize(1U);
    done_pin_.ensure(1U);
    bounds_[0].ensure(n_locations * kNRounds, stream_);
    if (mc != nullptr) {
      bounds_[1].ensure(n_locations * kNRounds, stream_);
    }
    auto const n_max_locations = n_locations + kRtLocationCapacity;
    for (auto& dq : query_) {
      dq.is_dest_.reserve((n_max_locations + 63U) / 64U, stream_);
      dq.dist_to_dest_.reserve(n_max_locations, stream_);
      dq.dest_locs_.reserve(kInitialDestLocations, stream_);
    }

    // ==== RAPTOR ====
    round_touched_stride_ = n_loc_words;
    round_touched_.resize(static_cast<std::size_t>(round_touched_stride_) *
                          kNRounds);
    time_at_dest_.resize(kNRounds);
    starts_.reserve(kInitialStarts, stream_);
    rec_out_.reserve(kInitialDestLocations * kNRounds, stream_);

    // ==== McRAPTOR ====
    if (mc != nullptr) {
      for (auto& dq : query_) {
        dq.lb_.reserve(n_max_locations, stream_);
        dq.lb_host_.reserve(n_max_locations);
      }
      large_routes_.resize(tt_.n_routes_ + kRtTransportCapacity);

      auto const boardings = mc->boardings_.value_or(kBoardingMax);
      utl::verify(boardings <= (1U << board_ref::kFirstBits),
                  "gpu mcraptor: {} boardings exceed the board ref", boardings);

      bag_locks_.resize(n_locations);
      bag_n_slots_.resize(n_locations);
      for (auto d = 0U; d != 2U; ++d) {
        dest_bag_[d].resize(kDestBagSize);
        dest_best_key_[d].resize(kNRounds);
        dest_best_total_[d].resize(kNRounds);
        dest_lock_[d].resize(1U);
      }

      touched_.resize(n_loc_words);

      large_route_count_.resize(1U);
      huge_route_count_.resize(1U);

      board_used_size_.resize(1U);
      counters_.resize(kNCounters);
      counters_pin_.ensure(kNCounters);

      auto const n_boardings =
          std::min<std::size_t>(n_route_stops * kSmallRouteBagSize, boardings);
      board_trips_.resize(n_boardings);
      board_parents_.resize(n_boardings);
      board_criteria_.resize(n_boardings);

      // a buffer per resident warp (the grids are resident)
      auto device = 0;
      auto n_sms = 0;
      auto sm_threads = 0;
      cudaGetDevice(&device);
      cudaDeviceGetAttribute(&n_sms, cudaDevAttrMultiProcessorCount, device);
      cudaDeviceGetAttribute(&sm_threads,
                             cudaDevAttrMaxThreadsPerMultiProcessor, device);
      pairwise_.resize(static_cast<std::size_t>(n_sms * sm_threads) /
                       kWarpSize * kPairwiseBufferSize);

      guide_labels_.resize(mc->guide_labels_.value_or(kGuideLabels));
      for (auto& g : guide_) {
        g.begin_.resize(n_locations);
        g.n_.resize(n_locations);
        g.count_.resize(1U);
        g.overflow_.resize(1U);
      }
      guide_targets_.reserve(kInitialGuideTargets, stream_);
      mc_starts_.reserve(kInitialStarts, stream_);
      mc_rec_out_.reserve(kMaxBagSlots, stream_);
      rec_count_.reserve(1U, stream_);
    }
  }

  ~impl();

  // per-query sizing: the rt timetable may be absent or may have
  // grown (rt updates) since the last query on this state
  void resize_rt(unsigned const n_rt_transports) {
    rt_transport_mark_.ensure(n_bitvec_words(n_rt_transports), stream_);
  }

  int device_;
  gpu_timetable const* gtt_;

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

  staged_buffer<std::pair<location_idx_t, unixtime_t>> starts_;

  // reusable reconstruction buffers
  staged_buffer<gpu_journey> rec_out_;

  device_timetable tt_;

  thrust::device_vector<packed_trip_t> et_result_;
  // et_result_ is all-invalid between rounds unless the mc phase used it
  bool et_result_dirty_{false};
  device_buffer<et_task> et_tasks_;
  thrust::device_vector<std::uint32_t> et_task_count_;
  thrust::device_vector<std::uint32_t> route_list_;
  thrust::device_vector<std::uint32_t> route_list_count_;

  device_buffer<delta_t> bounds_[2];

  cuda::std::span<mc_label_t> bags_;
  cuda::std::span<mc_label_t> bag_pool_;
  cuda::std::span<std::uint32_t> bag_chain_next_;
  cuda::std::span<std::uint32_t> bag_chain_head_;
  thrust::device_vector<std::uint32_t> bag_locks_;
  thrust::device_vector<bag_n_slots_t> bag_n_slots_;
  thrust::device_vector<mc_label_t> dest_bag_[2];
  thrust::device_vector<std::uint32_t> dest_lock_[2];
  thrust::device_vector<std::uint32_t> dest_best_key_[2];
  thrust::device_vector<std::uint32_t> dest_best_total_[2];
  cuda::std::span<mc_breadcrumb> breadcrumbs_;

  thrust::device_vector<std::uint32_t> touched_;

  thrust::device_vector<std::uint32_t> large_routes_;
  thrust::device_vector<std::uint32_t> large_route_count_;
  thrust::device_vector<std::uint32_t> huge_route_count_;

  cuda::std::span<route_stop_idx_t> mc_et_tasks_;
  cuda::std::span<board_ref> board_ref_;

  thrust::device_vector<packed_trip_t> board_trips_;
  thrust::device_vector<breadcrumb_idx_t> board_parents_;
  thrust::device_vector<stored_criteria_t> board_criteria_;
  thrust::device_vector<pairwise_boarding> pairwise_;

  thrust::device_vector<std::uint32_t> board_used_size_;
  thrust::device_vector<std::uint32_t> counters_;

  struct guide {
    thrust::device_vector<std::uint32_t> begin_;
    thrust::device_vector<std::uint32_t> n_;
    thrust::device_vector<std::uint32_t> count_;
    thrust::device_vector<std::uint32_t> overflow_;
  };
  thrust::device_vector<guide_entry> guide_labels_;
  std::array<guide, 2> guide_;
  staged_buffer<guide_target> guide_targets_;

  staged_buffer<mc_start_label> mc_starts_;

  staged_buffer<gpu_mc_journey> mc_rec_out_;
  pinned_host_buffer<std::uint32_t> counters_pin_;
  staged_buffer<std::uint32_t> rec_count_;

  cudaStream_t stream_;
};

}  // namespace nigiri::routing::gpu
