#pragma once

// gpu_mcraptor<SearchDir, Criteria> (gpu/mcraptor.h): its state, kernels and
// members on top of the device engine (gpu/mcraptor_impl.cuh). Each criteria
// set is instantiated in its own src/routing/gpu/criteria/<set>.cu
// (NIGIRI_GPU_MCRAPTOR_INSTANTIATE), so the sets compile in parallel.

#include "nigiri/routing/gpu/mcraptor.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <tuple>
#include <type_traits>

#include "nigiri/routing/gpu/cccl.cuh"

#include "thrust/device_vector.h"

#include "utl/helpers/algorithm.h"
#include "utl/verify.h"

#include "nigiri/logging.h"
#include "nigiri/routing/gpu/cuda_check.cuh"
#include "nigiri/routing/gpu/device_buffer.cuh"
#include "nigiri/routing/gpu/launch.cuh"
#include "nigiri/routing/gpu/mcraptor_impl.cuh"
#include "nigiri/routing/gpu/pinned_host_buffer.cuh"
#include "nigiri/routing/gpu/td_dest_buffers.cuh"
#include "nigiri/routing/gpu/timetable_impl.cuh"
#include "nigiri/routing/raptor/mc_reconstruct.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/special_stations.h"
#include "nigiri/td_footpath.h"

namespace nigiri::routing::gpu {

struct gpu_mcraptor_state::impl {
  impl(gpu_timetable const& gtt,
       gpu_mcraptor_limits const& limits,
       std::optional<gpu_mcraptor_scratch> const& scratch)
      : tt_{gtt.impl_->to_device_timetable()}, owns_stream_{!scratch} {
    utl::verify(limits.et_tasks_ <= stop_bag_ref::kMaxSlots,
                "gpu mcraptor: {} et task slots exceed the stop bag ref",
                limits.et_tasks_);
    if (scratch.has_value()) {
      stream_ = scratch->stream_;
    } else {
      cudaStreamCreate(&stream_);
    }
    // resize() zero-fills: only the 0xFF fills are explicit

    auto const n_locations = tt_.n_locations_;
    bags_.resize(static_cast<std::size_t>(n_locations) * kMcBagCap);
    async_byte_fill(bags_, 0xFF, stream_);
    // chained blocks: the pool scales with the labels, not a worst-case row
    bag_pool_cap_ = limits.bag_pool_blocks_.value_or(
        std::clamp(n_locations / 2U, kMcBagPoolMin, kMcBagPoolMax));
    bag_pool_.resize(static_cast<std::size_t>(bag_pool_cap_) * kMcBagBlock);
    async_byte_fill(bag_pool_, 0xFF, stream_);
    bag_chain_next_.resize(bag_pool_cap_);  // free blocks link to kMcInvalid
    async_byte_fill(bag_chain_next_, 0xFF, stream_);
    bag_chain_head_.resize(n_locations);
    async_byte_fill(bag_chain_head_, 0xFF, stream_);
    bag_locks_.resize(n_locations);
    bag_n_slots_.resize(n_locations);
    for (auto d = 0U; d != 2U; ++d) {
      dest_bag_[d].resize(kMcDestCap);
      dest_best_key_[d].resize(kMaxTransfers + 2U);
      dest_best_total_[d].resize(kMaxTransfers + 2U);
      dest_lock_[d].resize(1U);
    }

    auto const arena_cap =
        limits.breadcrumbs_.has_value()
            ? std::size_t{*limits.breadcrumbs_}
            : std::clamp(
                  static_cast<std::size_t>(n_locations) * kMcArenaPerLocation,
                  std::size_t{kMcArenaMin}, std::size_t{kMcArenaMax});
    utl::verify(arena_cap < kMcDemoted,
                "gpu mcraptor: {} breadcrumbs exceed the label's 27-bit index",
                arena_cap);
    breadcrumbs_.resize(arena_cap);

    touched_.resize(n_bitvec_words(n_locations));
    station_mark_.resize(n_bitvec_words(n_locations));
    prev_station_mark_.resize(n_bitvec_words(n_locations));
    route_mark_.resize(n_bitvec_words(tt_.n_routes_));

    route_list_.resize(tt_.n_routes_);
    route_list_count_.resize(1U);
    overflow_routes_.resize(tt_.n_routes_);
    overflow_route_count_.resize(1U);
    auto const n_route_stops = tt_.route_of_stop_.size();
    // stop bags per et task slot, not per route stop: a round only looks up
    // the boardable stops of its marked routes (see stop_bag_ref)
    auto const n_slots = std::min<std::size_t>(n_route_stops, limits.et_tasks_);
    if (scratch.has_value()) {
      et_task_list_ = {scratch->et_task_list_, n_slots};
      stop_bag_ref_ = {reinterpret_cast<stop_bag_ref*>(scratch->et_result_),
                       n_route_stops};
    } else {
      own_et_task_list_.resize(n_slots);
      own_stop_bag_ref_.resize(n_route_stops);
      et_task_list_ = to_mutable_view(own_et_task_list_);
      stop_bag_ref_ = to_mutable_view(own_stop_bag_ref_);
    }
    et_task_count_.resize(1U);
    stop_bag_trips_.resize(n_slots * kMcPrefixK);
    stop_bag_parents_.resize(n_slots * kMcPrefixK);
    stop_bag_board_extras_.resize(n_slots * kMcPrefixK);
    any_marked_.resize(1U);
    done_.resize(1U);
    counters_.resize(3U);

    for (auto& g : guide_) {
      g.labels_.resize(limits.guide_labels_);
      g.begin_.resize(n_locations);
      g.n_.resize(n_locations);
      g.count_.resize(1U);
      g.overflow_.resize(1U);
    }
    guide_targets_.resize(kMcGuideTargetCap);
  }

  // Work still queued on the stream (e.g. the selective clears at the end of
  // a query) would otherwise run on the buffers the members free below.
  ~impl() {
    cudaStreamSynchronize(stream_);
    if (owns_stream_) {
      cudaStreamDestroy(stream_);
    }
  }

  // per query: the rt timetable may be absent or have grown
  void resize_rt(unsigned const n_rt_transports) {
    rt_transport_mark_.ensure(n_bitvec_words(n_rt_transports), stream_);
  }

  void upload_query(
      unsigned const dir,
      nigiri::bitvec const& is_dest,
      std::vector<std::uint16_t> const& dist_to_dest,
      hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
      std::vector<std::uint16_t> const& lb) {
    is_intermodal_dest_[dir] = !dist_to_dest.empty();

    td_dest_[dir].upload(td_dist_to_dest, stream_);

    is_dest_pin_[dir].upload(
        is_dest_[dir].ensure(is_dest.blocks_.size(), stream_), is_dest.blocks_,
        stream_);
    dist_to_dest_pin_[dir].upload(
        dist_to_dest_dev_[dir].ensure(dist_to_dest.size(), stream_),
        dist_to_dest, stream_);
    if (lb.empty()) {  // no lower bounds supplied: inert zeros
      auto const n = static_cast<std::size_t>(tt_.n_locations_);
      CUDA_CHECK(cudaMemsetAsync(lb_dev_[dir].ensure(n, stream_), 0,
                                 n * sizeof(std::uint16_t), stream_));
    } else {
      lb_pin_[dir].upload(lb_dev_[dir].ensure(lb.size(), stream_), lb, stream_);
    }
  }

  bool is_intermodal_dest_[2];  // per direction: [0]=fwd, [1]=bwd

  device_timetable tt_;

  thrust::device_vector<mc_label_t> bags_;
  thrust::device_vector<mc_label_t> bag_pool_;
  thrust::device_vector<std::uint32_t> bag_chain_next_;
  thrust::device_vector<std::uint32_t> bag_chain_head_;
  std::uint32_t bag_pool_cap_;
  thrust::device_vector<std::uint32_t> bag_locks_;
  thrust::device_vector<std::uint8_t> bag_n_slots_;
  thrust::device_vector<mc_label_t> dest_bag_[2];
  thrust::device_vector<std::uint32_t> dest_lock_[2];
  thrust::device_vector<std::uint32_t> dest_best_key_[2];
  thrust::device_vector<std::uint32_t> dest_best_total_[2];
  thrust::device_vector<mc_breadcrumb> breadcrumbs_;

  thrust::device_vector<std::uint32_t> touched_;
  thrust::device_vector<std::uint32_t> station_mark_;
  thrust::device_vector<std::uint32_t> prev_station_mark_;
  thrust::device_vector<std::uint32_t> route_mark_;
  device_buffer<std::uint32_t> rt_transport_mark_;  // zeroed by next_start_time

  thrust::device_vector<std::uint32_t> route_list_;
  thrust::device_vector<std::uint32_t> route_list_count_;
  thrust::device_vector<std::uint32_t> overflow_routes_;
  thrust::device_vector<std::uint32_t> overflow_route_count_;
  // borrowed (gpu_mcraptor_scratch) or the own_* below
  cuda::std::span<std::uint32_t> et_task_list_;
  cuda::std::span<stop_bag_ref> stop_bag_ref_;
  thrust::device_vector<std::uint32_t> own_et_task_list_;
  thrust::device_vector<stop_bag_ref> own_stop_bag_ref_;
  thrust::device_vector<std::uint32_t> et_task_count_;
  thrust::device_vector<std::uint32_t> stop_bag_trips_;
  thrust::device_vector<std::uint32_t> stop_bag_parents_;
  thrust::device_vector<std::uint32_t> stop_bag_board_extras_;
  thrust::device_vector<std::uint32_t> any_marked_;
  thrust::device_vector<std::uint32_t> done_;
  pinned_host_buffer<std::uint32_t> done_pin_;
  // overflow flags (kMcOverflow*), breadcrumbs used, pool blocks used
  thrust::device_vector<std::uint32_t> counters_;

  // one guide copy per direction, taken by its searches and read by the other
  // direction's; outlives the search, and so does its overflow flag
  struct guide_copy {
    thrust::device_vector<mc_guide_entry> labels_;
    thrust::device_vector<std::uint32_t> begin_;
    thrust::device_vector<std::uint32_t> n_;
    thrust::device_vector<std::uint32_t> count_;
    thrust::device_vector<std::uint32_t> overflow_;
  };
  std::array<guide_copy, 2> guide_;
  thrust::device_vector<mc_guide_target> guide_targets_;
  pinned_host_buffer<mc_guide_target> guide_targets_pin_;

  device_buffer<std::uint64_t> is_dest_[2];
  pinned_host_buffer<std::uint64_t> is_dest_pin_[2];
  device_buffer<std::uint16_t> dist_to_dest_dev_[2];
  pinned_host_buffer<std::uint16_t> dist_to_dest_pin_[2];
  td_dest_buffers td_dest_[2];
  device_buffer<std::uint16_t> lb_dev_[2];
  pinned_host_buffer<std::uint16_t> lb_pin_[2];

  pinned_host_buffer<mc_seed> starts_pin_;
  device_buffer<mc_seed> starts_dev_;

  pinned_host_buffer<location_idx_t> rec_dest_pin_;
  device_buffer<location_idx_t> rec_dest_;
  device_buffer<gpu_mc_journey> rec_out_;
  pinned_host_buffer<gpu_mc_journey> rec_host_out_;
  pinned_host_buffer<std::uint32_t> overflow_pin_;
  device_buffer<std::uint32_t> rec_count_;
  pinned_host_buffer<std::uint32_t> rec_count_pin_;

  bool owns_stream_;  // else the owning scalar state's (gpu_mcraptor_scratch)
  cudaStream_t stream_;
};

// ---- kernels ----------------------------------------------------------------
// Every kernel after the init returns once done_ is set (the host resets it
// where a kernel sequence starts); the host checks it after each round to skip
// the remaining rounds' launches (as gpu raptor).

template <direction SearchDir, typename Criteria>
__global__ void mc_init_arrivals_kernel(mcraptor_impl<SearchDir, Criteria> r) {
  r.init_arrivals();
}

// with_rt: the query scans rt transports (see execute)
template <direction SearchDir, typename Criteria>
__global__ void mc_mark_routes_kernel(mcraptor_impl<SearchDir, Criteria> r,
                                      bool const with_rt) {
  if (!*r.done_) {
    r.mark_routes();
    if (with_rt) {
      r.mark_rt_transports();
    }
  }
}

template <direction SearchDir, typename Criteria>
__global__ void mc_begin_transit_phase_kernel(
    mcraptor_impl<SearchDir, Criteria> r) {
  if (!*r.done_ && !r.converged()) {  // converged: no route marked
    r.begin_transit_phase();
  }
}

template <direction SearchDir, typename Criteria>
__global__ void mc_et_build_route_list_kernel(
    mcraptor_impl<SearchDir, Criteria> r) {
  if (!*r.done_) {
    r.et_build_route_list();
  }
}

template <direction SearchDir, typename Criteria, bool IsWheelchair>
__global__ void mc_et_collect_tasks_kernel(
    mcraptor_impl<SearchDir, Criteria> r) {
  if (!*r.done_) {
    r.template et_collect_tasks<IsWheelchair>();
  }
}

template <direction SearchDir, typename Criteria>
__global__ void mc_et_run_lookups_kernel(mcraptor_impl<SearchDir, Criteria> r,
                                         unsigned const k) {
  if (!*r.done_) {
    r.et_run_lookups(k);
  }
}

template <direction SearchDir,
          typename Criteria,
          bool IsWheelchair,
          bool Overflow>
__global__ void mc_loop_routes_kernel(mcraptor_impl<SearchDir, Criteria> r,
                                      unsigned const k) {
  if (!*r.done_) {
    r.template loop_routes<IsWheelchair, Overflow>(k);
  }
}

// only launched when the query carries rt transports (see execute)
template <direction SearchDir, typename Criteria, bool IsWheelchair>
__global__ void mc_update_rt_transports_kernel(
    mcraptor_impl<SearchDir, Criteria> r, unsigned const k) {
  if (!*r.done_) {
    r.template update_rt_transports<IsWheelchair>(k);
  }
}

template <direction SearchDir, typename Criteria>
__global__ void mc_begin_footpath_phase_kernel(
    mcraptor_impl<SearchDir, Criteria> r) {
  if (!*r.done_ && !r.converged()) {  // converged: no stop improved
    r.begin_footpath_phase();
  }
}

template <direction SearchDir, typename Criteria>
__global__ void mc_footpaths_kernel(mcraptor_impl<SearchDir, Criteria> r,
                                    unsigned const k) {
  if (!*r.done_) {
    r.update_footpaths(k);
    r.route_mark_.reset();
    r.rt_transport_mark_.reset();
    if (get_global_thread_id() == 0U) {
      *r.any_marked_ = 0U;  // for the next round's marking (converged())
    }
  }
}

template <direction SearchDir, typename Criteria>
__global__ void mc_clear_bags_kernel(mcraptor_impl<SearchDir, Criteria> r) {
  r.clear_bags();
}

template <direction SearchDir, typename Criteria>
__global__ void mc_demote_bags_kernel(mcraptor_impl<SearchDir, Criteria> r) {
  r.demote_bags();
}

template <direction SearchDir, typename Criteria>
__global__ void mc_take_guide_kernel(mcraptor_impl<SearchDir, Criteria> r) {
  r.take_guide();
}

// one thread per destination bag slot; the journeys are packed at the front
template <direction SearchDir, typename Criteria>
__global__ void mc_reconstruct_kernel(location_idx_t const* const dest_list,
                                      std::uint32_t const n_dest,
                                      mcraptor_impl<SearchDir, Criteria> r,
                                      gpu_mc_journey* const out,
                                      std::uint32_t* const out_count) {
  auto const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_dest * kMcMaxBagSlots) {
    return;
  }
  auto const dest = dest_list[tid / kMcMaxBagSlots];
  auto const raw = r.bag_slots(dest)[tid % kMcMaxBagSlots];
  auto const lab = mc_label::of(raw);
  if (raw == kMcEmptySlot || lab.round_ == 0U ||
      lab.breadcrumb_ == kMcDemoted) {
    return;  // empty, a round-0 seed (no legs) or an earlier start's label
  }
  r.collect_chain(dest, lab, &out[atomicAdd(out_count, 1U)]);
}

// ---- algorithm --------------------------------------------------------------

template <direction SearchDir, typename Criteria>
gpu_mcraptor<SearchDir, Criteria>::gpu_mcraptor(
    timetable const& tt,
    rt_timetable const* rtt,
    gpu_mcraptor_state& state,
    bitvec& is_dest,
    std::array<bitvec, kMaxVias> const& /* is_via */,
    std::vector<std::uint16_t> const& dist_to_dest,
    hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
    std::vector<std::uint16_t> const& lb,
    std::vector<via_stop> const& via_stops,
    day_idx_t const base,
    clasz_mask_t const allowed_claszes,
    bool const require_bike_transport,
    bool const require_car_transport,
    bool const is_wheelchair,
    bool const no_compulsory_reservation,
    transfer_time_settings const& tts,
    profile_idx_t const prf_idx,
    mc_context const& ctx)
    : tt_{tt},
      rtt_{rtt},
      gpu_rtt_{rtt == nullptr ? nullptr
                              : static_cast<gpu_rt_timetable const*>(
                                    rtt->gpu_rtt_.ptr_.get())},
      state_{state},
      is_dest_{is_dest},
      base_{base},
      allowed_claszes_{allowed_claszes},
      ctx_{ctx},
      is_wheelchair_{is_wheelchair},
      transfer_time_settings_{tts},
      prf_idx_{prf_idx},
      worst_at_dest_{kInvalidDelta<SearchDir>} {
  utl::verify(via_stops.empty(), "gpu mcraptor: via stops not supported");
  utl::verify(!require_bike_transport && !require_car_transport &&
                  !no_compulsory_reservation,
              "gpu mcraptor: bike/car transport, reservation filter not "
              "supported");
  utl::verify(rtt == nullptr || gpu_rtt_ != nullptr,
              "gpu mcraptor: rt search requires the uploaded device rt "
              "timetable (rt_timetable::gpu_rtt_)");
  utl::verify(lb.empty() || lb.size() == (rtt == nullptr ? tt.n_locations()
                                                         : rtt->n_locations()),
              "gpu mcraptor: lower bounds required (kUseLowerBounds)");
  state_.impl_->resize_rt(rtt == nullptr ? 0U : rtt->n_rt_transports());
  reset_arrivals();
  state_.impl_->upload_query(kDirIdx, is_dest, dist_to_dest, td_dist_to_dest,
                             lb);
}

inline mc_guide_copy guide_view(gpu_mcraptor_state::impl::guide_copy& g) {
  auto const ptr = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
  return {.labels_ = ptr(g.labels_),
          .begin_ = ptr(g.begin_),
          .n_ = ptr(g.n_),
          .count_ = ptr(g.count_),
          .overflow_ = ptr(g.overflow_),
          .cap_ = static_cast<std::uint32_t>(g.labels_.size())};
}

// guided by the other direction's copy (take_guide() points at its own)
template <direction SearchDir, typename Criteria>
mcraptor_impl<SearchDir, Criteria> make_impl(
    gpu_mcraptor_state::impl& s,
    unsigned const dir_idx,
    transfer_time_settings const& tts,
    clasz_mask_t const allowed_claszes,
    mc_context const& ctx,
    profile_idx_t const prf_idx,
    day_idx_t const base,
    delta_t const worst_at_dest,
    cuda::std::span<mc_seed const> starts) {
  auto const ptr = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
  return mcraptor_impl<SearchDir, Criteria>{
      .any_marked_ = ptr(s.any_marked_),
      .done_ = ptr(s.done_),
      .overflow_ = ptr(s.counters_),
      .tt_ = s.tt_,
      .rtt_ = device_rt_timetable{},
      .transfer_time_settings_ = tts,
      .allowed_claszes_ = allowed_claszes,
      .ctx_ = ctx,
      .prf_idx_ = prf_idx,
      .base_ = base,
      .worst_at_dest_ = worst_at_dest,
      .starts_ = starts,
      .is_dest_ = {to_view(s.is_dest_[dir_idx])},
      .dist_to_end_ = to_view(s.dist_to_dest_dev_[dir_idx]),
      .td_dest_locs_ = s.td_dest_[dir_idx].locs(),
      .td_dest_ = s.td_dest_[dir_idx].offsets(),
      .lb_ = to_view(s.lb_dev_[dir_idx]),
      .bags_ = to_mutable_view(s.bags_),
      .bag_pool_ = to_mutable_view(s.bag_pool_),
      .bag_chain_head_ = {to_mutable_view(s.bag_chain_head_)},
      .bag_chain_next_ = to_mutable_view(s.bag_chain_next_),
      .bag_pool_count_ = ptr(s.counters_) + 2U,
      .bag_n_slots_ = {to_mutable_view(s.bag_n_slots_)},
      .bag_locks_ = {to_mutable_view(s.bag_locks_)},
      .dest_bag_ = to_mutable_view(s.dest_bag_[dir_idx]),
      .dest_lock_ = ptr(s.dest_lock_[dir_idx]),
      .dest_best_key_ = to_mutable_view(s.dest_best_key_[dir_idx]),
      .dest_best_total_ = to_mutable_view(s.dest_best_total_[dir_idx]),
      .breadcrumbs_ = to_mutable_view(s.breadcrumbs_),
      .n_breadcrumbs_ = ptr(s.counters_) + 1U,
      .touched_ = {to_mutable_view(s.touched_)},
      .station_mark_ = {to_mutable_view(s.station_mark_)},
      .prev_station_mark_ = {to_mutable_view(s.prev_station_mark_)},
      .route_mark_ = {to_mutable_view(s.route_mark_)},
      .rt_transport_mark_ = {to_mutable_view(s.rt_transport_mark_)},
      .route_list_ = to_mutable_view(s.route_list_),
      .route_list_count_ = ptr(s.route_list_count_),
      .overflow_routes_ = to_mutable_view(s.overflow_routes_),
      .overflow_route_count_ = ptr(s.overflow_route_count_),
      .et_task_list_ = s.et_task_list_,
      .et_task_count_ = ptr(s.et_task_count_),
      .stop_bag_ref_ = s.stop_bag_ref_,
      .stop_bag_trips_ = to_mutable_view(s.stop_bag_trips_),
      .stop_bag_parents_ = to_mutable_view(s.stop_bag_parents_),
      .stop_bag_board_extras_ = to_mutable_view(s.stop_bag_board_extras_),
      .guide_ = guide_view(s.guide_[dir_idx ^ 1U])};
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::reset_arrivals() {
  auto& s = *state_.impl_;
  worst_at_dest_ = kInvalidDelta<SearchDir>;
  async_byte_fill(s.dest_bag_[kDirIdx], 0xFF, s.stream_);
  async_byte_fill(s.dest_best_key_[kDirIdx], 0xFF, s.stream_);
  async_byte_fill(s.dest_best_total_[kDirIdx], 0xFF, s.stream_);
  async_byte_fill(s.counters_, 0, s.stream_);
  async_byte_fill(s.done_, 0, s.stream_);
  launch(mc_clear_bags_kernel<SearchDir, Criteria>, s.stream_,
         make_impl<SearchDir, Criteria>(s, kDirIdx, transfer_time_settings_,
                                        allowed_claszes_, ctx_, 0U, base_,
                                        worst_at_dest_, {}));
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::next_start_time() {
  starts_.clear();
  auto& s = *state_.impl_;
  async_byte_fill(s.done_, 0, s.stream_);
  launch(mc_demote_bags_kernel<SearchDir, Criteria>, s.stream_,
         make_impl<SearchDir, Criteria>(s, kDirIdx, transfer_time_settings_,
                                        allowed_claszes_, ctx_, 0U, base_,
                                        worst_at_dest_, {}));
  async_byte_fill(s.station_mark_, 0, s.stream_);
  async_byte_fill(s.prev_station_mark_, 0, s.stream_);
  async_byte_fill(s.route_mark_, 0, s.stream_);
  async_byte_fill(s.rt_transport_mark_, 0, s.stream_);
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::add_start(location_idx_t const l,
                                                  unixtime_t const t,
                                                  via_offset_t) {
  starts_.emplace_back(l, t);
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::execute(
    unixtime_t const start_time,
    std::uint8_t const max_transfers,
    std::array<unixtime_t, kMaxTransfers + 2U> const& worst_time_at_dest,
    pareto_set<journey>& results) {
  auto& s = *state_.impl_;
  constexpr auto const kFwd = SearchDir == direction::kForward;

  // one bound for all rounds: the loosest
  auto const d_worst =
      unix_to_delta(base(), kFwd ? std::ranges::max(worst_time_at_dest)
                                 : std::ranges::min(worst_time_at_dest));
  worst_at_dest_ = kFwd ? std::min(d_worst, worst_at_dest_)
                        : std::max(d_worst, worst_at_dest_);

  auto const d_start_dep = unix_to_delta(base(), start_time);

  auto* const starts_pin = s.starts_pin_.ensure(starts_.size());
  for (auto i = std::size_t{0U}; i != starts_.size(); ++i) {
    auto const arr = unix_to_delta(base(), starts_[i].second);
    auto const elapsed = kFwd ? arr - d_start_dep : d_start_dep - arr;
    starts_pin[i] = {
        starts_[i].first, arr,
        seed_walk<SearchDir>(tt_, rtt_, start_, starts_[i].first, start_time,
                             static_cast<std::uint16_t>(elapsed))};
  }
  auto* const starts_dev = s.starts_dev_.ensure(starts_.size(), s.stream_);
  CUDA_CHECK(cudaMemcpyAsync(starts_dev, starts_pin,
                             starts_.size() * sizeof(mc_seed),
                             cudaMemcpyHostToDevice, s.stream_));

  auto r = make_impl<SearchDir, Criteria>(
      s, kDirIdx, transfer_time_settings_, allowed_claszes_, ctx_, prf_idx_,
      base_, worst_at_dest_,
      cuda::std::span<mc_seed const>{starts_dev, starts_.size()});

  // rt: the rt traffic days make rt-updated static transports inactive (the rt
  // scan covers them); tt_.bitfields_ stays static (is_route_active reads it).
  auto const rt_active = gpu_rtt_ != nullptr;
  if (rt_active) {
    r.rtt_ = gpu_rtt_->impl_->to_device_rt_timetable(prf_idx_);
    r.tt_.transport_traffic_days_ = r.rtt_.transport_traffic_days_;
  }
  auto const with_rt_scan = rt_active && r.rtt_.n_rt_transports_ != 0U;

  auto const end_k =
      static_cast<std::uint32_t>(std::min(max_transfers, kMaxTransfers) + 2U);

  // BM-RAPTOR pruning (see mcraptor_impl::bound_prunes)
  if (bounds_ != nullptr) {
    r.bounds_ =
        cuda::std::span<delta_t const>{bounds_->device_, bounds_->size()};
    r.bounds_n_locations_ = bounds_->n_locations_;
    r.bounds_budget_ = bounds_->budget_;
    r.bounds_staggered_ = bounds_->staggered_;
  }
  r.cur_budget_ = end_k - 1U;  // trips allowed for this start time
  if (n_guide_targets_ != 0U) {
    r.guide_targets_ = cuda::std::span<mc_guide_target const>{
        thrust::raw_pointer_cast(s.guide_targets_.data()), n_guide_targets_};
  }

  // === ROUTING KERNELS ===
  async_byte_fill(s.done_, 0, s.stream_);  // this execute's convergence
  launch(mc_init_arrivals_kernel<SearchDir, Criteria>, s.stream_, r);
  for (auto k = 1U; k != end_k; ++k) {
    launch(mc_mark_routes_kernel<SearchDir, Criteria>, s.stream_, r,
           with_rt_scan);
    launch(mc_begin_transit_phase_kernel<SearchDir, Criteria>, s.stream_, r);
    launch(mc_et_build_route_list_kernel<SearchDir, Criteria>, s.stream_, r);
    if (is_wheelchair_) {
      launch(mc_et_collect_tasks_kernel<SearchDir, Criteria, true>, s.stream_,
             r);
    } else {
      launch(mc_et_collect_tasks_kernel<SearchDir, Criteria, false>, s.stream_,
             r);
    }
    launch(mc_et_run_lookups_kernel<SearchDir, Criteria>, s.stream_, r, k);
    // route and rt scans read round k - 1 and write round k (any order)
    auto const scans = [&]<bool IsWheelchair>() {
      launch(mc_loop_routes_kernel<SearchDir, Criteria, IsWheelchair, false>,
             s.stream_, r, k);
      launch(mc_loop_routes_kernel<SearchDir, Criteria, IsWheelchair, true>,
             s.stream_, r, k);
      if (with_rt_scan) {
        launch(
            mc_update_rt_transports_kernel<SearchDir, Criteria, IsWheelchair>,
            s.stream_, r, k);
      }
    };
    if (is_wheelchair_) {
      scans.template operator()<true>();
    } else {
      scans.template operator()<false>();
    }
    launch(mc_begin_footpath_phase_kernel<SearchDir, Criteria>, s.stream_, r);
    launch(mc_footpaths_kernel<SearchDir, Criteria>, s.stream_, r, k);
    if (k + 1U != end_k) {
      auto* done_host = s.done_pin_.ensure(1U);
      cudaMemcpyAsync(done_host, thrust::raw_pointer_cast(s.done_.data()),
                      sizeof(std::uint32_t), cudaMemcpyDeviceToHost, s.stream_);
      cudaStreamSynchronize(s.stream_);
      if (*done_host != 0U) {
        break;
      }
    }
  }

  // === DEVICE RECONSTRUCT ===
  auto dest_list = std::vector<location_idx_t>{};
  if (s.is_intermodal_dest_[kDirIdx]) {
    dest_list.push_back(get_special_station(special_station::kEnd));
  } else {
    is_dest_.for_each_set_bit(
        [&](auto const i) { dest_list.push_back(location_idx_t{i}); });
  }
  if (dest_list.empty()) {
    cudaStreamSynchronize(s.stream_);
    CUDA_CHECK(cudaPeekAtLastError());
    return;
  }

  auto const n_dest = static_cast<std::uint32_t>(dest_list.size());
  auto const total = n_dest * kMcMaxBagSlots;

  auto* const dest_dev = s.rec_dest_.ensure(dest_list.size(), s.stream_);
  s.rec_dest_pin_.upload(dest_dev, dest_list, s.stream_);
  auto* const rec_out_dev = s.rec_out_.ensure(total, s.stream_);
  auto* const rec_host = s.rec_host_out_.ensure(total);
  auto* const overflow_pin = s.overflow_pin_.ensure(4U);  // counters_, guide
  auto* const rec_count_dev = s.rec_count_.ensure(1U, s.stream_);
  auto* const rec_count_pin = s.rec_count_pin_.ensure(1U);

  // The kernel packs the journeys at the front: copy the count and a prefix
  // that usually holds all of them, so one sync suffices.
  auto const prefix = std::min(total, kMcRecPrefix);
  CUDA_CHECK(
      cudaMemsetAsync(rec_count_dev, 0, sizeof(std::uint32_t), s.stream_));
  {
    auto const threads = 128U;
    auto const blocks = (total + threads - 1U) / threads;
    mc_reconstruct_kernel<SearchDir, Criteria>
        <<<blocks, threads, 0, s.stream_>>>(dest_dev, n_dest, r, rec_out_dev,
                                            rec_count_dev);
  }
  CUDA_CHECK(cudaMemcpyAsync(rec_count_pin, rec_count_dev,
                             sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                             s.stream_));
  CUDA_CHECK(cudaMemcpyAsync(rec_host, rec_out_dev,
                             prefix * sizeof(gpu_mc_journey),
                             cudaMemcpyDeviceToHost, s.stream_));
  CUDA_CHECK(cudaMemcpyAsync(
      overflow_pin, thrust::raw_pointer_cast(s.counters_.data()),
      3U * sizeof(std::uint32_t), cudaMemcpyDeviceToHost, s.stream_));
  CUDA_CHECK(cudaMemcpyAsync(
      overflow_pin + 3U,
      thrust::raw_pointer_cast(s.guide_[kDirIdx ^ 1U].overflow_.data()),
      sizeof(std::uint32_t), cudaMemcpyDeviceToHost, s.stream_));
  cudaStreamSynchronize(s.stream_);
  CUDA_CHECK(cudaPeekAtLastError());
  auto const n_rec = *rec_count_pin;
  if (n_rec > prefix) {
    CUDA_CHECK(cudaMemcpyAsync(rec_host + prefix, rec_out_dev + prefix,
                               (n_rec - prefix) * sizeof(gpu_mc_journey),
                               cudaMemcpyDeviceToHost, s.stream_));
    cudaStreamSynchronize(s.stream_);
  }

  // capacity canaries: a lossy search must never go unnoticed
  utl::verify(n_guide_targets_ == 0U || overflow_pin[3] == 0U,
              "gpu mcraptor: capacity overflow: guide (cap {} labels)",
              s.guide_[kDirIdx ^ 1U].labels_.size());
  utl::verify(*overflow_pin == 0U,
              "gpu mcraptor: capacity overflow: bag={} (pool {} of {} blocks) "
              "arena={} ({} of {} breadcrumbs) route_bag={}",
              (*overflow_pin & kMcOverflowBag) != 0U, overflow_pin[2],
              s.bag_pool_cap_, (*overflow_pin & kMcOverflowArena) != 0U,
              overflow_pin[1], s.breadcrumbs_.size(),
              (*overflow_pin & kMcOverflowRouteBag) != 0U);

  // === HOST JOURNEYS ===
  // The kernel packs them in arbitrary order. Add them as the CPU engine does
  // (round, then destination location): on a tie, as equal journeys to the
  // several locations of a destination station, the same one wins.
  auto order = std::vector<std::uint32_t>(n_rec);
  std::iota(begin(order), end(order), 0U);
  std::sort(begin(order), end(order), [&](auto const a, auto const b) {
    return std::tie(rec_host[a].transfers_, rec_host[a].dest_l_) <
           std::tie(rec_host[b].transfers_, rec_host[b].dest_l_);
  });
  for (auto const idx : order) {
    auto const& gj = rec_host[idx];
    if (gj.state_ == reconstruction_result::kReconstructionFailed) {
      log(log_lvl::error, "search",
          "gpu mcraptor reconstruct failed: breadcrumb chain "
          "unreconstructable (dest={})",
          to_idx(gj.dest_l_));
      continue;
    }

    auto j = journey{};
    j.start_time_ = start_time;
    j.dest_time_ = delta_to_unix(base(), gj.dest_time_);
    j.dest_ = gj.dest_l_;
    j.transfers_ = gj.transfers_;
    Criteria::to_journey(gj.extras_, j);
    mc_add_legs<SearchDir>(
        tt_, rtt_, prf_idx_, base_, s.is_intermodal_dest_[kDirIdx],
        std::span<mc_breadcrumb const>{gj.chain_, gj.n_rides_}, j);
    results.add(std::move(j));
  }
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::reconstruct(query const& q,
                                                    journey& j) {
  mc_reconstruct_offsets<SearchDir>(tt_, rtt_, q, j);
  j.is_reconstructed_ = true;
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::take_guide() {
  auto& s = *state_.impl_;
  auto& g = s.guide_[kDirIdx];
  async_byte_fill(g.n_, 0, s.stream_);
  async_byte_fill(g.count_, 0, s.stream_);
  async_byte_fill(g.overflow_, 0, s.stream_);
  auto r = make_impl<SearchDir, Criteria>(s, kDirIdx, transfer_time_settings_,
                                          allowed_claszes_, ctx_, 0U, base_,
                                          worst_at_dest_, {});
  r.guide_ = guide_view(g);  // its own direction's copy
  launch(mc_take_guide_kernel<SearchDir, Criteria>, s.stream_, r);
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::set_guide(
    std::vector<journey const*> const& targets) {
  auto& s = *state_.impl_;
  // beyond the target buffer: unguided, which is complete, only slower
  n_guide_targets_ = targets.size() <= kMcGuideTargetCap
                         ? static_cast<std::uint32_t>(targets.size())
                         : 0U;
  if (n_guide_targets_ == 0U) {
    return;
  }
  // the previous search synchronized the stream: the pin is free
  auto* const pin = s.guide_targets_pin_.ensure(targets.size());
  for (auto i = 0U; i != targets.size(); ++i) {
    auto const& j = *targets[i];
    pin[i] = {.trips_ = static_cast<std::uint8_t>(j.transfers_ + 1U),
              .criteria_ = static_cast<std::uint16_t>(Criteria::of_journey(j))};
  }
  CUDA_CHECK(cudaMemcpyAsync(thrust::raw_pointer_cast(s.guide_targets_.data()),
                             pin, targets.size() * sizeof(mc_guide_target),
                             cudaMemcpyHostToDevice, s.stream_));
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::set_bounds(bmrap_bounds const* b) {
  bounds_ = (b == nullptr || b->empty()) ? nullptr : b;
  utl::verify(bounds_ == nullptr || bounds_->device_ != nullptr,
              "gpu mcraptor: bmrap bounds must be built on the device");
}

// one per gpu/criteria/<set>.cu, at global scope
#define NIGIRI_GPU_MCRAPTOR_INSTANTIATE(C)              \
  namespace nigiri::routing::gpu {                      \
  template class gpu_mcraptor<direction::kForward, C>;  \
  template class gpu_mcraptor<direction::kBackward, C>; \
  }

}  // namespace nigiri::routing::gpu
