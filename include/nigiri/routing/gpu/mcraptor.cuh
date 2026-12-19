#pragma once

#include "nigiri/routing/gpu/mcraptor.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <ranges>
#include <tuple>
#include <type_traits>

#include "nigiri/routing/gpu/cccl.cuh"

#include "thrust/device_vector.h"

#include "utl/helpers/algorithm.h"
#include "utl/verify.h"

#include "nigiri/logging.h"
#include "nigiri/routing/gpu/cuda_check.cuh"
#include "nigiri/routing/gpu/device_buffer.cuh"
#include "nigiri/routing/gpu/device_query.cuh"
#include "nigiri/routing/gpu/launch.cuh"
#include "nigiri/routing/gpu/mcraptor_impl.cuh"
#include "nigiri/routing/gpu/pinned_host_buffer.cuh"
#include "nigiri/routing/gpu/raptor_state.cuh"
#include "nigiri/routing/gpu/timetable_impl.cuh"
#include "nigiri/routing/raptor/mc_reconstruct.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/special_stations.h"
#include "nigiri/td_footpath.h"

namespace nigiri::routing::gpu {

// ---- kernels ----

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

template <direction SearchDir, typename Criteria, bool WithFilters>
__global__ void mc_et_collect_tasks_kernel(
    mcraptor_impl<SearchDir, Criteria> r) {
  if (!*r.done_) {
    r.template et_collect_tasks<WithFilters>();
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
          bool WithFilters,
          route_size Size>
__global__ void mc_loop_routes_kernel(mcraptor_impl<SearchDir, Criteria> r,
                                      unsigned const k) {
  if (!*r.done_) {
    r.template loop_routes<WithFilters, Size>(k);
  }
}

template <direction SearchDir, typename Criteria, bool WithFilters>
__global__ void mc_update_rt_transports_kernel(
    mcraptor_impl<SearchDir, Criteria> r, unsigned const k) {
  if (!*r.done_) {
    r.template update_rt_transports<WithFilters>(k);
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
__global__ void mc_copy_guide_labels_kernel(
    mcraptor_impl<SearchDir, Criteria> r) {
  r.copy_guide_labels();
}

// one thread per destination bag slot; the journeys are packed at the front
template <direction SearchDir, typename Criteria>
__global__ void mc_reconstruct_kernel(location_idx_t const* const dest_list,
                                      std::uint32_t const n_dest,
                                      mcraptor_impl<SearchDir, Criteria> r,
                                      gpu_mc_journey* const out,
                                      std::uint32_t* const out_count) {
  auto const tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n_dest * kMaxBagSlots) {
    return;
  }
  auto const dest = dest_list[tid / kMaxBagSlots];
  auto const raw = r.bag_slots(dest)[tid % kMaxBagSlots];
  auto const label = mc_label::of(raw);
  if (raw == mc_label::kEmptySlot || label.round_ == 0U ||
      label.breadcrumb_ == mc_label::kDemoted) {
    return;  // empty, a start label (no legs) or an earlier start's label
  }
  r.collect_chain(dest, label, &out[atomicAdd(out_count, 1U)]);
}

// ---- algorithm ----

template <direction SearchDir, typename Criteria>
gpu_mcraptor<SearchDir, Criteria>::gpu_mcraptor(timetable const& tt,
                                                rt_timetable const* rtt,
                                                gpu_raptor_state& state,
                                                query const& q,
                                                bool const fill_dest)
    : tt_{tt},
      rtt_{rtt},
      gpu_rtt_{rtt == nullptr ? nullptr
                              : static_cast<gpu_rt_timetable const*>(
                                    rtt->gpu_rtt_.ptr_.get())},
      state_{state},
      base_{base_day(tt, q)},
      allowed_claszes_{q.allowed_claszes_},
      ctx_{.avoided_ = q.avoided_claszes_},
      required_filters_{required_filters(q)},
      transfer_time_settings_{q.transfer_time_settings_},
      prf_idx_{q.prf_idx_},
      worst_at_dest_{kInvalidDelta<SearchDir>},
      start_{.offsets_ = &q.start_,
             .mode_ = q.start_match_mode_,
             .td_ = &q.td_start_} {
  utl::verify(q.via_stops_.empty(), "gpu mcraptor: via stops not supported");
  utl::verify(rtt == nullptr || gpu_rtt_ != nullptr,
              "gpu mcraptor: rt search requires the uploaded device rt "
              "timetable (rt_timetable::gpu_rtt_)");
  utl::verify(!state_.impl_->breadcrumbs_.empty(),
              "gpu mcraptor: state without mc buffers (gpu_mcraptor_limits)");
  auto& s = *state_.impl_;
  s.resize_rt(rtt == nullptr ? 0U : rtt->n_rt_transports());
  reset_arrivals();
  async_byte_fill(s.guide_[kDirIdx].count_, 0, s.stream_);
  if (fill_dest) {
    s.query_[kDirIdx].set(tt, rtt, q, SearchDir, kUseLowerBounds, s.stream_);
  }
}

inline guide_view to_view(gpu_raptor_state::impl& s, unsigned const dir_idx) {
  auto const ptr = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
  auto& g = s.guide_[dir_idx];
  return {.labels_ = {ptr(s.guide_labels_), s.guide_labels_.size()},
          .begin_ = ptr(g.begin_),
          .n_ = ptr(g.n_),
          .count_ = ptr(g.count_),
          .other_count_ = ptr(s.guide_[dir_idx ^ 1U].count_),
          .overflow_ = ptr(g.overflow_)};
}

template <direction SearchDir, typename Criteria>
mcraptor_impl<SearchDir, Criteria> make_impl(
    gpu_raptor_state::impl& s,
    unsigned const dir_idx,
    transfer_time_settings const& tts,
    clasz_mask_t const allowed_claszes,
    filter_mask_t const required_filters,
    mc_context const& ctx,
    profile_idx_t const prf_idx,
    day_idx_t const base,
    delta_t const worst_at_dest,
    cuda::std::span<mc_start_label const> starts) {
  return mcraptor_impl<SearchDir, Criteria>{
      .any_marked_ = ptr(s.any_marked_),
      .done_ = ptr(s.done_),
      .overflow_ = ptr(s.counters_) + kCounterOverflow,
      .tt_ = s.tt_,
      .rtt_ = device_rt_timetable{},
      .transfer_time_settings_ = tts,
      .allowed_claszes_ = allowed_claszes,
      .required_filters_ = required_filters,
      .ctx_ = ctx,
      .prf_idx_ = prf_idx,
      .base_ = base,
      .worst_at_dest_ = worst_at_dest,
      .starts_ = starts,
      .q_ = s.query_[dir_idx].view(),
      .bags_ = s.bags_,
      .bag_pool_ = s.bag_pool_,
      .bag_chain_head_ = {s.bag_chain_head_},
      .bag_chain_next_ = s.bag_chain_next_,
      .bag_pool_count_ = ptr(s.counters_) + kCounterBagPool,
      .bag_n_slots_ = {to_mutable_view(s.bag_n_slots_)},
      .bag_locks_ = {to_mutable_view(s.bag_locks_)},
      .dest_bag_ = to_mutable_view(s.dest_bag_[dir_idx]),
      .dest_lock_ = ptr(s.dest_lock_[dir_idx]),
      .dest_best_key_ = to_mutable_view(s.dest_best_key_[dir_idx]),
      .dest_best_total_ = to_mutable_view(s.dest_best_total_[dir_idx]),
      .breadcrumbs_ = s.breadcrumbs_,
      .n_breadcrumbs_ = ptr(s.counters_) + kCounterBreadcrumbs,
      .touched_ = {to_mutable_view(s.touched_)},
      .station_mark_ = {to_mutable_view(s.station_mark_)},
      .prev_station_mark_ = {to_mutable_view(s.prev_station_mark_)},
      .route_mark_ = {to_mutable_view(s.route_mark_)},
      .rt_transport_mark_ = {to_mutable_view(s.rt_transport_mark_)},
      .route_list_ = to_mutable_view(s.route_list_),
      .route_list_count_ = ptr(s.route_list_count_),
      .large_routes_ = to_mutable_view(s.large_routes_),
      .large_route_count_ = ptr(s.large_route_count_),
      .huge_route_count_ = ptr(s.huge_route_count_),
      .et_tasks_ = s.mc_et_tasks_,
      .et_task_count_ = ptr(s.et_task_count_),
      .board_ = {.ref_ = {s.board_ref_},
                 .used_size_ = ptr(s.board_used_size_),
                 .trips_ = {to_mutable_view(s.board_trips_)},
                 .parents_ = {to_mutable_view(s.board_parents_)},
                 .criteria_ = {to_mutable_view(s.board_criteria_)}},
      .pairwise_ = to_mutable_view(s.pairwise_),
      .guide_ = to_view(s, dir_idx ^ 1U)};
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::reset_arrivals() {
  auto& s = *state_.impl_;
  if (!s.mc_owns_shared_) {
    async_byte_fill(s.bags_, 0xFF, s.stream_);
    async_byte_fill(s.bag_pool_, 0xFF, s.stream_);
    async_byte_fill(s.bag_chain_head_, 0xFF, s.stream_);
    async_byte_fill(s.bag_chain_next_, 0xFF, s.stream_);
    s.mc_owns_shared_ = true;
  }
  worst_at_dest_ = kInvalidDelta<SearchDir>;
  async_byte_fill(s.dest_bag_[kDirIdx], 0xFF, s.stream_);
  async_byte_fill(s.dest_best_key_[kDirIdx], 0xFF, s.stream_);
  async_byte_fill(s.dest_best_total_[kDirIdx], 0xFF, s.stream_);
  launch(mc_clear_bags_kernel<SearchDir, Criteria>, s.stream_,
         make_impl<SearchDir, Criteria>(s, kDirIdx, transfer_time_settings_,
                                        allowed_claszes_, required_filters_,
                                        ctx_, 0U, base_, worst_at_dest_, {}));
  // after the clear kernel: it reads the last search's bag_pool_count_
  async_byte_fill(s.counters_, 0, s.stream_);
  async_byte_fill(s.done_, 0, s.stream_);
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::next_start_time() {
  starts_.clear();
  auto& s = *state_.impl_;
  async_byte_fill(s.done_, 0, s.stream_);
  launch(mc_demote_bags_kernel<SearchDir, Criteria>, s.stream_,
         make_impl<SearchDir, Criteria>(s, kDirIdx, transfer_time_settings_,
                                        allowed_claszes_, required_filters_,
                                        ctx_, 0U, base_, worst_at_dest_, {}));
  async_byte_fill(s.station_mark_, 0, s.stream_);
  async_byte_fill(s.prev_station_mark_, 0, s.stream_);
  async_byte_fill(s.route_mark_, 0, s.stream_);
  async_byte_fill(s.rt_transport_mark_, 0, s.stream_);
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::add_starts(
    std::span<start const> const starts) {
  for (auto const& s : starts) {
    starts_.emplace_back(s.stop_, s.time_at_stop_);
  }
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

  start_labels_.clear();
  for (auto const& [l, t] : starts_) {
    for_each_start_label<SearchDir>(
        tt_, rtt_, start_, base(), start_time, l, t,
        [&](mc_start_label const& sl) { start_labels_.push_back(sl); });
  }
  auto* const starts_dev = s.mc_starts_.upload_async(start_labels_, s.stream_);

  auto r = make_impl<SearchDir, Criteria>(
      s, kDirIdx, transfer_time_settings_, allowed_claszes_, required_filters_,
      ctx_, prf_idx_, base_, worst_at_dest_,
      cuda::std::span<mc_start_label const>{starts_dev, start_labels_.size()});

  // rt: the rt traffic days make rt-updated static transports inactive (the rt
  // scan covers them); tt_.bitfields_ stays static (is_route_active reads it).
  auto const rt_active = gpu_rtt_ != nullptr;
  if (rt_active) {
    r.rtt_ = gpu_rtt_->impl_->to_device_rt_timetable(prf_idx_);
    r.tt_.transport_traffic_days_ = r.rtt_.transport_traffic_days_;
  }
  auto const with_rt_scan = rt_active && r.rtt_.n_rt_transports_ != 0U;
  r.start_time_ = unix_to_delta(base(), start_time);

  auto const end_k = max_transfers + 2U;

  // BM-RAPTOR pruning (see mcraptor_impl::bound_prunes)
  r.bounds_ = bounds_;
  if (n_guide_targets_ != 0U) {
    r.guide_targets_ = cuda::std::span<guide_target const>{
        s.guide_targets_.dev_.data(), n_guide_targets_};
  }

  // ---- ROUTING KERNELS ----
  async_byte_fill(s.done_, 0, s.stream_);
  launch(mc_init_arrivals_kernel<SearchDir, Criteria>, s.stream_, r);
  for (auto k = 1U; k != end_k; ++k) {
    launch(mc_mark_routes_kernel<SearchDir, Criteria>, s.stream_, r,
           with_rt_scan);
    launch(mc_begin_transit_phase_kernel<SearchDir, Criteria>, s.stream_, r);
    launch(mc_et_build_route_list_kernel<SearchDir, Criteria>, s.stream_, r);
    if (required_filters_ != 0U) {
      launch(mc_et_collect_tasks_kernel<SearchDir, Criteria, true>, s.stream_,
             r);
    } else {
      launch(mc_et_collect_tasks_kernel<SearchDir, Criteria, false>, s.stream_,
             r);
    }
    launch(mc_et_run_lookups_kernel<SearchDir, Criteria>, s.stream_, r, k);
    auto const scans = [&]<bool WithFilters>() {
      launch(mc_loop_routes_kernel<SearchDir, Criteria, WithFilters,
                                   route_size::kSmall>,
             s.stream_, r, k);
      if (with_rt_scan) {
        launch(mc_update_rt_transports_kernel<SearchDir, Criteria, WithFilters>,
               s.stream_, r, k);
      }
      launch(mc_loop_routes_kernel<SearchDir, Criteria, WithFilters,
                                   route_size::kLarge>,
             s.stream_, r, k);
      launch<kLargeRouteWarps * kWarpSize>(
          mc_loop_routes_kernel<SearchDir, Criteria, WithFilters,
                                route_size::kHuge>,
          s.stream_, r, k);
    };
    if (required_filters_ != 0U) {
      scans.template operator()<true>();
    } else {
      scans.template operator()<false>();
    }
    launch(mc_begin_footpath_phase_kernel<SearchDir, Criteria>, s.stream_, r);
    launch(mc_footpaths_kernel<SearchDir, Criteria>, s.stream_, r, k);
    if (k + 1U != end_k) {
      auto const* const done =
          s.done_pin_.download_async(s.done_, 1U, s.stream_);
      CUDA_CHECK((cudaStreamSynchronize(s.stream_), cudaPeekAtLastError()));
      if (*done != 0U) {
        break;
      }
    }
  }

  // ---- DEVICE RECONSTRUCT ----
  auto const& dest = s.query_[kDirIdx].dest_locs_.dev_;
  if (dest.empty()) {
    CUDA_CHECK((cudaStreamSynchronize(s.stream_), cudaPeekAtLastError()));
    return;
  }

  auto const n_dest = static_cast<std::uint32_t>(dest.size());
  auto const max_dest_labels = n_dest * kMaxBagSlots;

  auto* const dest_dev = dest.data();
  auto* const rec_out_dev =
      s.mc_rec_out_.dev_.ensure(max_dest_labels, s.stream_);
  auto* const rec_count_dev = s.rec_count_.dev_.ensure(1U, s.stream_);

  // optimistic guess:
  // copy 64 journeys right away, more need a second round trip (below)
  auto const n_speculative = std::min(max_dest_labels, std::uint32_t{64U});
  async_byte_fill(s.rec_count_.dev_, 0, s.stream_);
  {
    auto const threads = 128U;
    auto const blocks = (max_dest_labels + threads - 1U) / threads;
    mc_reconstruct_kernel<SearchDir, Criteria>
        <<<blocks, threads, 0, s.stream_>>>(dest_dev, n_dest, r, rec_out_dev,
                                            rec_count_dev);
  }
  auto const* const rec_count_pin = s.rec_count_.download_async(1U, s.stream_);
  auto const* rec_host = s.mc_rec_out_.download_async(n_speculative, s.stream_);
  auto const* const counters =
      s.counters_pin_.download_async(s.counters_, kNCounters, s.stream_);
  CUDA_CHECK((cudaStreamSynchronize(s.stream_), cudaPeekAtLastError()));

  // capacity canaries: a lossy search must never go unnoticed
  auto const overflow = counters[kCounterOverflow];
  utl::verify(overflow == 0U,
              "gpu mcraptor: capacity overflow: bag={} (pool {} of {} blocks) "
              "arena={} ({} of {} breadcrumbs) route_bag={}",
              (overflow & kOverflowBag) != 0U, counters[kCounterBagPool],
              s.bag_chain_next_.size(), (overflow & kOverflowArena) != 0U,
              counters[kCounterBreadcrumbs], s.breadcrumbs_.size(),
              (overflow & kOverflowRouteBag) != 0U);

  auto const n_rec = *rec_count_pin;
  if (n_rec > n_speculative) {  // rare: all of them again
    rec_host = s.mc_rec_out_.download_async(n_rec, s.stream_);
    CUDA_CHECK((cudaStreamSynchronize(s.stream_), cudaPeekAtLastError()));
  }

  // ---- HOST JOURNEYS ----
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
    Criteria::to_journey(gj.criteria_, j);
    mc_add_legs(tt_, rtt_, SearchDir, prf_idx_, base_,
                s.query_[kDirIdx].is_intermodal_dest_,
                std::span<mc_breadcrumb const>{gj.chain_, gj.n_rides_}, j);
    results.add(std::move(j));
  }
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::reconstruct(query const& q,
                                                    journey& j) {
  mc_reconstruct_offsets(tt_, rtt_, SearchDir, q, j);
  j.is_reconstructed_ = true;
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::copy_guide_labels() {
  auto& s = *state_.impl_;
  auto& g = s.guide_[kDirIdx];
  async_byte_fill(g.n_, 0, s.stream_);
  async_byte_fill(g.overflow_, 0, s.stream_);
  async_byte_fill(g.count_, 0, s.stream_);
  auto r = make_impl<SearchDir, Criteria>(s, kDirIdx, transfer_time_settings_,
                                          allowed_claszes_, required_filters_,
                                          ctx_, 0U, base_, worst_at_dest_, {});
  r.guide_ = to_view(s, kDirIdx);  // its own direction's copy
  launch(mc_copy_guide_labels_kernel<SearchDir, Criteria>, s.stream_, r);
}

template <direction SearchDir, typename Criteria>
void gpu_mcraptor<SearchDir, Criteria>::set_guide_targets(
    std::vector<journey const*> const& targets) {
  auto& s = *state_.impl_;
  n_guide_targets_ = static_cast<std::uint32_t>(targets.size());
  s.guide_targets_.upload_async(
      targets.size(),
      [&](guide_target* out) {
        for (auto const* j : targets) {
          *out++ = {.trips_ = static_cast<std::uint8_t>(j->transfers_ + 1U),
                    .criteria_ =
                        static_cast<std::uint16_t>(Criteria::of_journey(*j))};
        }
      },
      s.stream_);
}

#define NIGIRI_GPU_MCRAPTOR_INSTANTIATE(C)              \
  namespace nigiri::routing::gpu {                      \
  template class gpu_mcraptor<direction::kForward, C>;  \
  template class gpu_mcraptor<direction::kBackward, C>; \
  }

}  // namespace nigiri::routing::gpu
