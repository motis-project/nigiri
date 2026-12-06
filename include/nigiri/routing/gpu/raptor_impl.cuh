#pragma once

#include "nigiri/routing/gpu/cccl.cuh"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/clasz_mask.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/query.h"
#include "nigiri/types.h"

#include "nigiri/routing/gpu/device_bitvec.cuh"
#include "nigiri/routing/gpu/device_td.cuh"
#include "nigiri/routing/gpu/device_times.h"
#include "nigiri/routing/gpu/device_timetable.cuh"
#include "nigiri/routing/gpu/journey_pod.h"
#include "nigiri/routing/gpu/stride.cuh"
#include "nigiri/routing/gpu/transit_phase.cuh"
#include "nigiri/routing/gpu/types.cuh"

namespace nigiri::routing::gpu {

constexpr auto const kNoTransferAllowedMinutes =
    static_cast<int>(kNoTransferAllowed.count());

#ifndef NIGIRI_CUDA_DEBUG
#define debug(...)
#else
#define debug(...) printf(__VA_ARGS__)
#endif

// a macro: a constexpr location_idx_t member bound to a reference (strong's
// operator==, copies) would have to exist in device memory
#define kIntermodalTarget (get_special_station(special_station::kEnd))

struct et_task {
  route_idx_t r_;
  stop_idx_t stop_idx_;
  delta_t time_;
};

template <direction SearchDir, bool WithBounds>
struct raptor_impl {
  static constexpr via_offset_t Vias = 0U;
  static constexpr auto kFwd = SearchDir == direction::kForward;
  static constexpr auto kBwd = SearchDir == direction::kBackward;
  static constexpr auto kInvalid = kInvalidDelta<SearchDir>;

  __device__ __forceinline__ bool is_better(auto a, auto b) {
    return kFwd ? a < b : a > b;
  }
  __device__ __forceinline__ bool is_better_or_eq(auto a, auto b) {
    return kFwd ? a <= b : a >= b;
  }
  __device__ __forceinline__ auto get_best(auto a, auto b) {
    return is_better(a, b) ? a : b;
  }
  __device__ __forceinline__ auto get_best(auto x, auto... y) {
    ((x = get_best(x, y)), ...);
    return x;
  }
  __device__ __forceinline__ auto min(auto x, auto y) { return x <= y ? x : y; }
  __device__ __forceinline__ auto dir(auto a) { return (kFwd ? 1 : -1) * a; }

  // For ping: comparison has to be <= instead of < so cells with equal arrival
  // times are still populated. Otherwise, the ping bounds are too strict for
  // pong to still find all optimal journeys.
  //
  // Loose pruning with <= instead of < is always enabled on the GPU.
  // Measured to have ~ the same performance as strict pruning.
  __device__ __forceinline__ bool is_better_loose(auto a, auto b) {
    return is_better_or_eq(a, b);
  }

  __device__ bool within_bounds(unsigned const k,
                                location_idx_t const l,
                                delta_t const t) {
    if constexpr (!WithBounds) {
      return true;
    } else {
      // FWD arrival + 5min transfer = earliest departure
      //   10:00      10:05
      // >>>>>|-------->*>>>>>
      //
      // BWD departure - 5min transfer = latest arrival
      //   10:00      10:05
      // <<<<<*<--------|<<<<<
      //
      // -> 10:00 < 10:05 would get rejected.
      // -> ping journey would not be found in pong
      auto const* const row = bounds_ + (bounds_last_k_ - k) * tt_.n_locations_;
      auto const transfer_time = tt_.transfer_time(rtt_, l);
      if (transfer_time == kNoTransferAllowedMinutes) {
        return true;
      }
      auto const transfer =
          dir(adjusted_transfer_time(transfer_time_settings_, transfer_time));
      return is_better_or_eq(static_cast<int>(t),
                             static_cast<int>(row[to_idx(l)]) + transfer);
    }
  }

  __device__ void init_arrivals(
      cuda::std::array<delta_t, kMaxTransfers + 2U> const worst_time_at_dest) {
    auto const global_t_id = get_global_thread_id();
    auto const global_stride = get_global_stride();

    for (auto i = global_t_id; i < starts_.size(); i += global_stride) {
      auto const l = starts_[i].first;
      auto const t = unix_to_delta(tt_.to_sys_days(base_), starts_[i].second);
      auto const v = via_offset_t{0};
      round_times_.update_min(0U, l, v, t, make_start_bc());
      touch_round(0U, l);
      station_mark_.mark(to_idx(l));
    }

    for (auto i = global_t_id; i < kMaxTransfers + 2U; i += global_stride) {
      time_at_dest_.update_min(i, worst_time_at_dest[i]);
    }
  }

  __device__ void reuse_previous_arrivals(unsigned const k) {
    auto const global_t_id = get_global_thread_id();

    if (has_reusable_round_times_ != 0U) {
      for_each_marked_bit(round_touched_.subspan(k * round_touched_stride_,
                                                 round_touched_stride_),
                          false, [&](unsigned const i) {
                            if (i < tt_.n_locations_) {
                              auto const l = location_idx_t{i};
                              for (auto v = 0U; v != Vias + 1; ++v) {
                                best_.update_min(l, v,
                                                 round_times_.get(k, l, v));
                              }
                            }
                          });

      for (auto d = global_t_id; d < n_dest_locs_; d += get_global_stride()) {
        update_time_at_dest(k, round_times_.get(k, dest_locs_[d], Vias));
      }
    }

    if (global_t_id == 0U) {
      *any_marked_ = 0U;
    }
  }

  __device__ void touch_round(unsigned const k, location_idx_t const l) {
    auto const i = to_idx(l);
    atomicOr(&round_touched_[k * round_touched_stride_ + (i / 32U)],
             std::uint32_t{1U} << (i % 32U));
  }

  // any_marked_: no route at the stations means convergence
  // (begin_transit_phase_kernel)
  // a route only for a station where it may board (else no task there)
  __device__ void mark_routes(unsigned const k) {
    mark_from_locations(
        station_mark_, tt_.location_routes_, route_mark_, any_marked_,
        [&](unsigned const l, route_idx_t const r) {
          if (route_mark_[to_idx(r)]) {
            return false;  // already marked (from another station)
          }
          auto const t = round_times_.get(k - 1, location_idx_t{l}, 0U);
          return t != kInvalid && may_board(k, r, t);
        });
  }

  __device__ void mark_rt_transports(unsigned const) {
    mark_from_locations(station_mark_, rtt_.location_rt_transports_,
                        rt_transport_mark_, any_marked_);
  }

  __device__ void begin_transit_phase() {
    prev_station_mark_.swap_reset(station_mark_);
    if (get_global_thread_id() == 0U) {
      *et_task_count_ = 0U;
      *route_list_count_ = 0U;
    }
  }

  __device__ void begin_footpath_phase() {
    prev_station_mark_.swap_reset(station_mark_);
  }

  __device__ void reconstruct_journey(location_idx_t const dest,
                                      unsigned const K,
                                      gpu_journey* out) {
    out->state_ = reconstruction_result::kNotReconstructed;
    auto cur_v = static_cast<via_offset_t>(Vias);
    auto const dest_time =
        round_times_.get(static_cast<std::uint8_t>(K), dest, cur_v);
    if (dest_time == kInvalid) {
      return;
    }
    out->dest_l_ = dest;
    out->dest_time_ = dest_time;
    out->transfers_ = static_cast<std::uint8_t>(K - 1U);

    auto const ev_arr_type = kFwd ? event_type::kArr : event_type::kDep;
    auto const ev_dep_type = kFwd ? event_type::kDep : event_type::kArr;

    auto cur_l = dest;
    auto cur_k = K;
    auto n = 0U;
    while (cur_k >= 1U) {
      auto const bc =
          round_times_.get_bc(static_cast<std::uint8_t>(cur_k), cur_l, cur_v);

      if (bc_is_start(bc)) {
        break;
      }

      auto const bc_t = bc_transport(bc);
      auto const board = static_cast<stop_idx_t>(bc_board(bc));
      auto const alight = static_cast<stop_idx_t>(bc_alight(bc));
      auto const arr_at_cur =
          round_times_.get(static_cast<std::uint8_t>(cur_k), cur_l, cur_v);

      auto const is_rt = is_rt_bc_transport(bc_t, rtt_.n_rt_transports_);
      auto day = day_idx_t{0U};
      auto train_arr = kInvalid;
      auto dep_at_board = kInvalid;
      auto board_loc = location_idx_t::invalid();
      auto alight_loc = location_idx_t::invalid();

      if (is_rt) {
        // rt transport: event times are stored absolute (relative to the rt
        // base day) -> exact, no traffic-day recovery needed
        auto const rt_t = rt_transport_idx_t{decode_rt_bc_transport(bc_t)};
        auto const stop_seq = rtt_.rt_transport_location_seq_[rt_t];
        board_loc = stop{stop_seq[board]}.location_idx();
        alight_loc = stop{stop_seq[alight]}.location_idx();
        train_arr = rtt_.time_at_stop(base_, rt_t, alight, ev_arr_type);
        dep_at_board = rtt_.time_at_stop(base_, rt_t, board, ev_dep_type);
      } else {
        auto const t_idx = transport_idx_t{bc_t};
        auto const r = tt_.transport_route_[t_idx];

        constexpr auto const kRecMaxDayShift =
            static_cast<int>(routing::kMaxTravelTime.count() / 1440 + 1);
        auto const event_mam_full =
            tt_.event_mam(r, t_idx, alight, ev_arr_type).count();
        auto const [arr_day, _] = split_day_mam(base_, arr_at_cur);
        auto found_day = false;
        for (auto off = 0; off != kRecMaxDayShift; ++off) {
          auto const cand = static_cast<int>(arr_day.v_) -
                            event_mam_full / 1440 - (kFwd ? off : -off);
          if (cand < 0) {
            continue;
          }
          if (!tt_.is_transport_active(rtt_, t_idx,
                                       static_cast<std::size_t>(cand))) {
            continue;
          }
          auto const tr = transport{
              t_idx, day_idx_t{static_cast<day_idx_t::value_t>(cand)}};
          auto const ev = tt_.time_at_stop(base_, r, tr, alight, ev_arr_type);
          if (is_better_or_eq(ev, arr_at_cur)) {
            day = day_idx_t{static_cast<day_idx_t::value_t>(cand)};
            train_arr = ev;
            found_day = true;
            break;
          }
        }
        if (!found_day) {
          out->state_ = reconstruction_result::kReconstructionFailed;
          return;
        }

        auto const tr = transport{t_idx, day};
        dep_at_board = tt_.time_at_stop(base_, r, tr, board, ev_dep_type);
        auto const stop_seq = tt_.route_location_seq_[r];
        board_loc = stop{stop_seq[board]}.location_idx();
        alight_loc = stop{stop_seq[alight]}.location_idx();
      }

      auto const is_egress = is_intermodal_dest() && cur_l == kIntermodalTarget;
      if (is_egress) {
        // no footpath leg: the last mile alight -> kEnd is the host's mumo
        // leg; the GPU journey's terminal is the ride's alighting stop
        out->dest_l_ = alight_loc;
      } else if (n != 0U || tt_.base_of(rtt_, alight_loc) != cur_l ||
                 train_arr != arr_at_cur /* skip 0min last leg */) {
        // Footpaths are always emitted (even zero minute reflexive transfers).
        // Journey structure: [WALK]? TRANSIT [TRANSIT WALK]*
        if (n >= kMaxRecLegs) {
          out->state_ = reconstruction_result::kReconstructionFailed;
          return;
        }
        auto& lg = out->legs_[n++];
        lg.is_footpath_ = true;
        lg.from_l_ = alight_loc;
        lg.to_l_ = cur_l;
        lg.dep_ = train_arr;
        lg.arr_ = arr_at_cur;
        lg.fp_duration_ = static_cast<std::uint16_t>(
            kFwd ? (arr_at_cur - train_arr) : (train_arr - arr_at_cur));
      }

      // transport leg board_loc -> alight_loc
      if (n >= kMaxRecLegs) {
        out->state_ = reconstruction_result::kReconstructionFailed;
        return;
      }
      auto& lg = out->legs_[n++];
      lg.is_footpath_ = false;
      lg.from_l_ = board_loc;
      lg.to_l_ = alight_loc;
      lg.dep_ = dep_at_board;
      lg.arr_ = train_arr;
      lg.transport_ =
          is_rt ? transport_idx_t::invalid() : transport_idx_t{bc_t};
      lg.rt_transport_ = is_rt
                             ? rt_transport_idx_t{decode_rt_bc_transport(bc_t)}
                             : rt_transport_idx_t::invalid();
      lg.day_ = day;
      lg.enter_stop_ = board;
      lg.exit_stop_ = alight;

      cur_l = board_loc;
      cur_k -= 1U;
    }

    out->start_l_ = cur_l;
    out->n_legs_ = static_cast<std::uint8_t>(n);
    // n == 0 with a valid dest label = inconsistent chain, flag loudly
    out->state_ = (n != 0U) ? reconstruction_result::kOk
                            : reconstruction_result::kReconstructionFailed;
  }

  // Combines the query's required modes (bike/car/reservation runtime flags +
  // IsWheelchair compile-time), delegating the 2-bit decode to each filter.
  // Only called from the WithFilters kernel variants.
  template <bool IsWheelchair, typename Key>
  __device__ __forceinline__ bool transport_allowed(
      device_transport_filters<Key> const& f,
      std::uint32_t const i,
      unsigned& section_mask) const {
    if (require_bike_transport_ &&
        !f.bike_.allows(i, kBikeSections, section_mask)) {
      return false;
    }
    if (require_car_transport_ &&
        !f.car_.allows(i, kCarSections, section_mask)) {
      return false;
    }
    if constexpr (IsWheelchair) {
      if (!f.wheelchair_.allows(i, kWheelchairSections, section_mask)) {
        return false;
      }
    }
    if (no_compulsory_reservation_ &&
        !f.reservation_not_required_.allows(i, kNoCompulsoryReservationSections,
                                            section_mask)) {
      return false;
    }
    return true;
  }

  template <bool WithClaszFilter, bool IsWheelchair, bool WithFilters>
  __device__ void loop_routes(unsigned const k) {
    // One warp per route:
    // - lanes cooperate on the route's stops via update_route_warp
    // - all lanes share warp_id for the warp shuffles and __any_sync
    auto const lane = get_lane_id();

    auto const n_marked = *route_list_count_;
    for (auto idx = get_global_warp_id(); idx < n_marked;
         idx += get_global_warp_stride()) {
      auto const i = route_list_[idx];
      auto const r = route_idx_t{i};
      if constexpr (WithClaszFilter) {
        if (!is_allowed(allowed_claszes_, tt_.route_clasz_[r])) {
          reset_et_results(r, lane);
          continue;
        }
      }

      if constexpr (WithFilters) {
        auto section_mask = 0U;
        if (!transport_allowed<IsWheelchair>(*tt_.filters_, i, section_mask)) {
          reset_et_results(r, lane);
          continue;
        }
        auto const marked =
            section_mask != 0U
                ? update_route_warp<IsWheelchair, true>(k, r, lane,
                                                        section_mask)
                : update_route_warp<IsWheelchair, false>(k, r, lane, 0U);
        if (marked && lane == 0U && !*any_marked_) {
          atomicOr(any_marked_, 1U);
        }
      } else {
        if (update_route_warp<false, false>(k, r, lane, 0U) && lane == 0U &&
            !*any_marked_) {
          atomicOr(any_marked_, 1U);
        }
      }
    }
  }

  // et_result_ is all-invalid between rounds: a route the scan skips resets
  // its stops' results itself
  __device__ void reset_et_results(route_idx_t const r, unsigned const lane) {
    auto const from = tt_.route_stop_offset(r);
    auto const n = static_cast<unsigned>(tt_.route_location_seq_[r].size());
    for (auto s = lane; s < n; s += kWarpSize) {
      et_result_[from + static_cast<stop_idx_t>(s)] = kEtInvalid;
    }
  }

  template <bool WithClaszFilter, bool IsWheelchair, bool WithFilters>
  __device__ void update_rt_transports(unsigned const k) {
    // one warp per marked rt transport: lanes cooperate over the stop
    // sequence (coalesced stop-time loads; boarding chain = warp prefix-max)
    auto const lane = get_lane_id();
    for_each_marked_word(
        rt_transport_mark_.blocks_,
        [&](unsigned const w, std::uint32_t const bits) {
          for_each_set_bit(bits, [&](unsigned const b) {
            auto const i = w * kWarpSize + b;

            if constexpr (WithClaszFilter) {
              if (!is_allowed(
                      allowed_claszes_,
                      rtt_.rt_transport_clasz_[rt_transport_idx_t{i}])) {
                return;
              }
            }

            if constexpr (WithFilters) {
              auto section_mask = 0U;
              if (!transport_allowed<IsWheelchair>(*rtt_.filters_, i,
                                                   section_mask)) {
                return;
              }
              auto const marked =
                  section_mask != 0U
                      ? update_rt_transport_warp<IsWheelchair, true>(
                            k, rt_transport_idx_t{i}, lane, section_mask)
                      : update_rt_transport_warp<IsWheelchair, false>(
                            k, rt_transport_idx_t{i}, lane, 0U);
              if (marked && lane == 0U && !*any_marked_) {
                atomicOr(any_marked_, 1U);
              }
            } else {
              if (update_rt_transport_warp<false, false>(
                      k, rt_transport_idx_t{i}, lane, 0U) &&
                  lane == 0U && !*any_marked_) {
                atomicOr(any_marked_, 1U);
              }
            }
          });
        });
  }

  template <bool IsWheelchair, bool WithSections>
  __device__ bool update_rt_transport_warp(
      unsigned const k,
      rt_transport_idx_t const rt_t,
      unsigned const lane,
      [[maybe_unused]] unsigned const section_mask) {
    auto const stop_seq = rtt_.rt_transport_location_seq_[rt_t];
    auto const n = static_cast<unsigned>(stop_seq.size());
    auto local_marked = false;

    // a single concrete transport, so the boarding chain is just "latest
    // boardable scan index so far" (any valid boarding is a correct
    // witness; latest = shortest ride, matches the sequential version)
    constexpr auto kNoBoard = -1;
    auto carried_board = kNoBoard;

    for (auto chunk = 0U; chunk < n; chunk += kWarpSize) {
      auto const i = chunk + lane;
      auto stop_idx = stop_idx_t{};
      auto my_board = kNoBoard;
      [[maybe_unused]] auto kill = false;

      if (i < n) {
        stop_idx = static_cast<stop_idx_t>(kFwd ? i : n - 1U - i);
        auto const stp = stop{stop_seq[stop_idx]};
        auto const is_dir_last = i + 1U == n;
        if (!is_dir_last && stp.can_start<SearchDir>(IsWheelchair) &&
            prev_station_mark_[to_idx(stp.location_idx())]) {
          auto const dep =
              rtt_.time_at_stop(base_, rt_t, stop_idx,
                                kFwd ? event_type::kDep : event_type::kArr);
          if (is_better_or_eq(round_times_.get(k - 1, stp.location_idx(), 0U),
                              dep)) {
            my_board = static_cast<int>(i);
          }
        }
        if constexpr (WithSections) {
          if (i != 0U) {
            auto const sec =
                static_cast<unsigned>(kFwd ? stop_idx - 1 : stop_idx);
            kill = rtt_.filters_->section_killed(section_mask, rt_t, sec);
          }
        }
      }

      // Inclusive prefix-max over boardable indices (kill resets the chain).
      auto incl = my_board;
      [[maybe_unused]] auto prefix_contains_kill = 0U;
      if constexpr (WithSections) {
        prefix_contains_kill = kill ? 1U : 0U;
        for (auto off = 1U; off < kWarpSize; off <<= 1) {
          auto const prev_incl = __shfl_up_sync(kAllLanes, incl, off);
          auto const prev_prefix_contains_kill =
              __shfl_up_sync(kAllLanes, prefix_contains_kill, off);
          if (lane >= off) {
            if (prefix_contains_kill == 0U) {
              incl = incl > prev_incl ? incl : prev_incl;
            }
            prefix_contains_kill |= prev_prefix_contains_kill;
          }
        }
      } else {
        for (auto off = 1U; off < kWarpSize; off <<= 1) {
          auto const prev_incl = __shfl_up_sync(kAllLanes, incl, off);
          if (lane >= off) {
            incl = incl > prev_incl ? incl : prev_incl;
          }
        }
      }

      // Boarding available when entering this stop = chain up to the
      // previous scan index.
      auto board = __shfl_up_sync(kAllLanes, incl, 1);
      if constexpr (WithSections) {
        auto prev_prefix_contains_kill =
            __shfl_up_sync(kAllLanes, prefix_contains_kill, 1);
        if (lane == 0U) {
          board = kNoBoard;
          prev_prefix_contains_kill = 0U;
        }
        board = kill ? kNoBoard
                     : (prev_prefix_contains_kill != 0U
                            ? board
                            : (board > carried_board ? board : carried_board));
      } else {
        if (lane == 0U) {
          board = kNoBoard;
        }
        board = board > carried_board ? board : carried_board;
      }

      // Arrival update.
      if (i != 0U && i < n && board != kNoBoard &&
          board < static_cast<int>(i)) {
        auto const stp = stop{stop_seq[stop_idx]};
        if (stp.can_finish<SearchDir>(IsWheelchair)) {
          auto const l = stp.location_idx();
          auto const by_transport =
              rtt_.time_at_stop(base_, rt_t, stop_idx,
                                kFwd ? event_type::kArr : event_type::kDep);
          if (is_better_loose(by_transport, time_at_dest_.get(k)) &&
              within_bounds(k, l, by_transport)) {
            auto const board_stop = static_cast<stop_idx_t>(
                kFwd ? static_cast<unsigned>(board)
                     : n - 1U - static_cast<unsigned>(board));
            if (tmp_.update_min(
                    l, 0U, by_transport,
                    make_transport_payload(encode_rt_bc_transport(to_idx(rt_t)),
                                           board_stop, stop_idx))) {
              station_mark_.mark(to_idx(l));  // only a strict improvement
            }
            local_marked = true;
          }
        }
      }

      // Carry across chunks.
      if constexpr (WithSections) {
        auto const incl_last = __shfl_sync(kAllLanes, incl, kWarpSize - 1U);
        auto const chunk_contains_kill =
            __shfl_sync(kAllLanes, prefix_contains_kill, kWarpSize - 1U);
        carried_board =
            chunk_contains_kill != 0U
                ? incl_last
                : (incl_last > carried_board ? incl_last : carried_board);
      } else {
        auto const m = incl > carried_board ? incl : carried_board;
        carried_board = __shfl_sync(kAllLanes, m, kWarpSize - 1U);
      }
    }

    return __any_sync(kAllLanes, local_marked);
  }

  __device__ __forceinline__ void relax_footpath(unsigned const k,
                                                 footpath const fp,
                                                 delta_t const tmp_time,
                                                 breadcrumb_t const bc,
                                                 delta_t const t_at_dest) {
    relax_fp_target(
        k, fp.target(),
        adjusted_transfer_time(transfer_time_settings_, fp.duration().count()),
        tmp_time, bc, t_at_dest);
  }

  __device__ __forceinline__ void relax_fp_target(unsigned const k,
                                                  location_idx_t const target_l,
                                                  int const duration,
                                                  delta_t const tmp_time,
                                                  breadcrumb_t const bc,
                                                  delta_t const t_at_dest) {
    auto const target = to_idx(target_l);
    auto const fp_target_time = clamp(tmp_time + dir(duration));

    // one best_ read, one round_times_ atomic: the ping writes every label
    // better than best_ (the pong needs complete bounds), the pong only those
    // it keeps; bookkeeping only if this write improved the cell
    if (!is_better(fp_target_time, best_.get(target_l, Vias))) {
      return;
    }
    auto const keep = is_better_loose(fp_target_time, t_at_dest) &&
                      within_bounds(k, target_l, fp_target_time);
    if constexpr (WithBounds) {
      if (!keep) {
        return;
      }
    }
    if (!round_times_.update_min(k, target_l, Vias, fp_target_time, bc)) {
      return;
    }
    touch_round(k, target_l);
    if (!keep) {
      return;
    }
    best_.update_min(target_l, Vias, fp_target_time);
    station_mark_.mark(target);
    if (is_dest_[target]) {
      update_time_at_dest(k, fp_target_time);
    }
  }

  // Footpaths from a source with td footpaths are time-dependent and replace
  // all its static footpaths. out: l is such a source, !out: l is the target
  // of td footpaths or of replaced static footpaths.
  template <bool WithTdFootpaths>
  __device__ __forceinline__ bool has_td_fps(location_idx_t const l,
                                             bool const out) const {
    if constexpr (WithTdFootpaths) {
      return rtt_.has_td_fps(prf_idx_, l, out);
    } else {
      return false;
    }
  }

  __device__ void update_td_dest_offsets(unsigned const k) {
    auto const gid = get_global_thread_id();
    auto const stride = get_global_stride();
    for (auto g = gid; g < td_dest_locs_.size(); g += stride) {
      auto const l = td_dest_locs_[g];

      if (!prev_station_mark_[to_idx(l)]) {
        continue;
      }

      auto const tmp_time = tmp_.get(l, Vias);
      if (tmp_time == kInvalid) {
        continue;
      }

      auto const offsets = td_dest_[td_dest_group_idx_t{g}];
      auto const r = d_get_td_duration<SearchDir>(
          offsets, 0U, static_cast<std::uint32_t>(offsets.size()),
          tt_.to_unix(base_, tmp_time));
      if (!r.valid_) {
        continue;
      }

      auto const end_time =
          clamp(tmp_time + dir(static_cast<int>(r.duration_.count())));
      if (is_better_loose(end_time, time_at_dest_.get(k)) &&
          is_better(end_time, best_.get(kIntermodalTarget, Vias))) {
        auto const bc = tmp_.get_bc(0U, l, Vias);
        round_times_.update_min(k, kIntermodalTarget, Vias, end_time, bc);
        touch_round(k, location_idx_t{kIntermodalTarget});
        best_.update_min(kIntermodalTarget, Vias, end_time);
        update_time_at_dest(k, end_time);
      }
    }
  }

  template <bool WithTdDest, bool WithTdFootpaths>
  __device__ void update_transfers_and_footpaths(unsigned const k) {
    constexpr auto const kWarpFpThreshold = 8U;
    auto const lane = get_lane_id();
    auto const intermodal = is_intermodal_dest();

    if constexpr (WithTdDest) {
      if (intermodal && !td_dest_locs_.empty()) {
        update_td_dest_offsets(k);
      }
    }

    for_each_marked_word(
        prev_station_mark_.blocks_,
        [&](unsigned const w, std::uint32_t const bits) {
          auto const base = w * kWarpSize;  // lane i <-> bit i of the mark word
          auto const my_i = base + lane;
          auto const my_marked = test_bit(&bits, lane);

          // per-lane state; sourced via shuffle by the cooperative hub path
          auto tmp_time = kInvalid;
          auto bc = breadcrumb_t{0U};
          auto n_fps = 0U;
          auto defer = false;
          auto use_td_fps = false;

          auto const t_at_dest = time_at_dest_.get(k);

          if (my_marked) {
            auto const l = location_idx_t{my_i};
            tmp_time = tmp_.get(l, Vias);
            if (tmp_time != kInvalid) {
              bc = tmp_.get_bc(0U, l, Vias);

              // same-station transfer
              auto const stop = intermodal ? l : tt_.base_of(rtt_, l);
              auto const is_dest_arrival =
                  !intermodal && is_dest_[to_idx(stop)];
              if (is_dest_arrival) {
                relax_fp_target(k, l, 0, tmp_time, bc, t_at_dest);
                if (stop != l && is_better(tmp_time, best_.get(stop, Vias)) &&
                    is_better_loose(tmp_time, t_at_dest)) {
                  round_times_.update_min(k, stop, Vias, tmp_time, bc);
                  touch_round(k, stop);
                  best_.update_min(stop, Vias, tmp_time);
                  update_time_at_dest(k, tmp_time);
                }
              } else if (auto const transfer_time = tt_.transfer_time(rtt_, l);
                         transfer_time != kNoTransferAllowedMinutes) {
                relax_fp_target(k, l,
                                adjusted_transfer_time(transfer_time_settings_,
                                                       transfer_time),
                                tmp_time, bc, t_at_dest);
              }

              // intermodal egress
              if (intermodal && dist_to_end_[my_i] != kUnreachable) {
                auto const end_time = clamp(tmp_time + dir(dist_to_end_[my_i]));
                if (is_better_loose(end_time, t_at_dest)) {
                  round_times_.update_min(
                      k, kIntermodalTarget, Vias, end_time,
                      bc /* write breadcrumb of last arriving transport */);
                  touch_round(k, location_idx_t{kIntermodalTarget});
                  best_.update_min(kIntermodalTarget, Vias, end_time);
                  update_time_at_dest(k, end_time);
                }
              }

              // footpaths: short lists inline, hubs deferred to the whole warp
              use_td_fps = has_td_fps<WithTdFootpaths>(l, kFwd);
              if (use_td_fps) {
                if constexpr (WithTdFootpaths) {
                  auto const td_fps = kFwd ? rtt_.td_->out_[prf_idx_][l]
                                           : rtt_.td_->in_[prf_idx_][l];
                  d_for_each_td_footpath<SearchDir>(
                      td_fps, tt_.to_unix(base_, tmp_time),
                      [&](location_idx_t const target, duration_t const d,
                          duration_t) {
                        relax_fp_target(k, target, static_cast<int>(d.count()),
                                        tmp_time, bc, t_at_dest);
                      });
                }
              }
              auto const& static_fps = kFwd ? tt_.footpaths_out_[prf_idx_]
                                            : tt_.footpaths_in_[prf_idx_];
              if ((!kFwd || !use_td_fps) && my_i < static_fps.size()) {
                auto const fps = static_fps[l];
                n_fps = static_cast<unsigned>(fps.size());
                if (n_fps <= kWarpFpThreshold) {
                  for (auto j = 0U; j != n_fps; ++j) {
                    if (!kFwd && use_td_fps &&
                        has_td_fps<WithTdFootpaths>(fps[j].target(), true)) {
                      continue;
                    }
                    relax_footpath(k, fps[j], tmp_time, bc, t_at_dest);
                  }
                } else {
                  defer = true;
                }
              }
            }
          }

          // hubs: all 32 lanes stride one deferred location's footpath list
          auto const deferred = __ballot_sync(kAllLanes, defer);
          for_each_set_bit(deferred, [&](unsigned const b) {
            auto const l = location_idx_t{base + b};
            auto const l_tmp = static_cast<delta_t>(__shfl_sync(
                kAllLanes, static_cast<int>(tmp_time), static_cast<int>(b)));
            auto const l_bc = __shfl_sync(kAllLanes, bc, static_cast<int>(b));
            auto const l_n = __shfl_sync(kAllLanes, n_fps, static_cast<int>(b));
            auto const l_use_td_fps =
                WithTdFootpaths && !kFwd &&
                __shfl_sync(kAllLanes, static_cast<int>(use_td_fps),
                            static_cast<int>(b)) != 0;
            auto const fps = kFwd ? tt_.footpaths_out_[prf_idx_][l]
                                  : tt_.footpaths_in_[prf_idx_][l];
            for (auto j = lane; j < l_n; j += kWarpSize) {
              if (l_use_td_fps &&
                  has_td_fps<WithTdFootpaths>(fps[j].target(), true)) {
                continue;
              }
              relax_footpath(k, fps[j], l_tmp, l_bc, t_at_dest);
            }
          });
        });

    // rt footpaths: expand all at once
    for (auto i = get_global_thread_id(); i < rtt_.rt_footpaths_.size();
         i += get_global_stride()) {
      auto const& e = rtt_.rt_footpaths_[i];
      auto const src = kFwd ? e.from_ : e.fp_.target();
      if (!prev_station_mark_[to_idx(src)]) {
        continue;
      }

      auto const tmp_time = tmp_.get(src, Vias);
      if (tmp_time == kInvalid) {
        continue;
      }

      relax_fp_target(k, kFwd ? e.fp_.target() : e.from_,
                      adjusted_transfer_time(transfer_time_settings_,
                                             e.fp_.duration().count()),
                      tmp_time, tmp_.get_bc(0U, src, Vias),
                      time_at_dest_.get(k));
    }
  }

  template <bool IsWheelchair, bool WithSections>
  __device__ bool update_route_warp(
      unsigned const k,
      route_idx_t const r,
      unsigned const lane,
      [[maybe_unused]] unsigned const section_mask) {
    auto const stop_seq = tt_.route_location_seq_[r];
    auto const n = static_cast<unsigned>(stop_seq.size());
    auto const route_stop_offset = tt_.route_stop_offset(r);
    auto local_marked = false;

    // The 64bit key:
    //  - 32bit MSB: earliest transport: (day, transport) = total order in route
    //  - 32bit LSB: scan-order index (not stop index)
    //    (forward: boarding index, backward: alighting index)
    //
    // Plain unsigned integer comparison yields lexicographical order
    // (transport, stop) selects earliest transport at earliest boarding index
    constexpr auto kEtKeyInvalid = ~std::uint64_t{0};
    auto carried_et = kEtKeyInvalid;

    for (auto chunk = 0U; chunk < n; chunk += kWarpSize) {
      // Note: continue for i >= n would be UB for __shfl_up_sync etc

      auto const i = chunk + lane;
      auto stop_idx = stop_idx_t{};
      auto my_key = kEtKeyInvalid;
      [[maybe_unused]] auto kill = false;

      if (i < n) {
        stop_idx = static_cast<stop_idx_t>(kFwd ? i : n - 1U - i);

        auto const et = et_result_[route_stop_offset + stop_idx];
        if (et != kEtInvalid) {
          my_key = (static_cast<std::uint64_t>(et) << 32U) | i;
          et_result_[route_stop_offset + stop_idx] = kEtInvalid;  // consumed
        }

        if constexpr (WithSections) {
          if (i != 0U) {
            auto const sec =
                static_cast<unsigned>(kFwd ? stop_idx - 1 : stop_idx);
            kill = tt_.filters_->section_killed(section_mask, r, sec);
          }
        }
      }

      // Inclusive prefix-min over previous keys in the chunk (including this).
      auto incl = my_key;
      [[maybe_unused]] auto prefix_contains_kill = 0U;
      if constexpr (WithSections) {
        prefix_contains_kill = kill ? 1U : 0U;
        for (auto off = 1U; off < kWarpSize; off <<= 1) {
          auto const prev_incl = __shfl_up_sync(kAllLanes, incl, off);
          auto const prev_prefix_contains_kill =
              __shfl_up_sync(kAllLanes, prefix_contains_kill, off);
          if (lane >= off) {
            if (prefix_contains_kill == 0U) {
              // no kill between lane-off and me
              incl = min(incl, prev_incl);
            }
            prefix_contains_kill |= prev_prefix_contains_kill;
          }
        }
      } else {
        // no section filters -> plain prefix-min
        for (auto off = 1U; off < kWarpSize; off <<= 1) {
          auto const prev_incl = __shfl_up_sync(kAllLanes, incl, off);
          if (lane >= off) {
            incl = min(incl, prev_incl);
          }
        }
      }

      // Get earliest transport from previous stop.
      auto et = __shfl_up_sync(kAllLanes, incl, 1);
      if constexpr (WithSections) {
        auto prev_prefix_contains_kill =
            __shfl_up_sync(kAllLanes, prefix_contains_kill, 1);
        if (lane == 0U) {
          et = kEtKeyInvalid;
          prev_prefix_contains_kill = 0U;
        }
        et =  // if no kill between chunk start and incl here -> min(et, carry)
            kill ? kEtKeyInvalid
                 : (prev_prefix_contains_kill != 0U ? et : min(et, carried_et));
      } else {
        if (lane == 0U) {
          et = kEtKeyInvalid;
        }
        et = min(et, carried_et);
      }

      // Update stop time.
      auto const et_board_i = static_cast<unsigned>(et & 0xFFFF'FFFFU);
      if (i < n && et != kEtKeyInvalid && et_board_i < i) {
        auto const stp = stop{stop_seq[stop_idx]};
        if (stp.can_finish<SearchDir>(IsWheelchair)) {
          auto const l = stp.location_idx();
          auto const l_idx = to_idx(l);
          auto const t = tt_.unpack_et<SearchDir>(
              r, static_cast<packed_trip_t>(et >> 32U), base_);
          auto const by_transport =
              tt_.time_at_stop(base_, r, t, stop_idx,
                               kFwd ? event_type::kArr : event_type::kDep);
          if (is_better_loose(by_transport, time_at_dest_.get(k)) &&
              within_bounds(k, l, by_transport)) {
            auto const board_stop = static_cast<stop_idx_t>(
                kFwd ? et_board_i : n - 1U - et_board_i);
            if (tmp_.update_min(l, 0U, by_transport,
                                make_transport_payload(t.t_idx_.v_, board_stop,
                                                       stop_idx))) {
              station_mark_.mark(l_idx);  // only a strict improvement
            }
            local_marked = true;
          }
        }
      }

      // Carry across chunks (sections: reset if the chunk contains a kill).
      if constexpr (WithSections) {
        auto const incl_last = __shfl_sync(kAllLanes, incl, kWarpSize - 1U);
        auto const chunk_contains_kill =
            __shfl_sync(kAllLanes, prefix_contains_kill, kWarpSize - 1U);
        carried_et =
            chunk_contains_kill != 0U ? incl_last : min(incl_last, carried_et);
      } else {
        carried_et =
            __shfl_sync(kAllLanes, min(incl, carried_et), kWarpSize - 1U);
      }
    }

    return __any_sync(kAllLanes, local_marked);
  }

  __device__ transport
  get_earliest_transport(unsigned const k,
                         route_idx_t const r,
                         stop_idx_t const stop_idx,
                         day_idx_t const day_at_stop,
                         minutes_after_midnight_t const mam_at_stop) {
    // an event equal to time-at-dest must still be boardable
    // (equal-arrival coverage for the pong)
    return tt_.get_earliest_transport<SearchDir>(
        rtt_, r, stop_idx, day_at_stop, mam_at_stop,
        [&](day_idx_t const day, auto const mam) {
          return is_better(time_at_dest_.get(k), to_delta(base_, day, mam));
        });
  }

  // et phase 1
  __device__ void et_build_route_list() {
    list_marked_routes(route_mark_, route_list_, route_list_count_,
                       any_marked_);
  }

  // false: a lookup of r at t returns no trip (as get_earliest_transport):
  // t is worse than time_at_dest(k) (every event gives up), or r runs on none
  // of the days it would iterate up to time_at_dest's day (events on later
  // days give up)
  __device__ bool may_board(unsigned const k,
                            route_idx_t const r,
                            delta_t const t) {
    auto const t_dest = time_at_dest_.get(k);
    if (is_better(t_dest, t)) {
      return false;
    }
    constexpr auto kNDays =
        static_cast<int>(kMaxTravelTime / date::days{1}) + 1;
    auto const day_of = [&](delta_t const x) {
      return static_cast<int>(split_day_mam(base_, x).first.v_);
    };
    auto const d0 = day_of(t);
    auto const d_dest = t_dest == kInvalid ? (kFwd ? d0 + kNDays : d0 - kNDays)
                                           : day_of(t_dest);
    return tt_.route_active_on_any_day(
        r,
        kFwd ? interval<int>{d0, cuda::std::min(d_dest + 1, d0 + kNDays)}
             : interval<int>{cuda::std::max(d_dest, d0 - kNDays + 1), d0 + 1});
  }

  // et phase 2: the route stops boarding (fwd) / alighting
  // (bwd) a round-(k-1) arrival; IsWheelchair: kernel-level (see loop_routes),
  // so can_start constant-folds
  template <bool IsWheelchair>
  __device__ void et_collect_tasks(unsigned const k) {
    collect_route_stop_tasks<et_task>(
        tt_, route_list_.first(*route_list_count_), et_task_count_,
        [&](route_idx_t const r, auto const& seq, unsigned const s,
            route_stop_idx_t, et_task& task) {
          if (kFwd ? s + 1U == seq.size() : s == 0U) {
            return false;
          }
          auto const stp = stop{seq[s]};
          auto const l = stp.location_idx();
          if (!stp.can_start<SearchDir>(IsWheelchair) ||
              !prev_station_mark_[l]) {
            return false;
          }
          auto const t = round_times_.get(k - 1, l, 0U);
          task = {r, static_cast<stop_idx_t>(s), t};
          return t != kInvalid;
        },
        [&](unsigned const pos, et_task const& task) {
          et_task_list_[pos] = task;
        });
  }

  // et PHASE 3: Do one earliest-transport lookup per task.
  __device__ void et_run_lookups(unsigned const k) {
    auto const gid = get_global_thread_id();
    auto const stride = get_global_stride();
    auto const n_tasks = *et_task_count_;
    for (auto i = gid; i < n_tasks; i += stride) {
      auto const task = et_task_list_[i];
      auto const r = task.r_;
      auto const stop_idx = task.stop_idx_;
      auto const [day, mam] = split_day_mam(base_, task.time_);
      auto const et = get_earliest_transport(k, r, stop_idx, day, mam);
      if (et.is_valid()) {  // else stays invalid (see et_result_)
        et_result_[tt_.route_stop_offset(r) + stop_idx] =
            tt_.pack_et<SearchDir>(r, et, base_);
      }
    }
  }

  __device__ __forceinline__ bool is_intermodal_dest() const {
    return !dist_to_end_.empty();
  }

  __device__ void update_time_at_dest(unsigned const k, delta_t const t) {
    for (auto i = k; i != max_transfers_ + 1U; ++i) {
      time_at_dest_.update_min(i, t);
    }
  }

  std::uint32_t* any_marked_;
  std::uint32_t* done_;
  device_timetable tt_;
  device_rt_timetable rtt_;
  transfer_time_settings transfer_time_settings_;
  std::uint8_t max_transfers_;
  clasz_mask_t allowed_claszes_;
  profile_idx_t prf_idx_;
  bool require_bike_transport_;
  bool require_car_transport_;
  bool no_compulsory_reservation_;
  day_idx_t base_;
  cuda::std::span<std::pair<location_idx_t, unixtime_t> const> starts_;
  device_bitvec<std::uint64_t const> is_dest_;
  cuda::std::span<std::uint16_t const> dist_to_end_;
  cuda::std::span<location_idx_t const> td_dest_locs_;
  d_vecvec_view<td_dest_offsets_t> td_dest_;
  device_times<SearchDir, Vias + 1> round_times_;
  device_times<SearchDir, Vias + 1> best_;
  device_times<SearchDir, Vias + 1> tmp_;
  device_times<SearchDir, 1U> time_at_dest_;
  device_bitvec<std::uint32_t> station_mark_;
  device_bitvec<std::uint32_t> prev_station_mark_;
  device_bitvec<std::uint32_t> route_mark_;
  device_bitvec<std::uint32_t> rt_transport_mark_;

  // tracking for efficient reset in reuse_previous_arrivals
  cuda::std::span<std::uint32_t> round_touched_;
  std::uint32_t round_touched_stride_{0U};
  // true once a round loop has written round_times_; cleared by
  // reset_arrivals(). Gates the reuse_previous_arrivals kernel.
  std::uint32_t has_reusable_round_times_{0U};
  cuda::std::span<location_idx_t const> dest_locs_;
  std::uint32_t n_dest_locs_{0U};

  // earliest transports per route stop; all-invalid between rounds (written by
  // et_run_lookups, reset by loop_routes)
  d_vecmap_view<route_stop_idx_t, packed_trip_t> et_result_;
  cuda::std::span<et_task> et_task_list_;  // this round's lookups
  std::uint32_t* et_task_count_;  // number of tasks this round

  // marked routes this round
  cuda::std::span<std::uint32_t> route_list_;
  std::uint32_t* route_list_count_;

  // ping bounds
  delta_t const* bounds_{nullptr};
  std::uint32_t bounds_last_k_{0U};
};

}  // namespace nigiri::routing::gpu

#undef kIntermodalTarget
