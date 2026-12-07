#pragma once

#include <cassert>
#include <cstdlib>
#include <limits>
#include <span>
#include <vector>

#include "nigiri/common/delta_t.h"
#include "nigiri/location_routes.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/mc_context.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/raptor/debug.h"
#include "nigiri/routing/raptor/raptor_state.h"
#include "nigiri/routing/raptor/raptor_stats.h"
#include "nigiri/routing/raptor/reconstruct.h"
#include "nigiri/routing/search_location.h"
#include "nigiri/routing/transfer_time_settings.h"
#include "nigiri/routing/transfers.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace nigiri::routing {

enum class search_mode { kOneToOne, kOneToAll };

template <direction SearchDir,
          bool Rt,
          via_offset_t Vias,
          search_mode SearchMode>
struct raptor {
  using algo_state_t = raptor_state;
  using algo_stats_t = raptor_stats;

  struct transport_times {
    delta_t first_dep_{0};
    delta const* offsets_{nullptr};
  };

  static constexpr bool kUseLowerBounds = true;

  u8_minutes get_transfer_time(location_idx_t const l) const {
    return routing::get_transfer_time(tt_, Rt ? rtt_ : nullptr, l);
  }

  static constexpr auto const kFwd = (SearchDir == direction::kForward);
  static constexpr auto const kBwd = (SearchDir == direction::kBackward);
  static constexpr auto const kInvalid = kInvalidDelta<SearchDir>;
  static constexpr auto const kUnreachable =
      std::numeric_limits<std::uint16_t>::max();
  static constexpr auto const kIntermodalTarget =
      to_idx(get_special_station(special_station::kEnd));
  static constexpr auto const kInvalidArray = []() {
    auto a = std::array<delta_t, Vias + 1>{};
    a.fill(kInvalid);
    return a;
  }();

  static bool is_better(auto a, auto b) { return kFwd ? a < b : a > b; }
  static bool is_better_or_eq(auto a, auto b) { return kFwd ? a <= b : a >= b; }
  static auto get_best(auto a, auto b) { return is_better(a, b) ? a : b; }
  static auto get_best(auto x, auto... y) {
    ((x = get_best(x, y)), ...);
    return x;
  }
  static auto dir(auto a) { return (kFwd ? 1 : -1) * a; }

  raptor(
      timetable const& tt,
      rt_timetable const* rtt,
      raptor_state& state,
      bitvec const& is_dest,
      std::array<bitvec, kMaxVias> const& is_via,
      std::vector<std::uint16_t> const& dist_to_dest,
      hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
      std::vector<std::uint16_t> const& lb,
      std::vector<via_stop> const& via_stops,
      day_idx_t const base,
      clasz_mask_t const allowed_claszes,
      filter_mask_t const required_filters,
      transfer_time_settings const& tts,
      profile_idx_t const prf_idx,
      mc_context const& = {})
      : tt_{tt},
        rtt_{rtt},
        n_days_{tt_.internal_interval_days().size().count()},
        n_locations_{Rt ? rtt->n_locations() : tt_.n_locations()},
        n_routes_{tt.n_routes()},
        n_rt_transports_{Rt ? rtt->n_rt_transports() : 0U},
        state_{state.resize(n_locations_, n_routes_, n_rt_transports_)},
        tmp_{state_.get_tmp<Vias>()},
        best_{state_.get_best<Vias>()},
        round_times_{state.get_round_times<Vias>()},
        is_dest_{is_dest},
        is_via_{is_via},
        dist_to_end_{dist_to_dest},
        td_dist_to_end_{td_dist_to_dest},
        lb_{lb},
        via_stops_{via_stops},
        base_{base},
        bounds_{std::as_const(state_).template get_bounds<Vias>()},
        prf_idx_{prf_idx},
        allowed_claszes_{allowed_claszes},
        required_filters_{required_filters},
        transfer_time_settings_{tts} {
    assert(Vias == via_stops_.size());

    if constexpr (Rt) {
      if (has_transfer_uncertainty(rtt_, tts)) {
        tmp_nominal_.resize(n_locations_);
        if constexpr (SearchMode == search_mode::kOneToOne) {
          nominal_dest_times_.resize(kMaxTransfers + 2U);
        }
      }
    }

    if constexpr (SearchMode == search_mode::kOneToAll) {
      state_.one_to_all_arrivals_.resize(kMaxTransfers + 2U, n_locations_);
    }
    reset_arrivals();

    if (is_intermodal_dest()) {
      // only used for intermodal queries (dist_to_dest != empty)
      end_reachable_.resize(n_locations_);
      for (auto i = 0U; i != dist_to_end_.size(); ++i) {
        if (dist_to_end_[i] != kUnreachable) {
          end_reachable_.set(i, true);
        }
      }
      for (auto const& [l, _] : td_dist_to_end_) {
        end_reachable_.set(to_idx(l), true);
      }
    }
  }

  algo_stats_t get_stats() const { return stats_; }

  void fill_bounds(std::size_t const n_rows) {
    auto& s = state_;
    auto const n = static_cast<std::size_t>(s.n_locations_);

    auto const src = std::as_const(s).template get_round_times<Vias>();
    auto dst = s.template get_bounds<Vias>();

    // Copy k=0 verbatim (rest is folded from here).
    for (auto x = std::size_t{0U}; x != n; ++x) {
      dst[0U][x] = src[0U][x];
    }

    // Fill gaps from lower rounds to higher rounds.
    for (auto k = std::size_t{1U}; k < n_rows; ++k) {
      for (auto x = std::size_t{0U}; x != n; ++x) {
        for (auto v = std::size_t{0U}; v != Vias + 1U; ++v) {
          dst[k][x][v] = kFwd ? std::min(src[k][x][v], dst[k - 1U][x][v])
                              : std::max(src[k][x][v], dst[k - 1U][x][v]);
        }
      }
    }

    if constexpr (Vias != 0U) {
      // Fill gaps from higher vias to lower vias.
      for (auto k = std::size_t{0U}; k != n_rows; ++k) {
        for (auto x = std::size_t{0U}; x != n; ++x) {
          auto& slots = dst[k][x];
          for (auto v = std::size_t{Vias}; v != 0U; --v) {
            slots[v - 1U] = kFwd ? std::min(slots[v - 1U], slots[v])
                                 : std::max(slots[v - 1U], slots[v]);
          }
        }
      }
    }

    if constexpr (Rt) {
      if (has_profile_td_footpaths(prf_idx_)) {
        // td_footpaths have no upper bound -> disable pruning
        constexpr auto const kPassAll =
            kFwd ? std::numeric_limits<delta_t>::min()
                 : std::numeric_limits<delta_t>::max();
        auto const& td_stops = (kFwd ? rtt_->has_td_footpaths_out_
                                     : rtt_->has_td_footpaths_in_)[prf_idx_];
        td_stops.for_each_set_bit([&](location_idx_t const x) {
          for (auto k = std::size_t{0U}; k != n_rows; ++k) {
            for (auto v = std::size_t{0U}; v != Vias + 1U; ++v) {
              dst[k][to_idx(x)][v] = kPassAll;
            }
          }
        });
      }
    }
  }

  void set_bounds(unsigned const last_round) { bounds_last_k_ = last_round; }

  void reset_arrivals() {
    utl::fill(time_at_dest_, kInvalid);
    round_times_.reset(kInvalidArray);
    for (auto& times : nominal_dest_times_) {
      times.clear();
    }
    if constexpr (SearchMode == search_mode::kOneToAll) {
      utl::fill(state_.one_to_all_arrivals_.entries_, kInvalid);
    }
  }

  void next_start_time() {
    utl::fill(best_, kInvalidArray);
    utl::fill(tmp_, kInvalidArray);
    utl::fill(tmp_nominal_, kInvalidArray);
    utl::fill(state_.prev_station_mark_.blocks_, 0U);
    utl::fill(state_.station_mark_.blocks_, 0U);
    utl::fill(state_.route_mark_.blocks_, 0U);
    if constexpr (Rt) {
      utl::fill(state_.rt_transport_mark_.blocks_, 0U);
    }
  }

  void add_start(location_idx_t const l,
                 unixtime_t const t,
                 via_offset_t const v = 0U) {
    trace_upd(
        "adding start [fwd={}] {}: {}, v={} [current: best={}, round={} => "
        "best={}]\n",
        kFwd, loc{tt_, l}, t, v, to_unix(best_[to_idx(l)][v]),
        to_unix(round_times_[0U][to_idx(l)][v]),
        get_best(t, to_unix(best_[to_idx(l)][v])));
    round_times_[0U][to_idx(l)][v] =
        get_best(to_delta(t), round_times_[0U][to_idx(l)][v]);
    state_.station_mark_.set(to_idx(l), true);
  }

  void execute(
      unixtime_t const start_time,
      std::uint8_t const max_transfers,
      std::array<unixtime_t, kMaxTransfers + 2U> const& worst_time_at_dest,
      pareto_set<journey>& results) {
    auto const end_k = std::min(max_transfers, kMaxTransfers) + 2U;

    for (auto k = 0U; k != time_at_dest_.size(); ++k) {
      time_at_dest_[k] =
          get_best(to_delta(worst_time_at_dest[k]), time_at_dest_[k]);
    }

    trace_print_init_state();

    if constexpr (SearchMode == search_mode::kOneToAll) {
      update_one_to_all_arrivals(0U);
    }
    for (auto k = 1U; k != end_k; ++k) {
      for (auto i = 0U; i != n_locations_; ++i) {
        for (auto v = 0U; v != Vias + 1; ++v) {
          best_[i][v] = get_best(round_times_[k][i][v], best_[i][v]);
        }
      }
      is_dest_.for_each_set_bit([&](std::uint64_t const i) {
        update_time_at_dest(k, round_times_[k][i][Vias]);
      });

      auto any_marked = false;
      state_.station_mark_.for_each_set_bit([&](std::uint64_t const i) {
        auto const l = location_idx_t{i};
        if constexpr (Rt) {
          for (auto const& rt_t : rtt_->location_rt_transports_[l]) {
            if (!rtt_->rt_transport_is_cancelled_[to_idx(rt_t)]) {
              any_marked = true;
              state_.rt_transport_mark_.set(to_idx(rt_t), true);
            }
          }
        }
        for (auto const& r : static_routes(tt_, Rt ? rtt_ : nullptr, l)) {
          any_marked = true;
          state_.route_mark_.set(to_idx(r), true);
        }
      });

      if (!any_marked) {
        trace_print_state_after_round();
        break;
      }

      std::swap(state_.prev_station_mark_, state_.station_mark_);
      utl::fill(state_.station_mark_.blocks_, 0U);

      auto const dispatch_filtered = [&](auto&& fn) {
        switch ((static_cast<unsigned>(allowed_claszes_ != all_clasz_allowed())
                 << 1U) |
                static_cast<unsigned>(required_filters_ != 0U)) {
          case 0b00: return fn.template operator()<false, false>();
          case 0b01: return fn.template operator()<false, true>();
          case 0b10: return fn.template operator()<true, false>();
          default: return fn.template operator()<true, true>();
        }
      };
      any_marked |=
          dispatch_filtered([&]<bool WithClaszFilter, bool WithFilters>() {
            return loop_routes<WithClaszFilter, WithFilters>(k);
          });
      if constexpr (Rt) {
        any_marked |=
            dispatch_filtered([&]<bool WithClaszFilter, bool WithFilters>() {
              return loop_rt_routes<WithClaszFilter, WithFilters>(k);
            });
      }

      if (!any_marked) {
        trace_print_state_after_round();
        break;
      }

      utl::fill(state_.route_mark_.blocks_, 0U);
      utl::fill(state_.rt_transport_mark_.blocks_, 0U);

      std::swap(state_.prev_station_mark_, state_.station_mark_);
      utl::fill(state_.station_mark_.blocks_, 0U);

      update_transfers(k);
      update_intermodal_footpaths(k);
      update_footpaths(k);
      update_td_offsets(k);
      if constexpr (SearchMode == search_mode::kOneToAll) {
        update_one_to_all_arrivals(k);
      }

      trace_print_state_after_round();
    }

    if constexpr (SearchMode == search_mode::kOneToAll) {
      return;
    }

    is_dest_.for_each_set_bit([&](auto const i) {
      for (auto k = 1U; k != end_k; ++k) {
        auto const dest_time = [&] {
          if (nominal_dest_times_.empty()) {
            return round_times_[k][i][Vias];
          }
          auto const& times = nominal_dest_times_[k];
          auto const it = times.find(location_idx_t{i});
          return it == end(times) ? kInvalid : it->second;
        }();
        if (dest_time != kInvalid) {
          trace("ADDING JOURNEY: start={}, dest={} @ {}, transfers={}\n",
                start_time, delta_to_unix(base(), dest_time),
                loc{tt_, location_idx_t{i}}, k - 1);
          auto const [optimal, it, dominated_by] = results.add(
              journey{.legs_ = {},
                      .start_time_ = start_time,
                      .dest_time_ = delta_to_unix(base(), dest_time),
                      .dest_ = location_idx_t{i},
                      .transfers_ = static_cast<std::uint8_t>(k - 1)});
          if (!optimal) {
            trace("  DOMINATED BY: start={}, dest={} @ {}, transfers={}\n",
                  dominated_by->start_time_, dominated_by->dest_time_,
                  loc{tt_, dominated_by->dest_}, dominated_by->transfers_);
          }
        }
      }
    });
  }

  void reconstruct(query const& q, journey& j) {
    if constexpr (SearchMode == search_mode::kOneToAll) {
      return;
    }
    trace("reconstruct({} - {}, {} transfers", j.departure_time(),
          j.arrival_time(), j.transfers_);
    reconstruct_journey<SearchDir>(tt_, rtt_, q, state_, j, base(), base_);
  }

  delta_t to_delta(unixtime_t const t) const {
    return unix_to_delta(base(), t);
  }

private:
  date::sys_days base() const {
    return tt_.internal_interval_days().from_ + as_int(base_) * date::days{1};
  }

  std::uint16_t get_lb(std::uint32_t const i) const {
    if constexpr (kUseLowerBounds) {
      assert(i < lb_.size());
      return lb_[i];
    } else {
      return 0U;
    }
  }

  bool lb_reachable(std::uint32_t const i) const {
    if constexpr (kUseLowerBounds) {
      assert(i < lb_.size());
      return lb_[i] != kUnreachable;
    } else {
      return true;
    }
  }

  // For ping: comparison has to be <= instead of < so cells with equal arrival
  // times are still populated. Otherwise, the ping bounds are too strict for
  // pong to still find all optimal journeys.
  //
  // Loose pruning with <= instead of < is always enabled on the CPU.
  // Measured to have ~ the same performance as strict pruning.
  bool is_better_loose(auto const a, auto const b) const {
    return is_better_or_eq(a, b);
  }

  bool within_bounds(unsigned const k,
                     std::size_t const l,
                     delta_t const t,
                     std::size_t const v) const {
    if (bounds_last_k_ == 0U) {
      return true;
    }

    assert(k <= bounds_last_k_);
    assert(v <= Vias);

    auto const row = bounds_[bounds_last_k_ - k];
    auto const slot = Vias - v;
    auto const via_stays = [&](std::size_t const stop) {
      auto stays = 0;
      if constexpr (Vias != 0U) {
        for (auto w = std::size_t{0U}; w != Vias; ++w) {
          if (is_via_[w][static_cast<bitvec::size_type>(stop)]) {
            stays += static_cast<int>(via_stops_[w].stay_.count());
          }
        }
      }
      return stays;
    };

    auto const transfer_time = get_transfer_time(location_idx_t{l});
    return transfer_time == kNoTransferAllowed ||
           is_better_or_eq(t,
                           row[l][slot] +
                               dir(adjusted_transfer_time(
                                   transfer_time_settings_,
                                   static_cast<int>(transfer_time.count()))) +
                               dir(via_stays(l)));
  }

  template <bool WithClaszFilter, bool WithFilters>
  bool loop_routes(unsigned const k) {
    auto any_marked = false;
    state_.route_mark_.for_each_set_bit([&](auto const r_idx) {
      auto const r = route_idx_t{r_idx};

      if constexpr (WithClaszFilter) {
        if (!is_allowed(allowed_claszes_, tt_.route_clasz_[r])) {
          return;
        }
      }

      // a required filter on no section -> skip, on some -> kill sections
      auto const section_mask =
          WithFilters ? get_section_mask(static_cast<std::uint32_t>(r_idx),
                                         required_filters_, tt_.route_flags_)
                      : filter_mask_t{0U};
      if ((section_mask & kNotAllowed) != 0U) {
        return;
      }

      ++stats_.n_routes_visited_;
      trace("┊ ├k={} updating route {}\n", k, r);

      any_marked |= section_mask != 0U
                        ? update_route<WithFilters, true>(k, r, section_mask)
                        : update_route<WithFilters, false>(k, r, section_mask);
    });
    return any_marked;
  }

  template <bool WithClaszFilter, bool WithFilters>
  bool loop_rt_routes(unsigned const k) {
    auto any_marked = false;
    state_.rt_transport_mark_.for_each_set_bit([&](auto const rt_t_idx) {
      auto const rt_t = rt_transport_idx_t{rt_t_idx};

      if constexpr (WithClaszFilter) {
        if (!is_allowed(allowed_claszes_,
                        rtt_->rt_transport_section_clasz_[rt_t][0])) {
          return;
        }
      }

      // a required filter on no section -> skip, on some -> kill sections
      auto const section_mask =
          WithFilters
              ? get_section_mask(static_cast<std::uint32_t>(rt_t_idx),
                                 required_filters_, rtt_->rt_transport_flags_)
              : filter_mask_t{0U};
      if ((section_mask & kNotAllowed) != 0U) {
        return;
      }

      ++stats_.n_routes_visited_;
      trace("┊ ├k={} updating rt transport {}\n", k, rt_t);

      any_marked |=
          section_mask != 0U
              ? update_rt_transport<WithFilters, true>(k, rt_t, section_mask)
              : update_rt_transport<WithFilters, false>(k, rt_t, section_mask);
    });
    return any_marked;
  }

  // Via states [first, last] at l, reached with v vias:
  // l is not the next via:
  //   -> v
  // Via stay duration == 0:
  //   -> v+1
  // Via stay duration != 0:
  //   - v (option not to spend the stay -> leave earlier)
  //   - v+1 (spend the stay -> leave later)
  std::pair<unsigned, unsigned> next_via_states(std::size_t const l,
                                                unsigned const v) const {
    auto const is_via =
        v < Vias && is_via_[v][static_cast<bitvec::size_type>(l)];
    auto const last = is_via ? v + 1U : v;
    auto const first = is_via && via_stops_[v].stay_ == 0_minutes ? last : v;
    return {first, last};
  }

  duration_t via_stay(unsigned const v, unsigned const target_v) const {
    return target_v == v ? 0_minutes : via_stops_[v].stay_;
  }

  void update_one_to_all_arrivals(unsigned const k) {
    for (auto i = 0U; i != n_locations_; ++i) {
      auto const l = location_idx_t{i};

      // Arrivals are tracked only at the base.
      auto const base = Rt ? rtt_->base(l) : tt_.base(l);

      // Take best over all transport arrivals.
      auto& by_transport = state_.one_to_all_arrivals_[k][to_idx(base)];
      by_transport = get_best(by_transport, nominal_arrival(i, Vias));

      // Take best over all walk arrivals.
      // (also contains unqualified transfer rule sides)
      if (base == l) {
        auto& at_stop = state_.one_to_all_arrivals_[k][i];
        at_stop = get_best(at_stop, round_times_[k][i][Vias]);
      }
    }
  }

  void update_transfers(unsigned const k) {
    state_.prev_station_mark_.for_each_set_bit([&](auto&& i) {
      auto const l = location_idx_t{static_cast<unsigned>(i)};
      for (auto v = 0U; v != Vias + 1; ++v) {
        auto const tmp_time = tmp_[i][v];
        auto const nominal = nominal_arrival(i, v);
        if (tmp_time == kInvalid && nominal == kInvalid) {
          continue;
        }

        auto const [first_v, last_v] = next_via_states(i, v);
        for (auto target_v = first_v; target_v <= last_v; ++target_v) {
          auto const stay = via_stay(v, target_v);
          auto const is_dest = target_v == Vias && is_dest_[i];

          trace("  loc={}, v={}, tmp={}, is_dest={}, target_v={}, stay={}\n",
                loc{tt_, location_idx_t{i}}, v, to_unix(tmp_time), is_dest,
                target_v, stay);

          auto const stop =
              is_intermodal_dest() ? l : (Rt ? rtt_->base(l) : tt_.base(l));
          auto const is_dest_arrival = !is_intermodal_dest() &&
                                       target_v == Vias &&
                                       is_dest_[to_idx(stop)];
          if (is_dest_arrival && nominal != kInvalid) {
            record_dest_time(k, to_idx(stop),
                             clamp(nominal + dir(stay.count())));
          }
          if (tmp_time == kInvalid) {
            continue;
          }
          auto const relax = [&](int const transfer_time) {
            auto const fp_target_time =
                clamp(tmp_time + transfer_time + dir(stay.count()));
            if (bounds_last_k_ == 0U &&
                is_better(fp_target_time, best_[i][target_v])) {
              round_times_[k][i][target_v] =
                  get_best(fp_target_time, round_times_[k][i][target_v]);
            }

            trace(
                "    transfer_time={}, fp_target_time={}, best@target={}, "
                "dest={}\n",
                transfer_time, to_unix(fp_target_time),
                to_unix(best_[i][target_v]), to_unix(time_at_dest_[k]));

            if (!is_better(fp_target_time, best_[i][target_v]) ||
                !is_better_loose(fp_target_time, time_at_dest_[k])) {
              return;
            }
            if (!lb_reachable(i) ||
                !is_better_loose(fp_target_time + dir(get_lb(i)),
                                 time_at_dest_[k])) {
              ++stats_.fp_update_prevented_by_lower_bound_;
              return;
            }
            if (!within_bounds(k, i, fp_target_time, target_v)) {
              return;
            }

            ++stats_.n_earliest_arrival_updated_by_footpath_;
            round_times_[k][i][target_v] = fp_target_time;
            best_[i][target_v] = fp_target_time;
            state_.station_mark_.set(i, true);
            if (is_dest) {
              update_time_at_dest(k, fp_target_time);
            }
          };

          if (is_dest_arrival) {
            relax(0);
            auto const arr = clamp(tmp_time + dir(stay.count()));
            if (stop != l && is_better(arr, best_[to_idx(stop)][Vias]) &&
                is_better_loose(arr, time_at_dest_[k])) {
              round_times_[k][to_idx(stop)][Vias] = arr;
              best_[to_idx(stop)][Vias] = arr;
              update_time_at_dest(k, arr);
            }
          } else if (auto const t = get_transfer_time(l);
                     t != kNoTransferAllowed) {
            relax(dir(adjusted_transfer_time(transfer_time_settings_,
                                             static_cast<int>(t.count()))));
          }
        }
      }
    });
  }

  void update_footpaths(unsigned const k) {
    state_.prev_station_mark_.for_each_set_bit([&](std::uint64_t const i) {
      auto const l_idx = location_idx_t{i};
      // Footpaths from a source with td footpaths are time-dependent
      // (see update_td_offsets) and replace all its static footpaths.
      auto const has_td_fps = [&](location_idx_t const x, bool const out) {
        if constexpr (Rt) {
          return has_profile_td_footpaths(prf_idx_) &&
                 (out ? rtt_->has_td_footpaths_out_
                      : rtt_->has_td_footpaths_in_)[prf_idx_]
                     .test(x);
        } else {
          return false;
        }
      };
      auto const use_td_fps = has_td_fps(l_idx, kFwd);
      if (kFwd && use_td_fps) {
        return;
      }

      auto const relax_fps = [&](auto const& bucket) {
        for (auto const& fp : bucket) {
          if (!kFwd && use_td_fps && has_td_fps(fp.target(), true)) {
            continue;
          }

          ++stats_.n_footpaths_visited_;

          auto const target = to_idx(fp.target());

          for (auto v = 0U; v != Vias + 1; ++v) {
            auto const tmp_time = tmp_[i][v];
            auto const nominal = nominal_arrival(i, v);
            if (tmp_time == kInvalid && nominal == kInvalid) {
              continue;
            }

            auto const [first_start_v, last_start_v] = next_via_states(i, v);
            for (auto start_v = first_start_v; start_v <= last_start_v;
                 ++start_v) {
              auto const [first_v, last_v] = next_via_states(target, start_v);
              for (auto target_v = first_v; target_v <= last_v; ++target_v) {
                auto const stay =
                    via_stay(v, start_v) + via_stay(start_v, target_v);
                auto const fp_duration = adjusted_transfer_time(
                    transfer_time_settings_, fp.duration().count());
                if (target_v == Vias && nominal != kInvalid) {
                  record_footpath_dest(
                      k, target,
                      clamp(nominal + dir(fp_duration + stay.count())));
                }
                if (tmp_time == kInvalid) {
                  continue;
                }
                auto const fp_target_time =
                    clamp(tmp_time + dir(fp_duration + stay.count()));
                if (bounds_last_k_ == 0U &&
                    is_better(fp_target_time, best_[target][target_v])) {
                  round_times_[k][target][target_v] = get_best(
                      fp_target_time, round_times_[k][target][target_v]);
                }

                if (is_better(fp_target_time, best_[target][target_v]) &&
                    is_better_loose(fp_target_time, time_at_dest_[k])) {
                  if (!lb_reachable(target) ||
                      !is_better_loose(fp_target_time + dir(get_lb(target)),
                                       time_at_dest_[k])) {
                    ++stats_.fp_update_prevented_by_lower_bound_;
                    trace_upd(
                        "┊ ├k={} *** LB NO UPD: (from={}, tmp={}) "
                        "--{}--> (to={}, "
                        "best={}) --> update => {}, LB={}, "
                        "LB_AT_DEST={}, DEST={}\n",
                        k, loc{tt_, l_idx}, to_unix(tmp_[to_idx(l_idx)][v]),
                        adjusted_transfer_time(transfer_time_settings_,
                                               fp.duration()),
                        loc{tt_, fp.target()}, best_[target][target_v],
                        to_unix(fp_target_time), get_lb(target),
                        to_unix(clamp(fp_target_time + dir(get_lb(target)))),
                        to_unix(time_at_dest_[k]));
                    continue;
                  }
                  if (!within_bounds(k, target, fp_target_time, target_v)) {
                    continue;
                  }

                  trace_upd(
                      "┊ ├k={}   footpath: ({}, tmp={}) --{}--> ({}, "
                      "best={}) --> "
                      "update => {}, v={}->{}, stay={}\n",
                      k, loc{tt_, l_idx}, to_unix(tmp_[to_idx(l_idx)][v]),
                      adjusted_transfer_time(transfer_time_settings_,
                                             fp.duration()),
                      loc{tt_, fp.target()}, to_unix(best_[target][target_v]),
                      to_unix(fp_target_time), v, target_v, stay);

                  ++stats_.n_earliest_arrival_updated_by_footpath_;
                  round_times_[k][target][target_v] = fp_target_time;
                  best_[target][target_v] = fp_target_time;
                  state_.station_mark_.set(target, true);
                  if (target_v == Vias && is_dest_[target]) {
                    update_time_at_dest(k, fp_target_time);
                  }
                } else {
                  trace(
                      "┊ ├k={}   NO FP UPDATE: {} [best={}] --{}--> {} "
                      "[best={}, time_at_dest={}]\n",
                      k, loc{tt_, l_idx},
                      to_unix(best_[to_idx(l_idx)][target_v]),
                      adjusted_transfer_time(transfer_time_settings_,
                                             fp.duration()),
                      loc{tt_, fp.target()}, to_unix(best_[target][target_v]),
                      to_unix(time_at_dest_[k]));
                }
              }
            }
          }
        }
      };
      auto const& static_fps = kFwd ? tt_.locations_.footpaths_out_[prf_idx_]
                                    : tt_.locations_.footpaths_in_[prf_idx_];
      if (l_idx < static_fps.size()) {
        relax_fps(static_fps[l_idx]);
      }
      if constexpr (Rt) {
        if (profile_uses_rt_virts(prf_idx_)) {
          relax_fps(
              (kFwd ? rtt_->rt_footpaths_out_ : rtt_->rt_footpaths_in_)[l_idx]);
        }
      }
    });
  }

  void update_td_offsets(unsigned const k) {
    if constexpr (!Rt) {
      return;
    }

    if (!has_profile_td_footpaths(prf_idx_)) {
      return;
    }

    state_.prev_station_mark_.for_each_set_bit([&](std::uint64_t const i) {
      auto const l_idx = location_idx_t{i};
      if (!(kFwd ? rtt_->has_td_footpaths_out_
                 : rtt_->has_td_footpaths_in_)[prf_idx_]
               .test(l_idx)) {
        return;
      }

      auto const& fps = kFwd ? rtt_->td_footpaths_out_[prf_idx_][l_idx]
                             : rtt_->td_footpaths_in_[prf_idx_][l_idx];

      for (auto v = 0U; v != Vias + 1; ++v) {
        auto const tmp_time = tmp_[i][v];
        auto const nominal = nominal_arrival(i, v);
        auto const relax = [&](delta_t const time, bool const dest_only) {
          if (time == kInvalid) {
            return;
          }
          for_each_footpath<SearchDir>(
              fps, to_unix(time),
              [&](location_idx_t const fp_target, duration_t const duration,
                  auto) {
                stats_.n_footpaths_visited_ += !dest_only;

                auto const target = to_idx(fp_target);

                auto const [first_start_v, last_start_v] =
                    next_via_states(i, v);
                for (auto start_v = first_start_v; start_v <= last_start_v;
                     ++start_v) {
                  auto const [first_v, last_v] =
                      next_via_states(target, start_v);
                  for (auto target_v = first_v; target_v <= last_v;
                       ++target_v) {
                    auto const stay =
                        via_stay(v, start_v) + via_stay(start_v, target_v);
                    auto const fp_target_time =
                        clamp(time + dir(duration.count() + stay.count()));
                    if (target_v == Vias && time == nominal) {
                      record_footpath_dest(k, target, fp_target_time);
                    }
                    if (dest_only) {
                      continue;
                    }
                    if (bounds_last_k_ == 0U &&
                        is_better(fp_target_time, best_[target][target_v])) {
                      round_times_[k][target][target_v] = get_best(
                          fp_target_time, round_times_[k][target][target_v]);
                    }

                    if (is_better(fp_target_time, best_[target][target_v]) &&
                        is_better_loose(fp_target_time, time_at_dest_[k])) {
                      if (!lb_reachable(target) ||
                          !is_better_loose(fp_target_time + dir(get_lb(target)),
                                           time_at_dest_[k])) {
                        ++stats_.fp_update_prevented_by_lower_bound_;
                        trace_upd(
                            "┊ ├k={} *** LB NO TD FP UPD: (from={}, "
                            "tmp={}) --{}--> "
                            "(to={}, best={}) --> update => {}, LB={}, "
                            "LB_AT_DEST={}, "
                            "DEST={}\n",
                            k, loc{tt_, l_idx}, to_unix(tmp_[to_idx(l_idx)][v]),
                            duration, loc{tt_, location_idx_t{target}},
                            best_[target][target_v], fp_target_time,
                            get_lb(target),
                            to_unix(
                                clamp(fp_target_time + dir(get_lb(target)))),
                            to_unix(time_at_dest_[k]));
                        continue;
                      }
                      if (!within_bounds(k, target, fp_target_time, target_v)) {
                        continue;
                      }

                      trace_upd(
                          "┊ ├k={}   td footpath: ({}, tmp={}) --{}--> "
                          "({}, best={}) "
                          "--> "
                          "update => {}, v={}->{}, stay={}\n",
                          k, loc{tt_, l_idx}, to_unix(tmp_[to_idx(l_idx)][v]),
                          duration, loc{tt_, location_idx_t{target}},
                          to_unix(best_[target][target_v]),
                          to_unix(fp_target_time), v, target_v, stay);

                      ++stats_.n_earliest_arrival_updated_by_footpath_;
                      round_times_[k][target][target_v] = fp_target_time;
                      best_[target][target_v] = fp_target_time;
                      state_.station_mark_.set(target, true);
                      if (target_v == Vias && is_dest_[target]) {
                        update_time_at_dest(k, fp_target_time);
                      }
                    } else {
                      trace(
                          "┊ ├k={}   NO TD FP UPDATE: {} [best={}] "
                          "--{}--> {} "
                          "[best={}, time_at_dest={}]\n",
                          k, loc{tt_, l_idx}, best_[to_idx(l_idx)][v], duration,
                          loc{tt_, location_idx_t{target}}, best_[target][v],
                          to_unix(time_at_dest_[k]));
                    }
                  }
                }

                return utl::cflow::kContinue;
              });
        };
        relax(tmp_time, false);
        if (nominal != tmp_time) {
          relax(nominal, true);
        }
      }
    });
  }

  void update_intermodal_footpaths(unsigned const k) {
    if (dist_to_end_.empty()) {
      return;
    }

    state_.prev_station_mark_.for_each_set_bit([&](auto const i) {
      if (!end_reachable_.test(i)) {
        trace_upd("┊ ├k={}   no end_reachable: {}\n", k,
                  loc{tt_, location_idx_t{i}});
        [[likely]];
        return;
      }

      trace_upd("┊ ├k={}   end_reachable: {}\n", k,
                loc{tt_, location_idx_t{i}});

      auto const l = location_idx_t{i};
      if (dist_to_end_[i] != std::numeric_limits<std::uint16_t>::max()) {
        [[likely]];

        // Case 1: l is last via -> add stay
        if constexpr (Vias != 0U) {
          constexpr auto v = Vias - 1U;
          auto const nominal = nominal_arrival(i, v);
          if (nominal != kInvalid && is_via_[v][i]) {
            auto const end_time = clamp(nominal  //
                                        + dir(via_stops_[v].stay_.count())  //
                                        + dir(dist_to_end_[i]));

            trace_upd(
                "┊ ├k={}, INTERMODAL FOOTPATH FROM LAST VIA: ({}, tmp={}) "
                "--({} +stay={})--> "
                "({}, best={})",
                k, loc{tt_, l}, to_unix(tmp_[to_idx(l)][v]), dist_to_end_[i],
                via_stops_[v].stay_,
                loc{tt_, location_idx_t{kIntermodalTarget}},
                to_unix(best_[kIntermodalTarget][Vias]), to_unix(end_time));

            if (is_better_loose(end_time, time_at_dest_[k])) {
              record_dest_time(k, kIntermodalTarget, end_time);
              round_times_[k][kIntermodalTarget][Vias] = end_time;
              best_[kIntermodalTarget][Vias] = end_time;
              update_time_at_dest(k, end_time);
              trace_upd(" -> update\n");
            } else {
              trace_upd(" -> no update\n");
            }
          }
        }

        // Case 2: l is no via -> don't add stay
        auto const tmp_time = nominal_arrival(i, Vias);
        if (tmp_time == kInvalid) {
          trace_upd("┊ ├k={}, loc={} NOT REACHED\n", k, loc{tt_, l});
          return;
        }

        auto const end_time = clamp(tmp_time + dir(dist_to_end_[i]));

        trace_upd(
            "┊ ├k={}, INTERMODAL FOOTPATH: ({}, tmp={}) --{}--> "
            "({}, best={})",
            k, loc{tt_, l}, to_unix(tmp_[to_idx(l)][Vias]), dist_to_end_[i],
            loc{tt_, location_idx_t{kIntermodalTarget}},
            to_unix(best_[kIntermodalTarget][Vias]), to_unix(end_time));

        if (is_better_loose(end_time, time_at_dest_[k])) {
          record_dest_time(k, kIntermodalTarget, end_time);
          round_times_[k][kIntermodalTarget][Vias] = end_time;
          best_[kIntermodalTarget][Vias] = end_time;
          update_time_at_dest(k, end_time);
          trace_upd(" -> update\n");
        } else {
          trace_upd(" -> no update\n");
        }
      }

      if (auto const it = td_dist_to_end_.find(l); it != end(td_dist_to_end_)) {
        [[unlikely]];

        auto const fp_start_time = nominal_arrival(i, Vias);
        if (fp_start_time == kInvalid) {
          return;
        }
        auto const fp =
            get_td_duration<SearchDir>(it->second, to_unix(fp_start_time));
        if (fp.has_value()) {
          auto const& [duration, _] = *fp;
          auto const end_time = clamp(fp_start_time + dir(duration.count()));

          if (is_better_loose(end_time, time_at_dest_[k]) &&
              is_better(end_time, best_[kIntermodalTarget][Vias])) {
            record_dest_time(k, kIntermodalTarget, end_time);
            round_times_[k][kIntermodalTarget][Vias] = end_time;
            best_[kIntermodalTarget][Vias] = end_time;
            update_time_at_dest(k, end_time);

            trace(
                "┊ │k={}  TD INTERMODAL FOOTPATH: location={}, "
                "start_time={}, dist_to_end={} --> update to {}\n",
                k, loc{tt_, l}, to_unix(fp_start_time), duration,
                to_unix(end_time));
          } else {
            trace(
                "┊ │k={}  TD INTERMODAL FOOTPATH: location={}, "
                "start_time={}, dist_to_end={} --> NO update to {} best={}\n",
                k, loc{tt_, l}, to_unix(fp_start_time), duration,
                to_unix(end_time), best_[kIntermodalTarget][Vias]);
          }
        }
      }
    });
  }

  template <bool WithFilters>
  bool wheelchair() const {
    if constexpr (WithFilters) {
      return (required_filters_ & kWheelchairSections) != 0U;
    } else {
      return false;
    }
  }

  template <bool WithFilters, bool WithSectionFilter>
  bool update_rt_transport(unsigned const k,
                           rt_transport_idx_t const rt_t,
                           filter_mask_t const section_mask) {
    auto const stop_seq = rtt_->rt_transport_location_seq_[rt_t];
    auto const rt_stop_virts = profile_uses_rt_virts(prf_idx_)
                                   ? rtt_->rt_stop_virts(rt_t)
                                   : std::span<location_idx_t const>{};
    // et[v] = there is an entry point on this transport such that the
    // journey has visited v via stops when the transport passes this stop
    auto et = std::array<bool, Vias + 1>{};
    auto any_marked = false;
    auto const n_stops = stop_seq.size();

    for (auto i = 0U; i != n_stops; ++i) {
      auto const stop_idx =
          static_cast<stop_idx_t>(kFwd ? i : n_stops - i - 1U);
      auto const stp = stop{stop_seq[stop_idx]};
      auto const l = rt_stop_virts.empty() || rt_stop_virts[stop_idx] ==
                                                  location_idx_t::invalid()
                         ? stp.location_idx()
                         : rt_stop_virts[stop_idx];
      auto const l_idx = cista::to_idx(l);
      auto const is_first = i == 0U;
      auto const is_last = i == n_stops - 1U;

      if constexpr (WithSectionFilter) {
        if (!is_first && section_killed(rt_t, section_mask,
                                        static_cast<unsigned>(
                                            kFwd ? stop_idx - 1 : stop_idx),
                                        rtt_->rt_flags_per_section_)) {
          et.fill(false);
        }
      }

      if ((kFwd && stop_idx != 0U) || (kBwd && stop_idx != n_stops - 1U)) {
        // passing a no-stay via stop moves the ride up one via slot
        if constexpr (Vias != 0U) {
          for (auto v = Vias; v != 0U; --v) {
            if (et[v - 1U] && is_via_[v - 1U][l_idx] &&
                via_stops_[v - 1U].stay_ == 0_minutes) {
              et[v] = true;
              et[v - 1U] = false;
            }
          }
        }

        constexpr auto kExit = kFwd ? event_type::kArr : event_type::kDep;
        auto const by_transport = rt_time_at_stop(rt_t, stop_idx, kExit);
        auto const transfer_time =
            clamp(by_transport + dir(rt_margin(rt_t, stop_idx, kExit)));
        for (auto j = 0U; j != Vias + 1; ++j) {
          auto const v = Vias - j;
          if (et[v] && stp.can_finish<SearchDir>(wheelchair<WithFilters>())) {
            auto current_best = get_best(round_times_[k - 1][l_idx][v],
                                         tmp_[l_idx][v], best_[l_idx][v]);

            if (is_better_loose(by_transport, time_at_dest_[k]) &&
                lb_reachable(l_idx) &&
                is_better_loose(by_transport + dir(get_lb(l_idx)),
                                time_at_dest_[k]) &&
                within_bounds(k, l_idx, by_transport, v)) {
              trace_upd(
                  "┊ │k={}    RT | name={}, dbg={}, "
                  "time_by_transport={}, "
                  "BETTER THAN current_best={} => update, {} marking station "
                  "{}!\n",
                  k, rtt_->default_trip_short_name(tt_, rt_t),
                  rtt_->dbg(tt_, rt_t), to_unix(by_transport),
                  to_unix(current_best),
                  !is_better(by_transport, current_best) ? "NOT" : "",
                  loc{tt_, stp.location_idx()});

              ++stats_.n_earliest_arrival_updated_by_route_;
              tmp_[l_idx][v] = get_best(transfer_time, tmp_[l_idx][v]);
              if (by_transport != transfer_time) {
                tmp_nominal_[l_idx][v] =
                    get_best(by_transport, tmp_nominal_[l_idx][v]);
              }
              state_.station_mark_.set(l_idx, true);
              if (is_better(by_transport, current_best)) {
                current_best = by_transport;
              }
              any_marked = true;
            }
          }
        }
      }

      if (!lb_reachable(l_idx)) {
        break;
      }

      if (is_last || !(stp.can_start<SearchDir>(wheelchair<WithFilters>())) ||
          !state_.prev_station_mark_[l_idx]) {
        continue;
      }

      constexpr auto kEntry = kFwd ? event_type::kDep : event_type::kArr;
      auto const by_transport = rt_time_at_stop(rt_t, stop_idx, kEntry);
      auto const board_time =
          by_transport - (k == 1U ? 0 : dir(rt_margin(rt_t, stop_idx, kEntry)));
      for (auto v = 0U; v != Vias + 1; ++v) {
        auto const prev_round_time = round_times_[k - 1][l_idx][v];
        if (prev_round_time != kInvalid &&
            is_better_or_eq(prev_round_time, board_time)) {
          et[v] = true;
        }
      }
    }
    return any_marked;
  }

  template <bool WithFilters, bool WithSectionFilter>
  bool update_route(unsigned const k,
                    route_idx_t const r,
                    filter_mask_t const section_mask) {
    auto const stop_seq = tt_.route_location_seq_[r];
    bool any_marked = false;

    auto et = std::array<std::array<transport, Vias + 1>, Vias + 1>{};
    auto et_times_cache =
        std::array<std::array<transport_times, Vias + 1>, Vias + 1>{};
    auto const n_stops = stop_seq.size();

    auto const rt = tt_.route_times_[r];
    auto const* const offsets = &tt_.pattern_offsets_[rt.pattern_start_];
    auto const get_transport_times = [&](transport const t) {
      auto const pattern =
          rt.n_patterns_ == 1U
              ? 0U
              : static_cast<unsigned>(tt_.transport_pattern_[t.t_idx_]);
      return transport_times{
          .first_dep_ =
              to_delta(t.day_, tt_.transport_first_dep_[t.t_idx_].count()),
          .offsets_ = offsets + pattern};
    };
    auto const get_time = [&](transport_times const& times,
                              stop_idx_t const stop_idx,
                              event_type const ev_type) {
      return clamp(times.first_dep_ +
                   times.offsets_[event_idx(stop_idx, ev_type) * rt.n_patterns_]
                       .count());
    };

    for (auto i = 0U; i != n_stops; ++i) {
      auto const stop_idx =
          static_cast<stop_idx_t>(kFwd ? i : n_stops - i - 1U);
      auto const stp = stop{stop_seq[stop_idx]};
      auto const l_idx = cista::to_idx(stp.location_idx());
      auto const is_first = i == 0U;
      auto const is_last = i == n_stops - 1U;

      if constexpr (WithSectionFilter) {
        if (!is_first && section_killed(r, section_mask,
                                        static_cast<unsigned>(
                                            kFwd ? stop_idx - 1 : stop_idx),
                                        tt_.route_flags_per_section_)) {
          et = {};
        }
      }

      if constexpr (Vias != 0U) {
        for (auto e = 0U; e != Vias; ++e) {
          for (auto o = Vias - e; o != 0U; --o) {
            auto& from = et[e][o - 1U];
            auto const cs = e + o - 1U;  // via state before the crossing
            if (from.is_valid() && is_via_[cs][l_idx] &&
                via_stops_[cs].stay_ == 0_minutes) {
              auto& to = et[e][o];
              if (!to.is_valid() ||
                  is_better(
                      get_time(et_times_cache[e][o - 1U], stop_idx,
                               kFwd ? event_type::kArr : event_type::kDep),
                      get_time(et_times_cache[e][o], stop_idx,
                               kFwd ? event_type::kArr : event_type::kDep))) {
                to = from;
                et_times_cache[e][o] = et_times_cache[e][o - 1U];
              }
              from = {};
            }
          }
        }
      }

      auto current_best = std::array<delta_t, Vias + 1>{};
      current_best.fill(kInvalid);

      for (auto j = 0U; j != Vias + 1; ++j) {
        auto const cs = Vias - j;  // current via state, descending
        for (auto e = 0U; e != cs + 1U; ++e) {
          auto const& ride = et[e][cs - e];
          if (!ride.is_valid()) {
            continue;
          }
          if (!stp.can_finish<SearchDir>(wheelchair<WithFilters>())) {
            trace(
                "┊ │k={} cs={}    *** NO UPD: in_allowed={}, "
                "out_allowed={}, label_allowed={}\n",
                k, cs, stp.in_allowed(), stp.out_allowed(),
                (kFwd ? stp.out_allowed() : stp.in_allowed()));
            continue;
          }
          auto const by_transport =
              get_time(et_times_cache[e][cs - e], stop_idx,
                       kFwd ? event_type::kArr : event_type::kDep);

          if (current_best[cs] == kInvalid) {
            current_best[cs] = get_best(round_times_[k - 1][l_idx][cs],
                                        tmp_[l_idx][cs], best_[l_idx][cs]);
          }

          assert(by_transport != std::numeric_limits<delta_t>::min() &&
                 by_transport != std::numeric_limits<delta_t>::max());
          if (is_better_loose(by_transport, time_at_dest_[k]) &&
              lb_reachable(l_idx) &&
              is_better_loose(by_transport + dir(get_lb(l_idx)),
                              time_at_dest_[k]) &&
              within_bounds(k, l_idx, by_transport, cs)) {
            trace_upd(
                "┊ │k={} cs={}    name={}, dbg={}, "
                "time_by_transport={}, "
                "BETTER THAN current_best={} => update, {} marking station "
                "{}!\n",
                k, cs, tt_.transport_name(ride.t_idx_), tt_.dbg(ride.t_idx_),
                to_unix(by_transport), to_unix(current_best[cs]),
                !is_better(by_transport, current_best[cs]) ? "NOT" : "",
                loc{tt_, stp.location_idx()});

            ++stats_.n_earliest_arrival_updated_by_route_;
            tmp_[l_idx][cs] = get_best(by_transport, tmp_[l_idx][cs]);
            state_.station_mark_.set(l_idx, true);
            if (is_better(by_transport, current_best[cs])) {
              current_best[cs] = by_transport;
            }
            any_marked = true;
          } else {
            trace(
                "┊ │k={} cs={}    *** NO UPD: at={}, name={}, "
                "dbg={}, "
                "time_by_transport={}, current_best={}\n",
                k, cs, loc{tt_, location_idx_t{l_idx}},
                tt_.transport_name(ride.t_idx_), tt_.dbg(ride.t_idx_),
                to_unix(by_transport), to_unix(current_best[cs]));
          }
        }
      }

      if (is_last || !stp.can_start<SearchDir>(wheelchair<WithFilters>()) ||
          !state_.prev_station_mark_[l_idx]) {
        continue;
      }

      if (!lb_reachable(l_idx)) {
        break;
      }

      for (auto v = 0U; v != Vias + 1; ++v) {
        // fresh boardings from a slot-v label always enter rider (v, 0);
        // carried riders (e < v with crossings) continue unaffected
        auto& fresh = et[v][0];
        auto const et_time_at_stop =
            fresh.is_valid()
                ? get_time(et_times_cache[v][0], stop_idx,
                           kFwd ? event_type::kDep : event_type::kArr)
                : kInvalid;
        auto const prev_round_time = round_times_[k - 1][l_idx][v];
        if (prev_round_time != kInvalid &&
            is_better_or_eq(prev_round_time, et_time_at_stop)) {
          auto const [day, mam] = split(prev_round_time);
          auto const new_et = get_earliest_transport(k, r, stop_idx, day, mam,
                                                     stp.location_idx());
          current_best[v] =
              get_best(current_best[v], best_[l_idx][v], tmp_[l_idx][v]);
          auto const new_times = new_et.is_valid() ? get_transport_times(new_et)
                                                   : transport_times{};
          if (new_et.is_valid() &&
              (current_best[v] == kInvalid ||
               is_better_or_eq(
                   get_time(new_times, stop_idx,
                            kFwd ? event_type::kDep : event_type::kArr),
                   et_time_at_stop))) {
            fresh = new_et;
            et_times_cache[v][0] = new_times;
            trace("┊ │k={} v={}    update et: time_at_stop={}\n", k, v,
                  to_unix(et_time_at_stop));
          } else if (new_et.is_valid()) {
            trace(
                "┊ │k={} v={}    update et: no update "
                "time_at_stop={}\n",
                k, v, to_unix(et_time_at_stop));
          }
        }
      }
    }
    return any_marked;
  }

  transport get_earliest_transport(unsigned const k,
                                   route_idx_t const r,
                                   stop_idx_t const stop_idx,
                                   day_idx_t const day_at_stop,
                                   minutes_after_midnight_t const mam_at_stop,
                                   location_idx_t const l) {
    ++stats_.n_earliest_trip_calls_;

    auto const event_times = tt_.event_times_at_stop(
        r, stop_idx, kFwd ? event_type::kDep : event_type::kArr);

    auto const n = static_cast<unsigned>(event_times.size());
    auto const t_offset_at = [&](unsigned const pos) {
      return kFwd ? pos : n - 1U - pos;
    };

    auto const seek_first_day = [&]() {
      auto lo = 0U;
      auto hi = n;
      while (lo < hi) {
        auto const mid = lo + (hi - lo) / 2U;
        if (is_better(event_times[t_offset_at(mid)].mam(),
                      mam_at_stop.count())) {
          lo = mid + 1U;
        } else {
          hi = mid;
        }
      }
      return lo;
    };

    trace("┊ │k={}    et: current_best_at_stop={}, stop_idx={}, location={}\n",
          k, tt_.to_unixtime(day_at_stop, mam_at_stop), stop_idx,
          loc{tt_, stop{tt_.route_location_seq_[r][stop_idx]}.location_idx()});

    auto const n_days_to_iterate = kMaxTravelTime / std::chrono::days{1} + 1U;
    for (auto i = day_idx_t::value_t{0U}; i != n_days_to_iterate; ++i) {
      auto const day = kFwd ? day_at_stop + i : day_at_stop - i;

      if (!tt_.is_route_active(r, day)) {
        continue;
      }

      auto const first = i == 0U ? seek_first_day() : 0U;
      if (first == n) {
        continue;
      }
      for (auto pos = first; pos != n; ++pos) {
        auto const t_offset = t_offset_at(pos);
        auto const ev = event_times[t_offset];
        auto const ev_mam = ev.mam();

        if (!is_better_loose(to_delta(day, ev_mam) + dir(get_lb(to_idx(l))),
                             time_at_dest_[k])) {
          trace(
              "┊ │k={}      => name={}, dbg={}, day={}={}, best_mam={}, "
              "transport_mam={}, transport_time={} => TIME AT DEST {} IS "
              "BETTER!\n",
              k, tt_.transport_name(tt_.route_transport_ranges_[r][t_offset]),
              tt_.dbg(tt_.route_transport_ranges_[r][t_offset]), day,
              tt_.to_unixtime(day, 0_minutes), mam_at_stop, ev_mam,
              tt_.to_unixtime(day, duration_t{ev_mam}),
              to_unix(time_at_dest_[k]));
          return {transport_idx_t::invalid(), day_idx_t::invalid()};
        }

        auto const t = event_times.transport(t_offset);
        if (i == 0U && !is_better_or_eq(mam_at_stop.count(), ev_mam)) {
          trace(
              "┊ │k={}      => transport={}, name={}, dbg={}, day={}/{}, "
              "best_mam={}, "
              "transport_mam={}, transport_time={} => NO REACH!\n",
              k, t, tt_.transport_name(t), tt_.dbg(t), i, day, mam_at_stop,
              ev_mam, ev);
          continue;
        }

        auto const ev_day_offset = ev.days();
        auto const start_day =
            static_cast<day_idx_t>(as_int(day) - ev_day_offset);
        if (!is_transport_active(t, start_day)) {
          trace(
              "┊ │k={}      => transport={}, name={}, dbg={}, day={}/{}, "
              "ev_day_offset={}, "
              "best_mam={}, "
              "transport_mam={}, transport_time={} => NO TRAFFIC!\n",
              k, t, tt_.transport_name(t), tt_.dbg(t), i, day, ev_day_offset,
              mam_at_stop, ev_mam, ev);
          continue;
        }

        trace(
            "┊ │k={}      => ET FOUND: name={}, dbg={}, at day {} "
            "(day_offset={}) - ev_mam={}, ev_time={}, ev={}\n",
            k, tt_.transport_name(t), tt_.dbg(t), day, ev_day_offset, ev_mam,
            ev, tt_.to_unixtime(day, duration_t{ev_mam}));
        return {t, static_cast<day_idx_t>(as_int(day) - ev_day_offset)};
      }
    }
    return {};
  }

  bool is_transport_active(transport_idx_t const t, day_idx_t const day) const {
    if constexpr (Rt) {
      return rtt_->is_transport_active(t, day);
    } else {
      return tt_.is_transport_active(t, day);
    }
  }

  delta_t rt_time_at_stop(rt_transport_idx_t const rt_t,
                          stop_idx_t const stop_idx,
                          event_type const ev_type) {
    return to_delta(rtt_->base_day_idx_,
                    rtt_->event_time(rt_t, stop_idx, ev_type));
  }

  int rt_margin(rt_transport_idx_t const rt_t,
                stop_idx_t const stop_idx,
                event_type const ev_type) const {
    return transfer_time_settings_.use_uncertainty(ev_type)
               ? uncertainty_margin(rtt_->uncertainty(rt_t, stop_idx, ev_type))
                     .count()
               : 0;
  }

  delta_t nominal_arrival(std::size_t const l, unsigned const v) const {
    return tmp_nominal_.empty() ? tmp_[l][v]
                                : get_best(tmp_[l][v], tmp_nominal_[l][v]);
  }

  void record_dest_time(unsigned const k,
                        std::size_t const l,
                        delta_t const time) {
    if (!nominal_dest_times_.empty() &&
        is_better_loose(time, time_at_dest_[k])) {
      auto& times = nominal_dest_times_[k];
      auto const [it, inserted] = times.try_emplace(location_idx_t{l}, time);
      if (!inserted) {
        it->second = get_best(it->second, time);
      }
      update_time_at_dest(k, time);
    }
  }

  void record_footpath_dest(unsigned const k,
                            std::size_t const target,
                            delta_t const time) {
    if (tmp_nominal_.empty()) {
      return;
    }
    if constexpr (SearchMode == search_mode::kOneToAll) {
      auto& arrival = state_.one_to_all_arrivals_[k][target];
      arrival = get_best(arrival, time);
    } else if (is_dest_[target]) {
      record_dest_time(k, target, time);
    }
  }

  delta_t to_delta(day_idx_t const day, std::int16_t const mam) {
    return clamp((as_int(day) - as_int(base_)) * 1440 + mam);
  }

  unixtime_t to_unix(delta_t const t) { return delta_to_unix(base(), t); }

  std::pair<day_idx_t, minutes_after_midnight_t> split(delta_t const x) {
    return split_day_mam(base_, x);
  }

  bool is_intermodal_dest() const { return !dist_to_end_.empty(); }

  void update_time_at_dest(unsigned const k, delta_t const t) {
    if constexpr (SearchMode == search_mode::kOneToAll) {
      return;
    }
    for (auto i = k; i != time_at_dest_.size(); ++i) {
      time_at_dest_[i] = get_best(time_at_dest_[i], t);
    }
  }

  int as_int(day_idx_t const d) const { return static_cast<int>(d.v_); }

  timetable const& tt_;
  rt_timetable const* rtt_{nullptr};
  int n_days_;
  std::uint32_t n_locations_, n_routes_, n_rt_transports_;
  raptor_state& state_;
  bitvec end_reachable_;
  std::span<std::array<delta_t, Vias + 1>> tmp_;
  // Endpoint times exclude the margins carried by transfer labels.
  std::vector<std::array<delta_t, Vias + 1>> tmp_nominal_;
  std::vector<hash_map<location_idx_t, delta_t>> nominal_dest_times_;
  std::span<std::array<delta_t, Vias + 1>> best_;
  flat_matrix_view<std::array<delta_t, Vias + 1>> round_times_;
  bitvec const& is_dest_;
  std::array<bitvec, kMaxVias> const& is_via_;
  std::vector<std::uint16_t> const& dist_to_end_;
  hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_end_;
  std::vector<std::uint16_t> const& lb_;
  std::vector<via_stop> const& via_stops_;
  std::array<delta_t, kMaxTransfers + 2> time_at_dest_;
  day_idx_t base_;
  raptor_stats stats_;
  flat_matrix_view<std::array<delta_t, Vias + 1U> const> bounds_;
  unsigned bounds_last_k_{0U};
  profile_idx_t prf_idx_{0U};
  clasz_mask_t allowed_claszes_;
  filter_mask_t required_filters_;
  transfer_time_settings transfer_time_settings_;
};

}  // namespace nigiri::routing
