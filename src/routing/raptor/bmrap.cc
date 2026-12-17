#include "nigiri/routing/raptor/bmrap.h"

#include <algorithm>
#include <map>
#include <optional>
#include <ranges>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "utl/erase_if.h"
#include "utl/helpers/algorithm.h"
#include "utl/raii.h"
#include "utl/to_vec.h"
#include "utl/verify.h"
#include "utl/visit.h"

#include "nigiri/routing/get_fastest_direct.h"
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/raptor/bmrap_stats.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/search_location.h"
#include "nigiri/routing/start_times.h"
#include "nigiri/special_stations.h"

namespace nigiri::routing {

using clk = std::chrono::steady_clock;

struct stopwatch {
  void lap(clk::duration& acc) {
    auto const now = clk::now();
    acc += now - t_;
    t_ = now;
  }
  clk::time_point t_{clk::now()};
};

std::array<unixtime_t, kMaxTransfers + 2U> all_rounds(unixtime_t const t) {
  auto a = std::array<unixtime_t, kMaxTransfers + 2U>{};
  a.fill(t);
  return a;
}

// sorts js by dest time: one group per dest time
template <direction SearchDir>
auto group_by_arrival(pareto_set<journey>& js) {
  utl::sort(js, [](journey const& a, journey const& b) {
    return is_better<SearchDir>(a.dest_time_, b.dest_time_);
  });
  return js | std::views::chunk_by([](journey const& a, journey const& b) {
           return a.dest_time_ == b.dest_time_;
         });
}

template <direction SearchDir, bool Rt, typename Criteria, typename AlgoState>
routing_result bmrap(timetable const& tt,
                     rt_timetable const* rtt,
                     search_state& s_state,
                     AlgoState& r_state,
                     query q,
                     std::optional<std::chrono::seconds> const timeout) {
  using namespace gpu;
  constexpr auto const kFwd = (SearchDir == direction::kForward);
  constexpr auto const kDir = duration_t{kFwd ? 1 : -1};
  constexpr auto const kGpu = std::is_same_v<AlgoState, gpu_raptor_state>;
  using ping_t = std::conditional_t<kGpu, gpu_raptor<SearchDir, false>,
                                    raptor<SearchDir, Rt>>;
  using pong_t = std::conditional_t<kGpu, gpu_raptor<flip(SearchDir), true>,
                                    raptor<flip(SearchDir), Rt>>;
  using mc_ping_t = std::conditional_t<kGpu, gpu_mcraptor<SearchDir, Criteria>,
                                       mcraptor<SearchDir, Criteria>>;
  using mc_pong_t =
      std::conditional_t<kGpu, gpu_mcraptor<flip(SearchDir), Criteria>,
                         mcraptor<flip(SearchDir), Criteria>>;

  utl::verify(mcraptor_supported(q, rtt),
              "bmrap: query not supported by the mcraptor engine");
  q.sanitize(tt);
  expand_td_offsets(tt, rtt, q);

  auto const t0 = clk::now();
  s_state.results_.clear();

  auto const is_better = [](auto const a, auto const b) {
    return routing::is_better<SearchDir>(a, b);
  };

  auto const fastest_direct = get_fastest_direct(tt, q, SearchDir);
  auto const is_ontrip = std::holds_alternative<unixtime_t>(q.start_time_);
  auto const search_interval = utl::visit(
      q.start_time_, [](interval<unixtime_t> const i) { return i; },
      [](unixtime_t const t) {
        return interval<unixtime_t>{t, t + duration_t{1}};
      });
  auto const qf = q.flip();
  auto const qs = [&]() {  // the starts, no destinations
    auto x = qf;
    x.destination_.clear();
    x.td_dest_.clear();
    x.dest_match_mode_ = location_match_mode::kExact;
    return x;
  }();

  auto stats = bmrap_stats{};
  auto setup_sw = stopwatch{};

  auto const is_aligned = q.is_aligned(SearchDir);
  auto scan_interval = search_interval;
  if (!is_aligned) {
    auto range_s_state = search_state{};
    auto const ar =
        raptor_search(tt, rtt, range_s_state, r_state, q, SearchDir, timeout);
    scan_interval = ar.interval_;
    setup_sw.lap(stats.range_time_);
  }

  auto ping = ping_t{tt, rtt, r_state, q};
  auto pong = pong_t{tt, rtt, r_state, qf, false};
  auto mc_ping = mc_ping_t{tt, rtt, r_state, q, false};
  auto mc_pong = mc_pong_t{tt, rtt, r_state, qf, false};
  auto const release_raptor = [&]() {
    if constexpr (kGpu) {
      pong.reset_arrivals();
      pong.next_start_time();
    }
  };
  auto const release_mc = [&]() {
    if constexpr (kGpu) {
      mc_ping.reset_arrivals();
    }
  };
  auto const release_mc_on_exit = utl::finally{[&]() { release_mc(); }};
  setup_sw.lap(stats.setup_time_);

  auto starts = std::vector<start>{};
  auto const starts_fwd = [&](unixtime_t const t) -> std::vector<start> const& {
    starts.clear();
    get_starts(SearchDir, tt, rtt, t, q, starts);
    return starts;
  };
  auto const starts_bwd = [&](unixtime_t const t) -> std::vector<start> const& {
    starts.clear();
    get_starts(flip(SearchDir), tt, rtt, t, qf, starts);
    return starts;
  };

  auto const reconstruct = [&](auto& algo, query const& rq,
                               pareto_set<journey>& journeys,
                               std::string_view const phase) {
    for (auto& j : journeys) {
      if (!j.is_reconstructed_ && !j.error_) {
        try {
          algo.reconstruct(rq, j);
        } catch (std::exception const& e) {
          j.error_ = true;
          log(log_lvl::error, "bmrap", "{} reconstruct failed: {}", phase,
              e.what());
        }
      }
    }
  };

  auto const query_max_k = static_cast<std::uint8_t>(q.max_transfers_ + 1U);
  auto const end_time =
      kFwd ? scan_interval.to_ : scan_interval.from_ - duration_t{1};

  auto start_time =
      kFwd ? scan_interval.from_ : scan_interval.to_ - duration_t{1};
  auto all_anchors = std::vector<triple>{};
  auto fwd_bounds = bounds_view{};

  auto step_anchors_valid_until = std::optional<unixtime_t>{};
  auto step_anchors = std::vector<triple>{};
  auto const get_step_anchors_max_k = [&]() {
    return slacked_k(
        std::ranges::max_element(step_anchors, {}, &triple::trips_)->trips_,
        query_max_k);
  };

  auto const n_results = [&](bool const include_too_slow) {
    return utl::count_if(s_state.results_, [&](journey const& j) {
      return is_better(j.start_time_, start_time) &&
             !outside_restriction<SearchDir>(all_anchors, triple_of(j)) &&
             (include_too_slow || (j.travel_time() < fastest_direct &&
                                   j.travel_time() <= q.max_travel_time_));
    });
  };

  auto const lookahead_end = kFwd ? search_interval.from_ + kMaxLookAhead
                                  : search_interval.to_ - kMaxLookAhead;
  while ((is_better(start_time, end_time) ||
          (is_aligned && n_results(true) + n_results(false) <
                             2 * static_cast<int>(q.min_connection_count_))) &&
         tt.external_interval().contains(start_time) &&
         is_better(start_time, lookahead_end) &&
         !(timeout && (clk::now() - t0) >= *timeout)) {
    // Anchors only go stale once the step passes the earliest anchor departure.
    if (!step_anchors_valid_until.has_value() ||
        is_better(*step_anchors_valid_until, start_time)) {
      ++stats.anchor_recomputes_;
      release_mc();

      // ---- 1. PING ----
      auto ping_results = pareto_set<journey>{};
      {
        auto sw = stopwatch{};

        ping.reset_arrivals();
        ping.prune_with_slack();
        ping.next_start_time();
        ping.add_starts(starts_fwd(start_time));
        auto const worst_at_dest =
            start_time +
            kDir * std::min(q.max_travel_time_ + kMinLookAhead, kMaxTravelTime)
                       .count();
        ping.execute(start_time, q.max_transfers_, all_rounds(worst_at_dest),
                     ping_results);
        sw.lap(stats.ping_time_);

        auto ping_trips = std::uint8_t{0U};
        for (auto const& j : ping_results) {
          ping_trips = std::max(ping_trips, j.trips());
        }
        fwd_bounds = ping.fill_bounds(slacked_k(ping_trips, query_max_k) + 1U,
                                      /*slot=*/0U);

        sw.lap(stats.fwd_bounds_time_);
      }

      // ---- 2. PONG ----
      {
        auto sw = stopwatch{};
        auto tight = pareto_set<journey>{};
        if (is_ontrip) {
          // skip pong for on-trip
          tight = std::move(ping_results);
          for (auto& j : tight) {
            std::swap(j.start_time_, j.dest_time_);
          }
        } else {
          pong.reset_arrivals();
          for (auto const group : group_by_arrival<SearchDir>(ping_results)) {
            auto const dest_time = group.front().dest_time_;
            auto const max_transfers =
                std::ranges::max_element(group, {}, &journey::transfers_)
                    ->transfers_;
            pong.set_bounds(fwd_bounds, max_transfers + 1U);
            pong.next_start_time();
            pong.add_starts(starts_bwd(dest_time));
            pong.execute(dest_time, max_transfers, all_rounds(start_time),
                         tight);
            for (auto const& j : group) {
              utl::verify(utl::any_of(tight,
                                      [&](journey const& t) {
                                        return t.transfers_ == j.transfers_ &&
                                               t.start_time_ == dest_time;
                                      }),
                          "no pong for transfers={}, start_time={} found",
                          j.transfers_, dest_time);
            }
          }
        }
        sw.lap(stats.pong_time_);

        step_anchors = utl::to_vec(tight, [](journey const& j) {
          return triple{j.dest_time_, j.start_time_, j.trips()};
        });
        if (step_anchors.empty()) {
          if (is_aligned) {
            stats.exit_ = 2U;
            break;
          }
          start_time += kDir * kMinLookAhead.count();
          continue;
        }
        for (auto const& a : step_anchors) {
          if (utl::find(all_anchors, a) == end(all_anchors)) {
            all_anchors.push_back(a);
          }
        }

        step_anchors_valid_until =
            utl::min_element(step_anchors, [&](triple const& a,
                                               triple const& b) {
              return is_better(a.dep_, b.dep_);
            })->dep_;
        auto const covered = start_time + kDir * (kMinLookAhead.count() - 1);
        if (is_better(covered, *step_anchors_valid_until)) {
          step_anchors_valid_until = covered;
        }
      }

      // ---- 3. SLACKED PONG ----
      {
        auto sw = stopwatch{};
        auto const max_k = get_step_anchors_max_k();
        auto r = pong_t{tt, rtt, r_state, qs, false};
        r.set_bounds(fwd_bounds, fwd_bounds.max_k_);
        r.produce_bounds();
        auto results = pareto_set<journey>{};
        for (auto const& run : get_bound_runs<SearchDir>(step_anchors, max_k)) {
          r.set_start_round(static_cast<unsigned>(max_k - run.max_k_));
          r.next_start_time();
          r.add_starts(starts_bwd(run.slacked_arr_));
          r.execute(run.slacked_arr_,
                    static_cast<std::uint8_t>(run.max_k_ - 1U),
                    all_rounds(start_time), results);
        }
        stats.slacked_pong_ = stats.slacked_pong_ + r.get_stats();
        auto const bounds = r.fill_bounds(max_k + 1U, /*slot=*/1U);
        mc_ping.set_bounds(bounds, bounds.max_k_);
        sw.lap(stats.slacked_pong_time_);
      }
      release_raptor();
    }
    ++stats.steps_;

    // ---- 4. MC PING ----
    auto mc_results = pareto_set<journey>{};
    {
      auto sw = stopwatch{};
      auto mc_worst = start_time;
      for (auto const& a : step_anchors) {
        if (auto const d = slacked_arr(a); is_better(mc_worst, d)) {
          mc_worst = d;
        }
      }
      mc_ping.reset_arrivals();
      mc_ping.next_start_time();
      mc_ping.add_starts(starts_fwd(start_time));
      mc_ping.execute(start_time,
                      static_cast<std::uint8_t>(get_step_anchors_max_k() - 1U),
                      all_rounds(mc_worst + kDir), mc_results);
      if (is_ontrip) {
        reconstruct(mc_ping, q, mc_results, "on-trip");
        for (auto& j : mc_results) {
          s_state.results_.add(std::move(j));
        }
      } else {
        mc_ping.take_guide();
      }
      sw.lap(stats.mc_ping_time_);
    }
    if (is_ontrip) {
      break;
    }

    // ---- 5. MC PONG ----
    auto loosest_dep = std::optional<unixtime_t>{};

    auto const update_loosest_dep = [&](unixtime_t const d) {
      if (!is_better(d, start_time) &&
          (!loosest_dep.has_value() || is_better(d, *loosest_dep))) {
        loosest_dep = d;
      }
    };

    auto step_results = pareto_set<journey>{};
    {
      auto sw = stopwatch{};
      auto const is_already_found = [&](journey const& j) {
        return utl::any_of(s_state.results_, [&](journey const& found) {
          return found.dest_time_ == j.dest_time_ &&
                 !is_better(found.start_time_, start_time) &&  // re-anchored
                 found.transfers_ == j.transfers_ &&
                 found.mc_criteria() == j.mc_criteria();
        });
      };

      for (auto const group : group_by_arrival<SearchDir>(mc_results)) {
        auto const arr = group.front().dest_time_;
        auto const group_transfers =
            std::ranges::max_element(group, {}, &journey::transfers_)
                ->transfers_;
        if (utl::all_of(group, is_already_found)) {
          ++stats.mc_pong_skipped_;
          for (auto const& r : s_state.results_) {
            if (r.dest_time_ == arr && r.transfers_ <= group_transfers) {
              update_loosest_dep(r.start_time_);
            }
          }
          continue;
        }

        auto const targets =
            utl::to_vec(group, [](journey const& j) { return &j; });
        mc_pong.reset_arrivals();
        mc_pong.set_bounds(fwd_bounds, group_transfers + 1U);
        mc_pong.next_start_time();
        mc_pong.add_starts(starts_bwd(arr));
        mc_pong.set_guide(targets);
        mc_pong.execute(arr, group_transfers, all_rounds(start_time - kDir),
                        step_results);
        utl::erase_if(step_results, [&](journey const& j) {
          return j.start_time_ == arr &&
                 utl::none_of(group, [&](journey const& t) {
                   return j.transfers_ == t.transfers_ &&
                          j.mc_criteria() == t.mc_criteria();
                 });
        });

        if constexpr (kFwd) {
          mc_pong.take_guide();
          sw.lap(stats.mc_pong_time_);

          // ---- 6. REALIZE ----
          auto deps = std::vector<unixtime_t>{};
          for (auto const& j : step_results) {
            if (j.start_time_ == arr &&
                utl::find(deps, j.dest_time_) == end(deps)) {
              deps.push_back(j.dest_time_);
            }
          }

          for (auto const d : deps) {
            auto ping_targets = std::vector<journey const*>{};
            auto max_transfers = std::uint8_t{0U};
            for (auto const& j : step_results) {
              if (j.start_time_ == arr && j.dest_time_ == d) {
                ping_targets.push_back(&j);
                max_transfers = std::max(max_transfers, j.transfers_);
              }
            }
            auto fwd = pareto_set<journey>{};
            mc_ping.set_guide(ping_targets);
            mc_ping.reset_arrivals();
            mc_ping.next_start_time();
            mc_ping.add_starts(starts_fwd(d));
            mc_ping.execute(d, max_transfers, all_rounds(arr + kDir), fwd);
            mc_ping.set_guide({});
            reconstruct(mc_ping, q, fwd, "realize");
            for (auto& f : fwd) {
              if (!f.error_ && f.is_reconstructed_) {
                s_state.results_.add(std::move(f));
              }
            }
          }

          sw.lap(stats.realize_time_);
        } else {
          reconstruct(mc_pong, qf, step_results, "mc pong");
          for (auto const& j : step_results) {
            if (j.start_time_ == arr && !j.error_) {
              auto copy = j;
              std::swap(copy.start_time_, copy.dest_time_);  // in search dir
              s_state.results_.add(std::move(copy));
            }
          }
        }
      }

      sw.lap(stats.mc_pong_time_);
    }

    // ---- 7. ADVANCE ----
    {
      for (auto const& a : step_anchors) {
        update_loosest_dep(a.dep_);
      }
      for (auto const& j : step_results) {
        update_loosest_dep(j.dest_time_);
      }

      auto const limit = start_time + kDir * kMinLookAhead.count();
      auto next = loosest_dep.value_or(start_time) + kDir;
      if (is_better(limit, next)) {
        next = limit;
      }
      utl::verify(is_better(start_time, next),
                  "no bmrapp progress: start_time={}, next={}", start_time,
                  next);
      start_time = next;
    }
  }

  auto const scanned =
      is_ontrip ? search_interval
      : is_aligned
          ? (kFwd ? interval<unixtime_t>{scan_interval.from_, start_time}
                  : interval<unixtime_t>{start_time + duration_t{1},
                                         scan_interval.to_})
          : scan_interval;

  utl::erase_if(s_state.results_, [&](journey const& j) {
    return !j.is_reconstructed_ || j.error_ ||
           !scanned.contains(j.start_time_) ||
           j.travel_time() >= fastest_direct ||
           j.travel_time() > q.max_travel_time_;
  });

  if (!kFwd && !is_ontrip) {
    for (auto& j : s_state.results_) {
      if (!j.legs_.empty()) {
        j.legs_.front().from_ = flip_special_station(j.legs_.front().from_);
        j.legs_.back().to_ = flip_special_station(j.legs_.back().to_);
      }
    }
  }

  utl::erase_if(s_state.results_, [&](journey const& j) {
    auto const drop = outside_restriction<SearchDir>(all_anchors, triple_of(j));
    stats.restricted_away_ += drop ? 1U : 0U;
    return drop;
  });

  utl::sort(s_state.results_, result_order);

  stats.is_aligned_ = is_aligned;
  stats.anchors_ = all_anchors.size();
  stats.ping_ = ping.get_stats();
  stats.pong_ = pong.get_stats();
  stats.mc_ping_ = mc_ping.get_stats();
  stats.mc_pong_ = mc_pong.get_stats();

  return routing_result{
      .journeys_ = &s_state.results_,
      .interval_ = scanned,
      .search_stats_ =
          {.setup_time_ = to_ms(stats.setup_time_),
           .execute_time_ =
               std::chrono::duration_cast<std::chrono::milliseconds>(
                   clk::now() - t0)},
      .algo_stats_ = stats.to_map()};
}

template <typename Criteria, typename AlgoState>
routing_result bmrap_search(timetable const& tt,
                            rt_timetable const* rtt,
                            search_state& s_state,
                            AlgoState& algo_state,
                            query q,
                            direction const search_dir,
                            std::optional<std::chrono::seconds> const timeout) {
  auto const go = [&]<direction Dir, bool Rt>() {
    return bmrap<Dir, Rt, Criteria, AlgoState>(tt, rtt, s_state, algo_state,
                                               std::move(q), timeout);
  };
  auto const fwd = search_dir == direction::kForward;
  return rtt == nullptr
             ? (fwd ? go.template operator()<direction::kForward, false>()
                    : go.template operator()<direction::kBackward, false>())
             : (fwd ? go.template operator()<direction::kForward, true>()
                    : go.template operator()<direction::kBackward, true>());
}

#define NIGIRI_BMRAPP_INSTANTIATE(C, S)                                \
  template routing_result bmrap_search<C>(                             \
      timetable const&, rt_timetable const*, search_state&, S&, query, \
      direction, std::optional<std::chrono::seconds>);

NIGIRI_BMRAPP_INSTANTIATE(mc_criteria<>, raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_criteria, raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(avoided_modes_criteria, raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(mode_switches_criteria, raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_avoided_modes_criteria, raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_mode_switches_criteria, raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(avoided_modes_mode_switches_criteria, raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_avoided_modes_mode_switches_criteria,
                          raptor_state)

#if defined(NIGIRI_CUDA)
NIGIRI_BMRAPP_INSTANTIATE(mc_criteria<>, gpu::gpu_raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_criteria, gpu::gpu_raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(avoided_modes_criteria, gpu::gpu_raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(mode_switches_criteria, gpu::gpu_raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_avoided_modes_criteria,
                          gpu::gpu_raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_mode_switches_criteria,
                          gpu::gpu_raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(avoided_modes_mode_switches_criteria,
                          gpu::gpu_raptor_state)
NIGIRI_BMRAPP_INSTANTIATE(non_transit_avoided_modes_mode_switches_criteria,
                          gpu::gpu_raptor_state)
#endif

#undef NIGIRI_BMRAPP_INSTANTIATE

}  // namespace nigiri::routing
