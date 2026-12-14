#include "./raptor_search.h"

#include <algorithm>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#include "gtest/gtest.h"

#include "utl/erase_if.h"
#include "utl/helpers/algorithm.h"
#include "utl/to_vec.h"
#include "utl/visit.h"

#include "nigiri/common/parse_time.h"
#include "nigiri/routing/get_fastest_direct.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor/pong.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/rt/rt_transfer_rules.h"
#include "nigiri/timetable.h"

#if defined(NIGIRI_CUDA)
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"
#endif

namespace nigiri::test {

std::string print_results(timetable const& tt,
                          rt_timetable const* rtt,
                          pareto_set<routing::journey> const& results) {
  std::stringstream ss;
  ss << "\n";
  for (auto const& x : results) {
    x.print(ss, tt, rtt);
    ss << "\n\n";
  }
  return ss.str();
}

// The barrier: a journey that leaves a search names stops, never the virtual
// locations the transfer rules are stored at.
void expect_no_virts(timetable const& tt,
                     rt_timetable const* rtt,
                     pareto_set<routing::journey> const& results) {
  for (auto const& j : results) {
    for (auto const& l : j.legs_) {
      EXPECT_EQ(rt::base(tt, rtt, l.from_), l.from_);
      EXPECT_EQ(rt::base(tt, rtt, l.to_), l.to_);
      if (auto const* fp = std::get_if<footpath>(&l.uses_); fp != nullptr) {
        EXPECT_EQ(rt::base(tt, rtt, fp->target()), fp->target());
      }
    }
  }
}

namespace {

using tuple_t = std::tuple<unixtime_t, unixtime_t, std::uint8_t>;

// what every engine must agree on, whichever equal-value legs it reports
std::vector<tuple_t> journey_tuples(pareto_set<routing::journey> const& js) {
  auto v = std::vector<tuple_t>{};
  for (auto const& j : js) {
    v.emplace_back(j.start_time_, j.dest_time_, j.transfers_);
  }
  std::sort(begin(v), end(v));
  return v;
}

// ... plus the McRAPTOR criteria, for engines optimizing the same ones
auto criteria(pareto_set<routing::journey> const& js) {
  auto v = utl::to_vec(js, [](auto const& j) { return j.criteria(); });
  utl::sort(v);
  return v;
}

template <typename State, typename Criteria = void, typename... StateArgs>
pareto_set<routing::journey> run_search(timetable const& tt,
                                        rt_timetable const* rtt,
                                        routing::query const& q,
                                        direction const search_dir,
                                        StateArgs&&... state_args) {
  auto search_state = routing::search_state{};
  auto state = State{std::forward<StateArgs>(state_args)...};
  return *routing::raptor_search<Criteria>(tt, rtt, search_state, state, q,
                                           search_dir)
              .journeys_;
}

using routing::mc_crits;
using msd = routing::mode_switches_dim;
using ntd = routing::non_transit_dim;

// The legs of a McRAPTOR journey reproduce the criteria it was optimized for:
// each walk (offset, footpath between stops - not the same-stop transfer)
// adds its non-transit units, the classes of the rides give the avoided-modes
// and the mode switches.
void expect_legs_match_criteria(timetable const& tt,
                                rt_timetable const* rtt,
                                pareto_set<routing::journey> const& js,
                                routing::clasz_mask_t const avoided_claszes,
                                mc_crits const c,
                                std::string_view const config) {
  using namespace routing;
  expect_no_virts(tt, rtt, js);
  // Between two trips at a stop with transfers.txt rules, the reported walk
  // is the rule's (fix_transfer_durations); the search counted the footpath it
  // took (between virtual locations), which the legs then no longer show.
  auto const rule_sets_walk = [&](journey const& j) {
    auto const& is_rule_location = tt.transfer_rules_.is_rule_location_;
    auto const rule_at = [&](location_idx_t const l) {
      return to_idx(l) < is_rule_location.size() && is_rule_location.test(l);
    };
    for (auto i = 1U; i + 1U < j.legs_.size(); ++i) {
      auto const& l = j.legs_[i];
      if (std::holds_alternative<footpath>(l.uses_) &&
          j.legs_[i - 1U].get_run().has_value() &&
          j.legs_[i + 1U].get_run().has_value() &&
          (rule_at(l.from_) || rule_at(l.to_))) {
        return true;
      }
    }
    return false;
  };
  for (auto const& j : js) {
    auto units = 0U;
    auto avoided = false;
    auto group = msd::kNoGroup;
    auto switches = 0U;
    auto rides = 0U;
    for (auto const& l : j.legs_) {
      utl::visit(
          l.uses_,
          [&](offset const& o) {
            units = ntd::add(units,
                             static_cast<std::uint32_t>(o.duration().count()));
          },
          [&](footpath const&) {
            // the leg spans the walk as adjusted by the transfer time
            // settings (its footpath holds the raw duration)
            if (l.from_ != l.to_) {
              units = ntd::add(units, static_cast<std::uint32_t>(
                                          (l.arr_time_ - l.dep_time_).count()));
            }
          },
          [&](journey::run_enter_exit const& ree) {
            ++rides;
            auto const cl =
                ree.r_.is_rt()
                    ? rtt->rt_transport_section_clasz_[ree.r_.rt_][0]
                    : tt.route_clasz_[tt.transport_route_[ree.r_.t_.t_idx_]];
            avoided = avoided || is_allowed(avoided_claszes, cl);
            auto const g = msd::group(cl);
            switches = std::min(
                switches + (group != msd::kNoGroup && group != g ? 1U : 0U),
                msd::kMaxSwitches);
            group = g;
          });
    }
    auto ss = std::stringstream{};
    ss << config << ": " << j.departure_time() << " -> " << j.arrival_time();
    EXPECT_EQ(rides == 0U ? 0U : rides - 1U, unsigned{j.transfers_})
        << ss.str();
    if (!rule_sets_walk(j)) {
      EXPECT_EQ(c.non_transit_ ? units * ntd::kBin : 0U,
                unsigned{j.non_transit_minutes_})
          << ss.str();
    }
    EXPECT_EQ(c.avoided_modes_ && avoided, j.uses_avoided_mode_) << ss.str();
    EXPECT_EQ(c.mode_switches_ ? switches : 0U, unsigned{j.mode_switches_})
        << ss.str();
  }
}

// Every journey with a ride comes back from a backward McRAPTOR (same
// criteria, complete) started at its far end: one at least as good. Catches
// invalid journeys and the other direction losing one; runs the backward code
// paths for every test.
template <typename Criteria>
void expect_found_backward(timetable const& tt,
                           rt_timetable const* rtt,
                           routing::query const& q,
                           direction const search_dir,
                           pareto_set<routing::journey> const& js,
                           std::string_view const config) {
  auto const has_ride = [](routing::journey const& j) {
    return utl::any_of(j.legs_, [](routing::journey::leg const& l) {
      return std::holds_alternative<routing::journey::run_enter_exit>(l.uses_);
    });
  };
  // a virtual start (leg alternatives, refreshes) is no destination
  if (utl::any_of(q.start_, [&](routing::offset const& o) {
        return rt::base(tt, rtt, o.target()) != o.target();
      })) {
    return;
  }
  auto bwd_q = q.flip();
  auto done = std::vector<unixtime_t>{};
  for (auto const& j : js) {
    if (!has_ride(j) || utl::find(done, j.dest_time_) != end(done)) {
      continue;
    }
    done.push_back(j.dest_time_);
    bwd_q.start_time_ = j.dest_time_;
    auto const bwd = run_search<routing::raptor_state, Criteria>(
        tt, rtt, bwd_q, flip(search_dir));
    for (auto const& x : js) {
      if (x.dest_time_ != j.dest_time_ || !has_ride(x)) {
        continue;
      }
      EXPECT_TRUE(utl::any_of(
          bwd,
          [&](routing::journey const& b) {
            return b.departure_time() >= x.departure_time() &&
                   b.arrival_time() <= x.arrival_time() &&
                   b.transfers_ <= x.transfers_ &&
                   b.non_transit_minutes_ <= x.non_transit_minutes_ &&
                   b.uses_avoided_mode_ <= x.uses_avoided_mode_ &&
                   b.mode_switches_ <= x.mode_switches_;
          }))
          << "journey not found backward (" << config
          << "): " << fmt::format("{}", x)
          << ", backward:" << print_results(tt, rtt, bwd);
    }
  }
}

// McRAPTOR criteria keep every raptor journey (or a variant of it)
template <typename Criteria>
pareto_set<routing::journey> expect_superset(timetable const& tt,
                                             rt_timetable const* rtt,
                                             routing::query const& q,
                                             direction const search_dir,
                                             std::vector<tuple_t> const& base,
                                             mc_crits const crits,
                                             std::string_view const config) {
  auto mc = run_search<routing::raptor_state, Criteria>(tt, rtt, q, search_dir);
  expect_legs_match_criteria(tt, rtt, mc, q.avoided_claszes_, crits, config);
  auto const mc_tuples = journey_tuples(mc);
  for (auto const& t : base) {
    EXPECT_TRUE(std::binary_search(begin(mc_tuples), end(mc_tuples), t))
        << "raptor journey missing in mcraptor (" << config << ")";
  }

  // From a fixed time t: exactly the range search (complete in the criteria)
  // over the start times a journey from t within the travel time limit can
  // use, as journeys from t
  if (auto const* const t = std::get_if<unixtime_t>(&q.start_time_)) {
    auto const ext = tt.external_interval();
    auto range_q = q;
    range_q.start_time_ =
        search_dir == direction::kForward
            ? interval<unixtime_t>{*t, std::min(*t + q.max_travel_time_ +
                                                    duration_t{1},
                                                ext.to_)}
            : interval<unixtime_t>{std::max(*t - q.max_travel_time_, ext.from_),
                                   *t + duration_t{1}};
    range_q.min_connection_count_ = 0U;
    auto const fastest_direct =
        routing::get_fastest_direct(tt, range_q, search_dir);
    auto from_t = pareto_set<routing::journey>{};
    for (auto j : run_search<routing::raptor_state, Criteria>(tt, rtt, range_q,
                                                              search_dir)) {
      j.start_time_ = *t;
      if (j.travel_time() < fastest_direct &&
          j.travel_time() <= q.max_travel_time_) {
        from_t.add(std::move(j));
      }
    }
    EXPECT_EQ(criteria(from_t), criteria(mc))
        << "mcraptor from a fixed time vs range (" << config << ")";
  }
  return mc;
}

template <typename Criteria, typename State, typename... StateArgs>
pareto_set<routing::journey> run_bmrap(timetable const& tt,
                                       rt_timetable const* rtt,
                                       routing::query const& q,
                                       direction const search_dir,
                                       StateArgs&&... state_args) {
  auto search_state = routing::search_state{};
  auto state = State{std::forward<StateArgs>(state_args)...};
  return *routing::bmrap_search<Criteria>(tt, rtt, search_state, state, q,
                                          search_dir)
              .journeys_;
}

// BM-RAPTOR keeps raptor's journeys (the anchors); on-trip it is exactly
// McRAPTOR's set cut down by the restriction, else (in the query's window) a
// subset of it
template <typename Criteria>
pareto_set<routing::journey> expect_bmrap(
    timetable const& tt,
    rt_timetable const* rtt,
    routing::query const& q,
    direction const search_dir,
    std::vector<tuple_t> const& base,
    pareto_set<routing::journey> const& mc,
    mc_crits const crits,
    std::string_view const config) {
  auto bm = run_bmrap<Criteria, routing::raptor_state>(tt, rtt, q, search_dir);
  expect_legs_match_criteria(tt, rtt, bm, q.avoided_claszes_, crits,
                             fmt::format("bmrap {}", config));
  auto const in_window = [&](unixtime_t const t) {
    return utl::visit(
        q.start_time_, [&](unixtime_t) { return true; },
        [&](interval<unixtime_t> const i) { return i.contains(t); });
  };
  auto const bm_tuples = journey_tuples(bm);
  for (auto const& t : base) {
    EXPECT_TRUE(!in_window(std::get<0>(t)) ||
                std::binary_search(begin(bm_tuples), end(bm_tuples), t))
        << "raptor journey missing in bmrap (" << config
        << "): " << std::get<0>(t) << " -> " << std::get<1>(t)
        << " transfers=" << unsigned{std::get<2>(t)}
        << ", bmrap:" << print_results(tt, rtt, bm);
  }
  if (std::holds_alternative<unixtime_t>(q.start_time_)) {
    auto const anchors = routing::anchors_of(mc);
    auto restricted = mc;
    utl::erase_if(restricted.els_, [&](routing::journey const& j) {
      return search_dir == direction::kForward
                 ? routing::outside_restriction<direction::kForward>(
                       anchors, routing::triple_of(j))
                 : routing::outside_restriction<direction::kBackward>(
                       anchors, routing::triple_of(j));
    });
    EXPECT_EQ(criteria(restricted), criteria(bm)) << "bmrap (" << config << ")";
  } else {
    auto const mc_values = criteria(mc);
    for (auto const& j : bm) {
      EXPECT_TRUE(
          !in_window(j.start_time_) ||
          std::binary_search(begin(mc_values), end(mc_values), j.criteria()))
          << "bmrap journey not in mcraptor's set (" << config << ")";
    }
  }
  return bm;
}

#if defined(NIGIRI_CUDA)
// Compared on values, not legs: racing device inserts may pick other trips of
// equal value.
template <typename Criteria>
void expect_gpu_equal(timetable const& tt,
                      rt_timetable const* rtt,
                      routing::query const& q,
                      direction const search_dir,
                      routing::gpu::gpu_timetable const& gpu_tt,
                      pareto_set<routing::journey> const& cpu,
                      mc_crits const crits,
                      std::string_view const config) {
  auto const gpu = run_search<routing::gpu::gpu_raptor_state, Criteria>(
      tt, rtt, q, search_dir, gpu_tt, routing::gpu::gpu_mcraptor_limits{});
  EXPECT_EQ(criteria(cpu), criteria(gpu)) << "gpu mcraptor (" << config << ")";
  expect_legs_match_criteria(tt, rtt, gpu, q.avoided_claszes_, crits,
                             fmt::format("gpu {}", config));
}
#endif

}  // namespace

struct range_result {
  pareto_set<routing::journey> journeys_;
  interval<unixtime_t> interval_;
};

static range_result search_range(timetable const& tt,
                                 rt_timetable const* rtt,
                                 routing::query q,
                                 direction const search_dir,
                                 bool const mc_same_legs) {
  auto search_state = routing::search_state{};
  auto algo_state = routing::raptor_state{};
  auto const result =
      routing::raptor_search(tt, rtt, search_state, algo_state, q, search_dir);
  auto results = *result.journeys_;
  auto const delivered = result.interval_;
  expect_no_virts(tt, rtt, results);
  auto const base_tuples = journey_tuples(results);
  auto const mc = routing::mcraptor_supported(q, rtt);

#if defined(NIGIRI_CUDA)
  // no device check: a CUDA build without a device should fail
  auto gpu_tt = std::optional<routing::gpu::gpu_timetable>{};
  // is_gpu_supported(q, rtt) needs the rtt upload below: its capacity by hand
  if (routing::gpu::is_gpu_supported(q) &&
      (rtt == nullptr ||
       rtt->n_rt_locations() <= routing::gpu::kRtLocationCapacity)) {
    gpu_tt.emplace(tt);
    if (rtt != nullptr) {
      // Re-upload every call: tests mutate rtt between searches.
      const_cast<rt_timetable&>(*rtt).gpu_rtt_.ptr_ =
          routing::gpu::make_gpu_rtt(tt, *rtt);
    }
    auto const gpu_results = run_search<routing::gpu::gpu_raptor_state>(
        tt, rtt, q, search_dir, *gpu_tt);
    expect_no_virts(tt, rtt, gpu_results);

    EXPECT_EQ(print_results(tt, rtt, results),
              print_results(tt, rtt, gpu_results));

    if (mc) {
      auto const gpu_plain =
          run_search<routing::gpu::gpu_raptor_state, routing::mc_criteria<>>(
              tt, rtt, q, search_dir, *gpu_tt,
              routing::gpu::gpu_mcraptor_limits{});
      EXPECT_EQ(base_tuples, journey_tuples(gpu_plain)) << "gpu mcraptor";
      expect_legs_match_criteria(tt, rtt, gpu_plain, q.avoided_claszes_, {},
                                 "gpu mcraptor");
    }
  }
#else
  [[maybe_unused]] static auto const warn_no_cuda_once = [&] {
    std::cerr << "\n[raptor_search] WARNING: built without NIGIRI_CUDA - the "
                 "GPU comparison checks are SKIPPED for this run.\n\n";
    return true;
  }();
#endif

  if (mc) {
    // without McRAPTOR criteria, mcraptor is raptor - down to the legs (as
    // found: mcraptor does not run optimize_footpaths)
    auto const mc_plain =
        run_search<routing::raptor_state, routing::mc_criteria<>>(tt, rtt, q,
                                                                  search_dir);
    if (mc_same_legs) {
      auto as_found_state = routing::raptor_state{};
      as_found_state.skip_optimize_footpaths_ = true;
      auto as_found_search_state = routing::search_state{};
      EXPECT_EQ(
          print_results(tt, rtt,
                        *routing::raptor_search(tt, rtt, as_found_search_state,
                                                as_found_state, q, search_dir)
                             .journeys_),
          print_results(tt, rtt, mc_plain))
          << "mcraptor";
    } else {
      EXPECT_EQ(base_tuples, journey_tuples(mc_plain)) << "mcraptor";
    }
    expect_legs_match_criteria(tt, rtt, mc_plain, q.avoided_claszes_, {},
                               "mcraptor");
    auto const bm_plain = expect_bmrap<routing::mc_criteria<>>(
        tt, rtt, q, search_dir, base_tuples, mc_plain, {}, "arrival only");
    expect_found_backward<routing::mc_criteria<>>(tt, rtt, q, search_dir,
                                                  results, "raptor");
    expect_found_backward<routing::mc_criteria<>>(tt, rtt, q, search_dir,
                                                  bm_plain, "bmrap");

    // every set of McRAPTOR criteria: the CPU, then the GPU on its values
    for (auto i = 1U; i != 8U; ++i) {
      auto const c = mc_crits{.non_transit_ = (i & 1U) != 0U,
                              .avoided_modes_ = (i & 2U) != 0U,
                              .mode_switches_ = (i & 4U) != 0U};
      auto const name =
          fmt::format("non_transit={} avoided_modes={} mode_switches={}",
                      c.non_transit_, c.avoided_modes_, c.mode_switches_);
      routing::with_mc_criteria(c, [&]<typename Criteria>(Criteria) {
        [[maybe_unused]] auto const cpu = expect_superset<Criteria>(
            tt, rtt, q, search_dir, base_tuples, c, name);
        [[maybe_unused]] auto const bm = expect_bmrap<Criteria>(
            tt, rtt, q, search_dir, base_tuples, cpu, c, name);
        expect_found_backward<Criteria>(tt, rtt, q, search_dir, cpu, name);
        expect_found_backward<Criteria>(tt, rtt, q, search_dir, bm,
                                        fmt::format("bmrap {}", name));
#if defined(NIGIRI_CUDA)
        // the plain one runs above
        if constexpr (!std::is_same_v<Criteria, routing::mc_criteria<>>) {
          if (gpu_tt.has_value()) {
            expect_gpu_equal<Criteria>(tt, rtt, q, search_dir, *gpu_tt, cpu, c,
                                       name);
          }
        }
        if (gpu_tt.has_value()) {
          auto const gpu_bm =
              run_bmrap<Criteria, routing::gpu::gpu_raptor_state>(
                  tt, rtt, q, search_dir, *gpu_tt,
                  routing::gpu::gpu_mcraptor_limits{.guide_labels_ = 1U
                                                                     << 16U});
          EXPECT_EQ(criteria(bm), criteria(gpu_bm))
              << "gpu bmrap (" << name << ")";
        }
#endif
      });
    }
  }

  return {std::move(results), delivered};
}

pareto_set<routing::journey> raptor_search(timetable const& tt,
                                           rt_timetable const* rtt,
                                           std::string_view from,
                                           std::string_view to,
                                           routing::start_time_t time,
                                           direction const search_dir,
                                           routing::clasz_mask_t const mask,
                                           bool const require_bikes_allowed,
                                           bool const require_cars_allowed,
                                           bool const no_compulsory_reservation,
                                           profile_idx_t const profile) {
  auto const src = source_idx_t{0};
  auto q = routing::query{
      .start_time_ = time,
      .start_ = {{tt.locations_.location_id_to_idx_.at({from, src}), 0_minutes,
                  0U}},
      .destination_ = {{tt.locations_.location_id_to_idx_.at({to, src}),
                        0_minutes, 0U}},
      .prf_idx_ = profile,
      .allowed_claszes_ = mask,
      .required_filters_ =
          (require_bikes_allowed ? routing::kBikeSections : 0U) |
          (require_cars_allowed ? routing::kCarSections : 0U) |
          (no_compulsory_reservation ? routing::kNoCompulsoryReservationSections
                                     : 0U),
      .via_stops_ = {}};
  return raptor_search(tt, rtt, std::move(q), search_dir);
}

pareto_set<routing::journey> raptor_search(
    timetable const& tt,
    rt_timetable const* rtt,
    std::string_view from,
    std::string_view to,
    std::string_view time,
    direction const search_dir,
    routing::clasz_mask_t mask,
    bool const require_bikes_allowed,
    bool const require_cars_allowed,
    bool const no_compulsory_reservation) {
  return raptor_search(tt, rtt, from, to,
                       parse_time_tz(time, "%Y-%m-%d %H:%M %Z"), search_dir,
                       mask, require_bikes_allowed, require_cars_allowed,
                       no_compulsory_reservation, 0U);
}

pareto_set<routing::journey> raptor_search(timetable const& tt,
                                           rt_timetable const* rtt,
                                           routing::query&& q,
                                           std::string_view from,
                                           std::string_view to,
                                           std::string_view time,
                                           direction const search_dir) {
  auto const src = source_idx_t{0};
  if (!from.empty()) {
    q.start_ = {
        {tt.locations_.location_id_to_idx_.at({from, src}), 0_minutes, 0U}};
  }
  if (!to.empty()) {
    q.destination_ = {
        {tt.locations_.location_id_to_idx_.at({to, src}), 0_minutes, 0U}};
  }
  if (!time.empty()) {
    q.start_time_ = parse_time_tz(time, "%Y-%m-%d %H:%M %Z");
  }
  return raptor_search(tt, rtt, std::move(q), search_dir);
}

pareto_set<routing::journey> raptor_intermodal_search(
    timetable const& tt,
    rt_timetable const* rtt,
    std::vector<routing::offset> start,
    std::vector<routing::offset> destination,
    routing::start_time_t const interval,
    direction const search_dir,
    std::uint8_t const min_connection_count,
    bool const extend_interval_earlier,
    bool const extend_interval_later,
    bool const mc_same_legs) {
  auto q = routing::query{
      .start_time_ = interval,
      .start_match_mode_ = routing::location_match_mode::kIntermodal,
      .dest_match_mode_ = routing::location_match_mode::kIntermodal,
      .start_ = std::move(start),
      .destination_ = std::move(destination),
      .min_connection_count_ = min_connection_count,
      .extend_interval_earlier_ = extend_interval_earlier,
      .extend_interval_later_ = extend_interval_later,
      .prf_idx_ = 0,
      .via_stops_ = {}};
  return raptor_search(tt, rtt, std::move(q), search_dir, mc_same_legs);
}

pareto_set<routing::journey> search_pong(timetable const& tt,
                                         rt_timetable const* rtt,
                                         routing::query q,
                                         direction const search_dir) {
  auto search_state = routing::search_state{};
  auto algo_state = routing::raptor_state{};
  auto results =
      *(routing::pong_search(tt, rtt, search_state, algo_state, q, search_dir)
            .journeys_);
  expect_no_virts(tt, rtt, results);

#if defined(NIGIRI_CUDA)
  // is_gpu_supported(q, rtt) needs the rtt upload below: its capacity by hand
  if (routing::gpu::is_gpu_supported(q) &&
      (rtt == nullptr ||
       rtt->n_rt_locations() <= routing::gpu::kRtLocationCapacity)) {
    auto gpu_search_state = routing::search_state{};
    auto gpu_timetable = routing::gpu::gpu_timetable{tt};
    auto gpu_state = routing::gpu::gpu_raptor_state{gpu_timetable};
    if (rtt != nullptr) {
      // Re-upload every call: tests mutate rtt between searches.
      const_cast<rt_timetable&>(*rtt).gpu_rtt_.ptr_ =
          routing::gpu::make_gpu_rtt(tt, *rtt);
    }
    auto gpu_results = *(routing::pong_search(tt, rtt, gpu_search_state,
                                              gpu_state, q, search_dir)
                             .journeys_);
    expect_no_virts(tt, rtt, gpu_results);

    EXPECT_EQ(print_results(tt, rtt, results),
              print_results(tt, rtt, gpu_results));
  }
#endif

  return results;
}

pareto_set<routing::journey> raptor_search(timetable const& tt,
                                           rt_timetable const* rtt,
                                           routing::query q,
                                           direction const search_dir,
                                           bool const mc_same_legs) {
  auto [results, delivered] =
      search_range(tt, rtt, q, search_dir, mc_same_legs);
  if (std::holds_alternative<interval<unixtime_t>>(q.start_time_)) {
    auto const pong_results = search_pong(tt, rtt, q, search_dir);
    auto const iv = std::get<interval<unixtime_t>>(q.start_time_);
    auto const in_window = [&](pareto_set<routing::journey> const& set) {
      auto filtered = pareto_set<routing::journey>{};
      for (auto const& j : set) {
        auto const anchor = search_dir == direction::kForward
                                ? j.departure_time()
                                : j.arrival_time();
        if (!q.extend_interval_earlier_) {
          EXPECT_GE(anchor, iv.from_);
        }
        if (!q.extend_interval_later_) {
          EXPECT_LT(anchor, iv.to_);
        }
        if (iv.contains(anchor)) {
          filtered.add(routing::journey{j});
        }
      }
      return filtered;
    };
    EXPECT_EQ(print_results(tt, rtt, in_window(results)),
              print_results(tt, rtt, in_window(pong_results)));
  }
  return results;
}

}  // namespace nigiri::test
