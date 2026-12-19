#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "nigiri/common/interval.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/raptor/bmrap.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/routing/raptor/raptor_state.h"
#include "nigiri/routing/raptor_search.h"

namespace nigiri::test {

struct range_result {
  pareto_set<routing::journey> journeys_;
  interval<unixtime_t> interval_;
  pareto_set<routing::journey> last_ontrip_{};
  std::vector<routing::triple> anchors_{};
};

enum class engine : std::uint8_t { kRange, kBmrap };

template <typename State,
          typename Criteria = void,
          engine E = engine::kRange,
          typename... StateArgs>
range_result run_search(timetable const& tt,
                        rt_timetable const* rtt,
                        routing::query const& q,
                        direction const search_dir,
                        StateArgs&&... state_args) {
  auto search_state = routing::search_state{};
  auto state = State{std::forward<StateArgs>(state_args)...};
  auto const r = [&]() {
    if constexpr (E == engine::kBmrap) {
      return routing::bmrap_search<Criteria>(tt, rtt, search_state, state, q,
                                             search_dir);
    } else {
      return routing::raptor_search<Criteria>(tt, rtt, search_state, state, q,
                                              search_dir);
    }
  }();
  return {*r.journeys_, r.interval_, {}, r.anchors_};
}

template <typename Criteria = routing::mc_criteria<>>
range_result search_bmrap(timetable const& tt,
                          rt_timetable const* rtt,
                          routing::query const& q,
                          direction const search_dir = direction::kForward) {
  return run_search<routing::raptor_state, Criteria, engine::kBmrap>(
      tt, rtt, q, search_dir);
}

std::string print_results(timetable const&,
                          rt_timetable const*,
                          pareto_set<routing::journey> const&);

pareto_set<routing::journey> raptor_search(
    timetable const&,
    rt_timetable const*,
    std::string_view from,
    std::string_view to,
    std::string_view time,
    direction = direction::kForward,
    routing::clasz_mask_t mask = routing::all_clasz_allowed(),
    bool require_bikes_allowed = false,
    bool require_cars_allowed = false,
    bool no_compulsory_reservation = false);

pareto_set<routing::journey> raptor_search(
    timetable const&,
    rt_timetable const*,
    std::string_view from,
    std::string_view to,
    routing::start_time_t,
    direction = direction::kForward,
    routing::clasz_mask_t mask = routing::all_clasz_allowed(),
    bool require_bikes_allowed = false,
    bool require_cars_allowed = false,
    bool no_compulsory_reservation = false,
    profile_idx_t const profile = 0U);

// mc_same_legs: plain mcraptor must report raptor's legs (without
// optimize_footpaths); off where raptor's reconstruction picks among
// equal-value journeys that mcraptor's breadcrumbs pin.
pareto_set<routing::journey> raptor_search(timetable const&,
                                           rt_timetable const*,
                                           routing::query,
                                           direction = direction::kForward,
                                           bool mc_same_legs = true,
                                           routing::mc_crits = {});

pareto_set<routing::journey> raptor_search(timetable const& tt,
                                           rt_timetable const* rtt,
                                           routing::query&& q,
                                           std::string_view from,
                                           std::string_view to,
                                           std::string_view time,
                                           direction const search_dir);

pareto_set<routing::journey> search_pong(timetable const&,
                                         rt_timetable const*,
                                         routing::query,
                                         direction = direction::kForward);

pareto_set<routing::journey> raptor_intermodal_search(
    timetable const&,
    rt_timetable const*,
    std::vector<routing::offset> start,
    std::vector<routing::offset> destination,
    routing::start_time_t,
    direction = direction::kForward,
    std::uint8_t min_connection_count = 0U,
    bool extend_interval_earlier = false,
    bool extend_interval_later = false,
    bool mc_same_legs = true);

}  // namespace nigiri::test
