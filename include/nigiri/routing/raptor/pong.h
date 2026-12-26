#pragma once

#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

static constexpr auto kMinLookAhead = 1_days;

// Pong (and bmrap) traverse huge parts of the timetable to collect the
// requested number of journeys. Journeys departing (kFwd) / arriving (!kFwd)
// weeks or months after / before the queried start time are most likely not
// interesting for the user, so the search is capped at this distance from the
// query start time. Six days (instead of a full week) prevents a query on a
// Monday from reporting journeys on the following / previous Monday.
static constexpr auto kMaxLookAhead = 6_days;

interval<unixtime_t> pong_search_interval(direction,
                                          timetable const&,
                                          query const&,
                                          duration_t min_look_ahead);

std::optional<std::array<journey::leg, 3U>> get_earliest_alternative(
    timetable const&,
    rt_timetable const*,
    query const&,
    location_idx_t from,
    location_idx_t to,
    unixtime_t from_arr,
    unixtime_t to_dep);

template <typename AlgoState>
routing_result pong_search(timetable const&,
                           rt_timetable const*,
                           search_state&,
                           AlgoState&,
                           query,
                           direction search_dir);

}  // namespace nigiri::routing