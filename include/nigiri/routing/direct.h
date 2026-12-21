#pragma once

#include <optional>
#include <tuple>
#include <vector>

#include "utl/generator.h"

#include "nigiri/common/interval.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/transfers.h"
#include "nigiri/types.h"

namespace nigiri {

struct timetable;
struct rt_timetable;

namespace routing {

std::optional<journey::leg> lookup_offset(timetable const&,
                                          location_idx_t,
                                          unixtime_t,
                                          event_type,
                                          offset_map_t const&,
                                          td_offsets_t const&);

std::optional<journey::leg> lookup_footpath(location_idx_t,
                                            unixtime_t,
                                            event_type,
                                            timetable const&,
                                            rt_timetable const*,
                                            query const&,
                                            offset_map_t const& offs,
                                            location_match_mode);

struct direct_candidates {
  std::vector<std::tuple<route_idx_t, stop_idx_t, stop_idx_t>> routes_;
  std::vector<std::tuple<rt_transport_idx_t, stop_idx_t, stop_idx_t>>
      rt_transports_;
};

direct_candidates get_direct_candidates(timetable const&,
                                        rt_timetable const*,
                                        query const&);

template <direction Dir>
utl::generator<std::vector<journey::leg>> get_direct_journeys(
    timetable const&,
    rt_timetable const*,
    query const&,
    direct_candidates const&,
    unixtime_t time);

template <direction Dir>
void enrich_with_slow_direct(timetable const&,
                             rt_timetable const*,
                             query const&,
                             interval<unixtime_t> const&,
                             pareto_set<journey>& results);

}  // namespace routing

}  // namespace nigiri