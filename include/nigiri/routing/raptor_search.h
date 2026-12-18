#pragma once

#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/search.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

interval<unixtime_t> raptor_search_interval(direction,
                                            timetable const&,
                                            query const&);

template <typename Criteria = mc_criteria<>, typename AlgoState>
routing_result raptor_search(timetable const&,
                             rt_timetable const*,
                             search_state&,
                             AlgoState&,
                             query,
                             direction search_dir);

}  // namespace nigiri::routing
