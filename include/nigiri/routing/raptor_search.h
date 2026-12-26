#pragma once

#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/raptor/raptor.h"
#include "nigiri/routing/search.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

interval<unixtime_t> raptor_search_interval(direction,
                                            timetable const&,
                                            query const&);

// Criteria = void: raptor, else McRAPTOR (on the state's mc buffers)
template <typename Criteria = void, typename AlgoState>
routing_result raptor_search(timetable const&,
                             rt_timetable const*,
                             search_state&,
                             AlgoState&,
                             query,
                             direction search_dir);

}  // namespace nigiri::routing
