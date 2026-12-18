#pragma once

#include "nigiri/routing/query.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

template <typename Criteria, typename AlgoState>
routing_result bmrap_search(timetable const&,
                            rt_timetable const*,
                            search_state&,
                            AlgoState&,
                            query,
                            direction search_dir);

}  // namespace nigiri::routing
