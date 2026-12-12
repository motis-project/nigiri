#pragma once

#include <chrono>
#include <optional>

#include "nigiri/routing/query.h"
#include "nigiri/routing/search.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

struct mcraptor_state;

// mcraptor_state: the mc phases' state on the CPU; a GPU AlgoState brings its
// own (gpu_raptor_state::mc_state()) and ignores it
template <typename Criteria, typename AlgoState>
routing_result bmrap_search(
    timetable const&,
    rt_timetable const*,
    search_state&,
    AlgoState&,
    mcraptor_state&,
    query,
    direction search_dir,
    std::optional<std::chrono::seconds> timeout = std::nullopt);

}  // namespace nigiri::routing
