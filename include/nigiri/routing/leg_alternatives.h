#pragma once

#include <optional>
#include <vector>

#include "nigiri/routing/direct.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/query.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

namespace nigiri::routing {

struct direct_cache {
  hash_map<std::pair<location_idx_t, location_idx_t>, direct_candidates>
      candidates_;
};

query make_alternative_query(timetable const&,
                             rt_timetable const*,
                             query const&,
                             location_idx_t from,
                             location_idx_t to);

std::vector<journey> get_leg_alternatives(
    timetable const&,
    rt_timetable const*,
    query const& direct_query,
    direct_candidates const&,
    direction search_dir,
    unixtime_t anchor_time,
    std::optional<unixtime_t> max_arrival,
    journey::run_enter_exit const& original,
    std::optional<journey::run_enter_exit> prev,
    std::optional<journey::run_enter_exit> next,
    std::size_t max_alternatives);

std::vector<journey> get_leg_alternatives(timetable const&,
                                          rt_timetable const*,
                                          query const&,
                                          journey const&,
                                          std::size_t leg_idx,
                                          std::size_t max_alternatives,
                                          direct_cache&);

}  // namespace nigiri::routing
