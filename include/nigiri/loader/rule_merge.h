#pragma once

#include <utility>
#include <vector>

#include "nigiri/transfer_rules.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
}

namespace nigiri::loader {

using same_stops_t = hash_map<location_idx_t, std::vector<location_idx_t>>;

using copied_rules_t =
    hash_map<transport_idx_t,
             std::vector<std::pair<transfer_rule_side_idx, stop_idx_t>>>;

void add_same_stops(timetable const&,
                    same_stops_t&,
                    route_idx_t a,
                    route_idx_t b);

void copy_rules(timetable const&,
                copied_rules_t&,
                transport_idx_t from,
                transport_idx_t to);

void write_merged_rules(timetable&, same_stops_t const&, copied_rules_t const&);

}  // namespace nigiri::loader
