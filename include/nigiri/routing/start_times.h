#pragma once

#include <chrono>
#include <set>
#include <vector>

#include "cista/reflection/comparable.h"

#include "nigiri/routing/query.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
struct rt_timetable;
}  // namespace nigiri

namespace nigiri::routing {

struct start {
  CISTA_FRIEND_COMPARABLE(start)
  unixtime_t time_at_start_;
  unixtime_t time_at_stop_;
  location_idx_t stop_;
  via_offset_t v_{0U};
};

void get_starts(
    direction,
    timetable const&,
    rt_timetable const*,
    start_time_t const& start_time,
    std::vector<offset> const& start_offsets,
    hash_map<location_idx_t, std::vector<td_offset>> const& start_td_offsets,
    std::vector<via_stop> const& via_stops,
    duration_t const max_start_offset,
    location_match_mode,
    std::vector<start>&,
    bool add_ontrip,
    profile_idx_t,
    transfer_time_settings const&);

void get_starts(direction,
                timetable const&,
                rt_timetable const*,
                start_time_t const&,
                query const&,
                std::vector<start>&,
                bool add_ontrip = false);

void expand_td_offsets(timetable const&, rt_timetable const*, query&);

std::vector<offset> collect_destinations(
    timetable const&,
    rt_timetable const*,
    std::vector<offset> const& destinations,
    location_match_mode);

void collect_via_destinations(timetable const&,
                              rt_timetable const*,
                              location_idx_t via,
                              bitvec& is_destination);

}  // namespace nigiri::routing
