#pragma once

#include <span>

#include "nigiri/routing/mc_breadcrumb.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
struct rt_timetable;
}  // namespace nigiri

namespace nigiri::routing {

struct query;
struct journey;

// label chain to journey's transit + transfer legs
void mc_add_legs(timetable const&,
                 rt_timetable const*,
                 direction search_dir,
                 profile_idx_t,
                 day_idx_t base_day,
                 bool is_intermodal_dest,
                 std::span<mc_breadcrumb const> chain,
                 journey&);

// offset legs and the start footpaths
void mc_reconstruct_offsets(timetable const&,
                            rt_timetable const*,
                            direction search_dir,
                            query const&,
                            query const& journey_q,
                            journey&);

}  // namespace nigiri::routing
