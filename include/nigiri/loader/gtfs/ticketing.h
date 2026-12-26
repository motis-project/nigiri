#pragma once

#include "nigiri/loader/gtfs/agency.h"
#include "nigiri/loader/gtfs/route.h"
#include "nigiri/loader/gtfs/stop.h"
#include "nigiri/loader/import_context.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
struct dir;
}  // namespace nigiri

namespace nigiri::loader::gtfs {

struct trip_data;

void load_ticketing(timetable& tt,
                    import_context&,
                    dir const& d,
                    agency_map_t const& agencies,
                    agency_ticketing_map_t const& agency_ticketing,
                    stops_map_t const& stops,
                    route_map_t const& routes,
                    trip_data const& trips,
                    source_idx_t const src);

}  // namespace nigiri::loader::gtfs
