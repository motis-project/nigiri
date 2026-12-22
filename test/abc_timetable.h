#pragma once

#include <chrono>

#include "date/date.h"

#include "nigiri/loader/dir.h"
#include "nigiri/common/interval.h"

// Stops A (0000001), B (0000002), C (0000003).
// All trips belong to service day Monday, 2020-03-30 only: the day after the
// switch to summer time, so local time (Europe/Berlin) is UTC+2 and GTFS times
// count from local midnight. Trips departing at 24:00 or later run on
// 2020-03-31: the GTFS loader keeps only trips running within the loaded
// period, so full_period() includes 2020-03-31.
//
// Each line is one template trip plus a frequencies.txt entry with
// exact_times=1. end_time is exclusive: one headway after the last departure.
//
// Display names are the route short names ("RE 1337", "RE 7331"), trip ids
// are the train numbers ("1337", "7331"). The default transfer time of 2 min
// applies at every stop.
namespace nigiri::test_data::abc_timetable {

constexpr interval<std::chrono::sys_days> full_period() {
  using namespace date;
  constexpr auto const from = (2020_y / March / 28).operator sys_days();
  constexpr auto const to = (2020_y / April / 1).operator sys_days();
  return {from, to};
}

// RE 1337: A 02:30 -> B 03:30 local (00:30 -> 01:30 UTC), every 30 min,
//          49 trips, last departure 26:30 (2020-03-31 00:30 UTC).
// RE 7331: B 02:30 -> A 03:30 local (00:30 -> 01:30 UTC), every 15 min,
//          93 trips, last departure 25:30 (2020-03-30 23:30 UTC).
inline loader::mem_dir files_simple() {
  return loader::mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn AG,https://bahn.de/,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
MO,20200330,1

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
0000001,A,54.798343,32.034466
0000002,B,55.197393,34.317551
0000003,C,56.376671,36.579810

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
1337,DB,RE 1337,,106
7331,DB,RE 7331,,106

# trips.txt
route_id,service_id,trip_id
1337,MO,1337
7331,MO,7331

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
1337,02:30:00,02:30:00,0000001,0
1337,03:30:00,03:30:00,0000002,1
7331,02:30:00,02:30:00,0000002,0
7331,03:30:00,03:30:00,0000001,1

# frequencies.txt
trip_id,start_time,end_time,headway_secs,exact_times
1337,02:30:00,27:00:00,1800,1
7331,02:30:00,25:45:00,900,1
)");
}

// Same as files_simple(), but RE 7331 runs B -> C instead of B -> A:
// RE 1337: A 02:30 -> B 03:30 local, every 30 min, 49 trips.
// RE 7331: B 02:30 -> C 03:30 local, every 15 min, 93 trips.
// A -> C needs one transfer at B.
inline loader::mem_dir files_abc() {
  return loader::mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn AG,https://bahn.de/,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
MO,20200330,1

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
0000001,A,54.798343,32.034466
0000002,B,55.197393,34.317551
0000003,C,56.376671,36.579810

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
1337,DB,RE 1337,,106
7331,DB,RE 7331,,106

# trips.txt
route_id,service_id,trip_id
1337,MO,1337
7331,MO,7331

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
1337,02:30:00,02:30:00,0000001,0
1337,03:30:00,03:30:00,0000002,1
7331,02:30:00,02:30:00,0000002,0
7331,03:30:00,03:30:00,0000003,1

# frequencies.txt
trip_id,start_time,end_time,headway_secs,exact_times
1337,02:30:00,27:00:00,1800,1
7331,02:30:00,25:45:00,900,1
)");
}

}  // namespace nigiri::test_data::abc_timetable
