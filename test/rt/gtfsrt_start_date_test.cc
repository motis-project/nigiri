#include "gtest/gtest.h"

#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/load.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/gtfsrt_resolve_run.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/timetable.h"

#include "./util.h"

using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::test;
using namespace date;
using namespace std::chrono_literals;

namespace {

// Los Angeles is UTC-7 in May: the UTC date is ahead of the local one from
// 17:00 local time on. No two trips run at the same clock time, the loader
// would merge them.
mem_dir test_files() {
  return mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
LA,LA,https://example.com,America/Los_Angeles

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
A,A,34.00,-118.00
B,B,34.01,-118.01

# routes.txt
agency_id,route_id,route_short_name,route_long_name,route_type
LA,R,R,,3

# trips.txt
route_id,service_id,trip_id
R,DAILY,EVENING
R,DAILY,AFTER_MIDNIGHT
R,DAILY,LATE_SERVICE
R,FRIDAY,FRIDAYS

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
EVENING,19:30:00,19:30:00,A,1
EVENING,20:00:00,20:00:00,B,2
AFTER_MIDNIGHT,00:30:00,00:30:00,A,1
AFTER_MIDNIGHT,01:00:00,01:00:00,B,2
LATE_SERVICE,24:40:00,24:40:00,A,1
LATE_SERVICE,25:10:00,25:10:00,B,2
FRIDAYS,19:40:00,19:40:00,A,1
FRIDAYS,20:10:00,20:10:00,B,2

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
DAILY,1,1,1,1,1,1,1,20190501,20190510
FRIDAY,0,0,0,0,1,0,0,20190501,20190510
)");
}

using service_dates = std::vector<std::string>;

struct feed {
  std::string trip_id_;
  date::sys_seconds feed_time_;
  std::optional<date::sys_seconds> predicted_departure_{};
};

// Applies one trip update without start_date and returns the service dates of
// the instances of the trip that have real-time data afterwards.
service_dates updated_days(feed const& f) {
  auto const tt =
      loader::load(test_files(), {2019_y / April / 28, 2019_y / May / 12});
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2019_y / May / 3});

  auto msg = transit_realtime::FeedMessage{};
  msg.mutable_header()->set_gtfs_realtime_version("2.0");
  msg.mutable_header()->set_timestamp(to_unix(f.feed_time_));

  auto* const entity = msg.add_entity();
  entity->set_id("1");
  auto* const tu = entity->mutable_trip_update();
  tu->mutable_trip()->set_trip_id(f.trip_id_);
  auto* const stu = tu->add_stop_time_update();
  stu->set_stop_sequence(1U);
  if (f.predicted_departure_.has_value()) {
    stu->mutable_departure()->set_time(
        static_cast<std::int64_t>(to_unix(*f.predicted_departure_)));
  } else {
    stu->mutable_departure()->set_delay(60);
  }

  rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg);

  auto updated = service_dates{};
  for (auto const* const service_date :
       {"20190501", "20190502", "20190503", "20190504", "20190505"}) {
    auto td = transit_realtime::TripDescriptor{};
    td.set_trip_id(f.trip_id_);
    td.set_start_date(service_date);
    auto const [r, trip] = rt::gtfsrt_resolve_run(
        date::sys_days{2019_y / May / 3}, tt, &rtt, source_idx_t{0}, td);
    if (r.valid() && r.is_rt()) {
      updated.emplace_back(service_date);
    }
  }
  return updated;
}

constexpr auto const kMay1 = date::sys_days{2019_y / May / 1};

}  // namespace

// 2019-05-03 19:00 in Los Angeles is 2019-05-04 02:00 UTC.
TEST(rt, gtfsrt_no_start_date_evening_west_of_utc) {
  EXPECT_EQ((service_dates{"20190503"}),
            updated_days(
                {"EVENING", kMay1 + 3_days + 2h, kMay1 + 3_days + 2h + 31min}));
}

// Without a predicted time the day stays the UTC date of the feed.
TEST(rt, gtfsrt_no_start_date_delay_only_keeps_the_utc_date) {
  EXPECT_EQ((service_dates{"20190504"}),
            updated_days({"EVENING", kMay1 + 3_days + 2h}));
}

// Predicted for 00:30 local on May 4, published at 23:00 local on May 3.
TEST(rt, gtfsrt_no_start_date_trip_after_the_next_midnight) {
  EXPECT_EQ((service_dates{"20190504"}),
            updated_days({"AFTER_MIDNIGHT", kMay1 + 3_days + 6h,
                          kMay1 + 3_days + 7h + 30min}));
}

// 24:40 of service day May 3 is May 4 00:40 local, 07:40 UTC.
TEST(rt, gtfsrt_no_start_date_stop_times_beyond_24h) {
  EXPECT_EQ((service_dates{"20190503"}),
            updated_days({"LATE_SERVICE", kMay1 + 3_days + 7h + 35min,
                          kMay1 + 3_days + 7h + 40min}));
}

// Delayed by three hours, past local midnight: still the instance of May 3.
TEST(rt, gtfsrt_no_start_date_long_delay) {
  EXPECT_EQ((service_dates{"20190503"}),
            updated_days(
                {"EVENING", kMay1 + 3_days + 5h, kMay1 + 3_days + 5h + 30min}));
}

// A Friday trip, reported on Sunday: no instance is near, nothing is updated.
TEST(rt, gtfsrt_no_start_date_no_instance_nearby) {
  EXPECT_EQ((service_dates{}), updated_days({"FRIDAYS", kMay1 + 5_days + 2h,
                                             kMay1 + 5_days + 2h + 40min}));
}

// The vehicle is seen at the last stop at 19:45 local on May 3.
TEST(rt, gtfsrt_no_start_date_vehicle_position) {
  auto const tt =
      loader::load(test_files(), {2019_y / April / 28, 2019_y / May / 12});
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2019_y / May / 3});
  auto const seen = kMay1 + 3_days + 2h + 45min;

  auto msg = transit_realtime::FeedMessage{};
  msg.mutable_header()->set_gtfs_realtime_version("2.0");
  msg.mutable_header()->set_timestamp(to_unix(seen));
  auto* const entity = msg.add_entity();
  entity->set_id("1");
  auto* const vp = entity->mutable_vehicle();
  vp->mutable_trip()->set_trip_id("EVENING");
  vp->mutable_position()->set_latitude(34.01F);
  vp->mutable_position()->set_longitude(-118.01F);
  vp->set_timestamp(to_unix(seen));

  rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg, true);

  auto td = transit_realtime::TripDescriptor{};
  td.set_trip_id("EVENING");
  td.set_start_date("20190503");
  auto const [r, trip] = rt::gtfsrt_resolve_run(
      date::sys_days{2019_y / May / 3}, tt, &rtt, source_idx_t{0}, td);
  ASSERT_TRUE(r.valid());
  EXPECT_TRUE(r.is_rt());
}
