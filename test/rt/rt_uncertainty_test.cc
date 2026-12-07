#include <limits>

#include "gtest/gtest.h"

#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/gpu/raptor.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/raptor_search.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/rt_timetable.h"

#include "../raptor_search.h"

using namespace date;
using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::loader::gtfs;
using namespace std::chrono_literals;

namespace {

constexpr auto kUseUncertainty = routing::transfer_time_settings{
    .use_arrival_uncertainty_ = true, .use_departure_uncertainty_ = true};

// T1 to T2 has one minute of slack after the transfer at B.
mem_dir test_files() {
  return mem_dir::read(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,0.0,1.0,,
B,B,,5.0,6.0,,
C,C,,10.0,11.0,,

# calendar_dates.txt
service_id,date,exception_type
S1,20190501,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
R1,DB,R1,,,3
R2,DB,R2,,,3
R3,DB,R3,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
R1,S1,T1,,
R2,S1,T2,,
R3,S1,T3,,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,A,1,0,0
T1,10:19:00,10:19:00,B,2,0,0
T2,10:22:00,10:22:00,B,1,0,0
T2,10:30:00,10:30:00,C,2,0,0
T3,10:01:00,10:01:00,A,1,0,0
T3,10:30:00,10:30:00,B,2,0,0
)");
}

transit_realtime::FeedMessage uncertainty_update_msg(
    std::int32_t const uncertainty_seconds,
    event_type const type = event_type::kArr) {
  auto const to_unix = [](auto&& x) {
    return std::chrono::time_point_cast<std::chrono::seconds>(x)
        .time_since_epoch()
        .count();
  };

  transit_realtime::FeedMessage msg;
  auto const hdr = msg.mutable_header();
  hdr->set_gtfs_realtime_version("2.0");
  hdr->set_incrementality(
      transit_realtime::FeedHeader_Incrementality_FULL_DATASET);
  hdr->set_timestamp(to_unix(date::sys_days{2019_y / May / 1} + 9h));

  auto const arrival = type == event_type::kArr;
  auto const e = msg.add_entity();
  e->set_id(arrival ? "1" : "2");
  e->set_is_deleted(false);

  auto const td = e->mutable_trip_update()->mutable_trip();
  td->set_trip_id(arrival ? "T1" : "T2");
  td->set_start_date("20190501");
  td->set_start_time(arrival ? "10:00:00" : "10:22:00");

  auto const stu = e->mutable_trip_update()->add_stop_time_update();
  stu->set_stop_sequence(arrival ? 2U : 1U);
  auto const event =
      arrival ? stu->mutable_arrival() : stu->mutable_departure();
  event->set_delay(0);
  event->set_uncertainty(uncertainty_seconds);

  return msg;
}

struct uncertainty_test {
  uncertainty_test() {
    tt = std::make_unique<timetable>(loader::load(
        test_files(), {2019_y / March / 25, 2019_y / November / 1}));
    rtt = rt::create_rt_timetable(*tt, date::sys_days{2019_y / May / 1});
  }

  void apply_update(transit_realtime::FeedMessage const& msg) {
    auto const stats =
        rt::gtfsrt_update_msg(*tt, rtt, source_idx_t{0}, "tag", msg);
    EXPECT_EQ(stats.total_entities_success_, msg.entity_size());
    rtt.update_lbs(*tt);
  }

  void apply_update(std::int32_t const seconds,
                    event_type const type = event_type::kArr) {
    apply_update(uncertainty_update_msg(seconds, type));
  }

  location_idx_t location(char const* id) const {
    return tt->locations_.location_id_to_idx_.at({id, source_idx_t{0}});
  }

  routing::query make_query(
      char const* dest = "C",
      routing::transfer_time_settings const settings = kUseUncertainty) const {
    return routing::query{
        .start_time_ = interval<unixtime_t>{sys_days{2019_y / May / 1} + 7h,
                                            sys_days{2019_y / May / 1} + 9h},
        .start_match_mode_ = routing::location_match_mode::kEquivalent,
        .dest_match_mode_ = routing::location_match_mode::kEquivalent,
        .start_ = {{location("A"), 0_minutes, 0U}},
        .destination_ = {{location(dest), 0_minutes, 0U}},
        .max_transfers_ = 1,
        .min_connection_count_ = 1,
        .extend_interval_earlier_ = false,
        .extend_interval_later_ = false,
        .prf_idx_ = 0,
        .allowed_claszes_ = routing::all_clasz_allowed(),
        .transfer_time_settings_ = settings,
        .via_stops_ = {}};
  }

  auto search(routing::query q, direction const dir, bool const pong) {
    if (dir == direction::kBackward) {
      q.flip_dir();
    }
    if (pong) {
      return nigiri::test::search_pong(*tt, &rtt, std::move(q), dir);
    }
    auto s = routing::search_state{};
    auto a = routing::raptor_state{};
    return *routing::raptor_search(*tt, &rtt, s, a, std::move(q), dir)
                .journeys_;
  }

  void expect_connections(
      std::size_t const n,
      routing::transfer_time_settings const settings = kUseUncertainty) {
    for (auto const dir : {direction::kForward, direction::kBackward}) {
      for (auto const pong : {false, true}) {
        SCOPED_TRACE(
            fmt::format("dir={}, pong={}", dir == direction::kForward, pong));
        EXPECT_EQ(search(make_query("C", settings), dir, pong).size(), n);
      }
    }
  }

  std::unique_ptr<timetable> tt;
  rt_timetable rtt;
};

}  // namespace

TEST(rt, uncertainty_no_update_connects) {
  auto t = uncertainty_test{};
  t.expect_connections(1U);
}

TEST(rt, uncertainty_arrival_only_keeps_connection) {
  auto t = uncertainty_test{};
  t.apply_update(120);

  auto const loc_b = t.location("B");
  ASSERT_FALSE(t.rtt.location_rt_transports_[loc_b].empty());
  auto const rt_t = t.rtt.location_rt_transports_[loc_b].front();
  EXPECT_EQ(t.rtt.uncertainty(rt_t, 1U, event_type::kArr), 120);
  EXPECT_EQ(t.rtt.uncertainty(rt_t, 0U, event_type::kDep), 0);
  auto const fr = rt::frun::from_rt(*t.tt, &t.rtt, rt_t);
  EXPECT_EQ(fr[1].uncertainty(event_type::kArr), 120);
  EXPECT_EQ(fr[1].uncertainty(event_type::kDep), 0);
  EXPECT_EQ(fr[1].time(event_type::kArr),
            fr[1].scheduled_time(event_type::kArr));

  t.expect_connections(1U);
}

TEST(rt, uncertainty_combines_arrival_and_departure) {
  auto t = uncertainty_test{};
  auto msg = uncertainty_update_msg(120);
  auto const departure = uncertainty_update_msg(120, event_type::kDep);
  *msg.add_entity() = departure.entity(0);
  t.apply_update(msg);
  t.expect_connections(0U);
  t.expect_connections(1U, {.use_arrival_uncertainty_ = true});
  t.expect_connections(1U, {.use_departure_uncertainty_ = true});
  t.expect_connections(1U, {});
}

TEST(rt, uncertainty_options_apply_to_the_selected_event) {
  constexpr auto arrival_only = routing::transfer_time_settings{
      .use_arrival_uncertainty_ = true};
  constexpr auto departure_only = routing::transfer_time_settings{
      .use_departure_uncertainty_ = true};

  auto t = uncertainty_test{};
  t.apply_update(121);
  t.expect_connections(0U, arrival_only);
  t.expect_connections(1U, departure_only);

  t.apply_update(0);
  t.apply_update(120, event_type::kDep);
  t.expect_connections(1U, departure_only);
  t.apply_update(121, event_type::kDep);
  t.expect_connections(1U, arrival_only);
  t.expect_connections(0U, departure_only);

  auto const defaults = t.make_query("C", {});
  EXPECT_TRUE(routing::gpu::is_gpu_supported(defaults, &t.rtt));
  EXPECT_TRUE(routing::mcraptor_supported(defaults, &t.rtt));
}

TEST(rt, uncertainty_replaced_with_prediction) {
  auto t = uncertainty_test{};
  t.apply_update(121);
  auto const q = t.make_query();
  EXPECT_FALSE(routing::gpu::is_gpu_supported(q, &t.rtt));
  EXPECT_FALSE(routing::mcraptor_supported(q, &t.rtt));
  t.apply_update(120);
  t.expect_connections(1U);
  t.apply_update(121);

  auto msg = uncertainty_update_msg(0);
  auto const update =
      msg.mutable_entity(0)->mutable_trip_update()->mutable_stop_time_update(0);
  update->mutable_arrival()->clear_uncertainty();
  t.apply_update(msg);
  EXPECT_TRUE(routing::gpu::is_gpu_supported(q, &t.rtt));
  EXPECT_TRUE(routing::mcraptor_supported(q, &t.rtt));
  t.expect_connections(1U);

  t.apply_update(121);
  update->clear_arrival();
  update->set_schedule_relationship(
      transit_realtime::TripUpdate_StopTimeUpdate_ScheduleRelationship_NO_DATA);
  t.apply_update(msg);
  EXPECT_FALSE(t.rtt.has_uncertainty());
  t.expect_connections(1U);
}

TEST(rt, uncertainty_keeps_endpoint_times) {
  auto t = uncertainty_test{};
  t.apply_update(121);
  for (auto const pong : {false, true}) {
    for (auto const intermodal : {false, true}) {
      auto q = t.make_query("B");
      if (intermodal) {
        q.dest_match_mode_ = routing::location_match_mode::kIntermodal;
        q.destination_ = {{t.location("B"), 2_minutes, 0U}};
      }
      auto const journeys = t.search(std::move(q), direction::kForward, pong);
      ASSERT_FALSE(journeys.empty());
      EXPECT_EQ(
          journeys.els_.front().dest_time_,
          sys_days{2019_y / May / 1} + (intermodal ? 8h + 21min : 8h + 19min));
      EXPECT_EQ(journeys.els_.front().dest_time_,
                journeys.els_.front().legs_.back().arr_time_);
    }
  }
}

TEST(rt, uncertainty_used_in_reconstruction) {
  auto t = uncertainty_test{};
  t.apply_update(240);
  auto msg = uncertainty_update_msg(0);
  auto const trip = msg.mutable_entity(0)->mutable_trip_update();
  trip->mutable_trip()->set_trip_id("T3");
  trip->mutable_trip()->set_start_time("10:01:00");
  trip->mutable_stop_time_update(0)->mutable_arrival()->set_delay(-600);
  t.apply_update(msg);

  auto q = t.make_query();
  q.start_time_ = unixtime_t{sys_days{2019_y / May / 1} + 7h};
  auto const journeys = t.search(std::move(q), direction::kForward, false);
  ASSERT_EQ(journeys.size(), 1U);
  EXPECT_EQ(journeys.els_.front().legs_.front().dep_time_,
            sys_days{2019_y / May / 1} + 8h + 1min);
}

TEST(rt, uncertainty_outside_routing_horizon) {
  auto t = uncertainty_test{};
  t.apply_update(std::numeric_limits<std::int32_t>::max());
  t.expect_connections(0U);
}
