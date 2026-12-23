#include "nigiri/rt/gtfsrt_alert.h"
#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/load.h"
#include "gtest/gtest.h"

#include "nigiri/loader/gtfs/files.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_alert.h"
#include "nigiri/rt/gtfsrt_resolve_run.h"
#include "nigiri/rt/gtfsrt_update.h"

#include "nigiri/rt/util.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

#include "./util.h"

using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::loader::gtfs;
using namespace nigiri::rt;
using namespace date;
using namespace std::chrono_literals;
using namespace std::string_literals;
using namespace std::string_view_literals;

namespace {

mem_dir test_files() {
  return mem_dir::read(R"(
     "(
# agency.txt
agency_name,agency_url,agency_timezone,agency_lang,agency_phone,agency_fare_url,agency_id
"grt",https://grt.ca,America/New_York,en,519-585-7555,http://www.grt.ca/en/fares/FarePrices.asp,grt

# stops.txt
stop_id,stop_code,stop_name,stop_desc,stop_lat,stop_lon,zone_id,stop_url,location_type,parent_station,wheelchair_boarding,platform_code
2351,2351,Block Line Station,,  43.422095, -80.462740,,
1033,1033,Block Line / Hanover,,  43.419023, -80.466600,,,0,,1,
2086,2086,Block Line / Kingswood,,  43.417796, -80.473666,,,0,,1,
2885,2885,Block Line / Strasburg,,  43.415733, -80.480340,,,0,,1,
2888,2888,Block Line / Laurentian,,  43.412766, -80.491494,,,0,,1,
3189,3189,Block Line / Westmount,,  43.411515, -80.498966,,,0,,1,
3895,3895,Fischer-Hallman / Westmount,,  43.406717, -80.500091,,,0,,1,
3893,3893,Fischer-Hallman / Activa,,  43.414221, -80.508534,,,0,,1,
2969,2969,Fischer-Hallman / Ottawa,,  43.416570, -80.510880,,,0,,1,
2971,2971,Fischer-Hallman / Mcgarry,,  43.423420, -80.518818,,,0,,1,
2986,2986,Fischer-Hallman / Queens,,  43.428585, -80.523337,,,0,,1,
3891,3891,Fischer-Hallman / Highland,,  43.431587, -80.525376,,,0,,1,
3143,3143,Fischer-Hallman / Victoria,,  43.436843, -80.529202,,,0,,1,
3144,3144,Fischer-Hallman / Stoke,,  43.439462, -80.535435,,,0,,1,
3146,3146,Fischer-Hallman / University Ave.,,  43.444402, -80.545691,,,0,,1,
1992,1992,Fischer-Hallman / Thorndale,,  43.448678, -80.550034,,,0,,1,
1972,1972,Fischer-Hallman / Erb,,  43.452906, -80.553686,,,0,,1,
3465,3465,Fischer-Hallman / Keats Way,,  43.458370, -80.557824,,,0,,1,
3890,3890,Fischer-Hallman / Columbia,,  43.467368, -80.565646,,,0,,1,
1117,1117,Columbia / U.W. - Columbia Lake Village,,  43.469091, -80.561788,,,0,,1,
3899,3899,Columbia / University Of Waterloo,,  43.474462, -80.546591,,,0,,1,
1223,1223,University Of Waterloo Station,,  43.474023, -80.540433,,
3887,3887,Phillip / Columbia,,  43.476409, -80.539399,,,0,,1,
2524,2524,Columbia / Hazel,,  43.480027, -80.531130,,,0,,1,
4073,4073,King / Columbia,,  43.482448, -80.526106,,,0,,1,
1916,1916,King / Weber,,  43.484988, -80.526677,,,0,,1,
1918,1918,King / Manulife,,  43.491207, -80.528026,,,0,,1,
1127,1127,Conestoga Station,,  43.498036, -80.528999,,
9001,9001,Northfield / Bridge,,  43.505000, -80.530000,,,0,,1,
9002,9002,Bridge / Lancaster,,  43.510000, -80.531000,,,0,,1,

# calendar_dates.txt
service_id,date,exception_type
201-Weekday-66-23SUMM-1111100,20230703,1
201-Weekday-66-23SUMM-1111100,20230704,1
201-Weekday-66-23SUMM-1111100,20230705,1
201-Weekday-66-23SUMM-1111100,20230706,1
201-Weekday-66-23SUMM-1111100,20230707,1
201-Weekday-66-23SUMM-1111100,20230710,1
201-Weekday-66-23SUMM-1111100,20230711,1
201-Weekday-66-23SUMM-1111100,20230712,1
201-Weekday-66-23SUMM-1111100,20230713,1
201-Weekday-66-23SUMM-1111100,20230714,1
201-Weekday-66-23SUMM-1111100,20230717,1
201-Weekday-66-23SUMM-1111100,20230718,1
201-Weekday-66-23SUMM-1111100,20230719,1
201-Weekday-66-23SUMM-1111100,20230720,1
201-Weekday-66-23SUMM-1111100,20230721,1
201-Weekday-66-23SUMM-1111100,20230724,1
201-Weekday-66-23SUMM-1111100,20230725,1
201-Weekday-66-23SUMM-1111100,20230726,1
201-Weekday-66-23SUMM-1111100,20230727,1
201-Weekday-66-23SUMM-1111100,20230728,1
201-Weekday-66-23SUMM-1111100,20230731,1
201-Weekday-66-23SUMM-1111100,20230801,1
201-Weekday-66-23SUMM-1111100,20230802,1
201-Weekday-66-23SUMM-1111100,20230803,1
201-Weekday-66-23SUMM-1111100,20230804,1
201-Weekday-66-23SUMM-1111100,20230808,1
201-Weekday-66-23SUMM-1111100,20230809,1
201-Weekday-66-23SUMM-1111100,20230810,1
201-Weekday-66-23SUMM-1111100,20230811,1
201-Weekday-66-23SUMM-1111100,20230814,1
201-Weekday-66-23SUMM-1111100,20230815,1
201-Weekday-66-23SUMM-1111100,20230816,1
201-Weekday-66-23SUMM-1111100,20230817,1
201-Weekday-66-23SUMM-1111100,20230818,1
201-Weekday-66-23SUMM-1111100,20230821,1
201-Weekday-66-23SUMM-1111100,20230822,1
201-Weekday-66-23SUMM-1111100,20230823,1
201-Weekday-66-23SUMM-1111100,20230824,1
201-Weekday-66-23SUMM-1111100,20230825,1
201-Weekday-66-23SUMM-1111100,20230828,1
201-Weekday-66-23SUMM-1111100,20230829,1
201-Weekday-66-23SUMM-1111100,20230830,1
201-Weekday-66-23SUMM-1111100,20230831,1
201-Weekday-66-23SUMM-1111100,20230901,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
201,grt,iXpress Fischer-Hallman,,3,https://www.grt.ca/en/schedules-maps/schedules.aspx

# trips.txt
route_id,service_id,trip_id,trip_headsign,direction_id,block_id,shape_id,wheelchair_accessible,bikes_allowed
201,201-Weekday-66-23SUMM-1111100,3248651,Conestoga Station,0,340341,2010025,1,1
201,201-Weekday-66-23SUMM-1111100,B,Bridge / Lancaster,0,340341,2010025,1,1

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
3248651,05:15:00,05:15:00,2351,1,0,0
3248651,05:16:00,05:16:00,1033,2,0,0
3248651,05:18:00,05:18:00,2086,3,0,0
3248651,05:19:00,05:19:00,2885,4,0,0
3248651,05:21:00,05:21:00,2888,5,0,0
3248651,05:22:00,05:22:00,3189,6,0,0
3248651,05:24:00,05:24:00,3895,7,0,0
3248651,05:26:00,05:26:00,3893,8,0,0
3248651,05:27:00,05:27:00,2969,9,0,0
3248651,05:29:00,05:29:00,2971,10,0,0
3248651,05:31:00,05:31:00,2986,11,0,0
3248651,05:32:00,05:32:00,3891,12,0,0
3248651,05:33:00,05:33:00,3143,13,0,0
3248651,05:35:00,05:35:00,3144,14,0,0
3248651,05:37:00,05:37:00,3146,15,0,0
3248651,05:38:00,05:38:00,1992,16,0,0
3248651,05:39:00,05:39:00,1972,17,0,0
3248651,05:40:00,05:40:00,3465,18,0,0
3248651,05:42:00,05:42:00,3890,19,0,0
3248651,05:43:00,05:43:00,1117,20,0,0
3248651,05:46:00,05:46:00,3899,21,0,0
3248651,05:47:00,05:49:00,1223,22,0,0
3248651,05:50:00,05:50:00,3887,23,0,0
3248651,05:53:00,05:53:00,2524,24,0,0
3248651,05:54:00,05:54:00,4073,25,0,0
3248651,05:55:00,05:55:00,1916,26,0,0
3248651,05:56:00,05:56:00,1918,27,0,0
3248651,05:58:00,05:58:00,1127,28,1,0
B,06:00:00,06:00:00,1127,1,0,0
B,06:05:00,06:05:00,9001,2,0,0
B,06:10:00,06:10:00,9002,3,0,0
)");
}

unixtime_t ut(std::uint64_t const s) {
  return unixtime_t{std::chrono::duration_cast<unixtime_t::duration>(
      std::chrono::seconds{s})};
}

// The run of the fixture's trip on a given day.
run run_on(timetable const& tt, date::sys_days const d) {
  auto td = transit_realtime::TripDescriptor{};
  *td.mutable_trip_id() = "3248651";
  return rt::gtfsrt_resolve_run(d, tt, nullptr, source_idx_t{0}, td).first;
}

std::size_t alerts_for(rt_timetable const& rtt,
                       timetable const& tt,
                       run r,
                       std::optional<stop_idx_t> const stop = std::nullopt) {
  if (stop) {
    r.stop_range_ = {*stop, static_cast<stop_idx_t>(*stop + 1U)};
  }
  return rtt.alerts_.get_alerts(tt, rtt, r, alert_stop_match::kStopMatch)
      .size();
}

}  // namespace

TEST(rt, gtfs_rt_alert_agency) {
  // Load static timetable.
  auto const today = date::sys_days{2023_y / August / 9};
  auto const tt = loader::load(test_files(), {today, 2023_y / August / 12});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2023_y / August / 10});
  auto stats = statistics{.total_entities_ = 0, .feed_timestamp_ = {}};

  auto a = transit_realtime::Alert{};
  auto ae = a.add_informed_entity();
  ae->set_agency_id("grt");

  // All three periods are given: the more precise communication_period and
  // impact_period must be used, the legacy active_period must be ignored.
  auto* active = a.add_active_period();
  active->set_start(1691650800);  // 2023-08-10T07:00Z
  active->set_end(1691654400);  // 2023-08-10T08:00Z
  auto* comm = a.add_communication_period();
  comm->set_start(1691654400);  // 2023-08-10T08:00Z
  comm->set_end(1691658000);  // 2023-08-10T09:00Z
  auto* impact = a.add_impact_period();
  impact->set_start(1691658000);  // 2023-08-10T09:00Z
  impact->set_end(1691661600);  // 2023-08-10T10:00Z

  // weird
  handle_alert(today, tt, rtt, source_idx_t{1}, "tag", a, stats);
  EXPECT_EQ(0U, values_of(rtt.alerts_.agency_, provider_idx_t{0}).size());

  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", a, stats);
  EXPECT_EQ(1U, values_of(rtt.alerts_.agency_, provider_idx_t{0}).size());

  auto const idx = alert_idx_t{0};
  ASSERT_EQ(1, rtt.alerts_.communication_period_[idx].size());
  ASSERT_EQ(1, rtt.alerts_.impact_period_[idx].size());
  EXPECT_EQ((interval<unixtime_t>{ut(1691654400), ut(1691658000)}),
            rtt.alerts_.communication_period_[idx][0]);
  EXPECT_EQ((interval<unixtime_t>{ut(1691658000), ut(1691661600)}),
            rtt.alerts_.impact_period_[idx][0]);

  // The impact period gates the alert, whatever the selector was: the run of
  // the 10th (09:15-09:58Z) overlaps it, the run of the 11th does not.
  EXPECT_EQ(1, alerts_for(rtt, tt, run_on(tt, 2023_y / August / 10)));
  EXPECT_EQ(0, alerts_for(rtt, tt, run_on(tt, 2023_y / August / 11)));
}

TEST(rt, gtfs_rt_alert_active_period_fallback) {
  // Load static timetable.
  auto const today = date::sys_days{2023_y / August / 9};
  auto const tt = loader::load(test_files(), {today, 2023_y / August / 12});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2023_y / August / 10});
  auto stats = statistics{.total_entities_ = 0, .feed_timestamp_ = {}};

  auto a = transit_realtime::Alert{};
  a.add_informed_entity()->set_agency_id("grt");

  // Only the legacy active_period is given (no communication/impact period):
  // it must still be supported and used as fallback for both periods.
  auto* active = a.add_active_period();
  active->set_start(600);
  active->set_end(1200);

  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", a, stats);
  EXPECT_EQ(1U, values_of(rtt.alerts_.agency_, provider_idx_t{0}).size());

  auto const idx = alert_idx_t{0};
  ASSERT_EQ(1, rtt.alerts_.communication_period_[idx].size());
  ASSERT_EQ(1, rtt.alerts_.impact_period_[idx].size());
  EXPECT_EQ((interval<unixtime_t>{ut(600), ut(1200)}),
            rtt.alerts_.communication_period_[idx][0]);
  EXPECT_EQ((interval<unixtime_t>{ut(600), ut(1200)}),
            rtt.alerts_.impact_period_[idx][0]);
}

TEST(rt, gtfs_rt_alert_trip_without_start_date) {
  auto const today = date::sys_days{2023_y / August / 9};
  auto const tt = loader::load(test_files(), {today, 2023_y / September / 1});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, today);
  auto stats = statistics{.total_entities_ = 0, .feed_timestamp_ = {}};

  // Alert on a trip_id without start_date: applies to every run of the trip
  // within the impact period, not only to the run on the feed day.
  auto a = transit_realtime::Alert{};
  a.add_informed_entity()->mutable_trip()->set_trip_id("3248651");
  auto* active = a.add_active_period();
  active->set_start(1690848000);  // 2023-08-01T00:00Z
  active->set_end(1692144000);  // 2023-08-16T00:00Z

  // A second, separate period: the alert applies during all of its periods.
  auto* second = a.add_active_period();
  second->set_start(1692576000);  // 2023-08-21T00:00Z
  second->set_end(1693008000);  // 2023-08-26T00:00Z

  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", a, stats);

  // The trip is not modified: no realtime transport must be created for it.
  auto const t = trip_idx_t{0};
  EXPECT_EQ(0, rtt.alerts_.rt_transport_.size());
  ASSERT_EQ(1U, values_of(rtt.alerts_.trip_, t).size());

  auto const alerts_on = [&](date::year_month_day const d) {
    return alerts_for(rtt, tt, run_on(tt, d));
  };

  // 2023-08-11, two days after the feed day, inside the first period.
  EXPECT_EQ(1, alerts_on(2023_y / August / 11));

  // 2023-08-17, in the gap between the two periods.
  EXPECT_EQ(0, alerts_on(2023_y / August / 17));

  // 2023-08-23, inside the second period.
  EXPECT_EQ(1, alerts_on(2023_y / August / 23));

  // A second alert on the same trip, with a period that has no end: it must
  // not look like it was over in 1970.
  auto b = transit_realtime::Alert{};
  b.add_informed_entity()->mutable_trip()->set_trip_id("3248651");
  b.add_active_period()->set_start(1690848000);  // 2023-08-01T00:00Z

  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", b, stats);

  auto const open_ended = alert_idx_t{1};
  ASSERT_EQ(2U, values_of(rtt.alerts_.trip_, t).size());
  ASSERT_EQ(1, rtt.alerts_.impact_period_[open_ended].size());
  EXPECT_EQ(unixtime_t::max(), rtt.alerts_.impact_period_[open_ended][0].to_);

  // 2023-08-17 is in the gap of the first alert, the open ended one applies.
  EXPECT_EQ(1, alerts_on(2023_y / August / 17));

  // Block 340341: 3248651 continues from its last stop (27) as B, 06:00-06:10
  // local. A leg over both trips gets the alerts of both trips, each checked
  // against its own part of the run: alert 3 (3248651 while B runs) matches
  // neither.
  auto c = transit_realtime::Alert{};
  c.add_informed_entity()->mutable_trip()->set_trip_id("B");
  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", c, stats);
  auto d = transit_realtime::Alert{};
  d.add_informed_entity()->mutable_trip()->set_trip_id("3248651");
  auto* while_b = d.add_active_period();
  while_b->set_start(1692266700);  // 2023-08-17T10:05Z
  while_b->set_end(1692267000);  // 2023-08-17T10:10Z
  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", d, stats);

  // handle_alert only appends: trip_ now holds trip 0 (a, b), B (c), trip 0
  // (d). gtfsrt_update_msg sorts once per message, called directly the test
  // has to sort before looking alerts up.
  rtt.alerts_.sort();

  // Sorted by trip, then by stop and alert: trip 0 has a (0), b (1) and d (3)
  // (none names a stop), c (2) is on B.
  auto const on_t = values_of(rtt.alerts_.trip_, t);
  ASSERT_EQ(3U, on_t.size());
  EXPECT_EQ(alert_idx_t{0}, on_t[0].alert_);
  EXPECT_EQ(alert_idx_t{1}, on_t[1].alert_);
  EXPECT_EQ(alert_idx_t{3}, on_t[2].alert_);

  auto both = run_on(tt, 2023_y / August / 17);
  both.stop_range_.to_ = stop_idx_t{30U};
  auto const on_both =
      rtt.alerts_.get_alerts(tt, rtt, both, alert_stop_match::kStopMatch);
  EXPECT_EQ(1, alerts_on(2023_y / August / 17));
  EXPECT_EQ(2U, on_both.size());
  EXPECT_TRUE(on_both.contains(alert_idx_t{2}));
}

TEST(rt, gtfs_rt_alert_trip_with_start_date) {
  auto const today = date::sys_days{2023_y / August / 9};
  auto const tt = loader::load(test_files(), {today, 2023_y / September / 1});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, today);
  auto stats = statistics{.total_entities_ = 0, .feed_timestamp_ = {}};

  // Alert on a trip_id with a start_date: it names one run of the trip.
  auto a = transit_realtime::Alert{};
  auto* td = a.add_informed_entity()->mutable_trip();
  td->set_trip_id("3248651");
  td->set_start_date("20230810");

  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", a, stats);

  // Naming a run must not copy it into the realtime timetable.
  auto const t = trip_idx_t{0};
  EXPECT_EQ(0, rtt.alerts_.rt_transport_.size());
  ASSERT_EQ(1U, values_of(rtt.alerts_.trip_, t).size());

  // The run of 2023-08-10 has the alert, the one of 2023-08-11 does not.
  EXPECT_EQ(1, alerts_for(rtt, tt, run_on(tt, 2023_y / August / 10)));
  EXPECT_EQ(0, alerts_for(rtt, tt, run_on(tt, 2023_y / August / 11)));
}

TEST(rt, gtfs_rt_alert_route_type) {
  auto const today = date::sys_days{2023_y / August / 9};
  auto const tt = loader::load(test_files(), {today, 2023_y / August / 12});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, today);
  auto stats = statistics{.total_entities_ = 0, .feed_timestamp_ = {}};

  auto const src = source_idx_t{0};
  auto const handle = [&](transit_realtime::Alert const& a) {
    handle_alert(today, tt, rtt, src, "tag", a, stats);
  };

  // The route of the test feed has route_type 0.
  auto matching = transit_realtime::Alert{};
  matching.add_informed_entity()->set_route_type(0);
  handle(matching);

  // Another route type: the trip must not pick this one up.
  auto other = transit_realtime::Alert{};
  other.add_informed_entity()->set_route_type(3);
  handle(other);

  // Same route type, narrowed to one stop.
  auto at_stop = transit_realtime::Alert{};
  auto* sel = at_stop.add_informed_entity();
  sel->set_route_type(0);
  *sel->mutable_stop_id() = "2351";
  handle(at_stop);

  // handle_alert only appends: route_type_ holds route types 0, 3, 0.
  // gtfsrt_update_msg sorts once per message, called directly the test has to
  // sort before looking alerts up.
  rtt.alerts_.sort();

  using route_type_key = pair<source_idx_t, route_type_t>;
  ASSERT_EQ(2U, values_of(rtt.alerts_.route_type_,
                          route_type_key{src, route_type_t{0}})
                    .size());
  ASSERT_EQ(1U, values_of(rtt.alerts_.route_type_,
                          route_type_key{src, route_type_t{3}})
                    .size());

  auto const r = run_on(tt, 2023_y / August / 10);

  // For the leg: only the alert that named no stop.
  EXPECT_EQ(1, alerts_for(rtt, tt, r));

  // For a stop: only the alert that named it. 2351 is the first stop of the
  // run, 1033 the second.
  EXPECT_EQ(1, alerts_for(rtt, tt, r, stop_idx_t{0}));
  EXPECT_EQ(0, alerts_for(rtt, tt, r, stop_idx_t{1}));
}

TEST(rt, gtfs_rt_alert_bad_trip_descriptor) {
  auto const today = date::sys_days{2023_y / August / 9};
  auto const tt = loader::load(test_files(), {today, 2023_y / September / 1});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, today);

  // Route-based descriptor without direction_id, start_date and start_time:
  // an error per the spec.
  auto const bad_trip = [](transit_realtime::Alert* a) {
    a->add_informed_entity()->mutable_trip()->set_route_id("201");
  };
  auto const good_trip = [](transit_realtime::Alert* a) {
    a->add_informed_entity()->mutable_trip()->set_trip_id("3248651");
  };

  auto msg = transit_realtime::FeedMessage{};
  msg.mutable_header()->set_gtfs_realtime_version("2.0");
  msg.mutable_header()->set_timestamp(1691539200);  // 2023-08-09T00:00Z

  // Entity 1: only a bad selector. Discarded.
  auto* e1 = msg.add_entity();
  e1->set_id("1");
  bad_trip(e1->mutable_alert());

  // Entity 2: a good selector recorded first, then a bad one. The bad one
  // must not abort the alert after the good one was recorded.
  auto* e2 = msg.add_entity();
  e2->set_id("2");
  good_trip(e2->mutable_alert());
  bad_trip(e2->mutable_alert());

  // Entity 3: comes after the errors and must still be applied.
  auto* e3 = msg.add_entity();
  e3->set_id("3");
  good_trip(e3->mutable_alert());

  auto const stats = gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg);

  EXPECT_EQ(3, stats.total_alerts_);
  EXPECT_EQ(2, stats.alert_trip_not_found_);

  // Alerts from entities 2 and 3 exist, nothing dangling from entity 1.
  ASSERT_EQ(2, rtt.alerts_.communication_period_.size());
  auto const by_trip = values_of(rtt.alerts_.trip_, trip_idx_t{0});
  ASSERT_EQ(2U, by_trip.size());
  EXPECT_EQ(alert_idx_t{0}, by_trip[0].alert_);
  EXPECT_EQ(alert_idx_t{1}, by_trip[1].alert_);
}

TEST(rt, gtfs_rt_alert_untagged_first) {
  auto const today = date::sys_days{2023_y / August / 9};
  auto const tt = loader::load(test_files(), {today, 2023_y / August / 12});
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2023_y / August / 10});
  auto stats = statistics{.total_entities_ = 0, .feed_timestamp_ = {}};

  auto a = transit_realtime::Alert{};
  a.add_informed_entity()->set_agency_id("grt");

  auto* de = a.mutable_header_text()->add_translation();
  de->set_text("Hallo");
  de->set_language("de");
  a.mutable_header_text()->add_translation()->set_text("Hello");
  auto* fr = a.mutable_header_text()->add_translation();
  fr->set_text("Bonjour");
  fr->set_language("fr");

  auto* de_img = a.mutable_image()->add_localized_image();
  de_img->set_url("https://example.org/de.png");
  de_img->set_media_type("image/png");
  de_img->set_language("de");
  auto* img = a.mutable_image()->add_localized_image();
  img->set_url("https://example.org/default.png");
  img->set_media_type("image/png");

  handle_alert(today, tt, rtt, source_idx_t{0}, "tag", a, stats);

  auto const& al = rtt.alerts_;
  auto const get = [&](alert_str_idx_t const x) {
    return std::string{al.strings_.try_get(x).value_or("-")};
  };
  auto const idx = alert_idx_t{0};

  auto const header = al.header_text_[idx];
  ASSERT_EQ(3U, header.size());
  EXPECT_EQ(alert_str_idx_t::invalid(), header[0].language_);
  EXPECT_EQ("Hello", get(header[0].text_));
  EXPECT_EQ("Hallo", get(header[1].text_));
  EXPECT_EQ("Bonjour", get(header[2].text_));

  auto const image = al.image_[idx];
  ASSERT_EQ(2U, image.size());
  EXPECT_EQ(alert_str_idx_t::invalid(), image[0].language_);
  EXPECT_EQ("https://example.org/default.png", get(image[0].url_));
  EXPECT_EQ("https://example.org/de.png", get(image[1].url_));
}
