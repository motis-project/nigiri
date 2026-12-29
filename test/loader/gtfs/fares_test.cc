#include "gtest/gtest.h"

#include <ranges>

#include "utl/to_vec.h"

#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/load.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/gtfsrt_update.h"
#include "nigiri/rt/rt_timetable.h"

#include "../../raptor_search.h"
#include "../../routing/results_to_string.h"
#include "../../transfer_rules_util.h"

using namespace date;
using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::loader::gtfs;
using namespace std::chrono_literals;
using nigiri::test::n_virts;
using nigiri::test::raptor_search;

namespace {

constexpr auto const kBasicTimetable = R"(
# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
weekday,1,1,1,1,1,0,0,20220101,20221231
weekend,0,0,0,0,0,1,1,20220101,20221231
everyday,1,1,1,1,1,1,1,20220101,20221231

# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,0.0,1.0,,
B,B,,0.02,1.03,,
C,C,,0.04,1.05,,
D,D,,0.06,1.07,,
E,E,,0.08,1.09,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
line1,DB,Line 1,,,3
line2,DB,Line 2,,,3
line3,DB,Line 3,,,3
air,DB,Line 4,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
line1,everyday,T1,T1,
line2,everyday,T2,T2,
line3,everyday,T3,T3,
air,everyday,T4,T4,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,00:00:00,00:00:00,A,1,0,0
T1,00:30:00,00:30:00,B,2,0,0
T2,00:35:00,00:35:00,B,1,0,0
T2,01:00:00,01:00:00,C,2,0,0
T3,01:05:00,01:05:00,C,1,0,0
T3,02:00:00,02:00:00,D,2,0,0
T4,02:05:00,02:05:00,D,1,0,0
T4,02:30:00,02:30:00,E,2,0,0

# frequencies.txt
trip_id,start_time,end_time,headway_secs
T1,00:00:00,24:00:00,3600
T2,00:35:00,24:35:00,3600
T3,01:05:00,25:05:00,3600
T4,02:05:00,26:05:00,3600
)";

constexpr auto const kBasicFares = R"(
# timeframes.txt
timeframe_group_id,start_time,end_time,service_id
offpeak,00:00:00,05:00:00,weekday
peak,5:00:00,9:30:00,weekday
offpeak,9:30:00,15:00:00,weekday
peak,15:00:00,19:00:00,weekday
offpeak,19:00:00,24:00:00,weekday
offpeak,,,weekend

# rider_categories.txt
rider_category_id,rider_category_name,is_default_fare_category,eligibility_url
adult,Adult,1,
reduced,Students and seniors,0,

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
paper-card,Paper Card,1
app,App,4
)";

constexpr auto const kAreaSets = R"(
# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
HSL_ticket,HSL Ticket,1
HSL_card,HSL Card,2
HSL_app,HSL App,4
contactless,Contactless CEMV,3

# rider_categories.txt
rider_category_id,rider_category_name,is_default_fare_category,eligibility_url
adult,Adult,1,
seventy_plus,70+,,
student,Student,,
pensioner,Pensioner with Kela,,"https://www.hsl.fi/en/tickets-and-fares/discounted-travel#:~:text=Read%20more-,Pensioners%20(Kela),-If%20you%20receive"
reduced_mobility,Reduced Mobility,,https://www.hsl.fi/en/tickets-and-fares/discounted-travel/people-with-reduced-mobility
children,Children 7 to 17,,https://www.hsl.fi/en/tickets-and-fares/discounted-travel

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,rider_category_id,currency,amount
one_two_zone_single_ticket,One-Two-zone Ticket,HSL_ticket,,EUR,3.20
three_zone_single_ticket,Three Zone Ticket,HSL_ticket,,EUR,4.40
four_zone_single_ticket,Four Zone Ticket,HSL_ticket,,EUR,4.80
one_two_zone_single_ticket,One-Two-zone Ticket,HSL_card,,EUR,3.20
three_zone_single_ticket,Three Zone Ticket,HSL_card,,EUR,4.40
four_zone_single_ticket,Four Zone Ticket,HSL_card,,EUR,4.80
one_two_zone_single_ticket,One-Two-zone Ticket,HSL_app,,EUR,3.20
three_zone_single_ticket,Three Zone Ticket,HSL_app,,EUR,4.40
four_zone_single_ticket,Four Zone Ticket,HSL_app,,EUR,4.80
one_two_zone_single_ticket,One-Two-zone Contactless,contactless,,EUR,3.40
three_zone_single_ticket,Three Zone Contactless,contactless,,EUR,4.70
four_zone_single_ticket,Four Zone Contactless,contactless,,EUR,5.10
one_two_zone_single_ticket,Pensioner One-Two-zone Ticket,HSL_card,pensioner,EUR,1.60
three_zone_single_ticket,Pensioner Three Zone Ticket,HSL_card,pensioner,EUR,2.20
four_zone_single_ticket,Pensioner Four Zone Ticket,HSL_card,pensioner,EUR,2.40
one_two_zone_single_ticket,Reduced Mobility One-Two-zone Ticket,HSL_card,reduced_mobility,EUR,1.60
three_zone_single_ticket,Reduced Mobility Three Zone Ticket,HSL_card,reduced_mobility,EUR,2.20
four_zone_single_ticket,Reduced Mobility Four Zone Ticket,HSL_card,reduced_mobility,EUR,2.40
one_two_zone_single_ticket,Children One-Two-zone Ticket,HSL_card,children,EUR,1.60
three_zone_single_ticket,Children Three Zone Ticket,HSL_card,children,EUR,2.20
four_zone_single_ticket,Children Four Zone Ticket,HSL_card,children,EUR,2.40
one_two_zone_single_ticket,Children One-Two-zone Ticket,HSL_app,children,EUR,1.60
three_zone_single_ticket,Children Three Zone Ticket,HSL_app,children,EUR,2.20
four_zone_single_ticket,Children Four Zone Ticket,HSL_app,children,EUR,2.40

# areas.txt
area_id,area_name
A,A
B,B
C,C
D,D

# stop_areas.txt
area_id,stop_id
A,A
B,B
C,C
D,D

# area_set_elements.txt
area_set_id,area_id
A_set,A
B_set,B
C_set,C
D_set,D
AB_set,A
AB_set,B
BC_set,B
BC_set,C
CD_set,C
CD_set,D
ABC_set,A
ABC_set,B
ABC_set,C
BCD_set,B
BCD_set,C
BCD_set,D
ABCD_set,A
ABCD_set,B
ABCD_set,C
ABCD_set,D

# fare_leg_rules.txt
leg_group_id,network_id,from_area_id,to_area_id,fare_product_id,contains_exactly_area_set_id
A_leg,HSL,,,one_two_zone_single_ticket,A_set
B_leg,HSL,,,one_two_zone_single_ticket,B_set
C_leg,HSL,,,one_two_zone_single_ticket,C_set
D_leg,HSL,,,one_two_zone_single_ticket,D_set
AB_leg,HSL,,,one_two_zone_single_ticket,AB_set
BC_leg,HSL,,,one_two_zone_single_ticket,BC_set
CD_leg,HSL,,,one_two_zone_single_ticket,CD_set
ABC_leg,HSL,,,three_zone_single_ticket,ABC_set
BCD_leg,HSL,,,three_zone_single_ticket,BCD_set
ABCD_leg,HSL,,,four_zone_single_ticket,ABCD_set

# networks.txt
network_id,network_name
HSL,Helsinki Regional Transport Authority

# fare_leg_join_rules.txt
from_network_id	,to_network_id,from_stop_id	,to_stop_id
HSL,HSL,,

# route_networks.txt
network_id,route_id
HSL,line1
HSL,line2
HSL,line3
HSL,air
)";

constexpr auto const kFareTimetable1 = R"(
# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency,rider_category_id
offpeak-pink-oneway-paper-card,Pink Paper Card,paper-card,3.00,EUR,adult
offpeak-pink-oneway-app,Pink App,app,2.50,EUR,adult
offpeak-pink-day-app,Pink Daypass,app,4.00,EUR,adult
offpeak-pink-week-app,Pink Weekpass,app,10.00,EUR,adult
offpeak-blue-oneway-paper-card,Blue Paper Card,paper-card,3.00,EUR,adult
offpeak-blue-oneway-app,Blue App,app,2.50,EUR,adult
offpeak-blue-day-app,Blue Daypass,app,4.00,EUR,adult
offpeak-blue-week-app,Blue Weekpass,app,10.00,EUR,adult
offpeak-full-oneway-paper-card,Full Paper Card,paper-card,4.00,EUR,adult
offpeak-full-oneway-app,Full App,app,3.50,EUR,adult
offpeak-full-day-app,Full Daypass,app,5.00,EUR,adult
offpeak-full-week-app,Full Weekpass,app,12.00,EUR,adult
peak-pink-oneway-paper-card,Peak Pink Paper Card,paper-card,6.00,EUR,adult
peak-pink-oneway-app,Peak Pink App,app,5.00,EUR,adult
peak-pink-day-app,Peak Pink Daypass,app,8.00,EUR,adult
peak-pink-week-app,Peak Pink Weekpass,app,20.00,EUR,adult
peak-blue-oneway-paper-card,Peak Blue Paper Card,paper-card,6.00,EUR,adult
peak-blue-oneway-app,Peak Blue App,app,5.00,EUR,adult
peak-blue-day-app,Peak Blue Daypass,app,8.00,EUR,adult
peak-blue-week-app,Peak Blue Weekpass,app,20.00,EUR,adult
peak-full-oneway-paper-card,Peak Full Paper Card,paper-card,8.00,EUR,adult
peak-full-oneway-app,Peak Full App,app,7.00,EUR,adult
peak-full-day-app,Peak Full Daypass,app,10.00,EUR,adult
peak-full-week-app,Peak Full Weekpass,app,24.00,EUR,adult
airport-card,Airport Card,paper-card,10.00,EUR,adult
peak-full-airport-ext,Full Airport Extension Card,paper-card,6.00,EUR,adult
reduced-offpeak-pink-oneway-paper-card,Pink Paper Card,paper-card,2.00,EUR,reduced
reduced-offpeak-pink-oneway-app,Pink App,app,1.50,EUR,reduced
reduced-offpeak-pink-day-app,Pink Daypass,app,2.50,EUR,reduced
reduced-offpeak-pink-week-app,Pink Weekpass,app,6.00,EUR,reduced
reduced-offpeak-blue-oneway-paper-card,Blue Paper Card,paper-card,2.00,EUR,reduced
reduced-offpeak-blue-oneway-app,Blue App,app,1.50,EUR,reduced
reduced-offpeak-blue-day-app,Blue Daypass,app,2.50,EUR,reduced
reduced-offpeak-blue-week-app,Blue Weekpass,app,6.00,EUR,reduced
reduced-offpeak-full-oneway-paper-card,Full Paper Card,paper-card,3.00,EUR,reduced
reduced-offpeak-full-oneway-app,Full App,app,2.50,EUR,reduced
reduced-offpeak-full-day-app,Full Daypass,app,3.50,EUR,reduced
reduced-offpeak-full-week-app,Full Weekpass,app,8.00,EUR,reduced
reduced-peak-pink-oneway-paper-card,Peak Pink Paper Card,paper-card,4.00,EUR,reduced
reduced-peak-pink-oneway-app,Peak Pink App,app,3.50,EUR,reduced
reduced-peak-pink-day-app,Peak Pink Daypass,app,5.00,EUR,reduced
reduced-peak-pink-week-app,Peak Pink Weekpass,app,12.00,EUR,reduced
reduced-peak-blue-oneway-paper-card,Peak Blue Paper Card,paper-card,4.00,EUR,reduced
reduced-peak-blue-oneway-app,Peak Blue App,app,3.50,EUR,reduced
reduced-peak-blue-day-app,Peak Blue Daypass,app,5.00,EUR,reduced
reduced-peak-blue-week-app,Peak Blue Weekpass,app,12.00,EUR,reduced
reduced-peak-full-oneway-paper-card,Peak Full Paper Card,paper-card,6.00,EUR,reduced
reduced-peak-full-oneway-app,Peak Full App,app,5.50,EUR,reduced
reduced-peak-full-day-app,Peak Full Daypass,app,7.00,EUR,reduced
reduced-peak-full-week-app,Peak Full Weekpass,app,16.00,EUR,reduced

# areas.txt
area_id,area_name
1,Area 1
2,Area 2
3,Area Air

# stop_areas.txt
area_id,stop_id
1,A
1,B
1,C
2,C
2,D
3,E

# networks.txt
network_id,network_name
blue,Blue Network
pink,Pink Network
air,Airport Shuttle

# fare_leg_join_rules.txt
from_network_id,to_network_id,from_stop_id,to_stop_id
pink,pink,,
pink,blue,,

# fare_leg_rules.txt
leg_group_id,network_id,from_area_id,to_area_id,from_timeframe_group_id,fare_product_id,rule_priority
core,,1,1,offpeak,offpeak-pink-oneway-paper-card,1
core,,1,1,offpeak,offpeak-pink-oneway-app,1
core,,1,1,offpeak,offpeak-pink-day-app,1
core,,1,1,offpeak,offpeak-pink-week-app,1
core,,1,1,peak,peak-pink-oneway-paper-card,1
core,,1,1,peak,peak-pink-oneway-app,1
core,,1,1,peak,peak-pink-day-app,1
core,,1,1,peak,peak-pink-week-app,1
core,,2,2,offpeak,offpeak-blue-oneway-paper-card,1
core,,2,2,offpeak,offpeak-blue-oneway-app,1
core,,2,2,offpeak,offpeak-blue-day-app,1
core,,2,2,offpeak,offpeak-blue-week-app,1
core,,2,2,peak,peak-blue-oneway-paper-card,1
core,,2,2,peak,peak-blue-oneway-app,1
core,,2,2,peak,peak-blue-day-app,1
core,,2,2,peak,peak-blue-week-app,1
core,,1,2,offpeak,offpeak-full-oneway-paper-card,
core,,1,2,offpeak,offpeak-full-oneway-app,
core,,1,2,offpeak,offpeak-full-day-app,
core,,1,2,offpeak,offpeak-full-week-app,
core,,1,2,peak,peak-full-oneway-paper-card,
core,,1,2,peak,peak-full-oneway-app,
core,,1,2,peak,peak-full-day-app,
core,,1,2,peak,peak-full-week-app,
core,,1,1,offpeak,reduced-offpeak-pink-oneway-paper-card,1
core,,1,1,offpeak,reduced-offpeak-pink-oneway-app,1
core,,1,1,offpeak,reduced-offpeak-pink-day-app,1
core,,1,1,offpeak,reduced-offpeak-pink-week-app,1
core,,1,1,peak,reduced-peak-pink-oneway-paper-card,1
core,,1,1,peak,reduced-peak-pink-oneway-app,1
core,,1,1,peak,reduced-peak-pink-day-app,1
core,,1,1,peak,reduced-peak-pink-week-app,1
core,,2,2,offpeak,reduced-offpeak-blue-oneway-paper-card,1
core,,2,2,offpeak,reduced-offpeak-blue-oneway-app,1
core,,2,2,offpeak,reduced-offpeak-blue-day-app,1
core,,2,2,offpeak,reduced-offpeak-blue-week-app,1
core,,2,2,peak,reduced-peak-blue-oneway-paper-card,1
core,,2,2,peak,reduced-peak-blue-oneway-app,1
core,,2,2,peak,reduced-peak-blue-day-app,1
core,,2,2,peak,reduced-peak-blue-week-app,1
core,,1,2,offpeak,reduced-offpeak-full-oneway-paper-card,
core,,1,2,offpeak,reduced-offpeak-full-oneway-app,
core,,1,2,offpeak,reduced-offpeak-full-day-app,
core,,1,2,offpeak,reduced-offpeak-full-week-app,
core,,1,2,peak,reduced-peak-full-oneway-paper-card,
core,,1,2,peak,reduced-peak-full-oneway-app,
core,,1,2,peak,reduced-peak-full-day-app,
core,,1,2,peak,reduced-peak-full-week-app,
air,air,2,3,,airport-card,

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
core,air,1,10800,1,0,peak-full-airport-ext

# route_networks.txt
network_id,route_id
pink,line1
pink,line2
blue,line3
air,air
)";

constexpr auto const kTimetableWithoutFares = R"(
# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
weekday,1,1,1,1,1,0,0,20220101,20221231
weekend,0,0,0,0,0,1,1,20220101,20221231
everyday,1,1,1,1,1,1,1,20220101,20221231

# agency.txt
agency_id,agency_name,agency_url,agency_timezone
DB,Deutsche Bahn,https://deutschebahn.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,0.0,1.0,,
B,B,,2.0,3.0,,
C,C,,4.0,5.0,,
D,D,,6.0,7.0,,
E,E,,8.0,9.0,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
line1,DB,Line 1,,,3
line2,DB,Line 2,,,3
line3,DB,Line 3,,,3
air,DB,Line 4,,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
line1,everyday,T1,T1,
line2,everyday,T2,T2,
line3,everyday,T3,T3,
air,everyday,T4,T4,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,00:00:00,00:00:00,A,1,0,0
T1,00:30:00,00:30:00,B,2,0,0
T2,00:35:00,00:35:00,B,1,0,0
T2,01:00:00,01:00:00,C,2,0,0
T3,01:05:00,01:05:00,C,1,0,0
T3,02:00:00,02:00:00,D,2,0,0
T4,02:05:00,02:05:00,D,1,0,0
T4,02:30:00,02:30:00,E,2,0,0

# frequencies.txt
trip_id,start_time,end_time,headway_secs
T1,00:00:00,24:00:00,3600
T2,00:35:00,24:35:00,3600
T3,01:05:00,25:05:00,3600
T4,02:05:00,26:05:00,3600
)";

}  // namespace

namespace {

// Profiles with the same cover (split into fare transfers and matched leg
// rules), in the order of their first profile.
struct cover_group {
  std::vector<fare_profile> profiles_;
  std::vector<fare_transfer> transfers_;
  leg_rules_t leg_rules_;
};

std::vector<cover_group> group_by_cover(feed_fares const& s) {
  auto const is_same_transfer = [](fare_transfer const& a,
                                   fare_transfer const& b) {
    return a.rules_ == b.rules_ && a.legs_ == b.legs_;
  };
  auto const has_same_cover = [&](fare_profile const& p, cover_group const& g) {
    if (p.transfers_.size() != g.transfers_.size() ||
        p.leg_rules_.size() != g.leg_rules_.size()) {
      return false;
    }
    for (auto i = 0U; i != p.transfers_.size(); ++i) {
      if (!is_same_transfer(p.transfers_[i], g.transfers_[i])) {
        return false;
      }
    }
    for (auto l = effective_fare_leg_idx_t{0U}; l != p.leg_rules_.size(); ++l) {
      if (!std::ranges::equal(p.leg_rules_[l], g.leg_rules_[l])) {
        return false;
      }
    }
    return true;
  };
  auto groups = std::vector<cover_group>{};
  for (auto const& p : s.profiles_) {
    auto const it = utl::find_if(
        groups, [&](cover_group const& g) { return has_same_cover(p, g); });
    if (it == end(groups)) {
      groups.push_back(cover_group{.profiles_ = {p},
                                   .transfers_ = p.transfers_,
                                   .leg_rules_ = p.leg_rules_});
    } else {
      it->profiles_.push_back(p);
    }
  }
  return groups;
}

}  // namespace

std::string to_string(timetable const& tt,
                      rt_timetable const* rtt,
                      feed_fares const& s,
                      fare_profile const& o) {
  auto ss = std::stringstream{};
  auto const& f = tt.fares_[s.src_];
  auto const is_transit = [](routing::journey::leg const& l) {
    return std::holds_alternative<routing::journey::run_enter_exit>(l.uses_);
  };

  for (auto const& transfer : o.transfers_) {
    if (!transfer.rules_.empty()) {
      ss << "FARE TRANSFER START\n";
      auto const same = [](auto const& a, auto const& b) { return a == b; };
      for (auto const rules : transfer.rules_ | std::views::chunk_by(same)) {
        auto const& r = rules.front();
        auto const product =
            r.fare_product_ == fare_product_idx_t::invalid()
                ? ""
                : tt.strings_.get(
                      f.fare_products_[r.fare_product_].front().name_);
        ss << "TRANSFER PRODUCT: " << product << "\n";
        ss << "RULE: " << r.fare_transfer_type_ << "\n";
      }
    }
    for (auto const l : transfer.legs_) {
      ss << "FARE LEG:\n";
      auto first = true;
      for (auto const& jl : s.legs_[l] | std::views::filter(is_transit)) {
        if (first) {
          first = false;
        } else {
          ss << "** JOINED WITH\n";
        }
        jl.print(ss, tt, rtt);
      }
      ss << "PRODUCTS\n";
      for (auto const& r : o.leg_rules_[l]) {
        auto const products = f.fare_products_[r.fare_product_];
        for (auto const& p : products) {
          auto const id = f.fare_product_id_[r.fare_product_];
          auto const& m = f.fare_media_[p.media_];
          if (products.size() != 1U) {
            ss << "id=" << tt.strings_.get(id) << ", name=";
          }
          ss << tt.strings_.get(p.name_) << " [priority=" << r.rule_priority_
             << "]: " << static_cast<double>(p.price_.amount_) / 1000.0 << " "
             << tt.strings_.get(p.price_.currency_)
             << ", fare_media_name=" << tt.strings_.get(m.name_)
             << ", fare_type=" << m.type_ << ", ride_category="
             << (p.rider_category_ == rider_category_idx_t::invalid()
                     ? "??"
                     : tt.strings_.get(
                           f.rider_categories_[p.rider_category_].name_))
             << "\n";
        }
      }
      ss << "\n\n";
    }
    if (!transfer.rules_.empty()) {
      ss << "FARE TRANSFER END\n";
    }
  }
  return ss.str();
}

// Fares of a journey within one feed.
feed_fares single_feed_fares(timetable const& tt,
                             rt_timetable const* rtt,
                             routing::journey const& j) {
  auto feeds = get_feed_fares(tt, rtt, j);
  EXPECT_EQ(1U, feeds.size());
  return std::move(feeds.at(0U));
}

// Default profile's fares of a journey within one feed (printed): the first
// profile, the default traveler (default rider category, any fare media).
std::string default_fares(timetable const& tt,
                          rt_timetable const* rtt,
                          routing::journey const& j) {
  auto const s = single_feed_fares(tt, rtt, j);
  EXPECT_EQ(fare_media_idx_t::invalid(), s.profiles_.front().media_);
  return to_string(tt, rtt, s, s.profiles_.front());
}

// Per profile of a cover group: rider category + fare media, total and the
// currency of the total (empty if not set).
using profile_summary_t =
    std::tuple<fare_profile, std::optional<cost_t>, std::string>;

std::vector<profile_summary_t> profiles(timetable const& tt,
                                        cover_group const& o) {
  return utl::to_vec(o.profiles_, [&](fare_profile const& p) {
    return profile_summary_t{
        p, p.total_.transform([](price const& x) { return x.amount_; }),
        std::string{p.total_
                        .and_then([&](price const& x) {
                          return tt.strings_.try_get(x.currency_);
                        })
                        .value_or("")}};
  });
}

// B's 10 min forbid the 5 min change T1 -> T2 that the line1 -> line2 rule
// allows: T1 and T2 stop at virtual locations of B. Fares are stated for the
// stops, so they stay the same.
constexpr auto const kRulesAtB = R"(
# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time,from_route_id,to_route_id,from_trip_id,to_trip_id
B,B,2,600,,,,
B,B,2,0,line1,line2,,
)";

TEST(fares, area_sets) {
  auto const tt =
      loader::load(mem_dir::read(fmt::format("{}{}{}", kBasicTimetable,
                                             kAreaSets, kRulesAtB)),
                   {2022_y / January / 1, 2022_y / December / 1});
  ASSERT_LT(0U, n_virts(tt));

  auto const results = raptor_search(tt, nullptr, "A", "C",
                                     unixtime_t{sys_days{2022_y / March / 30}});
  ASSERT_EQ(1U, results.size());

  constexpr auto const kExpected = R"(FARE LEG:
   0: A       A...............................................                               d: 30.03 00:00 [30.03 02:00]  [{name=Line 1, day=2022-03-30, id=T1, src=0}]
   1: B       B............................................... a: 30.03 00:30 [30.03 02:30]
** JOINED WITH
   0: B       B...............................................                               d: 30.03 00:35 [30.03 02:35]  [{name=Line 2, day=2022-03-30, id=T2, src=0}]
   1: C       C............................................... a: 30.03 01:00 [30.03 03:00]
PRODUCTS
id=three_zone_single_ticket, name=Three Zone Ticket [priority=0]: 4.4 EUR, fare_media_name=HSL Ticket, fare_type=PAPER, ride_category=??
id=three_zone_single_ticket, name=Three Zone Ticket [priority=0]: 4.4 EUR, fare_media_name=HSL Card, fare_type=CARD, ride_category=??
id=three_zone_single_ticket, name=Three Zone Ticket [priority=0]: 4.4 EUR, fare_media_name=HSL App, fare_type=APP, ride_category=??
id=three_zone_single_ticket, name=Three Zone Contactless [priority=0]: 4.7 EUR, fare_media_name=Contactless CEMV, fare_type=CONTACTLESS, ride_category=??
id=three_zone_single_ticket, name=Pensioner Three Zone Ticket [priority=0]: 2.2 EUR, fare_media_name=HSL Card, fare_type=CARD, ride_category=Pensioner with Kela
id=three_zone_single_ticket, name=Reduced Mobility Three Zone Ticket [priority=0]: 2.2 EUR, fare_media_name=HSL Card, fare_type=CARD, ride_category=Reduced Mobility
id=three_zone_single_ticket, name=Children Three Zone Ticket [priority=0]: 2.2 EUR, fare_media_name=HSL Card, fare_type=CARD, ride_category=Children 7 to 17
id=three_zone_single_ticket, name=Children Three Zone Ticket [priority=0]: 2.2 EUR, fare_media_name=HSL App, fare_type=APP, ride_category=Children 7 to 17


)";
  EXPECT_EQ(kExpected, default_fares(tt, nullptr, *results.begin()));
}

// The fares of the journey A -> C (joined at B) with these fare files and
// transfers.txt.
std::string fares_a_to_c(std::string_view const fares,
                         std::string_view const transfers,
                         std::string_view const tt_files) {
  auto const tt = loader::load(
      mem_dir::read(fmt::format("{}{}{}", tt_files, fares, transfers)),
      {2022_y / January / 1, 2022_y / December / 1});
  EXPECT_EQ(transfers.empty(), n_virts(tt) == 0U);
  auto const results = raptor_search(tt, nullptr, "A", "C",
                                     unixtime_t{sys_days{2022_y / March / 30}});
  EXPECT_EQ(1U, results.size());
  return results.size() == 0U ? std::string{"no journey"}
                              : default_fares(tt, nullptr, *results.begin());
}

// A leg join rule and B's area are stated for the stop B or its station BS,
// where T1 and T2 stop at virtual locations.
TEST(fares, leg_join_rule_stop_with_transfer_rules) {
  auto const replace = [](std::string s, std::string_view const from,
                          std::string_view const to) {
    auto const pos = s.find(from);
    EXPECT_NE(std::string::npos, pos);
    return pos == std::string::npos ? s : s.replace(pos, from.size(), to);
  };
  auto const b_in_station =
      replace(std::string{kBasicTimetable}, "B,B,,0.02,1.03,,\n",
              "BS,BS,,0.02,1.03,,1,\nB,B,,0.02,1.03,,,BS\n");
  auto const stated_for = [&](std::string_view const stop) {
    return replace(replace(std::string{kAreaSets}, "HSL,HSL,,\n",
                           fmt::format("HSL,HSL,{0},{0}\n", stop)),
                   "area_id,stop_id\nA,A\nB,B\n",
                   fmt::format("area_id,stop_id\nA,A\nB,{}\n", stop));
  };
  auto const expected = fares_a_to_c(stated_for("B"), "", b_in_station);
  EXPECT_NE(std::string::npos, expected.find("** JOINED WITH"));
  for (auto const stop : {"B", "BS"}) {
    for (auto const transfers : {"", kRulesAtB}) {
      EXPECT_EQ(expected,
                fares_a_to_c(stated_for(stop), transfers, b_in_station))
          << "stated for " << stop << ", transfers.txt: " << transfers;
    }
  }
}

// The join rule of kAreaSets (HSL -> HSL) has no stops: T1 and T2 are only
// joined if T1 ends and T2 starts at the same station. In the second
// timetable, T2 starts at B2 (no common station with B, a short walk away).
TEST(fares, leg_join_rule_without_stops_same_station) {
  auto const t2_from_b2 = [](std::string s) {
    auto const replace = [&](std::string_view const from,
                             std::string_view const to) {
      s.replace(s.find(from), from.size(), to);
    };
    replace("B,B,,0.02,1.03,,\n", "B,B,,0.02,1.03,,\nB2,B2,,0.0201,1.0301,,\n");
    replace("T2,00:35:00,00:35:00,B,1,0,0", "T2,00:35:00,00:35:00,B2,1,0,0");
    return s +
           "\n# transfers.txt\n"
           "from_stop_id,to_stop_id,transfer_type,min_transfer_time\n"
           "B,B2,2,120\n";
  };

  // Change at B: one effective fare leg.
  EXPECT_NE(
      std::string::npos,
      fares_a_to_c(kAreaSets, "", kBasicTimetable).find("** JOINED WITH"));

  // Change from B to B2: two fare legs.
  EXPECT_EQ(
      std::string::npos,
      fares_a_to_c(kAreaSets, "", t2_from_b2(std::string{kBasicTimetable}))
          .find("** JOINED WITH"));
}

TEST(fares, simple_fares) {
  auto tt =
      loader::load(mem_dir::read(fmt::format("{}{}{}", kBasicTimetable,
                                             kBasicFares, kFareTimetable1)),
                   {2022_y / January / 1, 2022_y / December / 1});

  {  // OFFPEAK TEST
    auto const results = raptor_search(
        tt, nullptr, "A", "E", unixtime_t{sys_days{2022_y / March / 30}});
    ASSERT_EQ(1U, results.size());
    constexpr auto const kExpected = R"(FARE TRANSFER START
TRANSFER PRODUCT: Full Airport Extension Card
RULE: A+AB
FARE LEG:
   0: A       A...............................................                               d: 30.03 00:00 [30.03 02:00]  [{name=Line 1, day=2022-03-30, id=T1, src=0}]
   1: B       B............................................... a: 30.03 00:30 [30.03 02:30]
** JOINED WITH
   0: B       B...............................................                               d: 30.03 00:35 [30.03 02:35]  [{name=Line 2, day=2022-03-30, id=T2, src=0}]
   1: C       C............................................... a: 30.03 01:00 [30.03 03:00]
** JOINED WITH
   0: C       C...............................................                               d: 30.03 01:05 [30.03 03:05]  [{name=Line 3, day=2022-03-30, id=T3, src=0}]
   1: D       D............................................... a: 30.03 02:00 [30.03 04:00]
PRODUCTS
Full App [priority=0]: 3.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Full Paper Card [priority=0]: 4 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Adult
Full Daypass [priority=0]: 5 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Full Weekpass [priority=0]: 12 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Full App [priority=0]: 2.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Full Paper Card [priority=0]: 3 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Students and seniors
Full Daypass [priority=0]: 3.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Full Weekpass [priority=0]: 8 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors


FARE LEG:
   0: D       D...............................................                               d: 30.03 02:05 [30.03 04:05]  [{name=Line 4, day=2022-03-30, id=T4, src=0}]
   1: E       E............................................... a: 30.03 02:30 [30.03 04:30]
PRODUCTS


FARE TRANSFER END
)";
    EXPECT_EQ(kExpected, default_fares(tt, nullptr, *results.begin()));
  }

  {  // PEAK TEST
    auto const results = raptor_search(
        tt, nullptr, "A", "E", unixtime_t{sys_days{2022_y / March / 30} + 6h});
    ASSERT_EQ(1U, results.size());
    constexpr auto const kExpected = R"(FARE TRANSFER START
TRANSFER PRODUCT: Full Airport Extension Card
RULE: A+AB
FARE LEG:
   0: A       A...............................................                               d: 30.03 06:00 [30.03 08:00]  [{name=Line 1, day=2022-03-30, id=T1, src=0}]
   1: B       B............................................... a: 30.03 06:30 [30.03 08:30]
** JOINED WITH
   0: B       B...............................................                               d: 30.03 06:35 [30.03 08:35]  [{name=Line 2, day=2022-03-30, id=T2, src=0}]
   1: C       C............................................... a: 30.03 07:00 [30.03 09:00]
** JOINED WITH
   0: C       C...............................................                               d: 30.03 07:05 [30.03 09:05]  [{name=Line 3, day=2022-03-30, id=T3, src=0}]
   1: D       D............................................... a: 30.03 08:00 [30.03 10:00]
PRODUCTS
Peak Full App [priority=0]: 7 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Peak Full Paper Card [priority=0]: 8 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Adult
Peak Full Daypass [priority=0]: 10 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Peak Full Weekpass [priority=0]: 24 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Peak Full App [priority=0]: 5.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Peak Full Paper Card [priority=0]: 6 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Students and seniors
Peak Full Daypass [priority=0]: 7 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Peak Full Weekpass [priority=0]: 16 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors


FARE LEG:
   0: D       D...............................................                               d: 30.03 08:05 [30.03 10:05]  [{name=Line 4, day=2022-03-30, id=T4, src=0}]
   1: E       E............................................... a: 30.03 08:30 [30.03 10:30]
PRODUCTS


FARE TRANSFER END
)";
    EXPECT_EQ(kExpected, default_fares(tt, nullptr, *results.begin()));
  }

  {  // OFFPEAK TEST
    auto const results = raptor_search(
        tt, nullptr, "C", "E", unixtime_t{sys_days{2022_y / March / 30}});
    ASSERT_EQ(1U, results.size());
    constexpr auto const kExpected = R"(FARE TRANSFER START
TRANSFER PRODUCT: Full Airport Extension Card
RULE: A+AB
FARE LEG:
   0: C       C...............................................                               d: 30.03 00:05 [30.03 02:05]  [{name=Line 3, day=2022-03-30, id=T3, src=0}]
   1: D       D............................................... a: 30.03 01:00 [30.03 03:00]
PRODUCTS
Blue App [priority=1]: 2.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Blue Paper Card [priority=1]: 3 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Adult
Blue Daypass [priority=1]: 4 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Blue Weekpass [priority=1]: 10 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Blue App [priority=1]: 1.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Blue Paper Card [priority=1]: 2 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Students and seniors
Blue Daypass [priority=1]: 2.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Blue Weekpass [priority=1]: 6 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors


FARE LEG:
   0: D       D...............................................                               d: 30.03 01:05 [30.03 03:05]  [{name=Line 4, day=2022-03-30, id=T4, src=0}]
   1: E       E............................................... a: 30.03 01:30 [30.03 03:30]
PRODUCTS


FARE TRANSFER END
)";
    EXPECT_EQ(kExpected, default_fares(tt, nullptr, *results.begin()));
  }
}

TEST(fares, rt_added_fares) {
  auto const to_unix = [](auto&& x) {
    return std::chrono::time_point_cast<std::chrono::seconds>(x)
        .time_since_epoch()
        .count();
  };

  auto tt =
      loader::load(mem_dir::read(fmt::format("{}{}{}", kBasicTimetable,
                                             kBasicFares, kFareTimetable1)),
                   {2022_y / January / 1, 2022_y / December / 1});

  // Create empty RT timetable.
  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2022_y / March / 30});

  transit_realtime::FeedMessage msg;

  auto const hdr = msg.mutable_header();
  hdr->set_gtfs_realtime_version("2.0");
  hdr->set_incrementality(
      transit_realtime::FeedHeader_Incrementality_FULL_DATASET);
  hdr->set_timestamp(to_unix(date::sys_days{2022_y / March / 30} + 9h));

  auto const e = msg.add_entity();
  e->set_id("1");
  e->set_is_deleted(false);

  auto const tu = e->mutable_trip_update();
  auto const td = tu->mutable_trip();
  td->set_start_time("02:35:00");
  td->set_start_date("20220330");
  td->set_trip_id("NEW");
  td->set_schedule_relationship(
      transit_realtime::TripDescriptor_ScheduleRelationship_NEW);
  tu->mutable_trip_properties()->set_trip_short_name("Additional");

  {
    auto const stop_update = tu->add_stop_time_update();
    stop_update->set_stop_sequence(1U);
    stop_update->set_stop_id("B");
    stop_update->mutable_departure()->set_time(1648600500);
  }
  {
    auto const stop_update = tu->add_stop_time_update();
    stop_update->set_stop_sequence(2U);
    stop_update->set_stop_id("E");
    stop_update->mutable_arrival()->set_time(1648600800);
  }

  auto const stats =
      rt::gtfsrt_update_msg(tt, rtt, source_idx_t{0}, "tag", msg);
  EXPECT_EQ(stats.total_entities_success_, 1U);

  {
    auto const results = raptor_search(
        tt, &rtt, "A", "E", unixtime_t{sys_days{2022_y / March / 30}});
    ASSERT_EQ(1U, results.size());
    constexpr auto const kExpected = R"(FARE LEG:
   0: A       A...............................................                               d: 30.03 00:00 [30.03 02:00]  [{name=Line 1, day=2022-03-30, id=T1, src=0}]
   1: B       B............................................... a: 30.03 00:30 [30.03 02:30]
PRODUCTS
Pink App [priority=1]: 2.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Pink Paper Card [priority=1]: 3 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Adult
Pink Daypass [priority=1]: 4 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Pink Weekpass [priority=1]: 10 EUR, fare_media_name=App, fare_type=APP, ride_category=Adult
Pink App [priority=1]: 1.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Pink Paper Card [priority=1]: 2 EUR, fare_media_name=Paper Card, fare_type=PAPER, ride_category=Students and seniors
Pink Daypass [priority=1]: 2.5 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors
Pink Weekpass [priority=1]: 6 EUR, fare_media_name=App, fare_type=APP, ride_category=Students and seniors


FARE LEG:
   0: B       B...............................................                                                             d: 30.03 00:35 [30.03 02:35]  RT 30.03 00:35 [30.03 02:35]
   1: E       E............................................... a: 30.03 00:40 [30.03 02:40]  RT 30.03 00:40 [30.03 02:40]
PRODUCTS


)";
    EXPECT_EQ(kExpected, default_fares(tt, &rtt, *results.begin()));
  }
}

TEST(fares, fares_without_fares) {
  // A timetable without fare files: its feed has no fare data, so the journey
  // gets no feed fares (its legs are unpriced by definition).
  auto const tt = loader::load(mem_dir::read(kTimetableWithoutFares),
                               {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(tt, nullptr, "A", "E",
                                     unixtime_t{sys_days{2022_y / March / 30}});
  ASSERT_EQ(1U, results.size());
  EXPECT_TRUE(get_feed_fares(tt, nullptr, *results.begin()).empty());
}

namespace {

// Two products (cash, card) per network, free transfer only for card holders.
// The cash product sorts first (cheaper), so the transfer rule has to be
// matched against all leg rules, not just the first one. Only the card
// products take part in the transfer (A+AB without transfer product = the
// following leg is included). Networks are only defined via routes.txt
// network_id (no networks.txt), as allowed by the GTFS spec, see
// https://github.com/motis-project/motis/issues/905
constexpr auto const kTransferThinningTimetable = R"(
# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
everyday,1,1,1,1,1,1,1,20220101,20221231

# agency.txt
agency_id,agency_name,agency_url,agency_timezone
MBTA,MBTA,https://mbta.com,America/New_York

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,0.0,1.0,,
B,B,,0.02,1.03,,
C,C,,0.04,1.05,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type,network_id
Red,MBTA,Red,Red Line,,1,rapid_transit
1,MBTA,1,Bus 1,,3,local_bus

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
Red,everyday,T1,T1,
1,everyday,T2,T2,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
T1,10:00:00,10:00:00,A,1,0,0
T1,10:30:00,10:30:00,B,2,0,0
T2,10:35:00,10:35:00,B,1,0,0
T2,11:00:00,11:00:00,C,2,0,0

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
cash,Cash,0
card,CharlieCard,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
prod_rapid_transit_cash,Subway Cash,cash,2.40,USD
prod_rapid_transit_card,Subway Card,card,2.90,USD
prod_local_bus_cash,Bus Cash,cash,1.70,USD
prod_local_bus_card,Bus Card,card,1.90,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
leg_rapid_transit_cash,rapid_transit,prod_rapid_transit_cash
leg_rapid_transit_card,rapid_transit,prod_rapid_transit_card
leg_local_bus_cash,local_bus,prod_local_bus_cash
leg_local_bus_card,local_bus,prod_local_bus_card

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
leg_rapid_transit_card,leg_local_bus_card,,7200,1,0,
)";

}  // namespace

TEST(fares, transfer_thins_out_non_matching_products) {
  auto const tt = loader::load(mem_dir::read(kTransferThinningTimetable),
                               {2022_y / January / 1, 2022_y / December / 1});
  ASSERT_EQ(1U, tt.fares_.size());
  EXPECT_EQ(2U, tt.fares_[source_idx_t{0}].networks_.size());
  EXPECT_EQ(2U, tt.fares_[source_idx_t{0}].route_networks_.size());

  auto const results = raptor_search(
      tt, nullptr, "A", "C", unixtime_t{sys_days{2022_y / March / 30} + 14h});
  ASSERT_EQ(1U, results.size());

  // Default traveler: card transfer (A+AB). The subway leg only lists the
  // card product matching the transfer rule; the bus leg is covered by the
  // transfer and lists no products.
  constexpr auto const kCardTransfer = R"(FARE TRANSFER START
TRANSFER PRODUCT: 
RULE: A+AB
FARE LEG:
   0: A       A...............................................                               d: 30.03 14:00 [30.03 10:00]  [{name=Red, day=2022-03-30, id=T1, src=0}]
   1: B       B............................................... a: 30.03 14:30 [30.03 10:30]
PRODUCTS
Subway Card [priority=0]: 2.9 USD, fare_media_name=CharlieCard, fare_type=CARD, ride_category=??


FARE LEG:
   0: B       B...............................................                               d: 30.03 14:35 [30.03 10:35]  [{name=1, day=2022-03-30, id=T2, src=0}]
   1: C       C............................................... a: 30.03 15:00 [30.03 11:00]
PRODUCTS


FARE TRANSFER END
)";

  // Cash travelers can't buy the card product the transfer requires:
  // separate legs, each with the products of its own network.
  constexpr auto const kSeparateLegs = R"(FARE LEG:
   0: A       A...............................................                               d: 30.03 14:00 [30.03 10:00]  [{name=Red, day=2022-03-30, id=T1, src=0}]
   1: B       B............................................... a: 30.03 14:30 [30.03 10:30]
PRODUCTS
Subway Cash [priority=0]: 2.4 USD, fare_media_name=Cash, fare_type=NONE, ride_category=??
Subway Card [priority=0]: 2.9 USD, fare_media_name=CharlieCard, fare_type=CARD, ride_category=??


FARE LEG:
   0: B       B...............................................                               d: 30.03 14:35 [30.03 10:35]  [{name=1, day=2022-03-30, id=T2, src=0}]
   1: C       C............................................... a: 30.03 15:00 [30.03 11:00]
PRODUCTS
Bus Cash [priority=0]: 1.7 USD, fare_media_name=Cash, fare_type=NONE, ride_category=??
Bus Card [priority=0]: 1.9 USD, fare_media_name=CharlieCard, fare_type=CARD, ride_category=??


)";
  // Fare media: cash = 0, card = 1. The default traveler (any media) and card
  // holders share the card transfer (cash products are cheaper per leg, but
  // not in sum): buy the subway card product (2.90), the bus is included.
  // Cash travelers get the separate legs: subway cash + bus cash (4.10).
  auto const s = single_feed_fares(tt, nullptr, *results.begin());
  auto const options = group_by_cover(s);
  ASSERT_EQ(2U, options.size());
  auto const cash =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  auto const card =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{1U}};
  EXPECT_EQ((std::vector<profile_summary_t>{{fare_profile{}, 2900, "USD"},
                                            {card, 2900, "USD"}}),
            profiles(tt, options[0]));
  EXPECT_EQ(kCardTransfer,
            to_string(tt, nullptr, s, options[0].profiles_.front()));
  EXPECT_EQ((std::vector<profile_summary_t>{{cash, 4100, "USD"}}),
            profiles(tt, options[1]));
  EXPECT_EQ(kSeparateLegs,
            to_string(tt, nullptr, s, options[1].profiles_.front()));
}

namespace {

// Modeled after Naolib (Nantes), see
// https://github.com/motis-project/motis/issues/911: free legs on weekends
// (rule priority) must not be replaced by a transfer with a paid product.
// On weekdays, the cheapest applicable transfer product (1h, not 24h) is used
// and legs outside of its duration limit are charged separately.
constexpr auto const kCheapestTransferFares = R"(
# networks.txt
network_id,network_name
1,Naolib

# route_networks.txt
network_id,route_id
1,line1
1,line2
1,line3
1,air

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1
none,No ticket needed,0

# fare_products.txt
fare_product_id,fare_product_name,amount,currency,fare_media_id
1h,1h,1.80,EUR,ticket
24h,24h,6.50,EUR,ticket
gratuit,Gratuit,0.00,EUR,none

# timeframes.txt
timeframe_group_id,start_time,end_time,service_id
weekend-free,0:00:00,24:00:00,weekend

# fare_leg_rules.txt
leg_group_id,network_id,from_timeframe_group_id,to_timeframe_group_id,fare_product_id,rule_priority
general_network,1,,,1h,
general_network,1,,,24h,
general_network,1,weekend-free,weekend-free,gratuit,1

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
general_network,general_network,-1,86400,0,2,24h
general_network,general_network,-1,3600,0,2,1h
)";

}  // namespace

TEST(fares, cheapest_transfer_or_separate_legs) {
  auto const tt =
      loader::load(mem_dir::read(fmt::format("{}{}", kBasicTimetable,
                                             kCheapestTransferFares)),
                   {2022_y / January / 1, 2022_y / December / 1});

  {  // Saturday: all legs free, no transfer product
    auto const results = raptor_search(
        tt, nullptr, "A", "D", unixtime_t{sys_days{2022_y / April / 2} + 10h});
    ASSERT_EQ(1U, results.size());

    // All traveler profiles (default, no ticket needed, paper ticket) share
    // the default traveler's cover: three free legs, total 0.
    auto const options =
        group_by_cover(single_feed_fares(tt, nullptr, *results.begin()));
    ASSERT_EQ(1U, options.size());
    EXPECT_EQ(3U, options[0].profiles_.size());
    EXPECT_EQ(3U, options[0].transfers_.size());
    EXPECT_EQ((profile_summary_t{fare_profile{}, 0, "EUR"}),
              profiles(tt, options[0]).front());
    constexpr auto const kExpected = R"(FARE LEG:
   0: A       A...............................................                               d: 02.04 10:00 [02.04 12:00]  [{name=Line 1, day=2022-04-02, id=T1, src=0}]
   1: B       B............................................... a: 02.04 10:30 [02.04 12:30]
PRODUCTS
Gratuit [priority=1]: 0 EUR, fare_media_name=No ticket needed, fare_type=NONE, ride_category=??


FARE LEG:
   0: B       B...............................................                               d: 02.04 10:35 [02.04 12:35]  [{name=Line 2, day=2022-04-02, id=T2, src=0}]
   1: C       C............................................... a: 02.04 11:00 [02.04 13:00]
PRODUCTS
Gratuit [priority=1]: 0 EUR, fare_media_name=No ticket needed, fare_type=NONE, ride_category=??


FARE LEG:
   0: C       C...............................................                               d: 02.04 11:05 [02.04 13:05]  [{name=Line 3, day=2022-04-02, id=T3, src=0}]
   1: D       D............................................... a: 02.04 12:00 [02.04 14:00]
PRODUCTS
Gratuit [priority=1]: 0 EUR, fare_media_name=No ticket needed, fare_type=NONE, ride_category=??


)";
    EXPECT_EQ(kExpected, default_fares(tt, nullptr, *results.begin()));
  }

  {  // Wednesday: 1h ticket for the first two legs (60min), third leg
     // separate
    auto const results = raptor_search(
        tt, nullptr, "A", "D", unixtime_t{sys_days{2022_y / March / 30} + 10h});
    ASSERT_EQ(1U, results.size());

    // All traveler profiles (default, paper ticket) share the default
    // traveler's cover: 1h transfer product (1.80) for the first two legs,
    // cheapest product 1h (1.80, not 24h) for the third leg, total 3.60. The
    // two legs of the AB transfer are covered and list no products.
    auto const options =
        group_by_cover(single_feed_fares(tt, nullptr, *results.begin()));
    ASSERT_EQ(1U, options.size());
    EXPECT_EQ(2U, options[0].profiles_.size());
    EXPECT_EQ(2U, options[0].transfers_.size());
    EXPECT_EQ((profile_summary_t{fare_profile{}, 3600, "EUR"}),
              profiles(tt, options[0]).front());
    constexpr auto const kExpected = R"(FARE TRANSFER START
TRANSFER PRODUCT: 1h
RULE: AB
FARE LEG:
   0: A       A...............................................                               d: 30.03 10:00 [30.03 12:00]  [{name=Line 1, day=2022-03-30, id=T1, src=0}]
   1: B       B............................................... a: 30.03 10:30 [30.03 12:30]
PRODUCTS


FARE LEG:
   0: B       B...............................................                               d: 30.03 10:35 [30.03 12:35]  [{name=Line 2, day=2022-03-30, id=T2, src=0}]
   1: C       C............................................... a: 30.03 11:00 [30.03 13:00]
PRODUCTS


FARE TRANSFER END
FARE LEG:
   0: C       C...............................................                               d: 30.03 11:05 [30.03 13:05]  [{name=Line 3, day=2022-03-30, id=T3, src=0}]
   1: D       D............................................... a: 30.03 12:00 [30.03 14:00]
PRODUCTS
1h [priority=0]: 1.8 EUR, fare_media_name=Ticket, fare_type=PAPER, ride_category=??
24h [priority=0]: 6.5 EUR, fare_media_name=Ticket, fare_type=PAPER, ride_category=??


)";
    EXPECT_EQ(kExpected, default_fares(tt, nullptr, *results.begin()));
  }
}

// Shape of a cover: per entry, whether it is a fare transfer and its number
// of effective fare legs.
using cover_shape_t = std::vector<std::pair<bool, std::size_t>>;
using option_shapes_t =
    std::vector<std::pair<std::vector<profile_summary_t>, cover_shape_t>>;

cover_shape_t cover_shape(std::vector<fare_transfer> const& transfers) {
  return utl::to_vec(transfers, [](fare_transfer const& t) {
    return cover_shape_t::value_type{!t.rules_.empty(), t.legs_.size()};
  });
}

// Cover groups of the only journey from A to `to`: profiles and cover shape.
option_shapes_t fare_shapes(std::string_view const fares,
                            std::string_view const to,
                            unixtime_t const start) {
  auto const tt =
      loader::load(mem_dir::read(fmt::format("{}{}", kBasicTimetable, fares)),
                   {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(tt, nullptr, "A", to, start);
  EXPECT_EQ(1U, results.size());
  return utl::to_vec(
      group_by_cover(single_feed_fares(tt, nullptr, *results.begin())),
      [&](cover_group const& o) {
        return std::pair{profiles(tt, o), cover_shape(o.transfers_)};
      });
}

// Legs T1, T2, T3 (lines 1-3) in network G, T4 (air) in network H, each leg
// 3.00. Discount transfers (A+AB+B): G->G -1.00 (unlimited), G->H -5.00.
constexpr auto const kRepeatedAndOtherRuleFares = R"(
# networks.txt
network_id,network_name
G,G
H,H

# route_networks.txt
network_id,route_id
G,line1
G,line2
G,line3
H,air

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
g,G Ticket,ticket,3.00,EUR
h,H Ticket,ticket,3.00,EUR
gg,G-G Discount,ticket,-1.00,EUR
gh,G-H Discount,ticket,-5.00,EUR

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg_g,G,g
lg_h,H,h

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg_g,lg_g,-1,,,1,gg
lg_g,lg_h,,,,1,gh
)";

TEST(fares, transfer_chain_repeats_and_switches_rules) {
  // The G->G rule (A+AB+B, unlimited) spans the consecutive changes T1 -> T2
  // and T2 -> T3, so its discount -1.00 counts once, every leg still pays its
  // own ticket (A + AB + B + C). One transfer [T1,T2,T3,T4] with G->G, G->G,
  // G->H: 3 + (-1 + 3) + 3 + (-5 + 3) = 6.00 (the G->H discount -5.00 exceeds
  // the H fare, but the transfer's total stays positive). Cutting it after T2
  // costs the same ([T1,T2] = 5.00 + [T3,T4] = 1.00), as does T1 + [T2,T3,T4]
  // (3.00 + 3.00); staying with G->G only ([T1,T2,T3] = 8.00 + T4 = 11.00)
  // loses the G->H discount. Of the tied covers, [T1,T2] + [T3,T4] wins (a
  // transfer from T1 wins over the standalone T1, the longer transfer from T1
  // is not cheaper). Same cover for the default traveler and ticket holders
  // (fare media: ticket = 0).
  auto const ticket =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ(
      (option_shapes_t{{{{fare_profile{}, 6000, "EUR"}, {ticket, 6000, "EUR"}},
                        {{true, 2U}, {true, 2U}}}}),
      fare_shapes(kRepeatedAndOtherRuleFares, "E",
                  unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

TEST(fares, unresolved_leg_rule_is_dropped) {
  // The Naolib-like fares (free on weekends via the timeframe group
  // weekend-free, rule priority 1), but the timeframe references a service
  // that does not exist. The free rule can't be resolved and must be dropped,
  // not turned into a rule without timeframe (= free every day).
  auto fares = std::string{kCheapestTransferFares};
  auto const tf = std::string_view{"weekend-free,0:00:00,24:00:00,weekend"};
  fares.replace(fares.find(tf), tf.size(),
                "weekend-free,0:00:00,24:00:00,no_such_service");

  // Wednesday: priced as without the free rule, the same as in
  // cheapest_transfer_or_separate_legs: 1h transfer for the first two legs,
  // 1h for the third, total 3.60 for the default traveler and the paper ticket
  // (fare media: ticket = 0). With the free rule active, all legs would be
  // free (total 0).
  auto const ticket =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ(
      (option_shapes_t{{{{fare_profile{}, 3600, "EUR"}, {ticket, 3600, "EUR"}},
                        {{true, 2U}, {false, 1U}}}}),
      fare_shapes(fares, "D", unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

// Naolib-like: T1 and T2 (network 1) are free on weekends (rule priority),
// otherwise 1h ticket (1.80) which also is the transfer product (AB, 1h).
// T3 (network 2) only has a product for the non-default rider category
// "reduced", i.e. no price for the default traveler.
constexpr auto const kUnpricedLegFares = R"(
# rider_categories.txt
rider_category_id,rider_category_name,is_default_fare_category,eligibility_url
adult,Adult,1,
reduced,Reduced,0,

# networks.txt
network_id,network_name
1,Naolib
2,School

# route_networks.txt
network_id,route_id
1,line1
1,line2
2,line3

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1
none,No ticket needed,0

# fare_products.txt
fare_product_id,fare_product_name,amount,currency,fare_media_id,rider_category_id
1h,1h,1.80,EUR,ticket,
gratuit,Gratuit,0.00,EUR,none,
school,School,1.00,EUR,ticket,reduced

# timeframes.txt
timeframe_group_id,start_time,end_time,service_id
weekend-free,0:00:00,24:00:00,weekend

# fare_leg_rules.txt
leg_group_id,network_id,from_timeframe_group_id,to_timeframe_group_id,fare_product_id,rule_priority
general_network,1,,,1h,
general_network,1,weekend-free,weekend-free,gratuit,1
school_network,2,,,school,

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
general_network,general_network,-1,3600,0,2,1h
)";

TEST(fares, unpriced_leg_does_not_decide_other_legs) {
  // Saturday: T1 and T2 are free, T3 has no price for the default traveler.
  // Every cover contains T3, so it must not influence how T1 and T2 are
  // covered: both stay free (standalone) instead of the paid 1h transfer
  // [T1,T2]. T3 is listed standalone with its (reduced) product.
  auto const options = fare_shapes(
      kUnpricedLegFares, "D", unixtime_t{sys_days{2022_y / April / 2} + 10h});
  EXPECT_EQ((cover_shape_t{{false, 1U}, {false, 1U}, {false, 1U}}),
            options.front().second);

  // Nothing to buy for T3 (no product for the default traveler: default rider
  // category Adult = 0, any fare media): counted as free, total 0 in the
  // currency of the free tickets for T1 and T2.
  EXPECT_EQ((profile_summary_t{fare_profile{rider_category_idx_t{0U},
                                            fare_media_idx_t::invalid()},
                               0, "EUR"}),
            options.front().first.front());
}

namespace {

// GTFS fare_product_ids per effective fare leg of the bought products
// (`list` = &fare_leg_products::picked_) or the alternatives
// (&fare_leg_products::alternatives_).
std::vector<std::vector<std::string>> fare_leg_product_ids(
    timetable const& tt,
    feed_fares const& s,
    vector_map<effective_fare_leg_idx_t, fare_leg_products> const&
        products_per_leg,
    std::vector<fare_product_ref> fare_leg_products::* const list) {
  auto const& f = tt.fares_[s.src_];
  return utl::to_vec(products_per_leg, [&](fare_leg_products const& x) {
    return utl::to_vec(x.*list, [&](fare_product_ref const& y) {
      return std::string{tt.strings_.get(f.fare_product_id_[y.product_idx_])};
    });
  });
}

// Effective fare legs of the profile without leg rules: the legs covered by
// their fare transfer, which list no leg products.
std::vector<effective_fare_leg_idx_t> legs_without_leg_rules(
    fare_profile const& o) {
  auto legs = std::vector<effective_fare_leg_idx_t>{};
  for (auto l = effective_fare_leg_idx_t{0U}; l != o.leg_rules_.size(); ++l) {
    if (o.leg_rules_[l].empty()) {
      legs.push_back(l);
    }
  }
  return legs;
}

// Effective fare legs marked as unpriced in the profile.
std::vector<effective_fare_leg_idx_t> unpriced_legs(fare_profile const& p) {
  auto legs = std::vector<effective_fare_leg_idx_t>{};
  for (auto l = effective_fare_leg_idx_t{0U}; l != p.fare_leg_products_.size();
       ++l) {
    if (p.fare_leg_products_[l].unpriced_) {
      legs.push_back(l);
    }
  }
  return legs;
}

// Fare profile of the only journey from A to D for the fare media `media`
// (no rider category); all profiles share one cover.
fare_profile picked_profile(feed_fares const& s, fare_media_idx_t const media) {
  EXPECT_EQ(1U, group_by_cover(s).size());
  auto const& profiles = s.profiles_;
  auto const it =
      utl::find(profiles, fare_profile{rider_category_idx_t::invalid(), media});
  EXPECT_NE(end(profiles), it);
  return *it;
}

}  // namespace

TEST(fares, profile_picked_products_and_unpriced_legs) {
  // Same Saturday journey as unpriced_leg_does_not_decide_other_legs. The
  // default profile picks the free product of T1 and T2 (fare media "No ticket
  // needed" = 1) and has no product for T3 (effective fare leg 2).
  auto const tt = loader::load(
      mem_dir::read(fmt::format("{}{}", kBasicTimetable, kUnpricedLegFares)),
      {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(
      tt, nullptr, "A", "D", unixtime_t{sys_days{2022_y / April / 2} + 10h});
  ASSERT_EQ(1U, results.size());
  auto const s = single_feed_fares(tt, nullptr, *results.begin());
  ASSERT_FALSE(s.profiles_.empty());
  auto const& p = s.profiles_.front();
  EXPECT_EQ(
      (fare_profile{rider_category_idx_t{0U}, fare_media_idx_t::invalid()}), p);
  EXPECT_EQ(
      (std::vector<std::vector<std::string>>{{"gratuit"}, {"gratuit"}, {}}),
      fare_leg_product_ids(tt, s, p.fare_leg_products_,
                           &fare_leg_products::picked_));
  for (auto const l :
       {effective_fare_leg_idx_t{0U}, effective_fare_leg_idx_t{1U}}) {
    ASSERT_EQ(1U, p.fare_leg_products_[l].picked_.size());
    EXPECT_EQ(fare_media_idx_t{1U},
              p.fare_leg_products_[l].picked_.front().product_->media_);
  }
  EXPECT_EQ(std::vector{effective_fare_leg_idx_t{2U}}, unpriced_legs(p));

  // The unpriced leg is a key of the feed fares' legs: T3 from C to D.
  auto const& t3 = s.legs_[unpriced_legs(p).front()];
  ASSERT_EQ(1U, t3.size());
  EXPECT_EQ("C", tt.locations_.ids_[t3.front().from_].view());
  EXPECT_EQ("D", tt.locations_.ids_[t3.front().to_].view());
}

TEST(fares, leg_without_rule_is_unpriced) {
  // Same Saturday journey A -> D as profile_picked_products_and_unpriced_legs,
  // but without the leg rule of the school network: T3 (line3) matches no leg
  // rule at all. It can't be priced, so it is reported as unpriced (effective
  // fare leg 2) instead of silently counting as free.
  auto fares = std::string{kUnpricedLegFares};
  auto const school_rule = std::string_view{"school_network,2,,,school,\n"};
  fares.erase(fares.find(school_rule), school_rule.size());
  auto const tt =
      loader::load(mem_dir::read(fmt::format("{}{}", kBasicTimetable, fares)),
                   {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(
      tt, nullptr, "A", "D", unixtime_t{sys_days{2022_y / April / 2} + 10h});
  ASSERT_EQ(1U, results.size());
  auto const s = single_feed_fares(tt, nullptr, *results.begin());
  auto const& p = s.profiles_.front();
  EXPECT_EQ(
      (fare_profile{rider_category_idx_t{0U}, fare_media_idx_t::invalid()}), p);
  EXPECT_EQ(std::vector{effective_fare_leg_idx_t{2U}}, unpriced_legs(p));
}

// T1 (network N1): single 2.00 for everyone. T2 (network N2): only a product
// for the non-default rider category "reduced" (1.00). A+AB transfer N1 -> N2
// with a transfer product for everyone (0.50). Rider categories: adult = 0
// (default), reduced = 1; fare media: ticket = 0.
constexpr auto const kTransferPricesUnpricedLegFares = R"(
# rider_categories.txt
rider_category_id,rider_category_name,is_default_fare_category,eligibility_url
adult,Adult,1,
reduced,Reduced,0,

# networks.txt
network_id,network_name
N1,N1
N2,N2

# route_networks.txt
network_id,route_id
N1,line1
N2,line2

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency,rider_category_id
single,Single,ticket,2.00,EUR,
school,School,ticket,1.00,EUR,reduced
transfer,Transfer,ticket,0.50,EUR,

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg1,N1,single
lg2,N2,school

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg1,lg2,,,,0,transfer
)";

TEST(fares, transfer_beats_unpriced_leg) {
  // The default traveler has no price for T2 alone, but the transfer covers it:
  // 2.00 + 0.50 = 2.50 for both legs, instead of T1 (2.00) with T2 unpriced.
  // Reduced: transfer 2.50 instead of 2.00 + 1.00. All profiles share the
  // transfer. Products without a rider category (Single, Transfer) count for
  // the default rider category Adult (0): default traveler = Adult with any
  // fare media, plus Adult and Reduced with the ticket.
  auto const ticket = [](rider_category_idx_t const category) {
    return fare_profile{category, fare_media_idx_t{0U}};
  };
  EXPECT_EQ((option_shapes_t{{{{fare_profile{rider_category_idx_t{0U},
                                             fare_media_idx_t::invalid()},
                                2500, "EUR"},
                               {ticket(rider_category_idx_t{0U}), 2500, "EUR"},
                               {ticket(rider_category_idx_t{1U}), 2500, "EUR"}},
                              {{true, 2U}}}}),
            fare_shapes(kTransferPricesUnpricedLegFares, "C",
                        unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

// Feed with rule priority. Stop A is in the areas X and Y, the only leg rule
// (network N) has no areas.
constexpr auto const kStopInTwoAreasFares = R"(
# areas.txt
area_id,area_name
X,X
Y,Y

# stop_areas.txt
area_id,stop_id
X,A
Y,A

# networks.txt
network_id,network_name
N,N

# route_networks.txt
network_id,route_id
N,line1

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
single,Single,ticket,2.00,EUR

# fare_leg_rules.txt
leg_group_id,network_id,from_area_id,to_area_id,fare_product_id,rule_priority
lg,N,,,single,0
)";

TEST(fares, leg_rule_listed_once) {
  // T1 starts at A: the rule without areas is found for both areas of A (X and
  // Y), but the leg lists it once.
  auto const tt = loader::load(
      mem_dir::read(fmt::format("{}{}", kBasicTimetable, kStopInTwoAreasFares)),
      {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(
      tt, nullptr, "A", "B", unixtime_t{sys_days{2022_y / March / 30} + 10h});
  ASSERT_EQ(1U, results.size());
  auto const o =
      group_by_cover(single_feed_fares(tt, nullptr, *results.begin())).front();
  ASSERT_EQ(1U, o.transfers_.size());
  EXPECT_EQ(1U, o.leg_rules_.front().size());
}

// Two rider categories, none flagged as default. T1 and T2 (network G) each
// have an adult (3.00) and a senior (1.00) product in separate leg groups.
// Free transfer (A+AB without transfer product) only for senior tickets.
constexpr auto const kNoDefaultCategoryFares = R"(
# rider_categories.txt
rider_category_id,rider_category_name,is_default_fare_category,eligibility_url
adult,Adult,0,
senior,Senior,0,

# networks.txt
network_id,network_name
G,G

# route_networks.txt
network_id,route_id
G,line1
G,line2

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency,rider_category_id
adult,Adult Ticket,ticket,3.00,EUR,adult
senior,Senior Ticket,ticket,1.00,EUR,senior

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg_adult,G,adult
lg_senior,G,senior

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg_senior,lg_senior,-1,,,0,
)";

TEST(fares, no_default_rider_category_no_reduced_prices) {
  // Without a default category, neither adult nor senior products are
  // available to the default traveler. The senior transfer (1.00 instead of
  // 2.00 for two senior tickets) must not be the default traveler's cover:
  // separate legs, nothing to buy (counted as free, total 0, no currency as
  // there is no ticket). Rider categories: adult = 0, senior = 1. Adults (no
  // transfer) share the separate legs with the default traveler (2 adult
  // tickets, 6.00), seniors get the transfer (1 senior ticket, 1.00).
  auto const adult =
      fare_profile{rider_category_idx_t{0U}, fare_media_idx_t{0U}};
  auto const senior =
      fare_profile{rider_category_idx_t{1U}, fare_media_idx_t{0U}};
  EXPECT_EQ((option_shapes_t{{{{fare_profile{}, 0, ""}, {adult, 6000, "EUR"}},
                              {{false, 1U}, {false, 1U}}},
                             {{{senior, 1000, "EUR"}}, {{true, 2U}}}}),
            fare_shapes(kNoDefaultCategoryFares, "C",
                        unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

// T1 (line1, network N1) is sold in EUR (2.00), T2 (line2, network N2) in CHF
// (3.00). Without transfer rules, each leg is paid on its own.
constexpr auto const kTwoCurrencyFares = R"(
# networks.txt
network_id,network_name
N1,N1
N2,N2

# route_networks.txt
network_id,route_id
N1,line1
N2,line2

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
eur,Euro Ticket,ticket,2.00,EUR
chf,Franc Ticket,ticket,3.00,CHF

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg_eur,N1,eur
lg_chf,N2,chf
)";

TEST(fares, different_currencies_no_total) {
  // The default traveler and the ticket profile both buy one ticket per leg
  // (separate legs), but 2.00 EUR + 3.00 CHF has no sum: no total and no
  // currency for either.
  auto const ticket =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ((option_shapes_t{{{{fare_profile{}, std::nullopt, ""},
                               {ticket, std::nullopt, ""}},
                              {{false, 1U}, {false, 1U}}}}),
            fare_shapes(kTwoCurrencyFares, "C",
                        unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

// T1, T2, T3 (network N) each cost 1.50 (single). One transfer rule N -> N
// with fare_transfer_type=2 (AB): transfer product 2.00, unlimited transfers,
// no duration limit.
constexpr auto const kRepeatedAbTransferFares = R"(
# networks.txt
network_id,network_name
N,N

# route_networks.txt
network_id,route_id
N,line1
N,line2
N,line3

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
single,Single,ticket,1.50,EUR
transfer,Transfer,ticket,2.00,EUR

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg,N,single

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg,lg,-1,,,2,transfer
)";

TEST(fares, ab_transfer_spans_consecutive_changes) {
  // GTFS fare_transfer_rules.txt, transfer_count=-1: the AB rule N -> N spans
  // both changes T1 -> T2 -> T3 as one transfer, its transfer product 2.00 is
  // bought once (like a time ticket valid for all rides). Covers: separate
  // legs 4.50, [T1,T2] + T3 = 2.00 + 1.50 = 3.50, [T1,T2,T3] = 2.00 (paying
  // the transfer product per change would cost 4.00). Default traveler and
  // ticket holders (fare media: ticket = 0) share the cover.
  auto const ticket =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ(
      (option_shapes_t{{{{fare_profile{}, 2000, "EUR"}, {ticket, 2000, "EUR"}},
                        {{true, 3U}}}}),
      fare_shapes(kRepeatedAbTransferFares, "D",
                  unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

namespace {

// Legs T1 (A -> B) and T2 (B -> C) of network N. Fare media: ticket = 0,
// app = 1. Three leg rules, sorted by the price of their first product row:
// Single (rule 0: ticket 1.50, app 1.40), Flex (rule 1: ticket 3.00,
// app 1.00) and Day pass (rule 2: ticket 6.00). A+AB transfer N -> N with
// the transfer product Transfer (ticket 0.50, app 0.30).
constexpr auto const kAlternativeRulesFares = R"(
# networks.txt
network_id,network_name
N,N

# route_networks.txt
network_id,route_id
N,line1
N,line2

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1
app,App,4

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
single,Single,ticket,1.50,EUR
single,Single,app,1.40,EUR
flex,Flex,ticket,3.00,EUR
flex,Flex,app,1.00,EUR
day,Day pass,ticket,6.00,EUR
transfer,Transfer,ticket,0.50,EUR
transfer,Transfer,app,0.30,EUR

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg,N,single
lg,N,flex
lg,N,day

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg,lg,-1,,,0,transfer
)";

}  // namespace

TEST(fares, cheapest_rule_and_row_per_profile) {
  auto const tt =
      loader::load(mem_dir::read(fmt::format("{}{}", kBasicTimetable,
                                             kAlternativeRulesFares)),
                   {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(
      tt, nullptr, "A", "C", unixtime_t{sys_days{2022_y / March / 30} + 10h});
  ASSERT_EQ(1U, results.size());

  // One cover group, one transfer covering both legs, which keeps all three leg
  // rules as alternatives (all in leg group lg).
  auto const s = single_feed_fares(tt, nullptr, *results.begin());
  auto const options = group_by_cover(s);
  ASSERT_EQ(1U, options.size());
  auto const& o = options.front();
  ASSERT_EQ(1U, o.transfers_.size());
  ASSERT_EQ(2U, o.transfers_.front().legs_.size());
  EXPECT_EQ(3U, o.leg_rules_[o.transfers_.front().legs_.from_].size());

  // All travelers take the transfer (A+AB: first leg + transfer product), each
  // with the cheapest rule and product row applicable to their media. The
  // default traveler (any media) and the app pick the app rows: Flex (1.00,
  // not Single 1.40) + Transfer 0.30 = 1.30 (vs. 2 x 1.00). The ticket
  // traveler picks the ticket rows: Single (1.50, not Flex 3.00) + Transfer
  // 0.50 = 2.00 (vs. 2 x 1.50). The Day pass is an alternative nobody picks.
  auto const ticket =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  auto const app =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{1U}};
  EXPECT_EQ((std::vector<profile_summary_t>{{fare_profile{}, 1300, "EUR"},
                                            {ticket, 2000, "EUR"},
                                            {app, 1300, "EUR"}}),
            profiles(tt, o));

  // Alternatives for T1: every other product of its leg rules that the
  // profile can buy (cheapest record each), sorted by price. Ticket: Flex
  // (3.00), Day pass (6.00). App: Single (1.40); the Day pass has no app row.
  // Default traveler (any media): Single (app, 1.40), Day pass (ticket, 6.00).
  // T2 is covered by the transfer: no alternatives.
  auto const alternatives = [&](fare_profile const& pr) {
    auto const it = utl::find(o.profiles_, pr);
    EXPECT_NE(end(o.profiles_), it);
    return fare_leg_product_ids(tt, s, it->fare_leg_products_,
                                &fare_leg_products::alternatives_);
  };
  using ids_t = std::vector<std::vector<std::string>>;
  EXPECT_EQ((ids_t{{"flex", "day"}, {}}), alternatives(ticket));
  EXPECT_EQ((ids_t{{"single"}, {}}), alternatives(app));
  EXPECT_EQ((ids_t{{"single", "day"}, {}}), alternatives(fare_profile{}));
}

// MBTA-like: T1 and T3 are buses (1.70), T2 is the subway (2.40). Two
// different A+AB rules: bus -> subway with an upgrade product (0.70), subway ->
// bus free, both within 2h of the first departure.
constexpr auto const kDifferentRulesFares = R"(
# networks.txt
network_id,network_name
bus,Bus
subway,Subway

# route_networks.txt
network_id,route_id
bus,line1
subway,line2
bus,line3

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
card,Card,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
bus,Bus,card,1.70,USD
subway,Subway,card,2.40,USD
upgrade,Upgrade,card,0.70,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg_bus,bus,bus
lg_subway,subway,subway

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg_bus,lg_subway,,7200,1,0,upgrade
lg_subway,lg_bus,,7200,1,0,
)";

TEST(fares, transfer_chains_different_rules) {
  // Bus -> subway -> bus. Each transfer is processed with its own rule (GTFS:
  // A > B = A + AB, B > C = S + BC): 1.70 + 0.70 = 2.40 for bus -> subway, then
  // + 0 for subway -> bus. One transfer covers all three legs, total 2.40 for
  // the default traveler and card holders (fare media: card = 0). With one
  // rule per transfer, the best cover would be [T1,T2] + T3 or T1 + [T2,T3],
  // both 4.10.
  auto const card =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ(
      (option_shapes_t{{{{fare_profile{}, 2400, "USD"}, {card, 2400, "USD"}},
                        {{true, 3U}}}}),
      fare_shapes(kDifferentRulesFares, "D",
                  unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

// Bay Area-like: T1 is BART (4.00), T2 and T3 are Muni (2.85 each). BART ->
// Muni is A+AB+B with an interagency credit (-2.85), Muni -> Muni is A+AB
// without product (free, unlimited), both within 2h of the first departure.
constexpr auto const kMixedTransferTypesFares = R"(
# networks.txt
network_id,network_name
BA,BART
SF,Muni

# route_networks.txt
network_id,route_id
BA,line1
SF,line2
SF,line3

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
clipper,Clipper,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
bart,BART,clipper,4.00,USD
muni,Muni,clipper,2.85,USD
credit,Interagency credit,clipper,-2.85,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg_ba,BA,bart
lg_sf,SF,muni

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg_ba,lg_sf,,7200,1,1,credit
lg_sf,lg_sf,-1,7200,1,0,
)";

TEST(fares, transfer_chains_mixed_transfer_types) {
  // BART -> Muni -> Muni: A > B with A+AB+B, then B > C with A+AB (GTFS:
  // S + BC): 4.00 - 2.85 + 2.85 + 0 = 4.00. One transfer covers all three
  // legs, total 4.00 for the default traveler and Clipper (fare media:
  // clipper = 0). With one rule per transfer, the best cover would be
  // [T1,T2] + T3 or T1 + [T2,T3], both 6.85.
  auto const clipper =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ(
      (option_shapes_t{{{{fare_profile{}, 4000, "USD"}, {clipper, 4000, "USD"}},
                        {{true, 3U}}}}),
      fare_shapes(kMixedTransferTypesFares, "D",
                  unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

TEST(fares, picked_products_sum_up_to_total) {
  // BART -> Muni -> Muni as in transfer_chains_mixed_transfer_types, for
  // Clipper holders (fare media: clipper = 0). Picked products per leg: T1
  // BART (4.00); change into T2: interagency credit (-2.85) and Muni for T2
  // (2.85, A+AB+B pays B); change into T3: rule without transfer product, T3
  // itself is covered (A+AB), so T3 is the only covered leg. The picked
  // products add up to the total 4.00.
  auto const tt =
      loader::load(mem_dir::read(fmt::format("{}{}", kBasicTimetable,
                                             kMixedTransferTypesFares)),
                   {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(
      tt, nullptr, "A", "D", unixtime_t{sys_days{2022_y / March / 30} + 10h});
  ASSERT_EQ(1U, results.size());
  auto const s = single_feed_fares(tt, nullptr, *results.begin());
  auto const p = picked_profile(s, fare_media_idx_t{0U});
  EXPECT_EQ(
      (std::vector<std::vector<std::string>>{{"bart"}, {"credit", "muni"}, {}}),
      fare_leg_product_ids(tt, s, p.fare_leg_products_,
                           &fare_leg_products::picked_));
  EXPECT_EQ(std::vector{effective_fare_leg_idx_t{2U}},
            legs_without_leg_rules(s.profiles_.front()));
  ASSERT_TRUE(p.total_.has_value());
  EXPECT_EQ(4000, p.total_->amount_);
}

TEST(fares, picked_products_ab_transfer) {
  // Cover [T1,T2,T3] from ab_transfer_spans_consecutive_changes, for ticket
  // holders (fare media: ticket = 0). One AB transfer over all three legs: all
  // legs are covered, no leg gets a leg product. The AB transfer product is
  // picked once and bought at the first leg (T1), where the traveler starts
  // with it; the changes into T2 and T3 are covered by it. Total 2.00.
  auto const tt =
      loader::load(mem_dir::read(fmt::format("{}{}", kBasicTimetable,
                                             kRepeatedAbTransferFares)),
                   {2022_y / January / 1, 2022_y / December / 1});
  auto const results = raptor_search(
      tt, nullptr, "A", "D", unixtime_t{sys_days{2022_y / March / 30} + 10h});
  ASSERT_EQ(1U, results.size());
  auto const s = single_feed_fares(tt, nullptr, *results.begin());
  auto const p = picked_profile(s, fare_media_idx_t{0U});
  EXPECT_EQ((std::vector<std::vector<std::string>>{{"transfer"}, {}, {}}),
            fare_leg_product_ids(tt, s, p.fare_leg_products_,
                                 &fare_leg_products::picked_));
  EXPECT_EQ(
      (std::vector{effective_fare_leg_idx_t{0U}, effective_fare_leg_idx_t{1U},
                   effective_fare_leg_idx_t{2U}}),
      legs_without_leg_rules(s.profiles_.front()));
  ASSERT_TRUE(p.total_.has_value());
  EXPECT_EQ(2000, p.total_->amount_);
}

// Bay Area-like: T1 is BART, T2 is Muni. Rider categories: adult = 0
// (default), youth = 1, senior = 2; fare media: clipper = 0. Fares adult /
// youth / senior: BART 4.00 / 2.65 / 1.95, Muni 2.85 / 0.00 / 1.40. BART ->
// Muni is A+AB+B with an interagency credit of -2.85 for all rider categories.
constexpr auto const kTransferCreditFares = R"(
# rider_categories.txt
rider_category_id,rider_category_name,is_default_fare_category,eligibility_url
adult,Adult,1,
youth,Youth,0,
senior,Senior,0,

# networks.txt
network_id,network_name
BA,BART
SF,Muni

# route_networks.txt
network_id,route_id
BA,line1
SF,line2

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
clipper,Clipper,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency,rider_category_id
bart,BART,clipper,4.00,USD,adult
bart,BART,clipper,2.65,USD,youth
bart,BART,clipper,1.95,USD,senior
muni,Muni,clipper,2.85,USD,adult
muni,Muni,clipper,0.00,USD,youth
muni,Muni,clipper,1.40,USD,senior
credit,Interagency credit,clipper,-2.85,USD,

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg_ba,BA,bart
lg_sf,SF,muni

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id
lg_ba,lg_sf,,7200,1,1,credit
)";

TEST(fares, transfer_total_not_negative) {
  // The credit applies in full, only a transfer's total can't become negative:
  // adults 4.00 - 2.85 + 2.85 = 4.00, youth 2.65 - 2.85 + 0.00 = -0.20 -> 0.00,
  // seniors 1.95 - 2.85 + 1.40 = 0.50. All take the transfer (cheaper than the
  // separate legs). The default traveler (default category Adult, any fare
  // media) pays the adult fares. The credit has no rider category: it counts
  // for every category and creates no profile of its own.
  auto const clipper = [](std::uint32_t const category) {
    return fare_profile{rider_category_idx_t{category}, fare_media_idx_t{0U}};
  };
  EXPECT_EQ((option_shapes_t{{{{fare_profile{rider_category_idx_t{0U},
                                             fare_media_idx_t::invalid()},
                                4000, "USD"},
                               {clipper(0U), 4000, "USD"},
                               {clipper(1U), 0, "USD"},
                               {clipper(2U), 500, "USD"}},
                              {{true, 2U}}}}),
            fare_shapes(kTransferCreditFares, "C",
                        unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

// T1 and T2 (network N). Fare media: ticket = 0, app = 1. Single: ticket 1.50,
// app 1.40. A+AB transfer N -> N with the transfer product: ticket 0.20, app
// 0.30. fare_media_behavior is empty (= same fare media on both legs).
constexpr auto const kSameMediaFares = R"(
# networks.txt
network_id,network_name
N,N

# route_networks.txt
network_id,route_id
N,line1
N,line2

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1
app,App,4

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
single,Single,ticket,1.50,EUR
single,Single,app,1.40,EUR
transfer,Transfer,ticket,0.20,EUR
transfer,Transfer,app,0.30,EUR

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg,N,single

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id,fare_media_behavior
lg,lg,-1,,,0,transfer,
)";

TEST(fares, transfer_requires_same_media) {
  auto const ticket =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  auto const app =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{1U}};
  auto const start = unixtime_t{sys_days{2022_y / March / 30} + 10h};

  // Same fare media for the whole transfer: ticket 1.50 + 0.20 = 1.70 or app
  // 1.40 + 0.30 = 1.70. The default traveler (any media) can't combine the
  // cheaper app single (1.40) with the cheaper ticket transfer (0.20).
  EXPECT_EQ((option_shapes_t{{{{fare_profile{}, 1700, "EUR"},
                               {ticket, 1700, "EUR"},
                               {app, 1700, "EUR"}},
                              {{true, 2U}}}}),
            fare_shapes(kSameMediaFares, "C", start));

  // fare_media_behavior=1 (any fare media): the default traveler combines app
  // single and ticket transfer, 1.40 + 0.20 = 1.60. Ticket and app holders
  // only have their own media: 1.70.
  auto any_media = std::string{kSameMediaFares};
  auto const rule = std::string_view{"lg,lg,-1,,,0,transfer,\n"};
  any_media.replace(any_media.find(rule), rule.size(),
                    "lg,lg,-1,,,0,transfer,1\n");
  EXPECT_EQ((option_shapes_t{{{{fare_profile{}, 1600, "EUR"},
                               {ticket, 1700, "EUR"},
                               {app, 1700, "EUR"}},
                              {{true, 2U}}}}),
            fare_shapes(any_media, "C", start));
}

// Bay Area-like: T1 is Caltrain (single 5.00, monthly pass 150.00), T2 is AC
// Transit (2.50), fare media: clipper = 0. Free A+AB transfer Caltrain -> AC
// only for monthly pass holders: filter_fare_product_id (not in GTFS, used by
// MBTA and the Bay Area feed) names the product required on the leg before
// the transfer.
constexpr auto const kPassOnlyTransferFares = R"(
# networks.txt
network_id,network_name
CT,Caltrain
AC,AC Transit

# route_networks.txt
network_id,route_id
CT,line1
AC,line2

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
clipper,Clipper,2

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
ct_single,Caltrain single,clipper,5.00,USD
ct_month,Caltrain monthly pass,clipper,150.00,USD
ac_single,AC single,clipper,2.50,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg_ct,CT,ct_single
lg_ct,CT,ct_month
lg_ac,AC,ac_single

# fare_transfer_rules.txt
from_leg_group_id,to_leg_group_id,transfer_count,duration_limit,duration_limit_type,fare_transfer_type,fare_product_id,filter_fare_product_id
lg_ct,lg_ac,,7200,1,0,,ct_month
)";

TEST(fares, transfer_filter_fare_product) {
  // The free transfer needs the monthly pass on T1 (150.00), so single fare
  // riders pay both legs separately: 5.00 + 2.50 = 7.50. Without the filter,
  // the Caltrain single would include the AC leg (5.00).
  auto const clipper =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ(
      (option_shapes_t{{{{fare_profile{}, 7500, "USD"}, {clipper, 7500, "USD"}},
                        {{false, 1U}, {false, 1U}}}}),
      fare_shapes(kPassOnlyTransferFares, "C",
                  unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

// T1 (network N): a single ticket (2.00) and a free product whose leg rule has
// the MBTA extension transfer_only=1 (not in GTFS).
constexpr auto const kTransferOnlyFares = R"(
# networks.txt
network_id,network_name
N,N

# route_networks.txt
network_id,route_id
N,line1

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
ticket,Ticket,1

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
single,Single,ticket,2.00,EUR
free,Free,ticket,0.00,EUR

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id,transfer_only
lg,N,single,
lg_free,N,free,1
)";

TEST(fares, transfer_only_rule_is_dropped) {
  // The transfer_only rule is dropped by the loader, so T1 costs 2.00 for the
  // default traveler and ticket holders (fare media: ticket = 0). Applied
  // without its condition, the free rule would make T1 free (total 0).
  auto const ticket =
      fare_profile{rider_category_idx_t::invalid(), fare_media_idx_t{0U}};
  EXPECT_EQ(
      (option_shapes_t{{{{fare_profile{}, 2000, "EUR"}, {ticket, 2000, "EUR"}},
                        {{false, 1U}}}}),
      fare_shapes(kTransferOnlyFares, "B",
                  unixtime_t{sys_days{2022_y / March / 30} + 10h}));
}

namespace {

// CSV escaping: a quote inside a quoted field is written twice ("").
constexpr auto const kQuotedNames = R"(
# networks.txt
network_id,network_name
N,"Net ""1"""

# route_networks.txt
network_id,route_id
N,line1

# areas.txt
area_id,area_name
a,"Area ""X"""

# fare_media.txt
fare_media_id,fare_media_name,fare_media_type
card,"Card ""Plus""",2

# rider_categories.txt
rider_category_id,rider_category_name,is_default_fare_category,eligibility_url
adult,"Adult ""18+""",1,

# fare_products.txt
fare_product_id,fare_product_name,fare_media_id,amount,currency
pass,"Muni 1-month ""A"" pass",card,104.00,USD

# fare_leg_rules.txt
leg_group_id,network_id,fare_product_id
lg,N,pass
)";

}  // namespace

TEST(fares, quoted_names_are_unescaped) {
  auto const tt = loader::load(
      mem_dir::read(fmt::format("{}{}", kBasicTimetable, kQuotedNames)),
      {2022_y / January / 1, 2022_y / December / 1});
  ASSERT_EQ(1U, tt.fares_.size());
  auto const& f = tt.fares_[source_idx_t{0}];

  // The display names are stored without the CSV escaping.
  EXPECT_EQ("Muni 1-month \"A\" pass",
            tt.strings_.get(f.fare_products_[fare_product_idx_t{0}][0].name_));
  EXPECT_EQ("Card \"Plus\"",
            tt.strings_.get(f.fare_media_[fare_media_idx_t{0}].name_));
  EXPECT_EQ(
      "Adult \"18+\"",
      tt.strings_.get(f.rider_categories_[rider_category_idx_t{0}].name_));
  EXPECT_EQ("Net \"1\"", tt.strings_.get(f.networks_[network_idx_t{0}].name_));
  EXPECT_EQ("Area \"X\"", tt.strings_.get(tt.areas_[area_idx_t{0}].name_));
}
