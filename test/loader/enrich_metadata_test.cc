#include "gtest/gtest.h"

#include <string>
#include <string_view>
#include <vector>

#include "fmt/format.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/load.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_resolve_run.h"
#include "nigiri/timetable.h"

#include "../transfer_rules_util.h"

using namespace nigiri;
using namespace nigiri::loader;

// A feed of a line A -> B (ride: 20 min), all feeds have their stops at the
// same place. Modelled after the two feeds in Transitous issue 2896:
// - DELFI has trip_short_name and route_color
// - HVV has neither, but its stops have a platform
struct enrich_route {
  std::string_view id_;
  std::string_view short_name_;
  std::string_view long_name_;
  std::string_view color_;
};

struct enrich_trip {
  std::string_view id_;
  std::string_view route_;
  std::string_view short_name_;
  unsigned dep_hour_;
  unsigned day_;  // runs on day_ .. day_ + n_days_ - 1 (0 = kDay)
  unsigned n_days_;
};

mem_dir enrich_feed(std::string_view const platform,
                    std::vector<enrich_route> const& routes,
                    std::vector<enrich_trip> const& trips) {
  auto s = fmt::format(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
AG,Agency,https://example.com,Europe/Berlin

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,platform_code
A,A,50.0,6.0,{0}
B,B,50.0,6.5,{0}

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type,route_color,route_text_color
)",
                       platform);
  for (auto const& r : routes) {
    s += fmt::format("{},AG,{},{},2,{},\n", r.id_, r.short_name_, r.long_name_,
                     r.color_);
  }
  s += "\n# calendar_dates.txt\nservice_id,date,exception_type\n";
  for (auto const& t : trips) {
    for (auto i = 0U; i != t.n_days_; ++i) {
      s += fmt::format(
          "S_{},{},1\n", t.id_,
          date::format("%Y%m%d", test::kDay + date::days{t.day_ + i}));
    }
  }
  s += "\n# trips.txt\nroute_id,service_id,trip_id,trip_short_name\n";
  for (auto const& t : trips) {
    s += fmt::format("{},S_{},{},{}\n", t.route_, t.id_, t.id_, t.short_name_);
  }
  s += "\n# stop_times.txt\n"
       "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n";
  for (auto const& t : trips) {
    s += fmt::format("{0},{1:02}:00:00,{1:02}:00:00,A,1\n", t.id_, t.dep_hour_);
    s += fmt::format("{0},{1:02}:20:00,{1:02}:20:00,B,2\n", t.id_, t.dep_hour_);
  }
  return mem_dir::read(s);
}

// What the de-DELFI script of Transitous does for regional trains:
// "RB61" + "82139" -> "RB61 (82139)"
constexpr auto const kDisplayNameScript = R"__(
function process_trip(trip)
  if trip:get_short_name() ~= "" then
    trip:set_display_name(trip:get_route():get_short_name() .. " (" .. trip:get_short_name() .. ")")
  end
end
)__";

// Source 0 = DELFI, source 1 = HVV: with the same days, HVV survives.
timetable load_enriched(mem_dir const& delfi, mem_dir const& hvv) {
  return loader::load(
      std::vector<loader::dir_source>{
          {delfi, {.user_script_ = kDisplayNameScript}}, {hvv, {}}},
      {test::kDay, test::kDay + date::days{3}},
      {.merge_dupes_intra_src_ = false, .merge_dupes_inter_src_ = true});
}

struct trip_metadata {
  friend bool operator==(trip_metadata const&, trip_metadata const&) = default;
  friend std::ostream& operator<<(std::ostream& out, trip_metadata const& x) {
    return out << "{" << x.src_ << ", " << x.short_name_ << ", "
               << x.display_name_ << ", " << x.color_ << ", " << x.platform_
               << "}";
  }

  unsigned src_;  // the feed of the surviving trip
  std::string short_name_;
  std::string display_name_;
  std::string color_;
  std::string platform_;
};

// What a user sees for the trip of the feed `src` on kDay + day.
trip_metadata get_metadata(timetable const& tt,
                           unsigned const src,
                           std::string_view const trip_id,
                           unsigned const day = 0U) {
  auto td = transit_realtime::TripDescriptor();
  *td.mutable_trip_id() = trip_id;
  auto const r = rt::gtfsrt_resolve_run(test::kDay + date::days{day}, tt,
                                        nullptr, source_idx_t{src}, td)
                     .first;
  if (!r.valid()) {
    return {};
  }
  auto const fr = rt::frun{tt, nullptr, r};
  auto const first = fr[0];
  return {
      .src_ = static_cast<unsigned>(
          to_idx(tt.trip_id_src_[first.get_trip_idx(event_type::kDep)])),
      .short_name_ =
          std::string{first.trip_short_name(event_type::kDep, std::nullopt)},
      .display_name_ =
          std::string{first.display_name(event_type::kDep, std::nullopt)},
      .color_ =
          to_str(first.get_route_color(event_type::kDep).color_).value_or(""),
      .platform_ = std::string{tt.get_default_translation(
          tt.locations_.platform_codes_[first.get_location_idx()])}};
}

// Transitous issue 2896: the HVV trip survives and keeps its platform, name
// and color come from the DELFI trip. Both trip ids lead to it.
TEST(loader, enrich_survivor_of_merge) {
  auto const tt = load_enriched(
      enrich_feed("", {{"R", "RB61", "", "FF0000"}},
                  {{"D", "R", "82139", 9U, 0U, 1U}}),
      enrich_feed("13D-F", {{"R", "RB61", "", ""}},
                  {{"H", "R", "", 9U, 0U, 1U}, {"H2", "R", "", 15U, 0U, 1U}}));

  auto const expected =
      trip_metadata{1U, "82139", "RB61 (82139)", "ff0000", "13D-F"};
  EXPECT_EQ(expected, get_metadata(tt, 1U, "H"));
  EXPECT_EQ(expected, get_metadata(tt, 0U, "D"));

  // H2 has no duplicate: no name to take over, but the color belongs to the
  // line (= route id), so it gets it from the match of H.
  EXPECT_EQ((trip_metadata{1U, "", "RB61", "ff0000", "13D-F"}),
            get_metadata(tt, 1U, "H2"));
}

// Values of the survivor are never replaced.
TEST(loader, enrich_keeps_existing_values) {
  auto const tt = load_enriched(enrich_feed("", {{"R", "RB61", "", "FF0000"}},
                                            {{"D", "R", "82139", 9U, 0U, 1U}}),
                                enrich_feed("1", {{"R", "61", "", "00FF00"}},
                                            {{"H", "R", "7", 9U, 0U, 1U}}));
  EXPECT_EQ((trip_metadata{1U, "7", "61", "00ff00", "1"}),
            get_metadata(tt, 1U, "H"));
}

// H runs on two days, DELFI has a trip for each of them.
TEST(loader, enrich_name_only_if_all_duplicates_agree) {
  auto const load = [](std::string_view const name_0,
                       std::string_view const name_1) {
    return load_enriched(enrich_feed("", {{"R", "RB61", "", "FF0000"}},
                                     {{"D0", "R", name_0, 9U, 0U, 1U},
                                      {"D1", "R", name_1, 9U, 1U, 1U}}),
                         enrich_feed("1", {{"R", "RB61", "", ""}},
                                     {{"H", "R", "", 9U, 0U, 2U}}));
  };

  // Same name on both days -> taken over.
  {
    auto const tt = load("82139", "82139");
    auto const expected =
        trip_metadata{1U, "82139", "RB61 (82139)", "ff0000", "1"};
    EXPECT_EQ(expected, get_metadata(tt, 1U, "H", 0U));
    EXPECT_EQ(expected, get_metadata(tt, 1U, "H", 1U));
  }

  // One without a name does not count as a contradiction.
  {
    auto const tt = load("", "82139");
    EXPECT_EQ("82139", get_metadata(tt, 1U, "H", 0U).short_name_);
  }

  // Different names: each would be wrong on the other day -> no name. The color
  // is the same on both days.
  {
    auto const tt = load("82139", "82141");
    auto const expected = trip_metadata{1U, "", "RB61", "ff0000", "1"};
    EXPECT_EQ(expected, get_metadata(tt, 1U, "H", 0U));
    EXPECT_EQ(expected, get_metadata(tt, 1U, "H", 1U));
  }
}

// D runs on days 0-1, H on days 1-2: both survive, H represents both on day 1.
// H has to be filled although D is not gone.
TEST(loader, enrich_partial_overlap) {
  auto const tt = load_enriched(
      enrich_feed("", {{"R", "RB61", "", "FF0000"}},
                  {{"D", "R", "82139", 9U, 0U, 2U}}),
      enrich_feed("1", {{"R", "RB61", "", ""}}, {{"H", "R", "", 9U, 1U, 2U}}));

  // Day 0: only D runs.
  EXPECT_EQ((trip_metadata{0U, "82139", "RB61 (82139)", "ff0000", ""}),
            get_metadata(tt, 0U, "D", 0U));

  // Day 1 (shared) and day 2 (only H)
  auto const expected =
      trip_metadata{1U, "82139", "RB61 (82139)", "ff0000", "1"};
  EXPECT_EQ(expected, get_metadata(tt, 0U, "D", 1U));
  EXPECT_EQ(expected, get_metadata(tt, 1U, "H", 1U));
  EXPECT_EQ(expected, get_metadata(tt, 1U, "H", 2U));
}

// D's route has no short name: the display name would fall back to the trip
// short name ("1300148"), which is worse than the "6" that H already has.
TEST(loader, enrich_keeps_display_name_without_route_short_name) {
  auto const delfi = enrich_feed("", {{"R", "", "Bus line 6", ""}},
                                 {{"D", "R", "1300148", 9U, 0U, 1U}});
  auto const hvv =
      enrich_feed("1", {{"R", "6", "", ""}}, {{"H", "R", "", 9U, 0U, 1U}});
  auto const tt = loader::load(
      std::vector<loader::dir_source>{{delfi, {}}, {hvv, {}}},
      {test::kDay, test::kDay + date::days{3}},
      {.merge_dupes_intra_src_ = false, .merge_dupes_inter_src_ = true});
  EXPECT_EQ((trip_metadata{1U, "1300148", "6", "", "1"}),
            get_metadata(tt, 1U, "H"));
}

// The trips of the HVV route match one trip of X (red) and two of Y (blue): the
// route gets the color of the one it matches more often, for all of its trips.
TEST(loader, enrich_color_from_most_frequent_match) {
  auto const tt = load_enriched(
      enrich_feed("", {{"X", "X", "", "FF0000"}, {"Y", "Y", "", "0000FF"}},
                  {{"D1", "X", "1", 9U, 0U, 1U},
                   {"D2", "Y", "2", 10U, 0U, 1U},
                   {"D3", "Y", "3", 11U, 0U, 1U}}),
      enrich_feed("1", {{"R", "R", "", ""}},
                  {{"H1", "R", "", 9U, 0U, 1U},
                   {"H2", "R", "", 10U, 0U, 1U},
                   {"H3", "R", "", 11U, 0U, 1U}}));
  for (auto const id : {"H1", "H2", "H3"}) {
    EXPECT_EQ("0000ff", get_metadata(tt, 1U, id).color_) << id;
  }
}
