#include "nigiri/loader/gtfs/ticketing.h"

#include <algorithm>

#include "nigiri/loader/dir.h"
#include "nigiri/loader/gtfs/agency.h"
#include "nigiri/loader/gtfs/stop.h"
#include "nigiri/loader/gtfs/trip.h"
#include "nigiri/logging.h"
#include "nigiri/timetable.h"
#include "nigiri/types.h"

#include "utl/lookup.h"
#include "utl/parser/csv_range.h"
#include "utl/progress_tracker.h"

constexpr auto kTicketingDeeplinks = "ticketing_deep_links.txt";
constexpr auto kTicketingIdentifiers = "ticketing_identifiers.txt";

namespace nigiri::loader::gtfs {

void read_ticketing_identifiers(timetable& tt,
                                import_context& ctx,
                                std::string_view file_content,
                                stops_map_t const& stops,
                                agency_map_t const& agencies) {
  struct ticketing_identifiers_row {
    utl::csv_col<utl::cstr, UTL_NAME("ticketing_stop_id")> ticketing_stop_id;
    utl::csv_col<utl::cstr, UTL_NAME("stop_id")> stop_id;
    utl::csv_col<utl::cstr, UTL_NAME("agency_id")> agency_id;
  };

  ctx.location_ticketing_identifier_.resize(tt.n_locations());

  utl::for_each_row<ticketing_identifiers_row>(
      file_content, [&](ticketing_identifiers_row const& t) {
        if (auto const l = utl::lookup(stops, t.stop_id->view())) {
          // The global provider index is only sorted after all feeds load.
          auto const provider = utl::lookup(agencies, t.agency_id->view());
          if (!provider) {
            return;
          }
          string_idx_t const str_idx =
              tt.strings_.store(t.ticketing_stop_id->view());
          ctx.location_ticketing_identifier_.at(*l).push_back(
              pair<provider_idx_t, string_idx_t>{*provider, str_idx});
        }
      });

  for (auto loc = location_idx_t{0U};
       loc != location_idx_t{ctx.location_ticketing_identifier_.size()};
       ++loc) {
    auto bucket = ctx.location_ticketing_identifier_[loc];
    utl::sort(bucket, [](auto&& a, auto&& b) { return a.first < b.first; });
  }
}

hash_map<std::string, ticketing_link_idx_t> read_ticketing_deep_links(
    timetable& tt, std::string_view file_content) {
  struct ticketing_deep_links_row {
    utl::csv_col<utl::cstr, UTL_NAME("ticketing_deep_link_id")>
        ticketing_deep_link_id;
    utl::csv_col<utl::cstr, UTL_NAME("web_url")> web_url;
    utl::csv_col<utl::cstr, UTL_NAME("android_intent_uri")> android_intent_uri;
    utl::csv_col<utl::cstr, UTL_NAME("ios_universal_link_url")> ios_url;
  };

  auto map = hash_map<std::string, ticketing_link_idx_t>{};

  utl::for_each_row<ticketing_deep_links_row>(
      file_content, [&](ticketing_deep_links_row const& t) {
        ticketing_link_idx_t const idx =
            ticketing_link_idx_t{tt.ticketing_links_.web_.size()};

        tt.ticketing_links_.web_.emplace_back(string{t.web_url->view()});
        tt.ticketing_links_.andoid_.emplace_back(
            string{t.android_intent_uri->view()});
        tt.ticketing_links_.ios_.emplace_back(string{t.ios_url->view()});

        map.emplace(t.ticketing_deep_link_id->view(), idx);
      });

  assert(tt.ticketing_links_.web_.size() == tt.ticketing_links_.andoid_.size());
  assert(tt.ticketing_links_.andoid_.size() == tt.ticketing_links_.ios_.size());

  return map;
}

void load_ticketing(timetable& tt,
                    import_context& ctx,
                    dir const& d,
                    agency_map_t const& agencies,
                    agency_ticketing_map_t const& agency_ticketing,
                    stops_map_t const& stops,
                    route_map_t const& routes,
                    trip_data const& trips,
                    source_idx_t const src) {
  auto const load = [&](std::string_view file_name) -> file {
    return d.exists(file_name) ? d.get_file(file_name) : file{};
  };

  utl::get_active_progress_tracker()->status("Load Ticketing");

  read_ticketing_identifiers(tt, ctx, load(kTicketingIdentifiers).data(), stops,
                             agencies);
  auto const deep_links =
      read_ticketing_deep_links(tt, load(kTicketingDeeplinks).data());

  for (auto const& [provider_idx, deep_link_id] : agency_ticketing) {
    auto const link = utl::lookup(deep_links, deep_link_id);
    if (!link.has_value()) {
      log(log_lvl::error, "nigiri.loader.gtfs.ticketing",
          "agency: ticketing_deep_link_id {} not found", deep_link_id);
      continue;
    }
    tt.providers_[provider_idx].ticketing_link_ = *link;
  }

  for (auto const& [route_id, route] : routes) {
    if (!route->ticketing_deep_link_id_.empty()) {
      auto const link = utl::lookup(deep_links, route->ticketing_deep_link_id_);
      if (!link.has_value()) {
        log(log_lvl::error, "nigiri.loader.gtfs.ticketing",
            "route {}: ticketing_deep_link_id {} not found", route_id,
            route->ticketing_deep_link_id_);
        continue;
      }
      tt.route_ids_[src].route_id_ticketing_link_[route->route_id_idx_] = *link;
    }
  }

  ctx.trip_ticketing_identifier_.resize(tt.n_trips());
  tt.trip_ticketing_unavailable_.resize(tt.n_trips());
  tt.locations_.ticketing_unavailable_.resize(tt.n_locations());

  for (auto const& trip : trips.data_) {
    if (trip.ticketing_unavailable_) {
      tt.trip_ticketing_unavailable_.set(trip.trip_idx_);
    }

    for (auto [idx, unavailable] :
         utl::enumerate(trip.stop_ticketing_unavailable_)) {
      if (unavailable) {
        // Google says:
        // Important: For a particular stop_id, if any of its stop_times has
        // ticketing_type=1, then all of its other stop_times must also have
        // ticketing_type=1.
        //
        // conclusion -> we can store it per location instead of per stop
        // time.
        auto const stop = nigiri::stop{trip.stop_seq_.at(idx)};
        tt.locations_.ticketing_unavailable_.set(stop.location_idx());
      }
    }

    if (!trip.ticketing_trip_id_.empty()) {
      auto const str_idx = tt.strings_.store(trip.ticketing_trip_id_);
      ctx.trip_ticketing_identifier_[trip.trip_idx_].push_back(str_idx);
    }
  }
}

}  // namespace nigiri::loader::gtfs
