#include "nigiri/loader/enrich_metadata.h"

#include <algorithm>
#include <string_view>
#include <tuple>

#include "utl/equal_ranges_linear.h"
#include "utl/erase_duplicates.h"
#include "utl/helpers/algorithm.h"

#include "nigiri/logging.h"
#include "nigiri/timetable.h"

namespace nigiri::loader {

void metadata_enricher::add_duplicate(transport_idx_t const a,
                                      transport_idx_t const b) {
  auto const a_sections = tt_.transport_to_trip_section_[a];
  auto const b_sections = tt_.transport_to_trip_section_[b];
  if (a_sections.size() != 1U || b_sections.size() != 1U) {
    return;
  }

  auto const a_trip = tt_.merged_trips_[a_sections.front()].front();
  auto const b_trip = tt_.merged_trips_[b_sections.front()].front();
  trips_.emplace_back(a_trip, b_trip);
  trips_.emplace_back(b_trip, a_trip);

  auto const a_route =
      route_id{tt_.trip_id_src_[a_trip], tt_.trip_route_id_[a_trip]};
  auto const b_route =
      route_id{tt_.trip_id_src_[b_trip], tt_.trip_route_id_[b_trip]};
  add_route(a_route, b_route);
  add_route(b_route, a_route);
}

void metadata_enricher::add_route(route_id const& target,
                                  route_id const& source) {
  if (target != source && target.second != route_id_idx_t::invalid() &&
      source.second != route_id_idx_t::invalid()) {
    ++routes_[{target, source}];
  }
}

void metadata_enricher::apply() {
  auto const timer = scoped_timer{"loader.enrich_metadata"};

  auto const short_name = [&](trip_idx_t const t) {
    return tt_.get_default_translation(tt_.trip_short_names_[t]);
  };
  auto const has_route_short_name = [&](trip_idx_t const t) {
    auto const r = tt_.trip_route_id_[t];
    return r != route_id_idx_t::invalid() &&
           !tt_.get_default_translation(
                   tt_.route_ids_[tt_.trip_id_src_[t]].route_id_short_names_[r])
                .empty();
  };
  auto const color = [&](route_id const& r) -> route_color& {
    return tt_.route_ids_[r.first].route_id_colors_[r.second];
  };

  auto names = std::vector<std::pair<trip_idx_t, trip_idx_t>>{};
  utl::erase_duplicates(trips_);
  utl::equal_ranges_linear(
      trips_, [](auto&& a, auto&& b) { return a.first == b.first; },
      [&](auto&& from, auto&& to) {
        if (!short_name(from->first).empty()) {
          return;
        }
        auto const named = std::find_if(
            from, to, [&](auto&& x) { return !short_name(x.second).empty(); });
        if (named != to && std::all_of(named, to, [&](auto&& x) {
              auto const name = short_name(x.second);
              return name.empty() || name == short_name(named->second);
            })) {
          names.push_back(*named);
        }
      });
  for (auto const& [target, source] : names) {
    tt_.trip_short_names_[target] = tt_.trip_short_names_[source];
    if (has_route_short_name(source)) {
      tt_.trip_display_names_[target] = tt_.trip_display_names_[source];
    }
  }

  auto routes = std::vector<std::pair<std::pair<route_id, route_id>, unsigned>>{
      begin(routes_), end(routes_)};
  utl::sort(routes, [](auto&& a, auto&& b) {
    return std::tuple{a.first.first, b.second, a.first.second} <
           std::tuple{b.first.first, a.second, b.first.second};
  });
  auto colors = std::vector<std::pair<route_id, route_color>>{};
  for (auto const& [r, _] : routes) {
    auto const& [target, source] = r;
    if (color(target).color_ == 0U && color(source).color_ != 0U &&
        (colors.empty() || colors.back().first != target)) {
      colors.emplace_back(target, color(source));
    }
  }
  for (auto const& [r, c] : colors) {
    color(r) = c;
  }

  log(log_lvl::info, "loader.enrich_metadata",
      "filled {} trip names, {} route colors", names.size(), colors.size());
}

}  // namespace nigiri::loader
