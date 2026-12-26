#include "nigiri/loader/link_nearby_stations.h"
#include "nigiri/loader/import_context.h"

#include "geo/latlng.h"
#include "geo/point_rtree.h"

#include "nigiri/constants.h"
#include "nigiri/timetable.h"

namespace nigiri::loader {

struct dist_at {
  explicit dist_at(geo::latlng const& x)
      : x_{x}, distance_lng_degrees_{geo::approx_distance_lng_degrees(x_)} {}

  double lt(geo::latlng const& y, double const z) const {
    auto const squared_dist =
        geo::approx_squared_distance(x_, y, distance_lng_degrees_);
    return squared_dist < std::pow(z, 2U);
  }

  double get(geo::latlng const& y) const {
    return std::sqrt(
        geo::approx_squared_distance(x_, y, distance_lng_degrees_));
  }

  geo::latlng x_;
  double distance_lng_degrees_;
};

void link_nearby_stations(
    timetable& tt,
    import_context& ctx,
    mutable_fws_multimap<location_idx_t, footpath>& walks) {
  constexpr auto const kLinkNearbyMaxDistance = 300.0;  // [m];
  constexpr auto const kEqDist = 100.0;  // [m];

  auto const locations_rtree =
      geo::make_point_rtree(tt.locations_.coordinates_);

  for (auto l_from_idx = location_idx_t{0U};
       l_from_idx != tt.locations_.src_.size(); ++l_from_idx) {
    auto const from_pos = tt.locations_.coordinates_[l_from_idx];
    if (std::abs(from_pos.lat_) < 2.0 && std::abs(from_pos.lng_) < 2.0) {
      continue;
    }

    auto const from_src = tt.locations_.src_[l_from_idx];
    if (from_src == source_idx_t::invalid()) {
      continue;  // no dummy stations
    }

    auto const from_name =
        tt.get_default_translation(tt.locations_.names_[l_from_idx]);
    auto dist = dist_at{from_pos};
    for (auto const& to_idx :
         locations_rtree.in_radius(from_pos, kLinkNearbyMaxDistance)) {
      auto const l_to_idx = location_idx_t{static_cast<unsigned>(to_idx)};
      if (l_from_idx == l_to_idx) {
        continue;
      }

      auto const to_src = tt.locations_.src_[l_to_idx];
      auto const to_pos = tt.locations_.coordinates_[l_to_idx];
      if (to_src == source_idx_t::invalid() /* no dummy stations */
          || from_src == to_src /* don't short-circuit */) {
        continue;
      }

      walks[l_from_idx].emplace_back(l_to_idx, walk_duration(dist.get(to_pos)));

      if (dist.lt(to_pos, kEqDist) ||
          (!from_name.empty() &&
           from_name ==
               tt.get_default_translation(tt.locations_.names_[l_to_idx]))) {
        ctx.equivalences_[l_from_idx].emplace_back(l_to_idx);
      }
    }
  }
}

}  // namespace nigiri::loader
