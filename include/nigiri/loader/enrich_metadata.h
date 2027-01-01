#pragma once

#include <utility>
#include <vector>

#include "nigiri/types.h"

namespace nigiri {
struct timetable;
}

namespace nigiri::loader {

struct metadata_enricher {
  using route_id = std::pair<source_idx_t, route_id_idx_t>;

  void add_duplicate(transport_idx_t, transport_idx_t);
  void add_route(route_id const& target, route_id const& source);
  void apply();

  timetable& tt_;
  std::vector<std::pair<trip_idx_t, trip_idx_t>> trips_{};
  hash_map<std::pair<route_id, route_id>, unsigned> routes_{};
};

}  // namespace nigiri::loader
