#pragma once

#include <cstdint>

#include "nigiri/common/delta_t.h"
#include "nigiri/types.h"

namespace nigiri::routing {

// index into the breadcrumb arena
using breadcrumb_idx_t = std::uint32_t;

// McRAPTOR's transit leg behind an arrival: the trip
// (transport_idx_t on traffic day day_, or rt_transport_idx_t if day_ is
// invalid), its board and alight stops, the arrival at the label's stop and
// the boarded label's breadcrumb (each engine has its own "start" sentinel).
struct mc_breadcrumb {
  std::uint32_t transport_;
  breadcrumb_idx_t parent_;
  day_idx_t day_;
  stop_idx_t board_;
  stop_idx_t alight_;
  delta_t arr_;
};
static_assert(sizeof(mc_breadcrumb) == 16U);

// McRAPTOR's round-0 label
struct mc_start_label {
  location_idx_t l_;
  delta_t arr_;
  std::uint16_t walk_;
};

}  // namespace nigiri::routing
