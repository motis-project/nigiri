#pragma once

#include <cstdint>

#include "nigiri/common/delta_t.h"
#include "nigiri/types.h"

namespace nigiri::routing {

using breadcrumb_idx_t = std::uint32_t;

struct mc_breadcrumb {
  std::uint32_t transport_;
  breadcrumb_idx_t parent_;
  day_idx_t day_;
  stop_idx_t board_;
  stop_idx_t alight_;
  delta_t arr_;
};
static_assert(sizeof(mc_breadcrumb) == 16U);

struct mc_start_label {
  location_idx_t l_;
  delta_t arr_;
  std::uint16_t walk_;
};

}  // namespace nigiri::routing
