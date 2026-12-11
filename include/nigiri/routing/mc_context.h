#pragma once

#include "nigiri/routing/clasz_mask.h"

namespace nigiri::routing {

struct mc_context {
  clasz_mask_t avoided_{to_mask(clasz::kAir)};
};

}  // namespace nigiri::routing
