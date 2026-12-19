#pragma once

#include <cstdint>

#include "cista/cuda_check.h"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/types.h"

namespace nigiri::routing {

struct guide_entry {
  delta_t t_;
  std::uint8_t round_;
  std::uint16_t criteria_;
};

struct guide_target {
  std::uint8_t trips_;
  std::uint16_t criteria_;
};

template <direction SearchDir,
          typename Criteria,
          typename Labels,
          typename Targets>
CISTA_CUDA_COMPAT bool guide_feasible(
    Labels const& guide_labels,
    Targets const& targets,
    unsigned const k,
    delta_t const t,
    criteria_bits_t const criteria,
    int const transfer_time /* negative for kBwd */) {
  for (auto const& x : guide_labels) {
    if (is_better<SearchDir>(x.t_ + transfer_time, t)) {
      continue;  // not catchable
    }

    for (auto const& target : targets) {
      if (k + x.round_ <= target.trips_ &&
          Criteria::join_fits(criteria, x.criteria_, target.criteria_)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace nigiri::routing
