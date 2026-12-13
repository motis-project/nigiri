#pragma once

#include <cstddef>
#include <cstdint>

#include "nigiri/common/delta_t.h"

namespace nigiri::routing {

// Pruning bounds of a finished bicriteria search (raptor::fill_bounds()), as
// in BM-RAPTOR (Delling, Dibbelt, Pajor: "Fast and Exact Public Transit
// Routing with Restricted Pareto Sets", ALENEX'19): at(i, v) is the paper's
// tau_arr^->(v, i) (the ping) or tau_dep^<-(v, i) (the anchor runs), the
// worst time (the readers' search direction and convention, delta_t on the
// producer's base day) at stop v that still connects with i trips left.
// A view on the producing raptor state's bounds slot (host or device memory,
// valid until the slot is filled again); at() on the host, without vias.
// max_k_: the producer's last row. A reader in round k uses row last_k - k
// (set_bounds(view, last_k)): its own budget for a single search's matrix (row
// i = at most i trips), max_k_ for the anchor runs' (their rounds staggered:
// all end in slot max_k_).
struct bounds_view {
  bool empty() const { return data_ == nullptr; }
  std::size_t size() const {
    return static_cast<std::size_t>(max_k_ + 1U) * n_locations_;
  }

  delta_t at(unsigned const rounds_left, std::uint32_t const l) const {
    return data_[static_cast<std::size_t>(rounds_left) * n_locations_ + l];
  }

  delta_t const* data_{nullptr};
  std::uint32_t n_locations_{0U};
  std::uint8_t max_k_{0U};
};

}  // namespace nigiri::routing
