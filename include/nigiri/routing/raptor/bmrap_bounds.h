#pragma once

#include <cstddef>
#include <cstdint>

#include "cista/cuda_check.h"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/limits.h"

namespace nigiri::routing {

// sigma_arr of the paper: a journey of `minutes` travel time may arrive
// kArrSlack times as late, by kArrSlackMin to kArrSlackCap minutes more. Shared
// by the anchor deadlines and the relaxed target pruning of the engines.
inline constexpr auto kArrSlack = 1.5;
inline constexpr auto kArrSlackMin = 20.0;
inline constexpr auto kArrSlackCap = 180.0;

CISTA_CUDA_COMPAT inline double relax_arr(double const minutes) {
  auto const extra = minutes * (kArrSlack - 1.0);
  return minutes + (extra < kArrSlackMin   ? kArrSlackMin
                    : extra > kArrSlackCap ? kArrSlackCap
                                           : extra);
}

// Pruning bounds of a finished bicriteria search (raptor::fill_bounds()), as
// in BM-RAPTOR (Delling, Dibbelt, Pajor: "Fast and Exact Public Transit
// Routing with Restricted Pareto Sets", ALENEX'19): at(i, v) is the paper's
// tau_arr^->(v, i) (the ping) or tau_dep^<-(v, i) (the anchor runs), the
// worst time (the readers' search direction and convention, delta_t on the
// producer's base day) at stop v that still connects with i trips left.
// A view on the producing raptor state's bounds slot (host or device memory,
// valid until the slot is filled again); at() on the host, without vias.
// max_k_: the producer's last row.
struct bmrap_bounds {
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
  // Row of a label in round k of a search with max k B: staggered (the anchor
  // runs of compute_bounds(), aligned to max_k_) max_k_ - k, else (row i = at
  // most i trips) B - k.
  bool staggered_{false};
};

}  // namespace nigiri::routing
