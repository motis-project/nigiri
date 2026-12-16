#pragma once

#include <cstddef>
#include <cstdint>

#include "cista/cuda_check.h"

#include "nigiri/common/delta_t.h"
#include "nigiri/types.h"

namespace nigiri::routing {

template <direction Dir>
constexpr bool is_better(auto const a, auto const b) {
  return Dir == direction::kForward ? a < b : a > b;
}

struct bounds_view {
  template <std::size_t Vias = 0U>
  bounds_view shifted(unsigned const last_k) const {
    auto r = *this;
    r.data_ += std::size_t{last_k} * n_locations_ * (Vias + 1U);
    return r;
  }

  template <direction SearchDir, std::size_t Vias = 0U>
  CISTA_CUDA_COMPAT bool within(std::size_t const k,
                                std::size_t const l,
                                delta_t const t,
                                std::size_t const v = Vias) const {
    return data_ == nullptr ||
           !is_better<SearchDir>(
               (data_ -
                k * n_locations_ * (Vias + 1U))[l * (Vias + 1U) + Vias - v],
               t);
  }

  delta_t const* data_{nullptr};
  std::uint32_t n_locations_{0U};
  std::uint8_t max_k_{0U};
};

}  // namespace nigiri::routing
