#pragma once

#include <cmath>
#include <cstdint>
#include <algorithm>

#include "cista/cuda_check.h"

namespace nigiri::routing {

CISTA_CUDA_COMPAT inline double slacked_travel(double const minutes) {
  constexpr auto const kArrSlack = 1.5;
  constexpr auto const kArrSlackMin = 20.0;
  constexpr auto const kArrSlackMax = 180.0;

  auto const extra = minutes * (kArrSlack - 1.0);
  return minutes + (extra < kArrSlackMin   ? kArrSlackMin
                    : extra > kArrSlackMax ? kArrSlackMax
                                           : extra);
}

inline std::uint8_t slacked_k(std::uint8_t const trips,
                              std::uint8_t const max) {
  constexpr auto const kTripSlack = 1.5;
  constexpr auto const kTripSlackMin = 1.0;
  constexpr auto const kTripSlackMax = 2.0;
  auto const extra =
      std::clamp(trips * (kTripSlack - 1.0), kTripSlackMin, kTripSlackMax);
  return static_cast<std::uint8_t>(
      std::clamp<double>(std::floor(trips + extra), trips, max));
}

}  // namespace nigiri::routing
