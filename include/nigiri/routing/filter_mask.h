#pragma once

#include "cista/cuda_check.h"

#include "nigiri/common/for_each_set_bit.h"
#include "nigiri/types.h"

namespace nigiri::routing {

using filter_mask_t = unsigned;

inline constexpr auto kBikeSections = 1U << route_flag::kBikesAllowed;
inline constexpr auto kCarSections = 1U << route_flag::kCarsAllowed;
inline constexpr auto kWheelchairSections =
    1U << route_flag::kWheelchairAccessible;
inline constexpr auto kNoCompulsoryReservationSections =
    1U << route_flag::kReservationNotRequired;

// a required filter passes on no section of the route / rt transport: skip it
inline constexpr auto kNotAllowed = 1U << 31U;

// true if pred(f) holds for one of the filters f in mask
template <typename Pred>
CISTA_CUDA_COMPAT bool any_filter(filter_mask_t const mask, Pred&& pred) {
  auto any = false;
  for_each_set_bit(
      mask, [&](unsigned const f) { any |= pred(static_cast<route_flag>(f)); });
  return any;
}

// flags: tt.route_flags_ / rtt.rt_transport_flags_ (or their device views)
// returns:
// - kNotAllowed set: skip whole route/rt_transport
// - else the required filters to check per section
//   (0 if all of them hold on all sections)
template <typename Flags>
CISTA_CUDA_COMPAT filter_mask_t get_section_mask(std::uint32_t const el,
                                                 filter_mask_t const required,
                                                 Flags const& flags) {
  auto mask = filter_mask_t{0U};
  for_each_set_bit(required, [&](unsigned const f) {
    // returns
    //   * 0 if allowed on all sections of el
    //   * filter_bit if on some sections only
    //   * kNotAllowed if on none
    mask |= flags[f].test(el * 2U)        ? 0U
            : flags[f].test(el * 2U + 1U) ? 1U << f
                                          : kNotAllowed;
  });
  return mask;
}

// section_mask: what get_section_mask(el, …) returned (only its bits have
// per-section data); callers MUST skip the call if it is 0
template <typename Key, typename PerSection>
CISTA_CUDA_COMPAT bool section_killed(Key const el,
                                      filter_mask_t const section_mask,
                                      unsigned const sec,
                                      PerSection const& per_section) {
  return any_filter(section_mask, [&](route_flag const f) {
    return !per_section[f][el][sec];
  });
}

}  // namespace nigiri::routing
