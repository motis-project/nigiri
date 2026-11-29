#pragma once

#include <cstdint>
#include <bit>
#include <type_traits>

#include "cista/cuda_check.h"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/clasz_mask.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/mc_context.h"
#include "nigiri/types.h"

// McRAPTOR's criteria besides a label's time.
//
// A criterion owns fields of mc_fields, the label's 16 bits. Derived from
// mc_dim (no-op updates), it defines what applies of
//
//   after_ride(f, c, ctx)      after riding a trip of class c
//   after_walk(f, minutes)     after a walk (offset, footpath)
//   finish(f)                  drops what only counts while the journey goes on
//   dominates(a, b)            a is no worse than b, whatever follows
//   join(prefix, suffix, out)  out: the joined journey's fields
//   to_journey, of_journey     to / from the journey's field

namespace nigiri::routing {

// The label's criteria as an integer: mc_fields' 16 bits, register-sized
// (narrower costs the GPU ~0.5% with criteria).
using criteria_bits_t = std::uint32_t;

struct mc_fields {
  std::uint16_t non_transit_ : 7 {0U};
  std::uint16_t uses_avoided_mode_ : 1 {0U};
  std::uint16_t group_ : 3 {0U};
  std::uint16_t switches_ : 4 {0U};
  std::uint16_t spare_ : 1 {0U};
};
static_assert(sizeof(mc_fields) == 2U &&
                  std::has_unique_object_representations_v<mc_fields>,
              "the label's 16 bits, all of them fields");

CISTA_CUDA_COMPAT constexpr std::uint16_t saturate(std::uint32_t const v,
                                                   std::uint32_t const max) {
  return static_cast<std::uint16_t>(v < max ? v : max);
}

struct mc_dim {
  CISTA_CUDA_COMPAT static void after_ride(mc_fields&,
                                           clasz,
                                           mc_context const&) {}
  CISTA_CUDA_COMPAT static void after_walk(mc_fields&, std::uint32_t) {}
  CISTA_CUDA_COMPAT static void finish(mc_fields&) {}
};

// ---- non_transit ------------------------------------------------------------
// Each walk (offset, footpath; not the same-stop transfer buffer) counts its
// minutes floored to whole units of kBin; units are summed and saturate at
// kMax. Per walk, so the sum is order-independent (forward and backward
// searches agree).
struct non_transit_dim : mc_dim {
  static constexpr std::uint32_t kBin = 5U;
  static constexpr std::uint32_t kMax = 0x7FU;

  CISTA_CUDA_COMPAT static constexpr std::uint32_t add(
      std::uint32_t const units, std::uint32_t const minutes) {
    return saturate(units + minutes / kBin, kMax);
  }
  CISTA_CUDA_COMPAT static void after_walk(mc_fields& f,
                                           std::uint32_t const minutes) {
    f.non_transit_ = static_cast<std::uint16_t>(add(f.non_transit_, minutes));
  }
  CISTA_CUDA_COMPAT static bool dominates(mc_fields const a,
                                          mc_fields const b) {
    return a.non_transit_ <= b.non_transit_;
  }
  CISTA_CUDA_COMPAT static void join(mc_fields const a,
                                     mc_fields const b,
                                     mc_fields& out) {
    out.non_transit_ = saturate(a.non_transit_ + b.non_transit_, kMax);
  }
  static void to_journey(mc_fields const f, journey& j) {
    j.non_transit_minutes_ = static_cast<std::uint16_t>(f.non_transit_ * kBin);
  }
  static void of_journey(journey const& j, mc_fields& f) {
    f.non_transit_ = saturate(j.non_transit_minutes_ / kBin, kMax);
  }
};

// ---- avoided_modes ----------------------------------------------------------
// "Uses an avoided vehicle class" (query::avoided_claszes_) as a Pareto
// dimension, not a filter.
struct avoided_modes_dim : mc_dim {
  CISTA_CUDA_COMPAT static void after_ride(mc_fields& f,
                                           clasz const c,
                                           mc_context const& ctx) {
    if (is_allowed(ctx.avoided_, c)) {
      f.uses_avoided_mode_ = 1U;
    }
  }
  CISTA_CUDA_COMPAT static bool dominates(mc_fields const a,
                                          mc_fields const b) {
    return a.uses_avoided_mode_ <= b.uses_avoided_mode_;
  }
  CISTA_CUDA_COMPAT static void join(mc_fields const a,
                                     mc_fields const b,
                                     mc_fields& out) {
    out.uses_avoided_mode_ =
        static_cast<std::uint16_t>(a.uses_avoided_mode_ | b.uses_avoided_mode_);
  }
  static void to_journey(mc_fields const f, journey& j) {
    j.uses_avoided_mode_ = f.uses_avoided_mode_ != 0U;
  }
  static void of_journey(journey const& j, mc_fields& f) {
    f.uses_avoided_mode_ = j.uses_avoided_mode_ ? 1U : 0U;
  }
};

// ---- mode switches ----------------------------------------------------------
// Vehicle class groups; a change of group between trips is a switch.
// Labels in different groups only dominate with a switch to spare (the next
// switch may differ); a finished journey has no group and no next switch.
struct mode_switches_dim : mc_dim {
  static constexpr std::uint32_t kNoGroup = 0U;  // no trip ridden yet
  static constexpr std::uint32_t kMaxSwitches = 0xFU;

  CISTA_CUDA_COMPAT static constexpr std::uint32_t group(clasz const c) {
    switch (c) {
      case clasz::kHighSpeed: return 1U;
      case clasz::kLongDistance: [[fallthrough]];
      case clasz::kNight: return 2U;
      case clasz::kCoach: return 3U;
      case clasz::kRegional: return 4U;
      case clasz::kSuburban: [[fallthrough]];
      case clasz::kSubway: return 5U;
      case clasz::kTram: [[fallthrough]];
      case clasz::kBus: return 6U;
      default: return 7U;
    }
  }
  CISTA_CUDA_COMPAT static void after_ride(mc_fields& f,
                                           clasz const c,
                                           mc_context const&) {
    auto const g = group(c);
    auto const sw = f.group_ != kNoGroup && f.group_ != g ? 1U : 0U;
    f.group_ = static_cast<std::uint16_t>(g);
    f.switches_ = saturate(f.switches_ + sw, kMaxSwitches);
  }
  CISTA_CUDA_COMPAT static void finish(mc_fields& f) { f.group_ = kNoGroup; }
  CISTA_CUDA_COMPAT static bool dominates(mc_fields const a,
                                          mc_fields const b) {
    auto const penalty =
        (a.group_ == b.group_ || a.group_ == kNoGroup) ? 0U : 1U;
    return a.switches_ + penalty <= b.switches_;
  }
  CISTA_CUDA_COMPAT static void join(mc_fields const a,
                                     mc_fields const b,
                                     mc_fields& out) {
    // a change of group where the halves meet is one more switch
    auto const junction =
        a.group_ != kNoGroup && b.group_ != kNoGroup && a.group_ != b.group_;
    out.switches_ = saturate(a.switches_ + b.switches_ + (junction ? 1U : 0U),
                             kMaxSwitches);
  }
  static void to_journey(mc_fields const f, journey& j) {
    j.mode_switches_ = static_cast<std::uint8_t>(f.switches_);
  }
  static void of_journey(journey const& j, mc_fields& f) {
    f.switches_ = saturate(j.mode_switches_, kMaxSwitches);
  }
};

// ---- the criteria set -------------------------------------------------------
// The criteria Dims on the label's 16 bits as an integer, as both engines store
// them next to the label's time. The time stays the engines': every scan
// shifts it, a boarding replaces it. Field-wise (finished) dominance implies
// ordered(a) <= ordered(b), whatever the fields' layout.
template <typename... Dims>
struct mc_criteria {
  static constexpr bool kAny = sizeof...(Dims) != 0U;

  CISTA_CUDA_COMPAT static mc_fields fields(criteria_bits_t const x) {
    return std::bit_cast<mc_fields>(static_cast<std::uint16_t>(x));
  }
  CISTA_CUDA_COMPAT static criteria_bits_t bits(mc_fields const f) {
    return std::bit_cast<std::uint16_t>(f);
  }
  CISTA_CUDA_COMPAT static mc_fields as_finished(criteria_bits_t const x) {
    auto f = fields(x);
    (Dims::finish(f), ...);
    return f;
  }
  CISTA_CUDA_COMPAT static criteria_bits_t after_ride(
      criteria_bits_t const x,
      [[maybe_unused]] clasz const c,
      [[maybe_unused]] mc_context const& ctx) {
    auto f = fields(x);
    (Dims::after_ride(f, c, ctx), ...);
    return bits(f);
  }
  CISTA_CUDA_COMPAT static criteria_bits_t after_walk(
      criteria_bits_t const x, [[maybe_unused]] std::uint32_t const minutes) {
    auto f = fields(x);
    (Dims::after_walk(f, minutes), ...);
    return bits(f);
  }
  CISTA_CUDA_COMPAT static bool dominates(criteria_bits_t const a,
                                          criteria_bits_t const b) {
    [[maybe_unused]] auto const fa = fields(a);
    [[maybe_unused]] auto const fb = fields(b);
    return (... && Dims::dominates(fa, fb));
  }
  CISTA_CUDA_COMPAT static bool finished_dominates(criteria_bits_t const a,
                                                   criteria_bits_t const b) {
    [[maybe_unused]] auto const fa = as_finished(a);
    [[maybe_unused]] auto const fb = as_finished(b);
    return (... && Dims::dominates(fa, fb));
  }
  CISTA_CUDA_COMPAT static criteria_bits_t ordered(criteria_bits_t const x) {
    return bits(as_finished(x));
  }
  CISTA_CUDA_COMPAT static bool join_fits(criteria_bits_t const prefix,
                                          criteria_bits_t const suffix,
                                          criteria_bits_t const target) {
    [[maybe_unused]] auto const p = fields(prefix);
    [[maybe_unused]] auto const s = fields(suffix);
    [[maybe_unused]] auto const t = fields(target);
    [[maybe_unused]] auto j = mc_fields{};
    (Dims::join(p, s, j), ...);
    return (... && Dims::dominates(j, t));
  }
  static void to_journey(criteria_bits_t const x, [[maybe_unused]] journey& j) {
    [[maybe_unused]] auto const f = as_finished(x);
    (Dims::to_journey(f, j), ...);
  }
  static criteria_bits_t of_journey([[maybe_unused]] journey const& j) {
    auto f = mc_fields{};
    (Dims::of_journey(j, f), ...);
    return bits(f);
  }
};

// ---- the configurations (each one instantiated by both engines) -------------
using non_transit_criteria = mc_criteria<non_transit_dim>;
using avoided_modes_criteria = mc_criteria<avoided_modes_dim>;
using mode_switches_criteria = mc_criteria<mode_switches_dim>;
using non_transit_avoided_modes_criteria =
    mc_criteria<non_transit_dim, avoided_modes_dim>;
using non_transit_mode_switches_criteria =
    mc_criteria<non_transit_dim, mode_switches_dim>;
using avoided_modes_mode_switches_criteria =
    mc_criteria<avoided_modes_dim, mode_switches_dim>;
using non_transit_avoided_modes_mode_switches_criteria =
    mc_criteria<non_transit_dim, avoided_modes_dim, mode_switches_dim>;

struct mc_crits {
  bool non_transit_{false};
  bool avoided_modes_{false};
  bool mode_switches_{false};
};

template <typename Fn>
auto with_criteria(mc_crits const c, Fn&& fn) {
  switch ((c.non_transit_ ? 1U : 0U) | (c.avoided_modes_ ? 2U : 0U) |
          (c.mode_switches_ ? 4U : 0U)) {
    case 0U: return fn(mc_criteria<>{});
    case 1U: return fn(non_transit_criteria{});
    case 2U: return fn(avoided_modes_criteria{});
    case 3U: return fn(non_transit_avoided_modes_criteria{});
    case 4U: return fn(mode_switches_criteria{});
    case 5U: return fn(non_transit_mode_switches_criteria{});
    case 6U: return fn(avoided_modes_mode_switches_criteria{});
    default: return fn(non_transit_avoided_modes_mode_switches_criteria{});
  }
}


// ---- guided searches (BMRAPP) ----------------------------------------------
// take_guide() copies a search's labels per stop; a guided search of the other
// direction (set_guide()) then keeps only the labels that join one of them into
// one of its targets. t_: the arrival (raw).
struct mc_guide_entry {
  delta_t t_;
  std::uint8_t round_;
  std::uint16_t criteria_;
};
// trips_: transfers + 1, criteria_: Criteria::of_journey()
struct mc_guide_target {
  std::uint8_t trips_;
  std::uint16_t criteria_;
};

// An arrival at a stop at t after k trips with `criteria` is kept iff one of
// the guide labels there is catchable from it (post-transfer: one buffer of
// `slack`) and the two join into one of the targets.
template <direction SearchDir,
          typename Criteria,
          typename Labels,
          typename Targets>
CISTA_CUDA_COMPAT bool guide_feasible(Labels const& labels,
                                      Targets const& targets,
                                      unsigned const k,
                                      delta_t const t,
                                      criteria_bits_t const criteria,
                                      int const slack) {
  for (auto const& e : labels) {
    if (SearchDir == direction::kForward ? t > e.t_ + slack
                                         : t < e.t_ - slack) {
      continue;  // not catchable
    }
    for (auto const& target : targets) {
      if (k + e.round_ <= target.trips_ &&
          Criteria::join_fits(criteria, e.criteria_, target.criteria_)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace nigiri::routing
