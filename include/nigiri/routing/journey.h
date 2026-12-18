#pragma once

#include <cinttypes>
#include <compare>
#include <iosfwd>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "nigiri/common/interval.h"
#include "nigiri/footpath.h"
#include "nigiri/routing/query.h"
#include "nigiri/rt/run.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
struct rt_timetable;
}  // namespace nigiri

namespace nigiri::routing {

struct mc_crits {
  static constexpr mc_crits all() { return {true, true, true}; }

  bool operator==(mc_crits const&) const = default;
  auto operator<=>(mc_crits const&) const = default;

  friend constexpr mc_crits operator&(mc_crits const a, mc_crits const b) {
    return {a.non_transit_ && b.non_transit_,
            a.avoided_modes_ && b.avoided_modes_,
            a.mode_switches_ && b.mode_switches_};
  }

  bool is_subset_of(mc_crits const o) const { return (*this & o) == *this; }

  bool non_transit_{false};
  bool avoided_modes_{false};
  bool mode_switches_{false};
};

struct journey {
  CISTA_FRIEND_COMPARABLE(journey)

  struct run_enter_exit {
    run_enter_exit() = default;
    run_enter_exit(rt::run r, stop_idx_t const a, stop_idx_t const b)
        : r_{std::move(r)},
          stop_range_{std::min(a, b),
                      static_cast<stop_idx_t>(std::max(a, b) + 1U)} {}

    friend bool operator==(run_enter_exit const& a, run_enter_exit const& b) {
      return std::tie(a.r_, a.stop_range_) == std::tie(b.r_, b.stop_range_);
    }

    friend bool operator<(run_enter_exit const& a, run_enter_exit const& b) {
      return std::tie(a.r_, a.stop_range_) < std::tie(b.r_, b.stop_range_);
    }

    rt::run r_;
    interval<stop_idx_t> stop_range_;
  };

  struct leg {
    leg() = default;

    template <typename T>
    leg(direction const d,
        location_idx_t const a,
        location_idx_t const b,
        unixtime_t const tima_at_a,
        unixtime_t const time_at_b,
        T&& uses)
        : from_{d == direction::kForward ? a : b},
          to_{d == direction::kForward ? b : a},
          dep_time_{d == direction::kForward ? tima_at_a : time_at_b},
          arr_time_{d == direction::kForward ? time_at_b : tima_at_a},
          uses_{std::forward<T>(uses)} {}

    void print(std::ostream&,
               timetable const&,
               rt_timetable const* = nullptr,
               unsigned n_indent = 0U,
               bool debug = false) const;

    std::optional<run_enter_exit> get_run() const {
      auto const* r = std::get_if<run_enter_exit>(&uses_);
      return r == nullptr ? std::nullopt : std::optional{*r};
    }

    friend bool operator==(leg const& a, leg const& b) {
      return std::tie(a.from_, a.to_, a.dep_time_, a.arr_time_, a.uses_) ==
             std::tie(b.from_, b.to_, b.dep_time_, b.arr_time_, b.uses_);
    }

    friend bool operator<(leg const& a, leg const& b) {
      return std::tie(a.from_, a.to_, a.dep_time_, a.arr_time_, a.uses_) <
             std::tie(b.from_, b.to_, b.dep_time_, b.arr_time_, b.uses_);
    }

    location_idx_t from_, to_;
    unixtime_t dep_time_, arr_time_;
    std::variant<run_enter_exit, footpath, offset> uses_;
  };

  bool dominates(journey const& o, mc_crits const c = mc_crits::all()) const {
    return dominates_without_mc_criteria(o) &&
           (!c.non_transit_ ||
            non_transit_minutes_ <= o.non_transit_minutes_) &&
           (!c.avoided_modes_ || uses_avoided_mode_ <= o.uses_avoided_mode_) &&
           (!c.mode_switches_ || mode_switches_ <= o.mode_switches_);
  }

  bool dominates_without_mc_criteria(journey const& o) const {
    auto const is_fwd = start_time_ != dest_time_
                            ? start_time_ <= dest_time_
                            : o.start_time_ <= o.dest_time_;
    if (is_fwd) {
      return transfers_ <= o.transfers_ && start_time_ >= o.start_time_ &&
             dest_time_ <= o.dest_time_;
    } else {
      return transfers_ <= o.transfers_ && start_time_ <= o.start_time_ &&
             dest_time_ >= o.dest_time_;
    }
  }

  void add(leg&& l) { legs_.emplace_back(l); }

  std::uint8_t trips() const {
    return static_cast<std::uint8_t>(transfers_ + 1U);
  }

  duration_t travel_time() const {
    return duration_t{std::abs((dest_time_ - start_time_).count())};
  }

  unixtime_t departure_time() const {
    return start_time_ <= dest_time_ ? start_time_ : dest_time_;
  }

  unixtime_t arrival_time() const {
    return start_time_ <= dest_time_ ? dest_time_ : start_time_;
  }

  auto mc_criteria(mc_crits const c = mc_crits::all()) const {
    return std::tuple{c.non_transit_ ? non_transit_minutes_ : std::uint16_t{0U},
                      c.avoided_modes_ && uses_avoided_mode_,
                      c.mode_switches_ ? mode_switches_ : std::uint8_t{0U}};
  }

  auto criteria(mc_crits const c = mc_crits::all()) const {
    return std::tuple_cat(
        std::tuple{departure_time(), arrival_time(), transfers_},
        mc_criteria(c));
  }

  void print(std::ostream&,
             timetable const&,
             rt_timetable const* = nullptr,
             bool debug = false) const;

  std::vector<leg> legs_{};
  unixtime_t start_time_{};
  unixtime_t dest_time_{};
  location_idx_t dest_{};
  std::uint8_t transfers_{0U};
  // McRAPTOR criteria, only set by McRAPTOR when it optimizes them
  std::uint16_t non_transit_minutes_{0U};  // walks, each floored to 5 minutes
  bool uses_avoided_mode_{false};  // rides a query::avoided_claszes_ class
  std::uint8_t mode_switches_{0U};  // vehicle-class switches
  bool error_{false};
  bool is_reconstructed_{false};
};

// the order of a search's results (the journey itself breaks ties)
inline bool result_order(journey const& a, journey const& b) {
  return std::tie(a.start_time_, a.transfers_, a.dest_time_,
                  a.non_transit_minutes_, a.uses_avoided_mode_,
                  a.mode_switches_, a) <  //
         std::tie(b.start_time_, b.transfers_, b.dest_time_,
                  b.non_transit_minutes_, b.uses_avoided_mode_,
                  b.mode_switches_, b);
}

// fmt: one line, times and criteria (print() has the legs)
std::string format_as(journey const&);

}  // namespace nigiri::routing
