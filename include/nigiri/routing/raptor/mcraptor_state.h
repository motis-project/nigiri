#pragma once

#include <cstdint>
#include <algorithm>
#include <array>
#include <vector>

#include "cista/containers/bitvec.h"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/mc_breadcrumb.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/types.h"

namespace nigiri::routing {

// A label's time (arrival; backward: departure) and criteria bits.
struct mc_value {
  mc_value() = default;
  mc_value(delta_t const arr, criteria_bits_t const criteria)
      : arr_{arr}, criteria_{static_cast<stored_criteria_t>(criteria)} {}

  delta_t arr_;
  stored_criteria_t criteria_{0U};
};

// the mc buffers of a raptor_state (raptor_state::mc_); one serves every
// criteria set (raptor_search<Criteria>)
struct mcraptor_state {
  static constexpr auto const kNoBreadcrumb = (std::uint32_t{1U} << 31U) - 1U;

  // round_ is an implicit Pareto dimension; dep_ tags the start time (the
  // bags outlive next_start_time())
  struct label {
    mc_value crit_;
    std::uint32_t breadcrumb_ : 31;  // kNoBreadcrumb: a start label
    std::uint32_t by_route_ : 1;  // transit arrival: gets footpaths relaxed
    std::uint8_t round_;
    delta_t dep_;
  };

  // per-location bag: inline buffer, arena overflow
  static constexpr auto const kInline = std::uint32_t{4U};
  static constexpr auto const kNoOverflow = std::uint32_t{0xFFFFFFFFU};

  // one cache line; labels at arena offset over_ once grown
  struct alignas(64) small_bag {
    std::uint16_t size_{0U};
    std::uint16_t cap_{static_cast<std::uint16_t>(kInline)};
    std::uint32_t over_{kNoOverflow};
    std::array<label, kInline> inline_;
  };

  struct bag_layer {
    void resize(std::size_t const n) {
      bags_.resize(n);
      touched_.resize(static_cast<std::uint32_t>(n));
    }

    label* data(small_bag& b) {
      return b.over_ == kNoOverflow ? b.inline_.data()
                                    : arena_.data() + b.over_;
    }
    label const* data(small_bag const& b) const {
      return b.over_ == kNoOverflow ? b.inline_.data()
                                    : arena_.data() + b.over_;
    }

    std::span<label> span(std::uint32_t const l) {
      auto& b = bags_[l];
      return {data(b), b.size_};
    }
    std::span<label const> span(std::uint32_t const l) const {
      auto const& b = bags_[l];
      return {data(b), b.size_};
    }

    bool empty(std::uint32_t const l) const { return bags_[l].size_ == 0U; }

    void push_back(std::uint32_t const l, label const& x) {
      auto& b = bags_[l];
      if (b.size_ == b.cap_) {
        grow(b);
      }
      data(b)[b.size_++] = x;
    }

    // outgrown spans are only reclaimed by clear()
    void grow(small_bag& b) {
      auto const new_cap = std::uint32_t{b.cap_} * 2U;
      utl::verify(new_cap <= std::numeric_limits<std::uint16_t>::max(),
                  "mcraptor: more than {} labels at one stop", b.cap_);
      auto const new_off = arena_size_;
      arena_size_ += new_cap;
      if (arena_size_ > arena_.size()) {
        arena_.resize(std::max<std::size_t>(arena_size_, arena_.size() * 2U));
      }
      auto const* const src = data(b);
      std::copy(src, src + b.size_, arena_.data() + new_off);
      b.over_ = new_off;
      b.cap_ = static_cast<std::uint16_t>(new_cap);
    }

    void clear() {
      touched_.for_each_set_bit([&](std::size_t const l) {
        auto& b = bags_[l];
        b.size_ = 0U;
        b.cap_ = static_cast<std::uint16_t>(kInline);
        b.over_ = kNoOverflow;
      });
      touched_.zero_out();
      arena_size_ = 0U;
    }

    std::vector<small_bag> bags_;
    bitvec touched_;
    std::vector<label> arena_;
    std::uint32_t arena_size_{0U};
  };

  mcraptor_state() = default;
  mcraptor_state(mcraptor_state const&) = delete;
  mcraptor_state& operator=(mcraptor_state const&) = delete;
  mcraptor_state(mcraptor_state&&) = default;
  mcraptor_state& operator=(mcraptor_state&&) = default;
  ~mcraptor_state() = default;

  mcraptor_state& resize(unsigned const n_locations,
                         unsigned const n_routes,
                         unsigned const n_rt_transports) {
    bag_.resize(n_locations);
    station_mark_.resize(n_locations);
    prev_station_mark_.resize(n_locations);
    route_mark_.resize(n_routes);
    rt_transport_mark_.resize(n_rt_transports);
    return *this;
  }

  bag_layer bag_;  // all rounds of a start time
  std::vector<mc_breadcrumb> breadcrumbs_;
  bitvec station_mark_;
  bitvec prev_station_mark_;
  bitvec route_mark_;
  bitvec rt_transport_mark_;

  // guided searches: one copy per direction (take_guide()), read by the other
  struct guide_copy {
    std::vector<mc_guide_entry> labels_;
    std::vector<std::uint32_t> begin_, n_;  // per location
    std::vector<std::uint32_t> stops_;  // those with labels
  };
  std::array<guide_copy, 2> guide_;
};

}  // namespace nigiri::routing
