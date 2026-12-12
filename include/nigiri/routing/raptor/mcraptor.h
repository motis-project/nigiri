#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <span>
#include <vector>

#include "cista/containers/bitvec.h"

#include "date/date.h"

#include "utl/helpers/algorithm.h"
#include "utl/verify.h"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/clasz_mask.h"
#include "nigiri/routing/filter_mask.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/mc_breadcrumb.h"
#include "nigiri/routing/mc_criteria.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/bmrap_bounds.h"
#include "nigiri/routing/raptor/raptor_stats.h"
#include "nigiri/routing/transfer_time_settings.h"
#include "nigiri/routing/transfers.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/td_footpath.h"
#include "nigiri/types.h"

namespace nigiri::routing {

bool mcraptor_supported(query const&, rt_timetable const*);

struct mc_start {
  std::vector<offset> const* offsets_{nullptr};
  location_match_mode mode_{location_match_mode::kExact};
  td_offsets_t const* td_{nullptr};
};

template <direction SearchDir>
mc_start_label start_label(timetable const& tt,
                           rt_timetable const* rtt,
                           mc_start const& start,
                           date::sys_days const base,
                           unixtime_t const start_time,
                           location_idx_t const l,
                           unixtime_t const t) {
  auto const elapsed = static_cast<std::uint16_t>(
      (SearchDir == direction::kForward ? t - start_time : start_time - t)
          .count());
  auto label =
      mc_start_label{.l_ = l, .arr_ = unix_to_delta(base, t), .walk_ = elapsed};

  // Reset walk=0 for station start at one of the equivalent start stops.
  if (start.offsets_ != nullptr &&
      start.mode_ != location_match_mode::kIntermodal) {
    auto const b = rt::base(tt, rtt, l);
    if (utl::any_of(*start.offsets_, [&](offset const& o) {
          return rt::base(tt, rtt, o.target()) == b;
        })) {
      label.walk_ = 0U;
      return label;
    }
  }

  // For td offsets `elapsed` contains waiting time.
  // -> count only walk duration
  auto const* const td_start = start.td_;
  if (td_start != nullptr) {
    if (auto const it = td_start->find(l); it != end(*td_start)) {
      auto const fp = get_td_duration<SearchDir>(it->second, start_time);
      if (fp.has_value() && fp->first.count() <= elapsed) {
        label.walk_ = static_cast<std::uint16_t>(fp->second.duration_.count());
      }
    }
  }

  return label;
}

// start_label() and, at a td start, one label per later window walking less:
// later, but less walking can be Pareto-optimal (for_each_td_duration())
template <direction SearchDir, typename Fn>
void for_each_start_label(timetable const& tt,
                          rt_timetable const* rtt,
                          mc_start const& start,
                          date::sys_days const base,
                          unixtime_t const start_time,
                          location_idx_t const l,
                          unixtime_t const t,
                          Fn&& fn) {
  auto const label =
      start_label<SearchDir>(tt, rtt, start, base, start_time, l, t);
  fn(label);
  if (start.td_ == nullptr) {
    return;
  }
  if (auto const it = start.td_->find(l); it != end(*start.td_)) {
    for_each_td_duration<SearchDir>(
        it->second, start_time, [&](duration_t const d, td_offset const& o) {
          auto const walk = static_cast<std::uint16_t>(o.duration_.count());
          if (walk < label.walk_) {
            fn(mc_start_label{
                .l_ = l,
                .arr_ = unix_to_delta(base, SearchDir == direction::kForward
                                                ? start_time + d
                                                : start_time - d),
                .walk_ = walk});
          }
          return true;
        });
  }
}

// A label's time (arrival; backward: departure) and criteria bits.
struct mc_value {
  mc_value() = default;
  mc_value(delta_t const arr, criteria_bits_t const criteria)
      : arr_{arr}, criteria_{static_cast<stored_criteria_t>(criteria)} {}

  delta_t arr_;
  stored_criteria_t criteria_{0U};
};

// one state serves every criteria set (raptor_search<Criteria>)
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

template <direction SearchDir, typename Criteria>
struct basic_mcraptor {
  using state_t = mcraptor_state;
  using algo_state_t = state_t;
  using algo_stats_t = raptor_stats;

  static constexpr bool kUseLowerBounds = true;
  static constexpr auto const kFwd = (SearchDir == direction::kForward);
  static constexpr auto const kDirIdx = kFwd ? 0U : 1U;
  static constexpr auto const kInvalid = kInvalidDelta<SearchDir>;
  static constexpr auto const kUnreachable =
      std::numeric_limits<std::uint16_t>::max();
  static constexpr auto const kArrEv =
      kFwd ? event_type::kArr : event_type::kDep;
  static constexpr auto const kDepEv =
      kFwd ? event_type::kDep : event_type::kArr;

  basic_mcraptor(
      timetable const&,
      rt_timetable const*,
      state_t&,
      bitvec const& is_dest,
      std::array<bitvec, kMaxVias> const& is_via,
      std::vector<std::uint16_t> const& dist_to_dest,
      hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_dest,
      std::vector<std::uint16_t> const& lb,
      std::vector<via_stop> const& via_stops,
      day_idx_t base,
      clasz_mask_t allowed_claszes,
      filter_mask_t required_filters,
      transfer_time_settings const&,
      profile_idx_t prf_idx,
      mc_context const& = {});

  algo_stats_t get_stats() const { return stats_; }

  void reset_arrivals();
  void next_start_time();
  void add_start(location_idx_t, unixtime_t, via_offset_t = 0U);
  void set_td_start(td_offsets_t const& td) { start_.td_ = &td; }
  void set_start_stops(std::vector<offset> const& offsets,
                       location_match_mode const mode) {
    start_.offsets_ = &offsets;
    start_.mode_ = mode;
  }

  void execute(
      unixtime_t start_time,
      std::uint8_t max_transfers,
      std::array<unixtime_t, kMaxTransfers + 2U> const& worst_time_at_dest,
      pareto_set<journey>& results);

  // BM-RAPTOR bounds on this search's base day; nullptr: plain McRAPTOR
  void set_bounds(bmrap_bounds const* b) { bounds_ = b; }

  // Guided searches (bmrap_profile.cc), as on the GPU: take_guide() copies
  // this search's labels, a search of the other direction with set_guide()
  // keeps only the labels that join one of them into one of the targets
  // (routing::guide_feasible()). No targets: not guided.
  void take_guide();
  void set_guide(std::vector<journey const*> const& targets);

  void reconstruct(query const&, journey&);

private:
  static bool is_better(auto a, auto b) { return kFwd ? a < b : a > b; }
  static bool is_better_or_eq(auto a, auto b) { return kFwd ? a <= b : a >= b; }
  static auto get_best(auto a, auto b) { return is_better(a, b) ? a : b; }
  static auto dir(auto a) { return (kFwd ? 1 : -1) * a; }
  static bool dominates(mc_value const& a, mc_value const& b) {
    return is_better_or_eq(a.arr_, b.arr_) &&
           Criteria::dominates(a.criteria_, b.criteria_);
  }
  static bool finished_dominates(mc_value const& a, mc_value const& b) {
    return is_better_or_eq(a.arr_, b.arr_) &&
           Criteria::finished_dominates(a.criteria_, b.criteria_);
  }

  struct route_label {
    transport t_;
    std::uint32_t trip_order_key_;
    stop_idx_t board_;
    std::uint32_t parent_;
    criteria_bits_t carried_;
  };

  date::sys_days base() const;

  bool loop_routes(unsigned k);
  bool update_route(unsigned k, route_idx_t, filter_mask_t section_mask);
  bool loop_rt_transports(unsigned k);
  bool update_rt_transport(unsigned k,
                           rt_transport_idx_t,
                           filter_mask_t section_mask);

  template <typename Stops, typename Ridable, typename Alight, typename Board>
  bool scan_stops(unsigned k,
                  Stops const&,
                  std::span<location_idx_t const> virts,
                  Ridable&&,
                  Alight&&,
                  Board&&);

  bool alight(unsigned k,
              std::uint32_t l_idx,
              stop_idx_t,
              delta_t by_transport,
              route_label const&,
              clasz,
              std::uint32_t transport,
              day_idx_t day);

  void board(std::uint32_t key,
             transport,
             stop_idx_t,
             std::uint32_t parent,
             criteria_bits_t carried);

  std::uint32_t trip_order_key(route_idx_t, transport) const;
  static bool is_earlier_trip(std::uint32_t a, std::uint32_t b) {
    return kFwd ? a < b : a > b;
  }

  void update_footpaths(unsigned k);
  void collect_dest_journeys(unsigned k,
                             unixtime_t start_time,
                             pareto_set<journey>& results);

  transport get_earliest_transport(route_idx_t,
                                   stop_idx_t,
                                   day_idx_t day_at_stop,
                                   minutes_after_midnight_t mam_at_stop,
                                   location_idx_t);

  template <typename Fn>
  void for_each_label(std::uint32_t l, unsigned round, Fn&&) const;

  bool bag_insert(std::uint32_t l,
                  mc_value const&,
                  std::uint32_t flagged_breadcrumb,
                  unsigned round,
                  bool by_route);

  bool merge_round(std::uint32_t l,
                   mc_value const&,
                   mc_breadcrumb const&,
                   unsigned round,
                   bool by_route);

  delta_t transfer_time(std::uint64_t l) const;
  location_idx_t base_of(std::uint32_t const l) const {
    return rt::base(tt_, rtt_, location_idx_t{l});
  }

  bool no_transfer(std::uint32_t const l) const {
    return get_transfer_time(tt_, rtt_, location_idx_t{l}) ==
           kNoTransferAllowed;
  }

  // see set_guide()
  bool guide_feasible(std::uint32_t l,
                      unsigned k,
                      delta_t t,
                      criteria_bits_t criteria) const;

  // t worse than tau_dep^<-(l, trips left)? t and the matrix are post-
  // transfer (see raptor::fill_bounds()): a transport arrival plus l's
  // transfer, a footpath arrival as is.
  bool bound_prunes(unsigned const k,
                    std::uint32_t const l,
                    delta_t const t) const {
    if (bounds_ == nullptr) {
      return false;
    }
    // row: see bmrap_bounds::staggered_
    auto const max_k = std::min<unsigned>(cur_max_k_, bounds_->max_k_);
    if (k > max_k) {
      return true;
    }
    auto const row = bounds_->staggered_ ? bounds_->max_k_ - k : max_k - k;
    return !is_better_or_eq(t, bounds_->at(row, l));
  }

  // bounded, bound_prunes() is the tighter cutoff
  std::uint16_t effective_lb(std::uint32_t const l_idx) const {
    return bounds_ != nullptr || lb_.empty() ? std::uint16_t{0U} : lb_[l_idx];
  }

  struct dest_entry {
    unsigned k_;
    mc_value crit_;
  };

  // Strict: a tie survives, so the bags keep every label that can complete to
  // one of the results (what guided searches join against).
  bool dest_dominates(unsigned const k,
                      mc_value const& crit,
                      std::uint16_t const lb) const {
    auto const projected = mc_value{clamp(crit.arr_ + dir(lb)), crit.criteria_};
    return utl::any_of(dest_bag_, [&](dest_entry const& e) {
      return e.k_ <= k && finished_dominates(e.crit_, projected) &&
             !(k <= e.k_ && finished_dominates(projected, e.crit_));
    });
  }

  void dest_bag_add(unsigned const k, mc_value const& crit) {
    auto removed = std::size_t{0U};
    for (auto i = std::size_t{0U}; i != dest_bag_.size(); ++i) {
      if (dest_bag_[i].k_ <= k &&
          finished_dominates(dest_bag_[i].crit_, crit)) {
        return;
      }
      if (k <= dest_bag_[i].k_ &&
          finished_dominates(crit, dest_bag_[i].crit_)) {
        ++removed;
        continue;
      }
      dest_bag_[i - removed] = dest_bag_[i];
    }
    dest_bag_.resize(dest_bag_.size() - removed + 1U);
    dest_bag_.back() = {k, crit};
  }

  delta_t time_at_stop(route_idx_t, transport, stop_idx_t, event_type) const;
  delta_t rt_time_at_stop(rt_transport_idx_t, stop_idx_t, event_type) const;

  bool is_transport_active(transport_idx_t, day_idx_t) const;

  delta_t to_delta(day_idx_t day, std::int16_t mam) const;
  unixtime_t to_unix(delta_t) const;
  std::pair<day_idx_t, minutes_after_midnight_t> split(delta_t) const;
  bool is_intermodal_dest() const { return !dist_to_end_.empty(); }

  timetable const& tt_;
  rt_timetable const* rtt_{nullptr};

  state_t& state_;
  bitvec const& is_dest_;
  std::vector<std::uint16_t> const& dist_to_end_;
  hash_map<location_idx_t, std::vector<td_offset>> const& td_dist_to_end_;
  mc_start start_;
  std::vector<std::uint16_t> const& lb_;
  delta_t worst_at_dest_;
  bmrap_bounds const* bounds_{nullptr};
  std::vector<mc_guide_target> guide_targets_;  // see set_guide()
  unsigned cur_max_k_{0U};  // trips of the current start time
  std::vector<dest_entry> dest_bag_;
  delta_t cur_dep_{};
  std::vector<std::pair<location_idx_t, unixtime_t>> starts_;
  day_idx_t base_;
  raptor_stats stats_;
  clasz_mask_t allowed_claszes_;
  mc_context ctx_;
  bool is_wheelchair_;
  filter_mask_t required_filters_;
  transfer_time_settings transfer_time_settings_;
  profile_idx_t prf_idx_;
  std::vector<route_label> route_bag_;
  std::vector<typename state_t::label> fp_labels_;
  std::vector<mc_breadcrumb> chain_;
};

}  // namespace nigiri::routing
