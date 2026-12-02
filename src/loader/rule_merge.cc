#include "nigiri/loader/rule_merge.h"

#include <algorithm>
#include <span>
#include <utility>
#include <vector>

#include "utl/concat.h"
#include "utl/erase_duplicates.h"
#include "utl/helpers/algorithm.h"
#include "utl/lookup.h"
#include "utl/zip.h"

#include "nigiri/loader/transfer_rules.h"
#include "nigiri/timetable.h"

namespace nigiri::loader {

void add_same_stops(timetable const& tt,
                    same_stops_t& same,
                    route_idx_t const a,
                    route_idx_t const b) {
  auto const& parents = tt.locations_.parents_;
  auto const add = [&](location_idx_t const l, location_idx_t const m) {
    if (l != location_idx_t::invalid()) {
      auto& v = same[l];
      if (utl::find(v, m) == end(v)) {
        v.push_back(m);
      }
    }
  };
  auto const seq_a = tt.route_location_seq_[a];
  auto const seq_b = tt.route_location_seq_[b];
  for (auto const [sa, sb] : utl::zip(seq_a, seq_b)) {
    auto const x = stop{sa}.location_idx();
    auto const y = stop{sb}.location_idx();
    if (x != y) {
      add(x, y);
      add(y, x);
      add(parents[x], y);
      add(parents[y], x);
    }
  }
}

std::span<location_idx_t const> same_as(same_stops_t const& same,
                                        location_idx_t const l) {
  auto const it = same.find(l);
  return it == end(same) ? std::span<location_idx_t const>{}
                         : std::span{it->second};
}

void copy_rules(timetable const& tt,
                copied_rules_t& copied,
                transport_idx_t const from,
                transport_idx_t const to) {
  auto const seq = tt.route_location_seq_[tt.transport_route_[from]];
  auto rules = std::vector<std::pair<transfer_rule_side_idx, stop_idx_t>>{};
  auto sig = signature_t{};
  for (auto i = stop_idx_t{0U}; i != seq.size(); ++i) {
    get_stop_signature(tt, from, i, stop{seq[i]}.location_idx(), sig);
    for (auto const r : sig) {
      rules.emplace_back(r, i);
    }
  }
  if (auto const v = utl::lookup(copied, from)) {
    utl::concat(rules, *v);
  }
  if (rules.empty()) {
    return;
  }

  // Duplicates that keep days of their own pass copied rules on in circles:
  // each transport holds every rule once.
  auto& v = copied[to];
  utl::concat(v, rules);
  utl::erase_duplicates(v);
}

void write_merged_rules(timetable& tt,
                        same_stops_t const& same,
                        copied_rules_t const& copied) {
  auto& tr = tt.transfer_rules_;

  // rule -> the trips it was copied to, with their stop
  auto copied_to =
      std::vector<std::pair<transfer_rule_side_idx,
                            std::pair<trip_idx_t, location_idx_t>>>{};
  for (auto const& [t, rules] : copied) {
    auto const seq = tt.route_location_seq_[tt.transport_route_[t]];
    for (auto const s : tt.transport_to_trip_section_[t]) {
      auto const trip = tt.merged_trips_[s].front();
      for (auto const& [r, i] : rules) {
        copied_to.push_back({r, {trip, stop{seq[i]}.location_idx()}});
      }
    }
  }
  utl::sort(copied_to);

  // The variants of a rule side at `s`: its trip or route (invalid trip) at s,
  // a route rule or one for any trip also at the stops that are the same as s,
  // the trips it was copied to at their stop.
  using variant_t = std::pair<trip_idx_t, location_idx_t>;
  auto const variants = [&](location_idx_t const s,  //
                            transfer_rule const& r,
                            transfer_rule_side_idx const x,
                            std::vector<variant_t>& v) {
    v.clear();
    v.emplace_back(trip_idx_t::invalid(), s);
    if (r.trip(x.ev_type()) == trip_idx_t::invalid()) {
      for (auto const l : same_as(same, s)) {
        v.emplace_back(trip_idx_t::invalid(), l);
      }
    }
    utl::concat(v, values_of(copied_to, x));
    utl::erase_duplicates(v);
  };

  // A copy of each rule for each combination of its side variants.
  auto from = std::vector<variant_t>{};
  auto to = std::vector<variant_t>{};
  auto const n_rules = tr.rules_.size();
  for (auto i = 0U; i != n_rules; ++i) {
    auto const rule = transfer_rule_idx_t{i};
    auto const r = tr.rules_[rule];
    variants(r.from_stop_, r, {rule, event_type::kArr}, from);
    variants(r.to_stop_, r, {rule, event_type::kDep}, to);
    for (auto const& [from_trip, from_stop] : from) {
      for (auto const& [to_trip, to_stop] : to) {
        if (from_trip == trip_idx_t::invalid() && from_stop == r.from_stop_ &&
            to_trip == trip_idx_t::invalid() && to_stop == r.to_stop_) {
          continue;  // the rule itself
        }
        auto copy = r;
        copy.from_stop_ = from_stop;
        copy.to_stop_ = to_stop;
        if (from_trip != trip_idx_t::invalid()) {
          copy.from_trip_ = from_trip;
          copy.from_route_ = route_id_idx_t::invalid();
        }
        if (to_trip != trip_idx_t::invalid()) {
          copy.to_trip_ = to_trip;
          copy.to_route_ = route_id_idx_t::invalid();
        }
        tr.rules_.push_back(copy);
      }
    }
  }
  store_rule_lookups(tt, {transfer_rule_idx_t{n_rules},
                          transfer_rule_idx_t{tr.rules_.size()}});
}

}  // namespace nigiri::loader
