#include "nigiri/loader/virt/rewrite_routes.h"

#include <cstdint>
#include <algorithm>
#include <iterator>
#include <utility>
#include <vector>

#include "utl/to_vec.h"

#include "nigiri/loader/import_context.h"
#include "nigiri/common/interval.h"
#include "nigiri/common/sparse_vecvec.h"
#include "nigiri/shapes_storage.h"
#include "nigiri/stop.h"
#include "nigiri/timetable.h"

namespace nigiri::loader {

// result[i] = v[order[i]]: reorders, and drops the entries order leaves out
template <typename V, typename Order>
V permute(V const& v, Order const& order) {
  auto p = V{};
  if constexpr (requires { v.bucket_starts_; }) {  // vecvec
    using data_size_t = typename decltype(p.data_)::size_type;
    using index_size_t = typename decltype(p.bucket_starts_)::size_type;
    auto n = data_size_t{0U};
    for (auto const i : order) {
      n += static_cast<data_size_t>(v[i].size());
    }
    p.bucket_starts_.reserve(static_cast<index_size_t>(order.size() + 1U));
    p.data_.reserve(n);
  } else {
    p.reserve(static_cast<typename V::size_type>(order.size()));
  }
  for (auto const i : order) {
    p.emplace_back(v[i]);
  }
  return p;
}

// keeps the default bucket; order lists each key at most once -> at most the
// buckets of v (exactly those, if no key is dropped)
template <typename K, typename V, typename Data, typename Order>
sparse_vecvec<K, V, Data> permute(sparse_vecvec<K, V, Data> const& v,
                                  Order const& order) {
  auto p = sparse_vecvec<K, V, Data>{};
  p.data_.bucket_starts_.reserve(v.data_.bucket_starts_.size());
  p.data_.data_.reserve(v.data_.data_.size());
  p.data_.emplace_back(v.data_[0U]);
  for (auto const i : order) {
    p.emplace_back(v[i]);
  }
  return p;
}

// Transports missing in route_transports are removed, as well as routes left
// without transports.
void rewrite_routes(
    timetable& tt,
    import_context& ctx,
    shapes_storage* shapes,
    vector_map<route_idx_t, route_idx_t> const& base_route,
    vecvec<route_idx_t, transport_idx_t> const& route_transports) {
  auto const n_routes = tt.route_transport_ranges_.size();
  auto const& starts = route_transports.bucket_starts_;

  auto const old_transports = std::exchange(tt.route_transport_ranges_, {});
  auto pieces = hash_map<route_idx_t, std::vector<route_idx_t>>{};
  for (auto r = route_idx_t{n_routes}; r != base_route.size(); ++r) {
    pieces[base_route[r]].push_back(r);
  }
  auto& ranges = ctx.route_stop_time_ranges_;
  auto& times = ctx.route_stop_times_;
  ranges.resize(base_route.size());
  auto block = std::vector<delta>{};
  auto const no_split = std::vector<route_idx_t>{};
  for (auto o = route_idx_t{0U}; o != n_routes; ++o) {
    auto const it = pieces.find(o);
    auto const& split = it == end(pieces) ? no_split : it->second;
    auto const n = static_cast<unsigned>(old_transports[o].size());
    auto const n_events =
        static_cast<unsigned>(tt.route_location_seq_[o].size() * 2U - 2U);
    auto i = ranges[o].from_;
    block.assign(times.begin() + i, times.begin() + i + n_events * n);
    auto const write = [&](route_idx_t const r) {
      auto const from = i;
      for (auto e = 0U; e != n_events; ++e) {
        for (auto const t : route_transports[r]) {
          times[i++] = block[e * n + to_idx(t - old_transports[o].from_)];
        }
      }
      ranges[r] = {from, i};
    };
    write(o);
    for (auto const r : split) {
      write(r);
    }
  }

  // New routes: the ones of base_route with transports. Stop sequences and stop
  // time ranges are indexed like base_route, the other route data by old route.
  auto kept = std::vector<route_idx_t>{};
  auto old = std::vector<route_idx_t>{};
  for (auto r = route_idx_t{0U}; r != base_route.size(); ++r) {
    if (!route_transports[r].empty()) {
      kept.push_back(r);
      old.push_back(base_route[r]);
      tt.route_transport_ranges_.emplace_back(
          transport_idx_t{starts[to_idx(r)]},
          transport_idx_t{starts[to_idx(r) + 1U]});
    }
  }
  tt.route_location_seq_ = permute(tt.route_location_seq_, kept);
  ctx.route_stop_time_ranges_ = permute(ctx.route_stop_time_ranges_, kept);
  tt.route_clasz_ = permute(tt.route_clasz_, old);
  tt.route_section_clasz_ = permute(tt.route_section_clasz_, old);
  for (auto f = 0U; f != kNumRouteFlags; ++f) {
    auto flags = bitvec{};
    flags.resize(static_cast<bitvec::size_type>(old.size() * 2U));
    for (auto i = 0U; i != old.size(); ++i) {
      flags.set(i * 2U, tt.route_flags_[f].test(to_idx(old[i]) * 2U));
      flags.set(i * 2U + 1U, tt.route_flags_[f].test(to_idx(old[i]) * 2U + 1U));
    }
    tt.route_flags_[f] = std::move(flags);
    tt.route_flags_per_section_[f] =
        permute(tt.route_flags_per_section_[f], old);
  }
  if (shapes != nullptr && shapes->route_bboxes_.size() == n_routes) {
    auto const bboxes = utl::to_vec(
        old, [&](route_idx_t const r) { return shapes->route_bboxes_[r]; });
    auto const segments = utl::to_vec(old, [&](route_idx_t const r) {
      return utl::to_vec(shapes->route_segment_bboxes_[r]);
    });
    shapes->route_bboxes_.resize(0U);
    shapes->route_segment_bboxes_.data_.resize(0U);
    shapes->route_segment_bboxes_.bucket_starts_.resize(0U);
    for (auto i = 0U; i != old.size(); ++i) {
      shapes->route_bboxes_.push_back(bboxes[i]);
      shapes->route_segment_bboxes_.emplace_back(segments[i]);
    }
  }

  auto const& order = route_transports.data_;
  auto inverse = vector_map<transport_idx_t, transport_idx_t>{};
  inverse.resize(tt.transport_traffic_days_.size(), transport_idx_t::invalid());
  for (auto t = transport_idx_t{0U}; t != order.size(); ++t) {
    inverse[order[to_idx(t)]] = t;
  }
  tt.transport_first_dep_offset_ =
      permute(tt.transport_first_dep_offset_, order);
  tt.transport_traffic_days_ = permute(tt.transport_traffic_days_, order);
  tt.transport_to_trip_section_ = permute(tt.transport_to_trip_section_, order);
  tt.transport_section_attributes_ =
      permute(tt.transport_section_attributes_, order);
  tt.transport_section_providers_.sequence_ =
      permute(tt.transport_section_providers_.sequence_, order);
  tt.transport_section_directions_.sequence_ =
      permute(tt.transport_section_directions_.sequence_, order);
  tt.transport_route_.resize(order.size());
  for (auto r = route_idx_t{0U}; r != tt.n_routes(); ++r) {
    for (auto const t : tt.route_transport_ranges_[r]) {
      tt.transport_route_[t] = r;
    }
  }
  for (auto trip = trip_idx_t{0U}; trip != ctx.trip_transport_ranges_.size();
       ++trip) {
    for (auto& range : ctx.trip_transport_ranges_[trip]) {
      range.first = inverse[range.first];
    }
  }

  // Remove dead transports.
  if (order.size() != inverse.size()) {
    auto trip_transport_ranges = decltype(ctx.trip_transport_ranges_){};
    auto trip_ranges = std::vector<transport_range_t>{};
    for (auto t = trip_idx_t{0U}; t != ctx.trip_transport_ranges_.size(); ++t) {
      trip_ranges.clear();
      std::ranges::copy_if(ctx.trip_transport_ranges_[t],
                           std::back_inserter(trip_ranges),
                           [](transport_range_t const& r) {
                             return r.first != transport_idx_t::invalid();
                           });
      trip_transport_ranges.emplace_back(trip_ranges);
    }
    ctx.trip_transport_ranges_ = std::move(trip_transport_ranges);
  }

  auto location_routes = mutable_fws_multimap<location_idx_t, route_idx_t>{};
  for (auto r = route_idx_t{0U}; r != tt.n_routes(); ++r) {
    for (auto const s : tt.route_location_seq_[r]) {
      auto routes = location_routes[stop{s}.location_idx()];
      if (routes.empty() || routes.back() != r) {
        routes.push_back(r);
      }
    }
  }
  tt.location_routes_.clear();
  for (auto l = location_idx_t{0U}; l != tt.n_locations(); ++l) {
    tt.location_routes_.emplace_back(location_routes[l]);
  }
}

}  // namespace nigiri::loader
