#include "nigiri/routing/raptor_search.h"

#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "date/date.h"

#include "fmt/format.h"
#include "fmt/ranges.h"

#include "utl/overloaded.h"
#include "utl/to_vec.h"

#include "nigiri/get_otel_tracer.h"
#include "nigiri/routing/gpu/mcraptor.h"
#include "nigiri/routing/gpu/raptor.h"
#include "nigiri/routing/interval_estimate.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/mcraptor.h"
#include "nigiri/routing/search_interval.h"
#include "nigiri/routing/start_times.h"

namespace nigiri::routing {

// TODO: remove once we implement pong for earlier+fwd / later+bwd
//       -> then range queries require a fixed interval
interval<unixtime_t> raptor_search_interval(direction const search_dir,
                                            timetable const& tt,
                                            query const& q) {
  auto const query_iv = start_time_interval(q.start_time_);
  auto const max_iv =
      search_dir == direction::kForward
          ? interval_estimator<direction::kForward>{tt, q}.max_interval()
          : interval_estimator<direction::kBackward>{tt, q}.max_interval();
  auto const extends = q.min_connection_count_ != 0U;
  auto const max_search_iv = interval{
      extends && q.extend_interval_earlier_
          ? std::min(query_iv.from_, max_iv.from_)
          : query_iv.from_,
      extends && q.extend_interval_later_ ? std::max(query_iv.to_, max_iv.to_)
                                          : query_iv.to_};
  return reachable_events(search_dir, max_search_iv, q.max_travel_time_);
}

namespace {

template <direction SearchDir,
          via_offset_t Vias,
          typename Criteria,
          typename AlgoState>
routing_result raptor_search_with_vias(
    timetable const& tt,
    rt_timetable const* rtt,
    search_state& s_state,
    AlgoState& r_state,
    query q,
    std::optional<std::chrono::seconds> const timeout) {
  auto const run = [&]<bool Rt>() {
    using algo_t = std::conditional_t<
        std::is_same_v<AlgoState, mcraptor_state>,
        basic_mcraptor<SearchDir, Criteria>,
        std::conditional_t<
            std::is_same_v<AlgoState, gpu::gpu_mcraptor_state>,
            gpu::gpu_mcraptor<SearchDir, Criteria>,
            std::conditional_t<
                std::is_same_v<AlgoState, gpu::gpu_raptor_state>,
                gpu::gpu_raptor<SearchDir, false>,
                raptor<SearchDir, Rt, Vias, search_mode::kOneToOne>>>>;
    return search<SearchDir, algo_t>{tt,      rtt,          s_state,
                                     r_state, std::move(q), timeout}
        .execute();
  };
  return rtt == nullptr ? run.template operator()<false>()
                        : run.template operator()<true>();
}

template <direction SearchDir, typename Criteria, typename AlgoState>
routing_result raptor_search_with_dir(
    timetable const& tt,
    rt_timetable const* rtt,
    search_state& s_state,
    AlgoState& algo_state,
    query q,
    std::optional<std::chrono::seconds> const timeout) {
  q.sanitize(tt);

  // If the real-time timetable has no data for the time span this query can
  // reach, it cannot influence the result - drop it and let the static
  // `Rt = false` code path handle the query.
  if (rtt != nullptr &&
      !rtt->affects(raptor_search_interval(SearchDir, tt, q), q.prf_idx_)) {
    rtt = nullptr;
  }
  expand_td_offsets(tt, rtt, q);

  static_assert(kMaxVias == 2,
                "raptor_search.cc needs to be adjusted for kMaxVias");

  switch (q.via_stops_.size()) {
    case 0:
    default:
      return raptor_search_with_vias<SearchDir, 0, Criteria>(
          tt, rtt, s_state, algo_state, std::move(q), timeout);
    case 1:
      return raptor_search_with_vias<SearchDir, 1, Criteria>(
          tt, rtt, s_state, algo_state, std::move(q), timeout);
    case 2:
      return raptor_search_with_vias<SearchDir, 2, Criteria>(
          tt, rtt, s_state, algo_state, std::move(q), timeout);
  }
}

std::string_view location_match_mode_str(location_match_mode const mode) {
  using namespace std::literals;
  switch (mode) {
    case location_match_mode::kExact: return "exact"sv;
    case location_match_mode::kOnlyChildren: return "only_children"sv;
    case location_match_mode::kEquivalent: return "equivalent"sv;
    case location_match_mode::kIntermodal: return "intermodal"sv;
  }
  std::unreachable();
}

}  // namespace

template <typename Criteria, typename AlgoState>
routing_result raptor_search(
    timetable const& tt,
    rt_timetable const* rtt,
    search_state& s_state,
    AlgoState& algo_state,
    query q,
    direction const search_dir,
    std::optional<std::chrono::seconds> const timeout) {
  auto span = get_otel_tracer()->StartSpan("raptor_search");
  auto scope = opentelemetry::trace::Scope{span};
  if (span->IsRecording()) {
    std::visit(utl::overloaded{
                   [&](interval<unixtime_t> const& interval) {
                     span->SetAttribute("nigiri.query.start_time_interval.from",
                                        date::format("%FT%RZ", interval.from_));
                     span->SetAttribute("nigiri.query.start_time_interval.to",
                                        date::format("%FT%RZ", interval.to_));
                   },
                   [&](unixtime_t const& t) {
                     span->SetAttribute("nigiri.query.start_time",
                                        date::format("%FT%RZ", t));
                   }},
               q.start_time_);
    span->SetAttribute("nigiri.query.start_match_mode",
                       location_match_mode_str(q.start_match_mode_));
    span->SetAttribute("nigiri.query.destination_match_mode",
                       location_match_mode_str(q.dest_match_mode_));
    span->SetAttribute("nigiri.query.use_start_footpaths",
                       q.use_start_footpaths_);
    span->SetAttribute("nigiri.query.start_count", q.start_.size());
    span->SetAttribute("nigiri.query.destination_count", q.destination_.size());
    span->SetAttribute("nigiri.query.td_start_count", q.td_start_.size());
    span->SetAttribute("nigiri.query.td_destination_count", q.td_dest_.size());
    span->SetAttribute("nigiri.query.max_start_offset",
                       q.max_start_offset_.count());
    span->SetAttribute("nigiri.query.max_transfers", q.max_transfers_);
    span->SetAttribute("nigiri.query.min_connection_count",
                       q.min_connection_count_);
    span->SetAttribute("nigiri.query.extend_interval_earlier",
                       q.extend_interval_earlier_);
    span->SetAttribute("nigiri.query.extend_interval_later",
                       q.extend_interval_later_);
    span->SetAttribute("nigiri.query.prf_idx", q.prf_idx_);
    span->SetAttribute("nigiri.query.allowed_classes", q.allowed_claszes_);
    span->SetAttribute("nigiri.query.require_bike_transport",
                       q.require_bike_transport_);
    span->SetAttribute("nigiri.query.transfer_time_settings.default",
                       q.transfer_time_settings_.default_);
    span->SetAttribute("nigiri.query.via_stops_count", q.via_stops_.size());
    span->SetAttribute(
        "nigiri.query.search_direction",
        search_dir == direction::kForward ? "forward" : "backward");
    if (timeout) {
      span->SetAttribute("nigiri.query.timeout", timeout.value().count());
    }
  }

  if (search_dir == direction::kForward) {
    return raptor_search_with_dir<direction::kForward, Criteria>(
        tt, rtt, s_state, algo_state, std::move(q), timeout);
  } else {
    return raptor_search_with_dir<direction::kBackward, Criteria>(
        tt, rtt, s_state, algo_state, std::move(q), timeout);
  }
}

#define NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, C)                         \
  template routing_result raptor_search<C, S>(                         \
      timetable const&, rt_timetable const*, search_state&, S&, query, \
      direction, std::optional<std::chrono::seconds>);
#define NIGIRI_MCRAPTOR_SEARCH_INSTANTIATE(S)                               \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, mc_criteria<>)                        \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, non_transit_criteria)                 \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, avoided_modes_criteria)               \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, mode_switches_criteria)               \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, non_transit_avoided_modes_criteria)   \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, non_transit_mode_switches_criteria)   \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(S, avoided_modes_mode_switches_criteria) \
  NIGIRI_RAPTOR_SEARCH_INSTANTIATE(                                         \
      S, non_transit_avoided_modes_mode_switches_criteria)

NIGIRI_RAPTOR_SEARCH_INSTANTIATE(raptor_state, mc_criteria<>)
NIGIRI_MCRAPTOR_SEARCH_INSTANTIATE(mcraptor_state)
#if defined(NIGIRI_CUDA)
NIGIRI_RAPTOR_SEARCH_INSTANTIATE(gpu::gpu_raptor_state, mc_criteria<>)
NIGIRI_MCRAPTOR_SEARCH_INSTANTIATE(gpu::gpu_mcraptor_state)
#endif

#undef NIGIRI_MCRAPTOR_SEARCH_INSTANTIATE
#undef NIGIRI_RAPTOR_SEARCH_INSTANTIATE

}  // namespace nigiri::routing
