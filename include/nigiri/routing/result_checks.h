#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "nigiri/common/interval.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/limits.h"
#include "nigiri/routing/pareto_set.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/bmrap_common.h"
#include "nigiri/types.h"

namespace nigiri {
struct timetable;
struct rt_timetable;
}  // namespace nigiri

namespace nigiri::routing {

// Range-RAPTOR start time == first trip's departure time
// Pong start time != first trip's departure time
// -> travel time is not measured from departure
// -> give Pong some slack
constexpr auto const kCheckedMaxTravelTime = kMaxTravelTime - 1_days;

struct check_result {
  check_result& operator+=(check_result const& o) {
    problems_.insert(end(problems_), begin(o.problems_), end(o.problems_));
    compared_ += o.compared_;
    return *this;
  }

  std::vector<std::string> problems_;
  std::uint64_t compared_{0U};
};

struct query_context {
  timetable const& tt_;
  query const& q_;
  direction dir_;
};

struct result_view {
  pareto_set<journey> const& journeys_;
  pareto_set<journey> const& last_ontrip_;
  std::vector<triple> const& anchors_;
  interval<unixtime_t> interval_;
  std::string_view label_;
};

std::vector<std::string> leg_problems(timetable const&,
                                      rt_timetable const*,
                                      query const&,
                                      journey const&,
                                      mc_crits);

query repeat_query(query, interval<unixtime_t>, direction);

pareto_set<journey> last_ontrip(
    query const&,
    interval<unixtime_t> reported,
    direction,
    std::function<pareto_set<journey>(query const&)> const& search);

check_result check_legs(timetable const&,
                        rt_timetable const*,
                        query const&,
                        pareto_set<journey> const&,
                        mc_crits);

check_result check_window(query const&, result_view);

check_result check_non_dominated(result_view, mc_crits);

check_result check_same_journeys(query_context const&,
                                 result_view,
                                 result_view,
                                 bool with_legs);

check_result check_same_interval(result_view, result_view);

check_result check_same_front(query_context const&,
                              result_view,
                              result_view,
                              mc_crits);

check_result check_restricted_front(query_context const&,
                                    result_view restricted,
                                    result_view unrestricted,
                                    mc_crits);

check_result check_no_early_stop(query_context const&,
                                 result_view,
                                 result_view);

check_result check_ontrip(
    timetable const&,
    query const&,
    direction,
    pareto_set<journey> const&,
    std::function<pareto_set<journey>(query const&)> const& search_range,
    std::string_view label);

check_result check_backward(
    timetable const&,
    rt_timetable const*,
    query const&,
    pareto_set<journey> const&,
    std::function<pareto_set<journey>(query const&)> const& search_backward,
    std::string_view label);

}  // namespace nigiri::routing
