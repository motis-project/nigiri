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
  std::vector<std::string> problems_;
  std::uint64_t mismatches_{0U}, compared_{0U}, other_legs_{0U};
};

std::vector<std::string> leg_problems(timetable const&,
                                      rt_timetable const*,
                                      query const&,
                                      journey const&,
                                      mc_crits);

check_result legs_problems(timetable const&,
                           rt_timetable const*,
                           query const&,
                           pareto_set<journey> const&,
                           mc_crits);

check_result same_problems(pareto_set<journey> const& a,
                           pareto_set<journey> const& b,
                           direction,
                           std::optional<interval<unixtime_t>> window,
                           bool with_legs,
                           std::string_view a_label,
                           std::string_view b_label);

check_result window_problems(query const&,
                             direction,
                             pareto_set<journey> const&,
                             interval<unixtime_t>,
                             std::string_view label);

check_result front_problems(timetable const&,
                            query const&,
                            direction,
                            pareto_set<journey> const& ref,
                            pareto_set<journey> const& cmp,
                            mc_crits crits,
                            bool is_pong_vs_range,
                            unsigned min_connection_count,
                            std::string_view ref_label,
                            std::string_view cmp_label);

check_result restricted_problems(pareto_set<journey> const& bm,
                                 interval<unixtime_t> bm_iv,
                                 pareto_set<journey> const& ref,
                                 interval<unixtime_t> ref_iv,
                                 direction,
                                 mc_crits,
                                 std::string_view bm_label,
                                 std::string_view ref_label);

check_result bmrapp_problems(timetable const&,
                             query const&,
                             direction,
                             pareto_set<journey> const& bm,
                             interval<unixtime_t> bm_iv,
                             pareto_set<journey> const& bicrit,
                             interval<unixtime_t> bicrit_iv,
                             unsigned min_connection_count,
                             std::string_view bm_label,
                             std::string_view bicrit_label);

check_result ontrip_problems(
    timetable const&,
    query const&,
    direction,
    pareto_set<journey> const&,
    std::function<pareto_set<journey>(query const&)> const& search_range,
    std::string_view label);

query inward_query(query, interval<unixtime_t>, direction);

check_result backward_problems(
    timetable const&,
    rt_timetable const*,
    query const&,
    pareto_set<journey> const&,
    std::function<pareto_set<journey>(query const&)> const& search_backward,
    std::string_view label);

}  // namespace nigiri::routing
