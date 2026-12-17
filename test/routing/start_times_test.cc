#include "gtest/gtest.h"

#include "utl/equal_ranges_linear.h"

#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/load.h"
#include "nigiri/routing/start_times.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/rt_timetable.h"

#include "nigiri/rt/frun.h"
#include "../loader/hrd/hrd_timetable.h"

using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::routing;
using namespace nigiri::test_data::hrd_timetable;

//   +---15--- 30freq --> A
//  /
// O-----30--  15freq --> B
//
// A:         [15-30],          [45-60],          [75-90], ...
// B: [0-30], [15-45], [30-60], [45-75], [60-90], [75-115], ...
constexpr auto const expected = R"(
start_time=2020-03-31 00:00
|  {time_at_start=2020-03-31 00:00, time_at_stop=2020-03-31 00:30, stop=B}
|  {time_at_start=2020-03-31 00:00, time_at_stop=2020-03-31 00:15, stop=A}
start_time=2020-03-30 23:45
|  {time_at_start=2020-03-30 23:45, time_at_stop=2020-03-31 00:00, stop=A}
start_time=2020-03-30 23:15
|  {time_at_start=2020-03-30 23:15, time_at_stop=2020-03-30 23:30, stop=A}
start_time=2020-03-30 23:00
|  {time_at_start=2020-03-30 23:00, time_at_stop=2020-03-30 23:30, stop=B}
start_time=2020-03-30 22:45
|  {time_at_start=2020-03-30 22:45, time_at_stop=2020-03-30 23:15, stop=B}
|  {time_at_start=2020-03-30 22:45, time_at_stop=2020-03-30 23:00, stop=A}
start_time=2020-03-30 22:30
|  {time_at_start=2020-03-30 22:30, time_at_stop=2020-03-30 23:00, stop=B}
start_time=2020-03-30 22:15
|  {time_at_start=2020-03-30 22:15, time_at_stop=2020-03-30 22:45, stop=B}
|  {time_at_start=2020-03-30 22:15, time_at_stop=2020-03-30 22:30, stop=A}
start_time=2020-03-30 22:00
|  {time_at_start=2020-03-30 22:00, time_at_stop=2020-03-30 22:30, stop=B}
start_time=2020-03-30 21:45
|  {time_at_start=2020-03-30 21:45, time_at_stop=2020-03-30 22:15, stop=B}
|  {time_at_start=2020-03-30 21:45, time_at_stop=2020-03-30 22:00, stop=A}
start_time=2020-03-30 21:30
|  {time_at_start=2020-03-30 21:30, time_at_stop=2020-03-30 22:00, stop=B}
start_time=2020-03-30 21:15
|  {time_at_start=2020-03-30 21:15, time_at_stop=2020-03-30 21:45, stop=B}
|  {time_at_start=2020-03-30 21:15, time_at_stop=2020-03-30 21:30, stop=A}
start_time=2020-03-30 21:00
|  {time_at_start=2020-03-30 21:00, time_at_stop=2020-03-30 21:30, stop=B}
start_time=2020-03-30 20:45
|  {time_at_start=2020-03-30 20:45, time_at_stop=2020-03-30 21:15, stop=B}
|  {time_at_start=2020-03-30 20:45, time_at_stop=2020-03-30 21:00, stop=A}
start_time=2020-03-30 20:30
|  {time_at_start=2020-03-30 20:30, time_at_stop=2020-03-30 21:00, stop=B}
start_time=2020-03-30 20:15
|  {time_at_start=2020-03-30 20:15, time_at_stop=2020-03-30 20:45, stop=B}
|  {time_at_start=2020-03-30 20:15, time_at_stop=2020-03-30 20:30, stop=A}
start_time=2020-03-30 20:00
|  {time_at_start=2020-03-30 20:00, time_at_stop=2020-03-30 20:30, stop=B}
start_time=2020-03-30 19:45
|  {time_at_start=2020-03-30 19:45, time_at_stop=2020-03-30 20:15, stop=B}
|  {time_at_start=2020-03-30 19:45, time_at_stop=2020-03-30 20:00, stop=A}
start_time=2020-03-30 19:30
|  {time_at_start=2020-03-30 19:30, time_at_stop=2020-03-30 20:00, stop=B}
start_time=2020-03-30 19:15
|  {time_at_start=2020-03-30 19:15, time_at_stop=2020-03-30 19:45, stop=B}
|  {time_at_start=2020-03-30 19:15, time_at_stop=2020-03-30 19:30, stop=A}
start_time=2020-03-30 19:00
|  {time_at_start=2020-03-30 19:00, time_at_stop=2020-03-30 19:30, stop=B}
start_time=2020-03-30 18:45
|  {time_at_start=2020-03-30 18:45, time_at_stop=2020-03-30 19:15, stop=B}
|  {time_at_start=2020-03-30 18:45, time_at_stop=2020-03-30 19:00, stop=A}
start_time=2020-03-30 18:30
|  {time_at_start=2020-03-30 18:30, time_at_stop=2020-03-30 19:00, stop=B}
start_time=2020-03-30 18:15
|  {time_at_start=2020-03-30 18:15, time_at_stop=2020-03-30 18:45, stop=B}
|  {time_at_start=2020-03-30 18:15, time_at_stop=2020-03-30 18:30, stop=A}
start_time=2020-03-30 18:00
|  {time_at_start=2020-03-30 18:00, time_at_stop=2020-03-30 18:30, stop=B}
start_time=2020-03-30 17:45
|  {time_at_start=2020-03-30 17:45, time_at_stop=2020-03-30 18:15, stop=B}
|  {time_at_start=2020-03-30 17:45, time_at_stop=2020-03-30 18:00, stop=A}
start_time=2020-03-30 17:30
|  {time_at_start=2020-03-30 17:30, time_at_stop=2020-03-30 18:00, stop=B}
start_time=2020-03-30 17:15
|  {time_at_start=2020-03-30 17:15, time_at_stop=2020-03-30 17:45, stop=B}
|  {time_at_start=2020-03-30 17:15, time_at_stop=2020-03-30 17:30, stop=A}
start_time=2020-03-30 17:00
|  {time_at_start=2020-03-30 17:00, time_at_stop=2020-03-30 17:30, stop=B}
start_time=2020-03-30 16:45
|  {time_at_start=2020-03-30 16:45, time_at_stop=2020-03-30 17:15, stop=B}
|  {time_at_start=2020-03-30 16:45, time_at_stop=2020-03-30 17:00, stop=A}
start_time=2020-03-30 16:30
|  {time_at_start=2020-03-30 16:30, time_at_stop=2020-03-30 17:00, stop=B}
start_time=2020-03-30 16:15
|  {time_at_start=2020-03-30 16:15, time_at_stop=2020-03-30 16:45, stop=B}
|  {time_at_start=2020-03-30 16:15, time_at_stop=2020-03-30 16:30, stop=A}
start_time=2020-03-30 16:00
|  {time_at_start=2020-03-30 16:00, time_at_stop=2020-03-30 16:30, stop=B}
start_time=2020-03-30 15:45
|  {time_at_start=2020-03-30 15:45, time_at_stop=2020-03-30 16:15, stop=B}
|  {time_at_start=2020-03-30 15:45, time_at_stop=2020-03-30 16:00, stop=A}
start_time=2020-03-30 15:30
|  {time_at_start=2020-03-30 15:30, time_at_stop=2020-03-30 16:00, stop=B}
start_time=2020-03-30 15:15
|  {time_at_start=2020-03-30 15:15, time_at_stop=2020-03-30 15:45, stop=B}
|  {time_at_start=2020-03-30 15:15, time_at_stop=2020-03-30 15:30, stop=A}
start_time=2020-03-30 15:00
|  {time_at_start=2020-03-30 15:00, time_at_stop=2020-03-30 15:30, stop=B}
start_time=2020-03-30 14:45
|  {time_at_start=2020-03-30 14:45, time_at_stop=2020-03-30 15:15, stop=B}
|  {time_at_start=2020-03-30 14:45, time_at_stop=2020-03-30 15:00, stop=A}
start_time=2020-03-30 14:30
|  {time_at_start=2020-03-30 14:30, time_at_stop=2020-03-30 15:00, stop=B}
start_time=2020-03-30 14:15
|  {time_at_start=2020-03-30 14:15, time_at_stop=2020-03-30 14:45, stop=B}
|  {time_at_start=2020-03-30 14:15, time_at_stop=2020-03-30 14:30, stop=A}
start_time=2020-03-30 14:00
|  {time_at_start=2020-03-30 14:00, time_at_stop=2020-03-30 14:30, stop=B}
start_time=2020-03-30 13:45
|  {time_at_start=2020-03-30 13:45, time_at_stop=2020-03-30 14:15, stop=B}
|  {time_at_start=2020-03-30 13:45, time_at_stop=2020-03-30 14:00, stop=A}
start_time=2020-03-30 13:30
|  {time_at_start=2020-03-30 13:30, time_at_stop=2020-03-30 14:00, stop=B}
start_time=2020-03-30 13:15
|  {time_at_start=2020-03-30 13:15, time_at_stop=2020-03-30 13:45, stop=B}
|  {time_at_start=2020-03-30 13:15, time_at_stop=2020-03-30 13:30, stop=A}
start_time=2020-03-30 13:00
|  {time_at_start=2020-03-30 13:00, time_at_stop=2020-03-30 13:30, stop=B}
start_time=2020-03-30 12:45
|  {time_at_start=2020-03-30 12:45, time_at_stop=2020-03-30 13:15, stop=B}
|  {time_at_start=2020-03-30 12:45, time_at_stop=2020-03-30 13:00, stop=A}
start_time=2020-03-30 12:30
|  {time_at_start=2020-03-30 12:30, time_at_stop=2020-03-30 13:00, stop=B}
start_time=2020-03-30 12:15
|  {time_at_start=2020-03-30 12:15, time_at_stop=2020-03-30 12:45, stop=B}
|  {time_at_start=2020-03-30 12:15, time_at_stop=2020-03-30 12:30, stop=A}
start_time=2020-03-30 12:00
|  {time_at_start=2020-03-30 12:00, time_at_stop=2020-03-30 12:30, stop=B}
start_time=2020-03-30 11:45
|  {time_at_start=2020-03-30 11:45, time_at_stop=2020-03-30 12:15, stop=B}
|  {time_at_start=2020-03-30 11:45, time_at_stop=2020-03-30 12:00, stop=A}
start_time=2020-03-30 11:30
|  {time_at_start=2020-03-30 11:30, time_at_stop=2020-03-30 12:00, stop=B}
start_time=2020-03-30 11:15
|  {time_at_start=2020-03-30 11:15, time_at_stop=2020-03-30 11:45, stop=B}
|  {time_at_start=2020-03-30 11:15, time_at_stop=2020-03-30 11:30, stop=A}
start_time=2020-03-30 11:00
|  {time_at_start=2020-03-30 11:00, time_at_stop=2020-03-30 11:30, stop=B}
start_time=2020-03-30 10:45
|  {time_at_start=2020-03-30 10:45, time_at_stop=2020-03-30 11:15, stop=B}
|  {time_at_start=2020-03-30 10:45, time_at_stop=2020-03-30 11:00, stop=A}
start_time=2020-03-30 10:30
|  {time_at_start=2020-03-30 10:30, time_at_stop=2020-03-30 11:00, stop=B}
start_time=2020-03-30 10:15
|  {time_at_start=2020-03-30 10:15, time_at_stop=2020-03-30 10:45, stop=B}
|  {time_at_start=2020-03-30 10:15, time_at_stop=2020-03-30 10:30, stop=A}
start_time=2020-03-30 10:00
|  {time_at_start=2020-03-30 10:00, time_at_stop=2020-03-30 10:30, stop=B}
start_time=2020-03-30 09:45
|  {time_at_start=2020-03-30 09:45, time_at_stop=2020-03-30 10:15, stop=B}
|  {time_at_start=2020-03-30 09:45, time_at_stop=2020-03-30 10:00, stop=A}
start_time=2020-03-30 09:30
|  {time_at_start=2020-03-30 09:30, time_at_stop=2020-03-30 10:00, stop=B}
start_time=2020-03-30 09:15
|  {time_at_start=2020-03-30 09:15, time_at_stop=2020-03-30 09:45, stop=B}
|  {time_at_start=2020-03-30 09:15, time_at_stop=2020-03-30 09:30, stop=A}
start_time=2020-03-30 09:00
|  {time_at_start=2020-03-30 09:00, time_at_stop=2020-03-30 09:30, stop=B}
start_time=2020-03-30 08:45
|  {time_at_start=2020-03-30 08:45, time_at_stop=2020-03-30 09:15, stop=B}
|  {time_at_start=2020-03-30 08:45, time_at_stop=2020-03-30 09:00, stop=A}
start_time=2020-03-30 08:30
|  {time_at_start=2020-03-30 08:30, time_at_stop=2020-03-30 09:00, stop=B}
start_time=2020-03-30 08:15
|  {time_at_start=2020-03-30 08:15, time_at_stop=2020-03-30 08:45, stop=B}
|  {time_at_start=2020-03-30 08:15, time_at_stop=2020-03-30 08:30, stop=A}
start_time=2020-03-30 08:00
|  {time_at_start=2020-03-30 08:00, time_at_stop=2020-03-30 08:30, stop=B}
start_time=2020-03-30 07:45
|  {time_at_start=2020-03-30 07:45, time_at_stop=2020-03-30 08:15, stop=B}
|  {time_at_start=2020-03-30 07:45, time_at_stop=2020-03-30 08:00, stop=A}
start_time=2020-03-30 07:30
|  {time_at_start=2020-03-30 07:30, time_at_stop=2020-03-30 08:00, stop=B}
start_time=2020-03-30 07:15
|  {time_at_start=2020-03-30 07:15, time_at_stop=2020-03-30 07:45, stop=B}
|  {time_at_start=2020-03-30 07:15, time_at_stop=2020-03-30 07:30, stop=A}
start_time=2020-03-30 07:00
|  {time_at_start=2020-03-30 07:00, time_at_stop=2020-03-30 07:30, stop=B}
start_time=2020-03-30 06:45
|  {time_at_start=2020-03-30 06:45, time_at_stop=2020-03-30 07:15, stop=B}
|  {time_at_start=2020-03-30 06:45, time_at_stop=2020-03-30 07:00, stop=A}
start_time=2020-03-30 06:30
|  {time_at_start=2020-03-30 06:30, time_at_stop=2020-03-30 07:00, stop=B}
start_time=2020-03-30 06:15
|  {time_at_start=2020-03-30 06:15, time_at_stop=2020-03-30 06:45, stop=B}
|  {time_at_start=2020-03-30 06:15, time_at_stop=2020-03-30 06:30, stop=A}
start_time=2020-03-30 06:00
|  {time_at_start=2020-03-30 06:00, time_at_stop=2020-03-30 06:30, stop=B}
start_time=2020-03-30 05:45
|  {time_at_start=2020-03-30 05:45, time_at_stop=2020-03-30 06:15, stop=B}
|  {time_at_start=2020-03-30 05:45, time_at_stop=2020-03-30 06:00, stop=A}
start_time=2020-03-30 05:30
|  {time_at_start=2020-03-30 05:30, time_at_stop=2020-03-30 06:00, stop=B}
start_time=2020-03-30 05:15
|  {time_at_start=2020-03-30 05:15, time_at_stop=2020-03-30 05:45, stop=B}
|  {time_at_start=2020-03-30 05:15, time_at_stop=2020-03-30 05:30, stop=A}
start_time=2020-03-30 05:00
|  {time_at_start=2020-03-30 05:00, time_at_stop=2020-03-30 05:30, stop=B}
start_time=2020-03-30 04:45
|  {time_at_start=2020-03-30 04:45, time_at_stop=2020-03-30 05:15, stop=B}
|  {time_at_start=2020-03-30 04:45, time_at_stop=2020-03-30 05:00, stop=A}
start_time=2020-03-30 04:30
|  {time_at_start=2020-03-30 04:30, time_at_stop=2020-03-30 05:00, stop=B}
start_time=2020-03-30 04:15
|  {time_at_start=2020-03-30 04:15, time_at_stop=2020-03-30 04:45, stop=B}
|  {time_at_start=2020-03-30 04:15, time_at_stop=2020-03-30 04:30, stop=A}
start_time=2020-03-30 04:00
|  {time_at_start=2020-03-30 04:00, time_at_stop=2020-03-30 04:30, stop=B}
start_time=2020-03-30 03:45
|  {time_at_start=2020-03-30 03:45, time_at_stop=2020-03-30 04:15, stop=B}
|  {time_at_start=2020-03-30 03:45, time_at_stop=2020-03-30 04:00, stop=A}
start_time=2020-03-30 03:30
|  {time_at_start=2020-03-30 03:30, time_at_stop=2020-03-30 04:00, stop=B}
start_time=2020-03-30 03:15
|  {time_at_start=2020-03-30 03:15, time_at_stop=2020-03-30 03:45, stop=B}
|  {time_at_start=2020-03-30 03:15, time_at_stop=2020-03-30 03:30, stop=A}
start_time=2020-03-30 03:00
|  {time_at_start=2020-03-30 03:00, time_at_stop=2020-03-30 03:30, stop=B}
start_time=2020-03-30 02:45
|  {time_at_start=2020-03-30 02:45, time_at_stop=2020-03-30 03:15, stop=B}
|  {time_at_start=2020-03-30 02:45, time_at_stop=2020-03-30 03:00, stop=A}
start_time=2020-03-30 02:30
|  {time_at_start=2020-03-30 02:30, time_at_stop=2020-03-30 03:00, stop=B}
start_time=2020-03-30 02:15
|  {time_at_start=2020-03-30 02:15, time_at_stop=2020-03-30 02:45, stop=B}
|  {time_at_start=2020-03-30 02:15, time_at_stop=2020-03-30 02:30, stop=A}
start_time=2020-03-30 02:00
|  {time_at_start=2020-03-30 02:00, time_at_stop=2020-03-30 02:30, stop=B}
start_time=2020-03-30 01:45
|  {time_at_start=2020-03-30 01:45, time_at_stop=2020-03-30 02:15, stop=B}
|  {time_at_start=2020-03-30 01:45, time_at_stop=2020-03-30 02:00, stop=A}
start_time=2020-03-30 01:30
|  {time_at_start=2020-03-30 01:30, time_at_stop=2020-03-30 02:00, stop=B}
start_time=2020-03-30 01:15
|  {time_at_start=2020-03-30 01:15, time_at_stop=2020-03-30 01:45, stop=B}
|  {time_at_start=2020-03-30 01:15, time_at_stop=2020-03-30 01:30, stop=A}
start_time=2020-03-30 01:00
|  {time_at_start=2020-03-30 01:00, time_at_stop=2020-03-30 01:30, stop=B}
start_time=2020-03-30 00:45
|  {time_at_start=2020-03-30 00:45, time_at_stop=2020-03-30 01:15, stop=B}
|  {time_at_start=2020-03-30 00:45, time_at_stop=2020-03-30 01:00, stop=A}
start_time=2020-03-30 00:30
|  {time_at_start=2020-03-30 00:30, time_at_stop=2020-03-30 01:00, stop=B}
start_time=2020-03-30 00:15
|  {time_at_start=2020-03-30 00:15, time_at_stop=2020-03-30 00:45, stop=B}
|  {time_at_start=2020-03-30 00:15, time_at_stop=2020-03-30 00:30, stop=A}
start_time=2020-03-30 00:00
|  {time_at_start=2020-03-30 00:00, time_at_stop=2020-03-30 00:30, stop=B}
)";

TEST(routing, start_times) {
  auto const src = source_idx_t{0U};
  auto const tt = loader::load(files_simple(), full_period());

  using namespace date;
  auto const A = tt.locations_.location_id_to_idx_.at(
      location_id{.id_ = "0000001", .src_ = src});
  auto const B = tt.locations_.location_id_to_idx_.at(
      location_id{.id_ = "0000002", .src_ = src});
  auto starts = std::vector<start>{};
  get_starts(direction::kForward, tt, nullptr,
             interval<unixtime_t>{sys_days{2020_y / March / 30},
                                  sys_days{2020_y / March / 31}},
             {{A, 15_minutes, 0}, {B, 30_minutes, 0}}, {}, {},
             duration_t::max(), location_match_mode::kExact, starts, true, 0,
             {});
  std::sort(begin(starts), end(starts),
            [](auto&& a, auto&& b) { return a > b; });
  starts.erase(std::unique(begin(starts), end(starts)), end(starts));

  std::stringstream ss;
  ss << "\n";
  utl::equal_ranges_linear(
      starts,
      [](start const& a, start const& b) {
        return a.time_at_start_ == b.time_at_start_;
      },
      [&](std::vector<start>::const_iterator const& from_it,
          std::vector<start>::const_iterator const& to_it) {
        ss << "start_time=" << from_it->time_at_start_ << "\n";
        for (auto const& s : it_range{from_it, to_it}) {
          ss << "|  {time_at_start=" << s.time_at_start_
             << ", time_at_stop=" << s.time_at_stop_ << ", stop="
             << tt.get_default_translation(tt.locations_.names_[s.stop_])
             << "}\n";
        }
      });

  EXPECT_EQ(std::string_view{expected}, ss.str());

  // Without on-trip starts, nothing separates A's last start from B's first,
  // both at 00:15: B's start reaches other trips, it is not redundant.
  starts.clear();
  get_starts(direction::kForward, tt, nullptr,
             interval<unixtime_t>{sys_days{2020_y / March / 30} + 15_minutes,
                                  sys_days{2020_y / March / 30} + 16_minutes},
             {{A, 15_minutes, 0}, {B, 30_minutes, 0}}, {}, {},
             duration_t::max(), location_match_mode::kExact, starts, false, 0,
             {});
  EXPECT_EQ(2U, starts.size());
}

namespace {

mem_dir rt_start_times_files() {
  return mem_dir::read(R"__(

# agency.txt
agency_id,agency_name,agency_url,agency_timezone
MTA,MOTIS Transit Authority,https://motis-project.de/,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
D,20240710,1

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station
A,A,,,,,,
B,B,,,,,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
AB,MTA,AB,AB,A -> B,0

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
AB,D,AB_TRIP,AB_TRIP,1

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
AB_TRIP,00:00,00:00,A,0,0,0
AB_TRIP,01:00,01:00,B,1,0,0

)__");
}

}  // namespace

TEST(routing, rt_start_times) {
  using namespace nigiri;
  using namespace nigiri::loader;
  using namespace nigiri::loader::gtfs;
  using namespace date;

  auto const src = source_idx_t{0};
  auto const tt = loader::load(rt_start_times_files(),
                               {2024_y / July / 1, 2024_y / July / 31});

  auto rtt = rt::create_rt_timetable(tt, sys_days{2024_y / July / 10});

  auto const A = tt.locations_.location_id_to_idx_.at(
      location_id{.id_ = "A", .src_ = src});

  auto const get_starts_str = [&]() {
    auto starts = std::vector<start>{};
    get_starts(direction::kForward, tt, &rtt,
               interval<unixtime_t>{sys_days{2024_y / July / 9} + 21_hours,
                                    sys_days{2024_y / July / 9} + 23_hours},
               {{A, 15_minutes, 0}}, {}, {}, duration_t::max(),
               location_match_mode::kExact, starts, true, 0, {});
    std::sort(begin(starts), end(starts),
              [](auto&& a, auto&& b) { return a > b; });
    starts.erase(std::unique(begin(starts), end(starts)), end(starts));

    std::stringstream ss;
    ss << "\n";
    utl::equal_ranges_linear(
        starts,
        [](start const& a, start const& b) {
          return a.time_at_start_ == b.time_at_start_;
        },
        [&](std::vector<start>::const_iterator const& from_it,
            std::vector<start>::const_iterator const& to_it) {
          ss << "start_time=" << from_it->time_at_start_ << "\n";
          for (auto const& s : it_range{from_it, to_it}) {
            ss << "|  {time_at_start=" << s.time_at_start_
               << ", time_at_stop=" << s.time_at_stop_ << ", stop="
               << tt.get_default_translation(tt.locations_.names_[s.stop_])
               << "}\n";
          }
        });
    return ss.str();
  };

  constexpr auto const expected_static = R"(
start_time=2024-07-09 23:00
|  {time_at_start=2024-07-09 23:00, time_at_stop=2024-07-09 23:15, stop=A}
start_time=2024-07-09 21:45
|  {time_at_start=2024-07-09 21:45, time_at_stop=2024-07-09 22:00, stop=A}
)";
  EXPECT_EQ(std::string_view{expected_static}, get_starts_str());

  auto const r = rt::run{{transport_idx_t{0U}, day_idx_t{13U}},
                         interval{stop_idx_t{0U}, stop_idx_t{1U}}};
  auto fr = rt::frun(tt, &rtt, {});
  fr.rt_ = rtt.add_rt_transport(src, tt, r.t_);

  rtt.update_time(fr.rt_, stop_idx_t{0U}, event_type::kDep,
                  sys_days{2024_y / July / 10});

  constexpr auto const expected_rt_no_start = R"(
start_time=2024-07-09 23:00
|  {time_at_start=2024-07-09 23:00, time_at_stop=2024-07-09 23:15, stop=A}
)";
  EXPECT_EQ(std::string_view{expected_rt_no_start}, get_starts_str());

  rtt.update_time(fr.rt_, stop_idx_t{0U}, event_type::kDep,
                  sys_days{2024_y / July / 9} + 21_hours + 15_minutes);

  constexpr auto const expected_rt_with_start = R"(
start_time=2024-07-09 23:00
|  {time_at_start=2024-07-09 23:00, time_at_stop=2024-07-09 23:15, stop=A}
start_time=2024-07-09 21:00
|  {time_at_start=2024-07-09 21:00, time_at_stop=2024-07-09 21:15, stop=A}
)";
  EXPECT_EQ(std::string_view{expected_rt_with_start}, get_starts_str());
}
