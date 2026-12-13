#pragma once

#include <cstdint>
#include <array>
#include <vector>

#include "nigiri/routing/limits.h"
#include "nigiri/routing/query.h"
#include "nigiri/types.h"

namespace nigiri {
struct rt_timetable;
struct timetable;
}  // namespace nigiri

namespace nigiri::routing {

struct destinations {
  void set(timetable const&,
           rt_timetable const*,
           query const&,
           direction,
           bool with_lb);

  bitvec is_dest_;
  std::vector<std::uint16_t> dist_to_dest_;
  td_offsets_t td_dist_to_dest_;
  std::array<bitvec, kMaxVias> is_via_;
  std::vector<via_stop> via_stops_;
  std::vector<std::uint16_t> lb_;
};

}  // namespace nigiri::routing
