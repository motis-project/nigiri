#include "nigiri/routing/raptor/mc_reconstruct.h"

#include <algorithm>

#include "utl/visit.h"

#include "nigiri/common/delta_t.h"
#include "nigiri/routing/journey.h"
#include "nigiri/routing/query.h"
#include "nigiri/routing/raptor/reconstruct.h"
#include "nigiri/routing/search_location.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

void mc_add_legs(timetable const& tt,
                 rt_timetable const* rtt,
                 direction const search_dir,
                 profile_idx_t const prf_idx,
                 day_idx_t const base_day,
                 bool const is_intermodal_dest,
                 std::span<mc_breadcrumb const> chain,
                 journey& j) {
  auto const is_fwd = search_dir == direction::kForward;
  auto const arr_ev = is_fwd ? event_type::kArr : event_type::kDep;
  auto const dep_ev = is_fwd ? event_type::kDep : event_type::kArr;
  constexpr auto const kIntermodalTarget =
      get_special_station(special_station::kEnd);
  auto const dir = [&](auto const x) { return is_fwd ? x : -x; };
  auto const base = tt.internal_interval_days().from_ +
                    static_cast<int>(base_day.v_) * date::days{1};
  auto const to_unix = [&](delta_t const d) { return delta_to_unix(base, d); };

  auto cur_l = j.dest_;
  for (auto const& bc : chain) {
    auto const fr =
        bc.day_ == day_idx_t::invalid()
            ? rt::frun::from_rt(tt, rtt, rt_transport_idx_t{bc.transport_})
            : rt::frun::from_t(tt, rtt,
                               {transport_idx_t{bc.transport_}, bc.day_});

    auto const board_loc = search_location(prf_idx, fr[bc.board_]);
    auto const alight_loc = search_location(prf_idx, fr[bc.alight_]);
    auto const train_arr = unix_to_delta(base, fr[bc.alight_].time(arr_ev));
    auto const dep_at_board = unix_to_delta(base, fr[bc.board_].time(dep_ev));

    if (is_intermodal_dest && cur_l == kIntermodalTarget) {
      // the last mile is added by mc_reconstruct_offsets
      j.dest_ = alight_loc;
    } else if (!j.legs_.empty() || rt::base(tt, rtt, alight_loc) != cur_l ||
               train_arr != bc.arr_) {
      j.legs_.emplace_back(journey::leg{
          search_dir, alight_loc, cur_l, to_unix(train_arr), to_unix(bc.arr_),
          footpath{cur_l, duration_t{static_cast<duration_t::rep>(
                              static_cast<std::uint16_t>(
                                  dir(bc.arr_ - train_arr)))}}});
    }
    j.legs_.emplace_back(
        journey::leg{search_dir, board_loc, alight_loc, to_unix(dep_at_board),
                     to_unix(train_arr),
                     journey::run_enter_exit{fr, bc.board_, bc.alight_}});

    cur_l = board_loc;
  }

  if (is_fwd) {
    std::reverse(begin(j.legs_), end(j.legs_));
  }

  // a backward search re-anchors footpaths to the previous trip's arrival
  for (auto z = std::size_t{1U}; z < j.legs_.size(); ++z) {
    utl::visit(j.legs_[z].uses_, [&](footpath const& fp) {
      j.legs_[z].dep_time_ = j.legs_[z - 1U].arr_time_;
      j.legs_[z].arr_time_ = j.legs_[z].dep_time_ + fp.duration();
    });
  }
}

void mc_reconstruct_offsets(timetable const& tt,
                            rt_timetable const* rtt,
                            direction const search_dir,
                            query const& q,
                            journey& j) {
  add_offset_legs(tt, rtt, search_dir, q, j, true);

  auto journey_q = q;
  if (search_dir == direction::kBackward) {
    journey_q.flip_dir();  // the legs are chronological -> flip query to fit
  }
  finalize_journey(tt, rtt, journey_q, j, false);
}

}  // namespace nigiri::routing
