#include "nigiri/routing/journey.h"

#include "utl/enumerate.h"
#include "utl/visit.h"

#include "nigiri/common/indent.h"
#include "nigiri/rt/frun.h"
#include "nigiri/timetable.h"

namespace nigiri::routing {

void journey::leg::print(std::ostream& out,
                         timetable const& tt,
                         rt_timetable const* rtt,
                         unsigned const n_indent,
                         bool const) const {
  utl::visit(
      uses_,
      [&](run_enter_exit const& t) {
        auto const fr = rt::frun{tt, rtt, t.r_};
        for (auto i = t.stop_range_.from_; i != t.stop_range_.to_; ++i) {
          if (!fr[i].is_cancelled()) {
            fr[i].print(out, i == t.stop_range_.from_,
                        i == t.stop_range_.to_ - 1U);
            out << "\n";
          }
        }
      },
      [&](footpath const x) {
        indent(out, n_indent);
        out << "FOOTPATH (duration=" << x.duration().count() << ")\n";
      },
      [&](offset const x) {
        indent(out, n_indent);
        out << "MUMO (";
        if (x.transport_mode_ != 0U) {
          out << "mode=" << x.transport_mode_ << ", ";
        }
        out << "payload=" << x.transport_mode_payload_
            << ", duration=" << x.duration().count() << ")\n";
      });
}

void journey::print(std::ostream& out,
                    timetable const& tt,
                    rt_timetable const* rtt,
                    bool const debug) const {
  if (legs_.empty()) {
    out << "no legs [start_time=" << start_time_ << ", dest_time=" << dest_time_
        << ", transfers=" << static_cast<int>(transfers_) << "\n";
    return;
  }

  if (debug) {
    out << " DURATION: " << travel_time() << " ";
  }
  out << "[" << departure_time() << ", " << arrival_time() << "]\n";
  out << "TRANSFERS: " << static_cast<int>(transfers_) << "\n";
  out << "     FROM: " << loc{tt, legs_.front().from_} << " ["
      << legs_.front().dep_time_ << "]\n";
  out << "       TO: " << loc{tt, legs_.back().to_} << " ["
      << legs_.back().arr_time_ << "]\n";
  for (auto const [i, l] : utl::enumerate(legs_)) {
    out << "leg " << i << ": " << loc{tt, l.from_} << " [" << l.dep_time_
        << "] -> " << loc{tt, l.to_} << " [" << l.arr_time_ << "]\n";
    l.print(out, tt, rtt, 1, debug);
  }
}

std::string format_as(journey const& j) {
  return fmt::format(
      "dep={} arr={} transfers={} walk={} avoided={} switches={}",
      j.departure_time(), j.arrival_time(), j.transfers_,
      j.non_transit_minutes_, j.uses_avoided_mode_, j.mode_switches_);
}

}  // namespace nigiri::routing
