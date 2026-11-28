#include "gtest/gtest.h"

#include "nigiri/routing/raptor/mcraptor.h"

using namespace nigiri;
using namespace nigiri::routing;

namespace {

using msd = mode_switches_dim;
using ntd = non_transit_dim;

mc_fields at(clasz const c, std::uint32_t const switches) {
  return {.group_ = static_cast<std::uint16_t>(msd::group(c)),
          .switches_ = static_cast<std::uint16_t>(switches)};
}

mc_fields as_finished(mc_fields f) {
  msd::finish(f);
  return f;
}

std::uint32_t join(mc_fields const a, mc_fields const b) {
  auto out = mc_fields{};
  msd::join(a, b, out);
  return out.switches_;
}

}  // namespace

// At a stop, a label of another group only dominates with a switch to spare:
// the next ride may switch one of the two but not the other. Before the first
// ride (msd::kNoGroup) there is nothing to switch from.
TEST(mode_switches, other_group_dominates_with_a_switch_to_spare) {
  auto const start = mc_fields{};

  EXPECT_TRUE(
      msd::dominates(at(clasz::kRegional, 1U), at(clasz::kRegional, 1U)));
  EXPECT_FALSE(msd::dominates(at(clasz::kRegional, 1U), at(clasz::kBus, 1U)));
  EXPECT_FALSE(msd::dominates(at(clasz::kBus, 1U), at(clasz::kRegional, 1U)));
  EXPECT_TRUE(msd::dominates(at(clasz::kRegional, 0U), at(clasz::kBus, 1U)));
  EXPECT_FALSE(
      msd::dominates(at(clasz::kRegional, 2U), at(clasz::kRegional, 1U)));
  EXPECT_TRUE(msd::dominates(start, at(clasz::kBus, 0U)));

  // a finished journey has no next ride: the count alone decides
  EXPECT_TRUE(msd::dominates(as_finished(at(clasz::kRegional, 1U)),
                             as_finished(at(clasz::kBus, 1U))));
  EXPECT_FALSE(msd::dominates(as_finished(at(clasz::kRegional, 2U)),
                              as_finished(at(clasz::kBus, 1U))));

  // halves of different groups meet with one more switch
  EXPECT_EQ(2U, join(at(clasz::kRegional, 1U), at(clasz::kBus, 0U)));
  EXPECT_EQ(1U, join(at(clasz::kBus, 1U), at(clasz::kBus, 0U)));
  EXPECT_EQ(1U, join(start, at(clasz::kBus, 1U)));
}

// The destination frontier prunes with ordered() before comparing field-wise:
// finished dominance has to imply ordered(a) <= ordered(b), and the integer
// has to keep every field.
TEST(mc_criteria, fields_are_independent_and_ordered) {
  using x = non_transit_avoided_modes_mode_switches_criteria;
  auto const make = [](std::uint32_t const nt, std::uint32_t const mf,
                       std::uint32_t const g, std::uint32_t const sw) {
    return x::bits({.non_transit_ = static_cast<std::uint16_t>(nt),
                    .uses_avoided_mode_ = static_cast<std::uint16_t>(mf),
                    .group_ = static_cast<std::uint16_t>(g),
                    .switches_ = static_cast<std::uint16_t>(sw)});
  };
  for (auto const nt : {0U, 1U, ntd::kMax}) {
    for (auto const mf : {0U, 1U}) {
      for (auto const g : {msd::kNoGroup, 3U, 7U}) {
        for (auto const sw : {0U, 2U, msd::kMaxSwitches}) {
          auto const a = make(nt, mf, g, sw);
          auto const f = x::fields(a);
          EXPECT_EQ(nt, std::uint32_t{f.non_transit_});
          EXPECT_EQ(mf, std::uint32_t{f.uses_avoided_mode_});
          EXPECT_EQ(g, std::uint32_t{f.group_});
          EXPECT_EQ(sw, std::uint32_t{f.switches_});
          for (auto const b : {make(nt, 1U, 1U, sw),
                               make(ntd::kMax, mf, g, msd::kMaxSwitches)}) {
            if (x::finished_dominates(a, b)) {
              EXPECT_LE(x::ordered(a), x::ordered(b));
            }
          }
        }
      }
    }
  }
}

TEST(non_transit, walks_count_in_floored_units) {
  EXPECT_EQ(0U, ntd::add(0U, ntd::kBin - 1U));
  EXPECT_EQ(1U, ntd::add(0U, ntd::kBin));
  // per walk: two short walks stay free, one of their combined length counts
  EXPECT_EQ(0U, ntd::add(ntd::add(0U, 3U), 3U));
  EXPECT_EQ(1U, ntd::add(0U, 6U));
  EXPECT_EQ(ntd::kMax, ntd::add(ntd::kMax, ntd::kBin));
}
