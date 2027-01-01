#include "gtest/gtest.h"

#include <array>

#include "nigiri/footpath.h"
#include "nigiri/stop.h"
#include "nigiri/types.h"

using namespace nigiri;

namespace nigiri::test {

template <typename T, typename Write>
unsigned write_and_sum(T const& zero, Write&& write) {
  auto const volatile n_rounds = 10U;
  auto x = std::array<T, 2U>{zero, zero};
  auto sum = 0U;
  for (auto i = 0U; i != n_rounds; ++i) {
    write(x[i % 2U], i);
    sum += x[0].value();
  }
  return sum;
}

}  // namespace nigiri::test

// Two elements, all bits zero. Round i (0..9) writes i to the lowest bit-field
// of element i % 2 and adds value() of element 0 to the sum.
// Element 0 is written in the even rounds and keeps its value in the odd ones:
// 0 + 0 + 2 + 2 + 4 + 4 + 6 + 6 + 8 + 8 = 40.
TEST(nigiri, bit_field_value_after_write) {
  // stop: location_ = lowest 28 bits
  EXPECT_EQ(40U, test::write_and_sum(
                     stop{location_idx_t{0U}, false, false, false, false},
                     [](stop& s, unsigned const i) { s.location_ = i; }));

  // footpath: target_ = lowest 24 bits
  EXPECT_EQ(40U, test::write_and_sum(
                     footpath{location_idx_t{0U}, duration_t{0}},
                     [](footpath& fp, unsigned const i) { fp.target_ = i; }));

  // delta: days_ = lowest 5 bits
  EXPECT_EQ(40U,
            test::write_and_sum(delta{std::uint16_t{0U}, std::uint16_t{0U}},
                                [](delta& d, unsigned const i) {
                                  d.days_ = static_cast<std::uint16_t>(i);
                                }));
}
