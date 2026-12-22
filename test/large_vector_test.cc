#include "gtest/gtest.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>

#include "cista/io.h"

#include "nigiri/common/interval.h"
#include "nigiri/types.h"

using namespace nigiri;

// Same layout as the stop times in the timetable, but with 8 bit sizes:
// 200 of 2^8 entries here correspond to more than 2^31 of 2^32 entries there.
struct small_stop_times {
  using size_type = std::uint8_t;
  using stop_times_t =
      cista::basic_vector<delta, cista::raw::ptr, false, size_type>;

  vector_map<route_idx_t, interval<size_type>> route_stop_time_ranges_;
  stop_times_t route_stop_times_;
};

constexpr auto const kSize = small_stop_times::size_type{200U};
constexpr auto const kSplit = small_stop_times::size_type{120U};

delta stop_time(unsigned const i) {
  return delta{static_cast<std::uint16_t>(i % 7U),
               static_cast<std::uint16_t>(i * 5U)};
}

// Bypasses reserve(), which can't grow beyond the largest power of two without
// cista 90a98c6.
small_stop_times::stop_times_t make_stop_times() {
  auto v = small_stop_times::stop_times_t{};
  v.el_ = static_cast<delta*>(std::malloc(kSize * sizeof(delta)));
  v.self_allocated_ = true;
  v.allocated_size_ = kSize;
  for (auto i = 0U; i != kSize; ++i) {
    std::construct_at(v.el_ + i, stop_time(i));
  }
  v.used_size_ = kSize;
  return v;
}

TEST(large_vector, read_more_than_largest_power_of_two) {
  auto const path =
      std::filesystem::temp_directory_path() / "nigiri_large_vector_test.bin";

  {
    auto x = small_stop_times{};
    x.route_stop_times_ = make_stop_times();
    x.route_stop_time_ranges_.emplace_back(
        interval{small_stop_times::size_type{0U}, kSplit});
    x.route_stop_time_ranges_.emplace_back(interval{kSplit, kSize});
    cista::write(path, x);
  }

  {
    auto const x = cista::read<small_stop_times>(path);
    ASSERT_EQ(kSize, x->route_stop_times_.size());
    EXPECT_EQ(kSize, x->route_stop_times_.allocated_size_);
    EXPECT_FALSE(x->route_stop_times_.self_allocated_);

    auto const range = x->route_stop_time_ranges_[route_idx_t{1U}];
    EXPECT_EQ(kSplit, range.from_);
    EXPECT_EQ(kSize, range.to_);

    for (auto i = 0U; i != kSize; ++i) {
      EXPECT_EQ(stop_time(i),
                x->route_stop_times_[static_cast<std::uint8_t>(i)]);
    }
  }

  std::filesystem::remove(path);
}
