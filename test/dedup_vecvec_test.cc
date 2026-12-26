#include "gtest/gtest.h"

#include <algorithm>
#include <type_traits>
#include <utility>
#include <vector>

#include "nigiri/common/dedup_vecvec.h"

using namespace nigiri;

TEST(dedup_vecvec, identical_buckets_stored_once) {
  using seq = basic_string<provider_idx_t>;

  auto v = dedup_vecvec<transport_idx_t, provider_idx_t>{};
  auto cache = v.make_cache();

  auto const a = seq{provider_idx_t{1U}, provider_idx_t{2U}};
  auto const b = seq{provider_idx_t{3U}};
  auto const empty = seq{};
  v.emplace_back(cache, a);
  v.emplace_back(cache, b);
  v.emplace_back(cache, empty);
  v.emplace_back(cache, a);
  v.emplace_back(cache, empty);
  v.emplace_back(cache, b);

  ASSERT_EQ(6U, v.size());
  EXPECT_EQ(3U, v.sequences_.size());
  EXPECT_EQ(v.sequence_[transport_idx_t{0U}], v.sequence_[transport_idx_t{3U}]);
  EXPECT_EQ(v.sequence_[transport_idx_t{1U}], v.sequence_[transport_idx_t{5U}]);
  EXPECT_EQ(v.sequence_[transport_idx_t{2U}], v.sequence_[transport_idx_t{4U}]);
  EXPECT_TRUE(std::ranges::equal(a, v[transport_idx_t{3U}]));
  EXPECT_TRUE(std::ranges::equal(b, v.at(transport_idx_t{5U})));
  EXPECT_TRUE(v[transport_idx_t{4U}].empty());
}

// make_sparse_vecvec(dedup_vecvec&&): the most frequent sequence ({1}, four
// times) becomes the default bucket, the other four keys keep their sequence
// index; the three distinct sequences are moved over, not copied per key.
TEST(dedup_vecvec, to_sparse) {
  auto d = dedup_vecvec<transport_idx_t, int>{};
  auto cache = d.make_cache();
  auto const ref =
      std::vector<std::vector<int>>{{1}, {}, {1}, {4, 5}, {1}, {}, {4, 5}, {1}};
  for (auto const& x : ref) {
    d.emplace_back(cache, x);
  }

  auto const v = make_sparse_vecvec(std::move(d));
  static_assert(std::is_same_v<std::decay_t<decltype(v)>,
                               sparse_dedup_vecvec<transport_idx_t, int>>);
  ASSERT_EQ(ref.size(), v.size());
  EXPECT_EQ(3U, v.data_.sequences_.size());
  EXPECT_EQ(5U, v.data_.sequence_.size());  // default {1} + 4 others
  for (auto i = 0U; i != ref.size(); ++i) {
    EXPECT_TRUE(std::ranges::equal(ref[i], v[transport_idx_t{i}])) << "i=" << i;
  }
}
