#pragma once

#include <limits>
#include <type_traits>

#include "nigiri/routing/gpu/cccl.cuh"

#include "thrust/device_vector.h"

#include "cista/containers/bitvec.h"
#include "cista/containers/vecvec.h"
#include "cista/strong.h"

#include "nigiri/common/flat_matrix_view.h"

#include "nigiri/routing/gpu/cuda_check.cuh"

namespace nigiri::routing::gpu {

// a stop of a route: the index into route_location_seq_'s data
// (route_stop_offset(r) + stop_idx)
using route_stop_idx_t = cista::strong<std::uint32_t, struct _route_stop_idx>;

static constexpr auto const kUnreachable =
    std::numeric_limits<std::uint16_t>::max();

template <typename T>
using device_flat_matrix_view = base_flat_matrix_view<cuda::std::span<T>>;

// raw device pointer (thrust::device_vector, device_buffer)
template <typename V>
auto* ptr(V& v) {
  return thrust::raw_pointer_cast(v.data());
}

// Parenthesised: braces pick CUDA 13's span(initializer_list) for T = bool.
template <typename T>
cuda::std::span<T const> to_view(thrust::device_vector<T> const& v) {
  return cuda::std::span<T const>(ptr(v), v.size());
}

template <typename T>
cuda::std::span<T> to_mutable_view(thrust::device_vector<T>& v) {
  return cuda::std::span<T>(ptr(v), v.size());
}

// thrust::fill would synchronize the stream
template <typename V>
void async_byte_fill(V& v, int const byte, cudaStream_t const stream) {
  if (!v.empty()) {
    CUDA_CHECK(cudaMemsetAsync(
        ptr(v), byte, v.size() * sizeof(typename V::value_type), stream));
  }
}

template <typename T>
thrust::device_vector<typename T::value_type> to_device(T const& t) {
  return thrust::device_vector<typename T::value_type>(begin(t), end(t));
}

inline thrust::device_vector<std::uint64_t> to_device(
    cista::raw::bitvec const& t) {
  return to_device(t.blocks_);
}

template <typename Host>
struct device_vecvec {
  using H = std::decay_t<Host>;
  using data_value_type = typename H::data_value_type;
  using index_value_type = typename H::index_value_type;
  device_vecvec() = default;
  explicit device_vecvec(H const& h)
      : data_{to_device(h.data_)}, index_{to_device(h.bucket_starts_)} {}
  thrust::device_vector<data_value_type> data_;
  thrust::device_vector<index_value_type> index_;
};

template <typename Host>
using d_vecvec_view = cista::basic_vecvec<
    typename std::decay_t<Host>::key,
    cuda::std::span<typename std::decay_t<Host>::data_value_type const>,
    cuda::std::span<typename std::decay_t<Host>::index_value_type const>>;

template <typename Host>
d_vecvec_view<Host> to_view(device_vecvec<Host> const& h) {
  return {.data_ = to_view(h.data_), .bucket_starts_ = to_view(h.index_)};
}

// per-key device data, shallow like span: d_vecmap_view<K, V const> is
// read-only (timetable), d_vecmap_view<K, V> the state the kernels write
// (marks, sizes, locks)
template <typename K, typename V>
struct d_vecmap_view {
  d_vecmap_view() = default;
  d_vecmap_view(cuda::std::span<V> data) : data_{data} {}
  // read-only views only (V const)
  d_vecmap_view(thrust::device_vector<std::remove_const_t<V>> const& data)
      : data_{to_view(data)} {}

  __forceinline__ __device__ V& operator[](K const k) const {
    return data_[to_idx(k)];
  }
  __forceinline__ __device__ bool empty() const { return data_.empty(); }

  cuda::std::span<V> data_;
};

}  // namespace nigiri::routing::gpu