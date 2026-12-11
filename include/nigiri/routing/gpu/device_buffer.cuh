#pragma once

#include <cstddef>

#include <cuda_runtime_api.h>

#include "nigiri/routing/gpu/cccl.cuh"
#include "nigiri/routing/gpu/cuda_check.cuh"

namespace nigiri::routing::gpu {

// like thrust::device_vector BUT
// - no value-initialization (no init kernel for fully overwritten buffers)
// - no cudaMalloc which synchronizes the whole device (allocation is
//   stream-ordered via cudaMallocAsync)
template <typename T>
struct device_buffer {
  using value_type = T;

  device_buffer() = default;

  device_buffer(device_buffer const&) = delete;
  device_buffer& operator=(device_buffer const&) = delete;

  ~device_buffer() {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
  }

  // sets the used size; contents are undefined until written
  T* ensure(std::size_t const n, cudaStream_t const stream) {
    if (n > cap_) {
      if (ptr_ != nullptr) {
        // forget the old buffer first: if the allocation below throws, a
        // later ensure() must not hand out (nor the dtor free) freed memory
        auto* const old = ptr_;
        ptr_ = nullptr;
        size_ = cap_ = 0U;
        CUDA_CHECK(cudaFreeAsync(old, stream));
      }
      CUDA_CHECK(cudaMallocAsync(reinterpret_cast<void**>(&ptr_), n * sizeof(T),
                                 stream));
      cap_ = n;
    }
    size_ = n;
    return ptr_;
  }

  void clear() { size_ = 0U; }

  T* data() { return ptr_; }
  T const* data() const { return ptr_; }
  std::size_t size() const { return size_; }
  bool empty() const { return size_ == 0U; }

  T* ptr_{nullptr};
  std::size_t size_{0U};
  std::size_t cap_{0U};
};

template <typename T>
cuda::std::span<T const> to_view(device_buffer<T> const& b) {
  return {b.data(), b.size()};
}

template <typename T>
cuda::std::span<T> to_mutable_view(device_buffer<T>& b) {
  return {b.data(), b.size()};
}

}  // namespace nigiri::routing::gpu
