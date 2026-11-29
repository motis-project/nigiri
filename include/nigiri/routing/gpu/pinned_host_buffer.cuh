#pragma once

#include <cstddef>
#include <algorithm>

#include <cuda_runtime_api.h>

#include "nigiri/routing/gpu/cuda_check.cuh"

namespace nigiri::routing::gpu {

// grow-only page-locked host staging buffer: cudaMemcpyAsync from pageable
// host memory degrades to a synchronous copy through the driver's own pinned
// staging area, so per-query uploads stage here first.
template <typename T>
struct pinned_host_buffer {
  pinned_host_buffer() = default;

  pinned_host_buffer(pinned_host_buffer const&) = delete;
  pinned_host_buffer& operator=(pinned_host_buffer const&) = delete;

  ~pinned_host_buffer() {
    if (ptr_ != nullptr) {
      cudaFreeHost(ptr_);
    }
  }

  T* ensure(std::size_t const n) {
    if (n > cap_) {
      if (ptr_ != nullptr) {
        cudaFreeHost(ptr_);
        ptr_ = nullptr;  // consistent if the allocation below throws
        cap_ = 0U;
      }
      CUDA_CHECK(
          cudaMallocHost(reinterpret_cast<void**>(&ptr_), n * sizeof(T)));
      cap_ = n;
    }
    return ptr_;
  }

  // src -> this staging buffer -> dev, async (the buffer must outlive the copy)
  template <typename Range>
  void upload(T* const dev, Range const& src, cudaStream_t const stream) {
    if (src.empty()) {
      return;
    }
    auto* const p = ensure(src.size());
    std::copy(begin(src), end(src), p);
    CUDA_CHECK(cudaMemcpyAsync(dev, p, src.size() * sizeof(T),
                               cudaMemcpyHostToDevice, stream));
  }

  T* ptr_{nullptr};
  std::size_t cap_{0U};
};

}  // namespace nigiri::routing::gpu
