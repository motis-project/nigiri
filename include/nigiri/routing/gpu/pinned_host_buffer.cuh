#pragma once

#include <cstddef>
#include <algorithm>

#include <cuda_runtime_api.h>

#include "thrust/memory.h"

#include "nigiri/routing/gpu/cuda_check.cuh"
#include "nigiri/routing/gpu/device_buffer.cuh"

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

  // src -> this staging buffer -> dev (sized to src), async: this buffer must
  // outlive the copy
  template <typename Range>
  T* upload(device_buffer<T>& dev,
            Range const& src,
            cudaStream_t const stream) {
    auto* const d = dev.ensure(src.size(), stream);
    if (!src.empty()) {
      auto* const p = ensure(src.size());
      std::copy(begin(src), end(src), p);
      CUDA_CHECK(cudaMemcpyAsync(d, p, src.size() * sizeof(T),
                                 cudaMemcpyHostToDevice, stream));
    }
    return d;
  }

  // the first n elements of dev (device_buffer, thrust::device_vector) -> this
  // buffer, async: read it after the stream synchronized
  template <typename DeviceVec>
  T* download(DeviceVec const& dev,
              std::size_t const n,
              cudaStream_t const stream) {
    T const* const src = thrust::raw_pointer_cast(dev.data());
    auto* const p = ensure(n);
    CUDA_CHECK(
        cudaMemcpyAsync(p, src, n * sizeof(T), cudaMemcpyDeviceToHost, stream));
    return p;
  }

  T* ptr_{nullptr};
  std::size_t cap_{0U};
};

}  // namespace nigiri::routing::gpu
