#pragma once

#include "cuda_runtime.h"

namespace nigiri::routing::gpu {

inline constexpr auto kWarpSize = 32U;
inline constexpr auto kAllLanes = ~std::uint32_t{0};

__device__ __forceinline__ unsigned get_block_thread_id() {
  return threadIdx.x + (blockDim.x * threadIdx.y);
}

__device__ __forceinline__ unsigned get_global_thread_id() {
  return get_block_thread_id() + (blockDim.x * blockDim.y * blockIdx.x);
}

__device__ __forceinline__ unsigned get_block_stride() {
  return blockDim.x * blockDim.y;
}

__device__ __forceinline__ unsigned get_global_stride() {
  return get_block_stride() * gridDim.x * gridDim.y;
}

__device__ __forceinline__ unsigned get_lane_id() {
  return get_global_thread_id() % kWarpSize;
}

__device__ __forceinline__ unsigned get_global_warp_id() {
  return get_global_thread_id() / kWarpSize;
}

__device__ __forceinline__ unsigned get_global_warp_stride() {
  return get_global_stride() / kWarpSize;
}

}  // namespace nigiri::routing::gpu