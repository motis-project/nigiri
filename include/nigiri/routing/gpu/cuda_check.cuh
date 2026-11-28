#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cuda_runtime_api.h>

namespace nigiri::routing::gpu {

inline void handle_cuda_error(cudaError_t const err,
                              char const* const file,
                              int const line) {
  cudaGetLastError();
  auto const msg = std::string{"CUDA error: "} + cudaGetErrorString(err) +
                   " at " + file + ":" + std::to_string(line);
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "%s (CUDA context lost, aborting)\n", msg.c_str());
    std::abort();
  }
  throw std::runtime_error{msg};
}

}  // namespace nigiri::routing::gpu

#define CUDA_CHECK(code)                                                     \
  do {                                                                       \
    if (auto const cuda_check_err = (code); cuda_check_err != cudaSuccess) { \
      ::nigiri::routing::gpu::handle_cuda_error(cuda_check_err, __FILE__,    \
                                                __LINE__);                   \
    }                                                                        \
  } while (false)
