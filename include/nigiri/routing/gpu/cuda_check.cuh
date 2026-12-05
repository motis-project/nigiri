#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include <cuda_runtime_api.h>

#include "fmt/format.h"

namespace nigiri::routing::gpu {

inline void handle_cuda_error(cudaError_t const err,
                              char const* const file,
                              int const line) {
  cudaGetLastError();
  auto const e = std::runtime_error{fmt::format(
      "CUDA error: {} at {}:{}", cudaGetErrorString(err), file, line)};
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::fprintf(stderr, "%s (CUDA context lost, aborting)\n", e.what());
    std::abort();
  }
  throw e;
}

}  // namespace nigiri::routing::gpu

#define CUDA_CHECK(code)                                                     \
  do {                                                                       \
    if (auto const cuda_check_err = (code); cuda_check_err != cudaSuccess) { \
      ::nigiri::routing::gpu::handle_cuda_error(cuda_check_err, __FILE__,    \
                                                __LINE__);                   \
    }                                                                        \
  } while (false)
