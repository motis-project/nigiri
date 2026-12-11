#pragma once

#include <cinttypes>
#include <bit>

#include "cista/cuda_check.h"

namespace nigiri {

// Warning for GPU: if fn contains warp collectives such as __shfl_sync, word
// MUST be warp-uniform so all lanes iterate in lockstep
template <typename Fn>
#ifdef __CUDA_ARCH__
__forceinline__
#endif
    CISTA_CUDA_COMPAT void for_each_set_bit(std::uint32_t word, Fn&& fn) {
  while (word != 0U) {
#ifdef __CUDA_ARCH__
    auto const i = static_cast<unsigned>(__ffs(static_cast<int>(word))) - 1U;
#else
    auto const i = static_cast<unsigned>(std::countr_zero(word));
#endif
    word &= word - 1U;  // clear LSB
    fn(i);
  }
}

}  // namespace nigiri
