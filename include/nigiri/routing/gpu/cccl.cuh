#pragma once

// The CCCL headers of the GPU code. date.h's NOEXCEPT macro breaks CCCL's
// token pasting: hidden across these includes only (push/pop: date/tz.h still
// needs it).
#pragma push_macro("NOEXCEPT")
#undef NOEXCEPT
#include "cuda/atomic"
#include "cuda/std/array"
#include "cuda/std/bit"
#include "cuda/std/span"
#pragma pop_macro("NOEXCEPT")
