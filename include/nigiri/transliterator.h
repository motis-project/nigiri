#pragma once

#include <memory>
#include <vector>

#include "nigiri/types.h"

namespace nigiri {

struct transliterator {
  transliterator();
  ~transliterator();

  bool place_international(std::vector<translation>&);

  struct impl;
  std::unique_ptr<impl> impl_;
};

}  // namespace nigiri
