#pragma once

#include <memory>
#include <vector>

#include "nigiri/types.h"

namespace nigiri {

// Import-time transliteration with one ICU transliterator per language.
struct transliterator {
  transliterator();

  // Places the version for readers of other languages at kInternationalIdx:
  // moves an existing entry there (English, else for a non-Latin default a
  // Latin-script one, "-Latn" first) or adds a transliteration
  // ("<language>-Latn"; Japanese from the ja-Hrkt reading). Returns false if
  // there is none.
  bool place_international(std::vector<translation>&);

  struct impl;
  std::shared_ptr<impl> impl_;  // shared: copies share the caches
};

}  // namespace nigiri
