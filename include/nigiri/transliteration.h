#pragma once

#include <cstdint>
#include <array>
#include <memory>
#include <string_view>
#include <vector>

#include "nigiri/types.h"

namespace nigiri {

// Language subtag and likely script of a language tag, e.g. "zh-TW" -> zh +
// Hant, "uk-UA" -> uk + Cyrl, "fr-CH" -> fr + Latn.
struct lang_info {
  static constexpr auto kUnknownScript = std::int32_t{-1};

  bool is_latin() const;
  bool same_language(lang_info const&) const;

  std::array<char, 12U> base_{};  // null-terminated, empty if unresolvable
  std::int32_t script_{kUnknownScript};  // UScriptCode
};

// Cached per thread: ICU is only called for the first lookup of a tag.
lang_info get_lang_info(std::string_view lang);

// Import-time transliteration with one ICU transliterator per language.
struct transliterator {
  transliterator();
  transliterator(transliterator const&) = delete;
  transliterator(transliterator&&) noexcept;
  transliterator& operator=(transliterator const&) = delete;
  transliterator& operator=(transliterator&&) noexcept;
  ~transliterator();

  // Appends a Latin transliteration ("<language>-Latn") if no entry is
  // written in Latin script yet. Japanese is romanized from the ja-Hrkt
  // (kana) reading only. Results that still contain letters of other scripts
  // are dropped.
  void add_transliteration(std::vector<translation>&);

  struct impl;
  std::unique_ptr<impl> impl_;
};

}  // namespace nigiri
