#include "nigiri/transliteration.h"

#include <algorithm>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "unicode/translit.h"
#include "unicode/uchar.h"
#include "unicode/uloc.h"
#include "unicode/uscript.h"

#include "utl/get_or_create.h"
#include "utl/helpers/algorithm.h"

#include "nigiri/logging.h"

namespace nigiri {

bool lang_info::is_latin() const { return script_ == USCRIPT_LATIN; }

bool lang_info::same_language(lang_info const& o) const {
  return base_[0] != '\0' && base_ == o.base_;
}

lang_info compute_lang_info(std::string const& lang) {
  auto info = lang_info{};

  auto status = U_ZERO_ERROR;
  auto const base_len = uloc_getLanguage(lang.c_str(), info.base_.data(),
                                         info.base_.size(), &status);
  if (U_FAILURE(status) ||
      static_cast<std::size_t>(base_len) >= info.base_.size()) {
    info.base_ = {};
  }

  status = U_ZERO_ERROR;
  auto maximized = std::array<char, ULOC_FULLNAME_CAPACITY>{};
  auto const maximized_len = uloc_addLikelySubtags(
      lang.c_str(), maximized.data(), maximized.size(), &status);
  if (U_FAILURE(status) ||
      static_cast<std::size_t>(maximized_len) >= maximized.size()) {
    return info;
  }

  status = U_ZERO_ERROR;
  auto script = std::array<char, ULOC_SCRIPT_CAPACITY>{};
  auto const script_len =
      uloc_getScript(maximized.data(), script.data(), script.size(), &status);
  if (U_FAILURE(status) || script_len <= 0 ||
      static_cast<std::size_t>(script_len) >= script.size()) {
    return info;
  }

  status = U_ZERO_ERROR;
  auto codes = std::array<UScriptCode, 8U>{};
  auto const n =
      uscript_getCode(script.data(), codes.data(), codes.size(), &status);
  if (U_SUCCESS(status) && n == 1) {
    info.script_ = codes[0];
  }
  return info;
}

lang_info get_lang_info(std::string_view lang) {
  // Bounded: language tags in requests are user input.
  constexpr auto const kMaxCacheSize = 4096U;
  thread_local auto cache = hash_map<std::string, lang_info>{};
  auto key = std::string{lang};
  if (auto const it = cache.find(key); it != end(cache)) {
    return it->second;
  }
  auto const info = compute_lang_info(key);
  if (cache.size() < kMaxCacheSize) {
    cache.emplace(std::move(key), info);
  }
  return info;
}

// True if the text contains Latin letters and nothing specific to another
// script (by Script_Extensions: digits, punctuation, and combining marks
// shared with Latin are fine, e.g. the modifier letter in "Pasazhyrsʹkyy").
bool is_latin_text(std::string_view s) {
  auto const u = icu::UnicodeString::fromUTF8(s);
  auto has_latin_letter = false;
  for (auto i = 0; i < u.length(); i = u.moveIndex32(i, 1)) {
    auto const c = u.char32At(i);
    auto status = U_ZERO_ERROR;
    auto scripts = std::array<UScriptCode, 16U>{};
    auto const n = std::min(
        uscript_getScriptExtensions(c, scripts.data(), scripts.size(), &status),
        static_cast<std::int32_t>(scripts.size()));
    auto compatible = false;
    for (auto j = 0; j < n; ++j) {
      auto const sc = scripts[static_cast<std::size_t>(j)];
      if (sc == USCRIPT_LATIN) {
        compatible = true;
        has_latin_letter = has_latin_letter || u_isalpha(c);
      } else if (sc == USCRIPT_COMMON || sc == USCRIPT_INHERITED) {
        compatible = true;
      }
    }
    if (!compatible) {
      return false;
    }
  }
  return has_latin_letter;
}

std::unique_ptr<icu::Transliterator> create_transliterator(
    std::string const& id) {
  auto ec = U_ZERO_ERROR;
  auto t =
      std::unique_ptr<icu::Transliterator>(icu::Transliterator::createInstance(
          icu::UnicodeString::fromUTF8(id), UTRANS_FORWARD, ec));
  if (t == nullptr || U_FAILURE(ec)) {
    log(log_lvl::debug, "nigiri.transliterate", "no transliterator for {}", id);
    return nullptr;
  }
  return t;
}

std::string apply_transliterator(icu::Transliterator const& t,
                                 std::string_view text) {
  auto s = icu::UnicodeString::fromUTF8(text);
  t.transliterate(s);
  s.findAndReplace(icu::UnicodeString{static_cast<UChar32>(0x30FB)},  // ・
                   icu::UnicodeString{static_cast<UChar32>(' ')});
  auto out = std::string{};
  s.toUTF8String(out);
  return out;
}

struct transliterator::impl {
  icu::Transliterator* get(lang_info const& l) {
    auto const base = std::string{l.base_.data()};
    return utl::get_or_create(
               by_lang_, base,
               [&]() { return create_transliterator(base + "-Latn"); })
        .get();
  }

  icu::Transliterator* kana() {
    if (!kana_created_) {
      kana_ = create_transliterator("ja_Hrkt-Latn");
      kana_created_ = true;
    }
    return kana_.get();
  }

  hash_map<std::string, std::unique_ptr<icu::Transliterator>> by_lang_;
  std::unique_ptr<icu::Transliterator> kana_;
  bool kana_created_{false};
};

transliterator::transliterator() : impl_{std::make_unique<impl>()} {}
transliterator::transliterator(transliterator&&) noexcept = default;
transliterator& transliterator::operator=(transliterator&&) noexcept = default;
transliterator::~transliterator() = default;

// No readable romanization: abjads don't write (short) vowels (Hebrew
// "דיזנגוף סנטר" -> "dyzngwf sntr" for Dizengoff Center), ICU's Thai-Latin is
// letter by letter (ISO 11940).
bool is_excluded_script(std::int32_t const script) {
  return script == USCRIPT_ARABIC || script == USCRIPT_HEBREW ||
         script == USCRIPT_THAANA || script == USCRIPT_THAI;
}

void transliterator::add_transliteration(
    std::vector<translation>& translations) {
  auto const is_candidate = [](lang_info const& l) {
    return l.script_ != lang_info::kUnknownScript && !l.is_latin() &&
           !is_excluded_script(l.script_) && l.base_[0] != '\0';
  };
  auto const is_ja = [](lang_info const& l) {
    return std::string_view{l.base_.data()} == "ja";
  };

  if (utl::none_of(translations,
                   [&](translation const& t) {
                     return is_candidate(get_lang_info(t.get_language()));
                   }) ||
      utl::any_of(translations, [](translation const& t) {
        return is_latin_text(t.get_text());
      })) {
    return;
  }

  auto result = std::string{};
  auto result_lang = std::string{};
  for (auto const& t : translations) {
    auto const l = get_lang_info(t.get_language());
    if (!is_candidate(l)) {
      continue;
    }

    if (is_ja(l)) {
      // Kanji readings depend on the context (and are often special for
      // place names): only romanize the kana reading (ja-Hrkt).
      auto const reading =
          utl::find_if(translations, [&](translation const& x) {
            auto const r = get_lang_info(x.get_language());
            return is_ja(r) && r.script_ == USCRIPT_KATAKANA_OR_HIRAGANA;
          });
      auto* const kana = impl_->kana();
      if (reading == end(translations) || kana == nullptr) {
        continue;
      }
      result = apply_transliterator(*kana, reading->get_text());
      result_lang = "ja-Latn";
    } else {
      auto* const t11n = impl_->get(l);
      if (t11n == nullptr) {
        continue;
      }
      result = apply_transliterator(*t11n, t.get_text());
      result_lang = std::format("{}-Latn", l.base_.data());
    }

    if (is_latin_text(result)) {
      break;
    }
    result.clear();
  }

  if (!result.empty()) {
    auto& x = translations.emplace_back();
    x.set_language(result_lang);
    x.set_text(result);
  }
}

}  // namespace nigiri
