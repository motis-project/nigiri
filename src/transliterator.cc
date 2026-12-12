#include "nigiri/transliterator.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "unicode/locid.h"
#include "unicode/translit.h"
#include "unicode/uchar.h"
#include "unicode/uscript.h"

#include "utl/get_or_create.h"

namespace nigiri {

// Language subtag and likely script of a language tag,
// e.g. "zh-TW" -> zh + Hant, "uk-UA" -> uk + Cyrl.
struct lang_info {
  std::string base_;
  UScriptCode script_{USCRIPT_INVALID_CODE};
};

struct transliterator::impl {
  lang_info lang(translation const& t) {
    auto key = std::string{t.get_language()};
    return utl::get_or_create(lang_info_, key, [&]() {
      auto locale = icu::Locale{key.c_str()};

      auto info = lang_info{};
      info.base_ = locale.getLanguage();

      auto ec = U_ZERO_ERROR;
      locale.addLikelySubtags(ec);

      if (U_SUCCESS(ec)) {
        info.script_ = static_cast<UScriptCode>(
            u_getPropertyValueEnum(UCHAR_SCRIPT, locale.getScript()));
      }

      return info;
    });
  }

  hash_map<std::string, lang_info> lang_info_;
  hash_map<std::string, std::unique_ptr<icu::Transliterator>> by_id_;
};

transliterator::transliterator() : impl_{std::make_unique<impl>()} {}
transliterator::~transliterator() = default;

bool transliterator::place_international(
    std::vector<translation>& translations) {
  if (translations.empty()) {
    return false;
  }

  // Preference for international:
  // - 0: English
  // - 1: romanization from the feed (*-Latn, e.g. ja-Latn)
  // - 2: other Latin script, e.g. [el] Μώλος + [fr] Molos => fr = international
  // - 3: none of the above => add a transliteration (non-Latin default only)
  auto const latin_default =
      impl_->lang(translations.front()).script_ == USCRIPT_LATIN;
  auto const rank = [&](translation const& t) {
    auto const l = impl_->lang(t);
    if (l.base_.starts_with("en")) {
      return 0;
    }
    if (latin_default || l.script_ != USCRIPT_LATIN) {
      return 3;
    }
    return t.get_language().contains("-Latn") ? 1 : 2;
  };
  auto const best = std::ranges::min_element(
      std::next(begin(translations), kInternationalIdx), end(translations), {},
      rank);

  // International version already there
  // -> just move it to index=1 (kInternationalIdx)
  if (best != end(translations) && rank(*best) != 3) {
    std::rotate(std::next(begin(translations), kInternationalIdx), best,
                std::next(best));
    return true;
  }

  // Default language is already in Latin script.
  // -> transliteration would add nothing
  if (latin_default) {
    return false;
  }

  // Search for a translation that can be transliterated.
  // e.g. ja-Jpan => can't be (kanji), ja-Hrkt works (kana)
  for (auto const& t : translations) {
    auto const l = impl_->lang(t);
    if (std::ranges::contains(
            std::array{USCRIPT_ARABIC, USCRIPT_HEBREW, USCRIPT_THAANA,
                       USCRIPT_THAI, USCRIPT_JAPANESE},
            l.script_)) {
      continue;  // no added value
    }

    // Try to transliterate.
    auto const id = l.base_ + "-Latn";
    // NFC: some rules (el, mk) output combining accents.
    auto const& t11n = utl::get_or_create(impl_->by_id_, id, [&]() {
      auto ec = U_ZERO_ERROR;
      auto x = std::unique_ptr<icu::Transliterator>{
          icu::Transliterator::createInstance(
              icu::UnicodeString::fromUTF8(id + "; Any-NFC"), UTRANS_FORWARD,
              ec)};
      if (U_FAILURE(ec)) {
        x.reset();
      }
      return x;
    });
    if (t11n == nullptr) {
      continue;  // didn't work
    }

    // Register transliteration as *-Latn.
    auto s = icu::UnicodeString::fromUTF8(t.get_text());
    t11n->transliterate(s);
    auto const result = s.toUTF8String<std::string>();
    if (result != t.get_text() /* anything changed? */) {
      auto const x = translations.emplace(
          std::next(begin(translations), kInternationalIdx));
      x->set_language(id);
      x->set_text(result);
      return true;
    }
  }
  return false;
}

}  // namespace nigiri
