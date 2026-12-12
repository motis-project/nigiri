#include "gtest/gtest.h"

#include <algorithm>
#include <string>
#include <tuple>
#include <vector>

#include "nigiri/loader/load.h"
#include "nigiri/timetable.h"
#include "nigiri/translations_view.h"

using namespace nigiri;
using namespace date;

std::string make_feed(std::string_view feed_lang,
                      std::string_view stops,
                      std::string_view translations = "") {
  auto feed = std::string{R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
A,Agency,https://example.org,Europe/Berlin

# routes.txt
route_long_name,route_short_name,agency_id,route_type,route_id

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence

# trips.txt
route_id,service_id,trip_id

# calendar_dates.txt
service_id,exception_type,date

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
)"};
  feed += stops;
  if (!feed_lang.empty()) {
    feed +=
        "\n# feed_info.txt\nfeed_publisher_name,feed_publisher_url,feed_lang\n";
    feed += "X,https://example.org,";
    feed += feed_lang;
    feed += "\n";
  }
  feed += R"(
# translations.txt
table_name,field_name,language,translation,record_id,record_sub_id,field_value
)";
  feed += translations;
  return feed;
}

timetable load_feed(std::string const& feed) {
  auto const d = loader::mem_dir::read(feed);
  return loader::load({loader::dir_source{d, loader::loader_config{}}},
                      {2019_y / May / 1, 2019_y / May / 2});
}

std::string_view get_stop_translation(timetable const& tt,
                                      std::string_view id,
                                      std::string lang) {
  auto const l = tt.find(location_id{id, source_idx_t{0}});
  return tt.translate({{lang}}, tt.locations_.names_[*l]);
}

std::vector<std::string> stop_languages(timetable const& tt,
                                        std::string_view id) {
  auto const loc_idx = tt.find(location_id{id, source_idx_t{0}});
  auto ret = std::vector<std::string>{};
  for (auto const [l, text] :
       get_translation_view(tt, tt.locations_.names_[*loc_idx])) {
    ret.emplace_back(tt.languages_.get(l));
  }
  return ret;
}

// Latin names stay untouched.
TEST(transliteration, cyrillic) {
  auto const tt = load_feed(make_feed("uk",
                                      R"(A,Київ-Пасажирський,50.44,30.49
B,Chełm,51.14,23.49
C,Львів-Головний,49.84,23.99
)"));
  EXPECT_EQ(get_stop_translation(tt, "A", "uk-Latn"), "Kyiv-Pasazhyrskyi");
  EXPECT_EQ(get_stop_translation(tt, "B", "uk-Latn"), "Chełm");
  EXPECT_EQ(stop_languages(tt, "B"), (std::vector<std::string>{""}));
  EXPECT_EQ(get_stop_translation(tt, "C", "uk-Latn"), "Lviv-Holovnyi");
}

TEST(transliteration, zh) {
  auto const tt = load_feed(make_feed("zh", "S,一面坡,45.06,128.08\n"));
  EXPECT_EQ(get_stop_translation(tt, "S", "zh-Latn"), "yī miàn pō");
}

// Unknown feed language (no feed_info.txt, "mul"): no transliteration.
TEST(transliteration, unknown_feed_lang) {
  for (auto const lang : {"", "mul"}) {
    auto const tt = load_feed(make_feed(lang, "S,Київ,50.44,30.49\n"));
    EXPECT_EQ(get_stop_translation(tt, "S", "en"), "Київ") << lang;
    EXPECT_EQ(stop_languages(tt, "S"), (std::vector<std::string>{""})) << lang;
  }
}

// Exact language, else English (no regional variants: zh-HK gets English).
TEST(transliteration, exact_then_english) {
  auto const tt = load_feed(make_feed("zh", "S,台北車站,25.04,121.51\n",
                                      R"(stops,stop_name,zh-cn,台北车站,S,,
stops,stop_name,zh-tw,臺北車站,S,,
stops,stop_name,en,Taipei Main Station,S,,
)"));
  EXPECT_EQ(get_stop_translation(tt, "S", "zh-tw"), "臺北車站");
  EXPECT_EQ(get_stop_translation(tt, "S", "zh-cn"), "台北车站");
  EXPECT_EQ(get_stop_translation(tt, "S", "zh-HK"), "Taipei Main Station");
  EXPECT_EQ(get_stop_translation(tt, "S", "zh"), "台北車站");
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "Taipei Main Station");
  EXPECT_EQ(get_stop_translation(tt, "S", "de"), "Taipei Main Station");
  // English exists: no transliteration stored.
  EXPECT_TRUE(std::ranges::none_of(
      stop_languages(tt, "S"), [](auto&& l) { return l.ends_with("-Latn"); }));
}

// English (any region) before a transliteration.
TEST(transliteration, english_before_transliteration) {
  auto const tt = load_feed(make_feed("ja", "S,高知駅,33.57,133.54\n",
                                      R"(stops,stop_name,ja-Latn,Kochi-eki,S,,
stops,stop_name,en-GB,Kochi Station,S,,
)"));
  EXPECT_EQ(get_stop_translation(tt, "S", "de"), "Kochi Station");
  EXPECT_EQ(get_stop_translation(tt, "S", "ja-Latn"), "Kochi-eki");
  EXPECT_EQ(get_stop_translation(tt, "S", "ja"), "高知駅");
}

// No English: the feed's romanization ("-Latn"), else another Latin-script
// translation (fr), before a transliteration.
TEST(transliteration, other_latin_translation) {
  auto const tt = load_feed(make_feed("ru",
                                      R"(A,Москва,55.75,37.62
B,Москва,55.75,37.62
)",
                                      R"(stops,stop_name,fr,Moscou,A,,
stops,stop_name,fr,Moscou,B,,
stops,stop_name,ru-Latn,Moskva,B,,
)"));
  EXPECT_EQ(get_stop_translation(tt, "A", "de"), "Moscou");
  EXPECT_EQ(stop_languages(tt, "A"), (std::vector<std::string>{"ru", "fr"}));
  EXPECT_EQ(get_stop_translation(tt, "B", "de"), "Moskva");
  EXPECT_EQ(get_stop_translation(tt, "B", "fr"), "Moscou");
}

// Latin default: English for other languages if it exists, else the default
// (no regional variants: fr-CH). Translations are not transliterated.
TEST(transliteration, latin_default) {
  auto const tt = load_feed(make_feed("de",
                                      R"(A,Genf,46.21,6.14
B,München,48.14,11.56
)",
                                      R"(stops,stop_name,fr,Genève,A,,
stops,stop_name,uk,Женева,A,,
stops,stop_name,en,Munich,B,,
)"));
  EXPECT_EQ(get_stop_translation(tt, "A", "fr"), "Genève");
  EXPECT_EQ(get_stop_translation(tt, "A", "fr-CH"), "Genf");
  EXPECT_EQ(get_stop_translation(tt, "A", "es"), "Genf");
  EXPECT_EQ(stop_languages(tt, "A").size(), 3U);
  EXPECT_EQ(get_stop_translation(tt, "B", "es"), "Munich");
}

// Japanese: only the kana reading (ja-Hrkt) is romanized (Hepburn as on
// signs: no long vowel marks, n -> m before b/p), never kanji.
TEST(transliteration, japanese_reading) {
  auto const tt =
      load_feed(make_feed("ja",
                          R"(TOKYO,東京駅,35.68,139.77
OSAKA,大阪駅,34.70,135.50
HAIBARA,岡・拝原,35.00,139.00
PIER,桟橋,33.55,133.54
)",
                          R"(stops,stop_name,ja-Hrkt,とうきょうえき,TOKYO,,
stops,stop_name,ja-Hrkt,おか・はいばら,HAIBARA,,
stops,stop_name,ja-Hrkt,さんばし,PIER,,
)"));
  EXPECT_EQ(get_stop_translation(tt, "TOKYO", "en"), "Tokyoeki");
  EXPECT_EQ(get_stop_translation(tt, "TOKYO", "ja"), "東京駅");
  EXPECT_EQ(get_stop_translation(tt, "HAIBARA", "en"), "Oka Haibara");
  EXPECT_EQ(get_stop_translation(tt, "PIER", "en"), "Sambashi");
  // No reading: nothing stored, the original is returned.
  EXPECT_EQ(get_stop_translation(tt, "OSAKA", "en"), "大阪駅");
  EXPECT_EQ(stop_languages(tt, "OSAKA"), (std::vector<std::string>{""}));
}

// Nothing to transliterate (numbers): nothing stored.
TEST(transliteration, unchanged_not_stored) {
  auto const tt = load_feed(make_feed("bg", "S,10113,42.70,23.32\n"));
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "10113");
  EXPECT_EQ(stop_languages(tt, "S"), (std::vector<std::string>{""}));
}

// No transliteration for abjads (no vowels written) and Thai (ICU: letter by
// letter): the original is returned.
TEST(transliteration, excluded_scripts) {
  for (auto const& [lang, name] :
       {std::pair{"he", "דיזנגוף סנטר"}, std::pair{"ar", "القاهرة"},
        std::pair{"fa", "تهران"}, std::pair{"ps", "کابل"},
        std::pair{"dv", "މާލެ"}, std::pair{"th", "แอร์อุบล"}}) {
    auto const tt =
        load_feed(make_feed(lang, std::string{"S,"} + name + ",30.00,30.00\n"));
    EXPECT_EQ(get_stop_translation(tt, "S", "en"), name) << lang;
    EXPECT_EQ(stop_languages(tt, "S"), (std::vector<std::string>{""})) << lang;
  }
}

// Region subtags in feed_lang: transliterator and tag from the language.
TEST(transliteration, region_in_feed_lang) {
  auto const tt = load_feed(make_feed("uk-UA", "S,Київ,50.44,30.49\n"));
  EXPECT_EQ(stop_languages(tt, "S"),
            (std::vector<std::string>{"uk-UA", "uk-Latn"}));
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "Kyiv");
  EXPECT_EQ(get_stop_translation(tt, "S", "uk-UA"), "Київ");
}

// No exact match, no English: the transliteration, also for readers of the
// source script (sr) and for malformed or unknown tags.
TEST(transliteration, no_exact_match) {
  auto const tt = load_feed(make_feed("uk", "S,Київ,50.44,30.49\n"));
  EXPECT_EQ(get_stop_translation(tt, "S", "sr"), "Kyiv");
  EXPECT_EQ(get_stop_translation(tt, "S", "de-DE,de;q=0.9"), "Kyiv");
  EXPECT_EQ(get_stop_translation(tt, "S", ""), "Kyiv");
  EXPECT_EQ(get_stop_translation(tt, "S", "xx"), "Kyiv");
}

// No language: the default. Several languages: the first one that exists.
TEST(transliteration, requested_languages) {
  using langs = std::vector<std::string>;
  auto const tt = load_feed(
      make_feed("uk", "S,Київ,50.44,30.49\n", "stops,stop_name,fr,Kiev,S,,\n"));
  auto const name =
      tt.locations_.names_[*tt.find(location_id{"S", source_idx_t{0}})];
  EXPECT_EQ(tt.translate(std::nullopt, name), "Київ");
  EXPECT_EQ(tt.translate(langs{"xx", "fr"}, name), "Kiev");
  EXPECT_EQ(tt.translate(langs{"uk", "fr"}, name), "Київ");
}

// Ukrainian: national system (2010) as on signs, not BGN/PCGN 1965 (Kyyiv).
TEST(transliteration, ukrainian_national_system) {
  auto const tt = load_feed(make_feed("uk",
                                      R"(A,Згурівка,50.50,31.77
B,Знам'янка,48.72,32.66
C,Їжакевичі,50.95,28.75
D,Запоріжжя,47.84,35.14
)"));
  EXPECT_EQ(get_stop_translation(tt, "A", "en"), "Zghurivka");
  EXPECT_EQ(get_stop_translation(tt, "B", "en"), "Znamianka");
  EXPECT_EQ(get_stop_translation(tt, "C", "en"), "Yizhakevychi");
  EXPECT_EQ(get_stop_translation(tt, "D", "en"), "Zaporizhzhia");
}

// Korean: Revised Romanization as on signs, incl. sound changes between
// syllables (종로 -> Jongno, 왕십리 -> Wangsimni).
TEST(transliteration, korean_revised_romanization) {
  auto const tt =
      load_feed(make_feed("ko",
                          R"(A,부산,35.18,129.08
B,강남,37.50,127.03
C,종로,37.57,126.98
D,왕십리,37.56,127.04
E,서울역,37.55,126.97
)",
                          "stops,stop_name,en,Seoul Station,E,,\n"));
  EXPECT_EQ(get_stop_translation(tt, "A", "en"), "Busan");
  EXPECT_EQ(get_stop_translation(tt, "B", "en"), "Gangnam");
  EXPECT_EQ(get_stop_translation(tt, "C", "en"), "Jongno");
  EXPECT_EQ(get_stop_translation(tt, "D", "en"), "Wangsimni");
  EXPECT_EQ(get_stop_translation(tt, "E", "en"), "Seoul Station");
  EXPECT_EQ(get_stop_translation(tt, "A", "ko"), "부산");
}

// Bulgarian: official system (Sofia, not BGN's Sofiya), incl. names in
// capitals and Roman numerals written with І.
TEST(transliteration, bulgarian_official_system) {
  auto const tt = load_feed(make_feed("bg",
                                      R"(A,София,42.70,23.32
B,Кърджали,41.64,25.37
C,БУЛ. ЦАР БОРИС ІІІ,42.69,23.29
D,България,42.70,23.32
)"));
  EXPECT_EQ(get_stop_translation(tt, "A", "en"), "Sofia");
  EXPECT_EQ(get_stop_translation(tt, "B", "en"), "Kardzhali");
  EXPECT_EQ(get_stop_translation(tt, "C", "en"), "BUL. TSAR BORIS III");
  EXPECT_EQ(get_stop_translation(tt, "D", "en"), "Bulgaria");
}

// BGN/PCGN (Georgian capitalized: the script has no case) and MNS (mn).
TEST(transliteration, other_systems) {
  for (auto const& [lang, name, latin] :
       {std::tuple{"ru", "Москва", "Moskva"},
        std::tuple{"el", "Αθήνα", "Athína"},
        std::tuple{"ka", "თბილისი", "Tbilisi"},
        std::tuple{"mk", "Скопје", "Skopje"},
        std::tuple{"sr", "Београд", "Beograd"},
        std::tuple{"hy", "Երևան", "Yerevan"},
        std::tuple{"be", "Мінск", "Minsk"},
        std::tuple{"mn", "Улаанбаатар", "Ulaanbaatar"}}) {
    auto const tt =
        load_feed(make_feed(lang, std::string{"S,"} + name + ",30.00,30.00\n"));
    EXPECT_EQ(get_stop_translation(tt, "S", "en"), latin) << lang;
  }
}
