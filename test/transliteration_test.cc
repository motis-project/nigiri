#include "gtest/gtest.h"

#include <algorithm>
#include <string>
#include <vector>

#include "nigiri/loader/load.h"
#include "nigiri/timetable.h"
#include "nigiri/translations_view.h"

using namespace nigiri;
using namespace date;

namespace {

constexpr auto const kGTFS = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
1,Укрзалізниця,https://www.uz.gov.ua/,Europe/Kyiv

# routes.txt
route_long_name,route_short_name,agency_id,route_type,route_id

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type,shape_dist_traveled

# trips.txt
route_id,service_id,shape_id,trip_id,wheelchair_accessible,bikes_allowed

# calendar_dates.txt
service_id,exception_type,date

# stops.txt
stop_name,stop_id,stop_lat,stop_lon
Київ-Пасажирський,2200005,50.440014,30.488482
Chełm,5100303,51.141315,23.4942
Львів-Головний,2200025,49.83993,23.993702

# feed_info.txt
feed_lang,feed_start_date,feed_end_date
uk,20190501,20190502
)";

constexpr auto const kGTFSNoLang = R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
1,Укрзалізниця,https://www.uz.gov.ua/,Europe/Kyiv

# routes.txt
route_long_name,route_short_name,agency_id,route_type,route_id

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type,shape_dist_traveled

# trips.txt
route_id,service_id,shape_id,trip_id,wheelchair_accessible,bikes_allowed

# calendar_dates.txt
service_id,exception_type,date

# stops.txt
stop_name,stop_id,stop_lat,stop_lon
Київ-Пасажирський,2200005,50.440014,30.488482
Chełm,5100303,51.141315,23.4942
Львів-Головний,2200025,49.83993,23.993702
)";

constexpr auto const kGTFSmul = R"(
# feed_info.txt
feed_lang
mul

# agency.txt
agency_id,agency_name,agency_url,agency_timezone
1,Укрзалізниця,https://www.uz.gov.ua/,Europe/Kyiv

# routes.txt
route_long_name,route_short_name,agency_id,route_type,route_id

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type,shape_dist_traveled

# trips.txt
route_id,service_id,shape_id,trip_id,wheelchair_accessible,bikes_allowed

# calendar_dates.txt
service_id,exception_type,date

# stops.txt
stop_name,stop_id,stop_lat,stop_lon
Київ-Пасажирський,2200005,50.440014,30.488482
Chełm,5100303,51.141315,23.4942
Львів-Головний,2200025,49.83993,23.993702
)";

constexpr auto const kGTFSzh = R"(
# feed_info.txt
feed_lang
zh

# stops.txt
stop_name,stop_id,stop_lat,stop_lon
一面坡,YPB,45.059406,128.0753
一面坡北,YXB,45.083714,128.08044

# routes.txt
route_long_name,route_short_name,agency_id,route_type,route_id

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type,shape_dist_traveled

# trips.txt
route_id,service_id,shape_id,trip_id,wheelchair_accessible,bikes_allowed

# calendar_dates.txt
service_id,exception_type,date

# agency.txt
agency_id,agency_name,agency_url,agency_timezone
CR,中国国家铁路集团有限公司,https://www.12306.cn,Asia/Shanghai
)";
}  // namespace

std::string_view get_stop_translation(timetable const& tt,
                                      std::string_view id,
                                      std::string lang) {
  auto const loc_idx = tt.find(location_id{id, static_cast<source_idx_t>(0)});
  auto const translation_idx = tt.locations_.names_[*loc_idx];
  auto const s = tt.translate({{lang}}, translation_idx);
  return s;
}

TEST(transliteration, cyrillic) {
  auto const tt = loader::load(loader::mem_dir::read(kGTFS),
                               {2019_y / May / 1, 2019_y / May / 2});

  ASSERT_EQ(get_stop_translation(tt, "2200005", "uk-Latn"),
            "Kyiv-Pasazhyrskyi");
  ASSERT_EQ(get_stop_translation(tt, "5100303", "uk-Latn"),
            "Chełm");  // Make sure not to touch existing latin names
  ASSERT_EQ(get_stop_translation(tt, "2200025", "uk-Latn"), "Lviv-Holovnyi");
}

TEST(transliteration, zh) {
  auto const tt = loader::load(loader::mem_dir::read(kGTFSzh),
                               {2019_y / May / 1, 2019_y / May / 2});

  ASSERT_EQ(get_stop_translation(tt, "YPB", "zh-Latn"), "yī miàn pō");
}

TEST(transliteration, fallback) {
  auto const tt = loader::load(loader::mem_dir::read(kGTFS),
                               {2019_y / May / 1, 2019_y / May / 2});

  ASSERT_EQ(get_stop_translation(tt, "2200005", "en"), "Kyiv-Pasazhyrskyi");
  ASSERT_EQ(get_stop_translation(tt, "2200025", "sr"), "Львів-Головний");
}

TEST(transliteration, no_lang) {
  auto const tt = loader::load(loader::mem_dir::read(kGTFSNoLang),
                               {2019_y / May / 1, 2019_y / May / 2});

  ASSERT_EQ(get_stop_translation(tt, "2200005", "uk-Latn"),
            "Київ-Пасажирський");
  ASSERT_EQ(get_stop_translation(tt, "5100303", "uk-Latn"), "Chełm");
  ASSERT_EQ(get_stop_translation(tt, "2200025", "uk-Latn"), "Львів-Головний");
}

TEST(transliteration, mul) {
  auto const tt = loader::load(loader::mem_dir::read(kGTFSmul),
                               {2019_y / May / 1, 2019_y / May / 2});

  ASSERT_EQ(get_stop_translation(tt, "2200005", "uk-Latn"),
            "Київ-Пасажирський");
  ASSERT_EQ(get_stop_translation(tt, "5100303", "uk-Latn"), "Chełm");
  ASSERT_EQ(get_stop_translation(tt, "2200025", "uk-Latn"), "Львів-Головний");
}
namespace {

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

timetable load_feed(std::string const& feed, loader::loader_config c = {}) {
  auto const d = loader::mem_dir::read(feed);
  return loader::load({loader::dir_source{d, std::move(c)}},
                      {2019_y / May / 1, 2019_y / May / 2});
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

}  // namespace

// An exact translation wins over a same-language variant earlier in the list.
TEST(transliteration, exact_before_variant) {
  auto const tt = load_feed(make_feed("zh", "S,台北車站,25.04,121.51\n",
                                      R"(stops,stop_name,zh-cn,台北车站,S,,
stops,stop_name,zh-tw,臺北車站,S,,
stops,stop_name,en,Taipei Main Station,S,,
)"));
  EXPECT_EQ(get_stop_translation(tt, "S", "zh-tw"), "臺北車站");
  EXPECT_EQ(get_stop_translation(tt, "S", "zh-cn"), "台北车站");
  EXPECT_EQ(get_stop_translation(tt, "S", "zh-HK"), "臺北車站");  // Hant
  EXPECT_EQ(get_stop_translation(tt, "S", "zh"), "台北車站");
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "Taipei Main Station");
  EXPECT_EQ(get_stop_translation(tt, "S", "de"), "Taipei Main Station");
  // English exists: no transliteration stored.
  EXPECT_TRUE(std::ranges::none_of(
      stop_languages(tt, "S"), [](auto&& l) { return l.ends_with("-Latn"); }));
}

// Regional variants fall back to the language, also if no feed uses the tag.
TEST(transliteration, regional_variant) {
  auto const tt = load_feed(make_feed("de", "S,Genf,46.21,6.14\n",
                                      R"(stops,stop_name,fr,Genève,S,,
stops,stop_name,it,Ginevra,S,,
)"));
  EXPECT_EQ(get_stop_translation(tt, "S", "fr-CH"), "Genève");
  EXPECT_EQ(get_stop_translation(tt, "S", "it-CH"), "Ginevra");
  EXPECT_EQ(get_stop_translation(tt, "S", "de-CH"), "Genf");
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "Genf");
}

// No transliteration if a Latin-script entry already exists.
TEST(transliteration, latin_entry_exists) {
  auto const tt = load_feed(
      make_feed("uk", "S,Київ,50.44,30.49\n", "stops,stop_name,en,Kyiv,S,,\n"));
  EXPECT_EQ(stop_languages(tt, "S"), (std::vector<std::string>{"uk", "en"}));
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "Kyiv");
  EXPECT_EQ(get_stop_translation(tt, "S", "uk"), "Київ");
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

// ICU output that still contains letters of the source script is dropped
// (Han-Latin leaves the katakana).
TEST(transliteration, no_mixed_script_output) {
  auto const tt = load_feed(make_feed("zh", "S,アライ照明,35.68,139.77\n"));
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "アライ照明");
  EXPECT_EQ(stop_languages(tt, "S"), (std::vector<std::string>{""}));
}

// No transliteration for abjads (no vowels written) and Thai (ICU: letter by
// letter): the original is returned.
TEST(transliteration, excluded_scripts) {
  for (auto const [lang, name] :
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
  EXPECT_EQ(get_stop_translation(tt, "S", "uk"), "Київ");
}

// loader_config::default_feed_lang_ for feeds without feed_lang.
TEST(transliteration, default_feed_lang) {
  auto c = loader::loader_config{};
  c.default_feed_lang_ = "uk";
  auto const tt = load_feed(make_feed("", "S,Київ,50.44,30.49\n"), c);
  EXPECT_EQ(get_stop_translation(tt, "S", "en"), "Kyiv");
}

// Malformed or unknown language tags from requests.
TEST(transliteration, malformed_request) {
  auto const tt = load_feed(make_feed("uk", "S,Київ,50.44,30.49\n"));
  EXPECT_EQ(get_stop_translation(tt, "S", "de-DE,de;q=0.9"), "Kyiv");
  EXPECT_EQ(get_stop_translation(tt, "S", ""), "Kyiv");
  EXPECT_EQ(get_stop_translation(tt, "S", "xx"), "Kyiv");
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
