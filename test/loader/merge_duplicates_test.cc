#include "boost/json.hpp"
#include <filesystem>
#include <fstream>
#include "gtest/gtest.h"

#include "utl/helpers/algorithm.h"
#include "utl/to_vec.h"
#include "utl/zip.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/gtfs/files.h"
#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/import_context.h"
#include "nigiri/loader/init_finish.h"
#include "nigiri/loader/load.h"
#include "nigiri/rt/gtfsrt_resolve_run.h"
#include "nigiri/timetable.h"
#include "nigiri/timetable_metrics.h"
#include "nigiri/transfer_rules.h"

#include "../transfer_rules_util.h"

using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::loader::gtfs;
using namespace date;

namespace {

mem_dir rbo500_a_files() {
  return mem_dir::read(R"__(
# trips.txt
"route_id","service_id","trip_id","trip_headsign","trip_short_name","direction_id","block_id","shape_id","wheelchair_accessible","bikes_allowed"
"de:vvo:27-500_3",1171,2593445697,"Hoyerswerda Bahnhof","",0,,50181,0,0
"de:von:27-500_3",1171,2593399070,"Hoyerswerda Bahnhof","",0,,89021,0,0

# routes.txt
"route_id","agency_id","route_short_name","route_long_name","route_type","route_color","route_text_color","route_desc"
"de:vvo:27-500_3",8197,"500","",3,"","",""
"de:von:27-500_3",7874,"500","",3,"","",""

# agency.txt
"agency_id","agency_name","agency_url","agency_timezone","agency_lang","agency_phone"
8197,"RBO-Busverkehr","https://www.delfi.de","Europe/Berlin","",""
7874,"RBO-Bus","https://www.delfi.de","Europe/Berlin","",""

# stop_times.txt
"trip_id","arrival_time","departure_time","stop_id","stop_sequence","pickup_type","drop_off_type","stop_headsign"
2593445697,9:23:00,9:23:00,"de:14625:7501:0:7",0,0,0,""
2593445697,9:24:00,9:24:00,"de:14625:7500:3:1",1,0,0,""
2593445697,9:27:00,9:27:00,"de:14625:7502:0:1",2,0,0,""
2593445697,9:29:00,9:29:00,"de:14625:7507:0:1",3,0,0,""
2593445697,9:31:00,9:31:00,"de:14625:7578:0:1",4,0,0,""
2593445697,9:33:00,9:33:00,"de:14625:7577:0:1",5,0,0,""
2593445697,9:36:00,9:36:00,"de:14625:7652:0:1",6,0,0,""
2593445697,9:38:00,9:38:00,"de:14625:7661:0:1",7,0,0,""
2593445697,9:40:00,9:40:00,"de:14625:7770:0:1",8,0,0,""
2593445697,9:42:00,9:42:00,"de:14625:7685:0:1",9,0,0,""
2593445697,9:45:00,9:45:00,"de:14625:7687:0:1",10,0,0,""
2593445697,9:46:00,9:46:00,"de:14625:7689:0:1",11,0,0,""
2593445697,9:48:00,9:48:00,"de:14625:7692:0:1",12,0,0,""
2593445697,9:51:00,9:51:00,"de:14625:7733:0:1",13,0,0,""
2593445697,9:54:00,9:54:00,"de:14625:7720:0:1",14,0,0,""
2593445697,9:55:00,9:55:00,"de:14625:7721:0:1",15,0,0,""
2593445697,9:58:00,9:58:00,"de:14625:6969:1:1",16,0,0,""
2593445697,10:01:00,10:01:00,"de:14625:6967:1:1",17,0,0,""
2593445697,10:06:00,10:06:00,"de:14625:6954:1:1",18,0,0,""
2593445697,10:12:00,10:12:00,"de:14625:8063:0:1",19,0,0,""
2593445697,10:16:00,10:16:00,"de:14625:8044:0:1",20,0,0,""
2593445697,10:18:00,10:18:00,"de:14625:8041:1:1",21,0,0,""
2593445697,10:20:00,10:20:00,"de:14625:8010:1:2",22,0,0,""
2593445697,10:23:00,10:23:00,"de:14625:8000:3:3",23,0,0,""
2593399070,9:23:00,9:23:00,"de:14625:7501:0:7_G",0,0,0,""
2593399070,9:24:00,9:24:00,"de:14625:7500:3:1",1,0,0,""
2593399070,9:27:00,9:27:00,"de:14625:7502:0:1_G",2,0,0,""
2593399070,9:29:00,9:29:00,"de:14625:7507:0:1_G",3,0,0,""
2593399070,9:31:00,9:31:00,"de:14625:7578:0:1_G",4,0,0,""
2593399070,9:33:00,9:33:00,"de:14625:7577:0:1_G",5,0,0,""
2593399070,9:36:00,9:36:00,"de:14625:7652:0:1_G",6,0,0,""
2593399070,9:38:00,9:38:00,"de:14625:7661:0:3",7,0,0,""
2593399070,9:40:00,9:40:00,"de:14625:7770:0:1_G",8,0,0,""
2593399070,9:42:00,9:42:00,"de:14625:7685:0:1_G",9,0,0,""
2593399070,9:45:00,9:45:00,"de:14625:7687:0:1_G",10,0,0,""
2593399070,9:46:00,9:46:00,"de:14625:7689:0:1_G",11,0,0,""
2593399070,9:48:00,9:48:00,"de:14625:7692:0:1_G",12,0,0,""
2593399070,9:51:00,9:51:00,"de:14625:7733:0:1",13,0,0,""
2593399070,9:54:00,9:54:00,"de:14625:7720:0:1_G",14,0,0,""
2593399070,9:55:00,9:55:00,"de:14625:7721:0:1_G",15,0,0,""
2593399070,9:58:00,9:58:00,"de:14625:6969:1:1",16,0,0,""
2593399070,10:01:00,10:01:00,"de:14625:6967:1:1",17,0,0,""
2593399070,10:06:00,10:06:00,"de:14625:6954:1:1_G",18,0,0,""
2593399070,10:12:00,10:12:00,"de:14625:8063:0:1_G",19,0,0,""
2593399070,10:16:00,10:16:00,"de:14625:8044:0:1",20,0,0,""
2593399070,10:18:00,10:18:00,"de:14625:8041:0:1",21,0,0,""
2593399070,10:20:00,10:20:00,"de:14625:8010:1:2",22,0,0,""
2593399070,10:23:00,10:23:00,"de:14625:8000:3:3",23,0,0,""

# stops.txt
"stop_id","stop_code","stop_name","stop_desc","stop_lat","stop_lon","location_type","parent_station","wheelchair_boarding","platform_code","level_id"
"de:14625:8000:3:3","","Hoyerswerda Bahnhof","Bus","51.433460000000","14.231371000000",0,,0,"3","2"
"de:14625:8010:1:2","","Hoyerswerda Behördenpark","Haltestelle","51.435196000000","14.245690000000",0,,0,"2","2"
"de:14625:8041:1:1","","Hoyersw. Albert-Einstein-Str.",,"51.438769000000","14.255931000000",0,,0,"",""
"de:14625:8044:0:1","","Hoyerswerda Lausitzer Platz","Hoyerswerda Lausitzer Platz","51.438909000000","14.262749000000",0,,0,"1","2"
"de:14625:8063:0:1","","Hoyerswerda Straße E",,"51.430979000000","14.285477000000",0,,0,"",""
"de:14625:6967:1:1","","Groß Särchen Cafe","Haltestelle","51.365574000000","14.310145000000",0,,0,"1","2"
"de:14625:7721:0:1","","Caminau Kaolinwerk",,"51.337281000000","14.342223000000",0,,0,"",""
"de:14625:6954:1:1","","Maukendorf, B96",,"51.396982000000","14.294828000000",0,,0,"",""
"de:14625:7577:0:1","","Bautzen Hoyerswerdaer Straße",,"51.196612000000","14.409462000000",0,,0,"",""
"de:14625:7689:0:1","","Neudorf (b Neschwitz) B96",,"51.275680000000","14.339798000000",0,,0,"",""
"de:14625:7770:0:1","","Schwarzadler",,"51.236410000000","14.370826000000",0,,0,"",""
"de:14625:6969:1:1","","Wartha (b Königswartha) B 96","Haltestelle","51.350478000000","14.326431000000",0,,0,"1","2"
"de:14625:7685:0:1","","Luga (b Neschwitz) B 96",,"51.247304000000","14.357117000000",0,,0,"",""
"de:14625:7661:0:1","","Cölln Goldene Höhe",,"51.223349000000","14.388262000000",0,,0,"",""
"de:14625:7578:0:1","","Bautzen Abzw Seidau",,"51.191849000000","14.412400000000",0,,0,"",""
"de:14625:7502:0:1","","Bautzen Lauengraben",,"51.179670000000","14.425210000000",0,,0,"",""
"de:14625:7652:0:1","","Kleinwelka Gasthof",,"51.213283000000","14.392942000000",0,,0,"",""
"de:14625:7500:3:1","","Bautzen Bahnhof","Bus","51.173723000000","14.429764000000",0,,0,"1","2"
"de:14625:7501:0:7","","Bautzen August-Bebel-Pl (ZOB)",,"51.177395000000","14.433501000000",0,,0,"",""
"de:14625:7507:0:1","","Bautzen Fiedlerstraße",,"51.181241000000","14.414960000000",0,,0,"",""
"de:14625:7733:0:1","","Königswartha Kirchplatz","Königswartha Kirchplatz","51.309930000000","14.328767000000",0,,0,"1","2"
"de:14625:7692:0:1","","Zescha B 96",,"51.293148000000","14.327994000000",0,,0,"",""
"de:14625:7687:0:1","","Holscha B 96",,"51.266817000000","14.344775000000",0,,0,"",""
"de:14625:7720:0:1","","Caminau Dorf",,"51.328065000000","14.341298000000",0,,0,"",""
"de:14625:8063:0:1_G","","Hoyerswerda Straße E",,"51.430979000000","14.285477000000",0,,0,"",""
"de:14625:6954:1:1_G","","Maukendorf, B96",,"51.396982000000","14.294828000000",0,,0,"",""
"de:14625:7689:0:1_G","","Neudorf (b Neschwitz) B96",,"51.275579000000","14.339825000000",0,,0,"",""
"de:14625:7501:0:7_G","","Bautzen August-Bebel-Pl (ZOB)",,"51.177395000000","14.433501000000",0,,0,"",""
"de:14625:7692:0:1_G","","Zescha B 96",,"51.293098000000","14.328012000000",0,,0,"",""
"de:14625:7685:0:1_G","","Luga (b Neschwitz) B 96",,"51.247191000000","14.357171000000",0,,0,"",""
"de:14625:7770:0:1_G","","Schwarzadler",,"51.236348000000","14.370835000000",0,,0,"",""
"de:14625:7720:0:1_G","","Caminau Dorf",,"51.327913000000","14.341181000000",0,,0,"",""
"de:14625:7502:0:1_G","","Bautzen Lauengraben",,"51.179602000000","14.424958000000",0,,0,"",""
"de:14625:7661:0:3","","Cölln Goldene Höhe",,"51.224749000000","14.386394000000",0,,0,"",""
"de:14625:7577:0:1_G","","Bautzen Hoyerswerdaer Straße",,"51.196443000000","14.409480000000",0,,0,"",""
"de:14625:7578:0:1_G","","Bautzen Abzw Seidau",,"51.191781000000","14.412436000000",0,,0,"",""
"de:14625:7721:0:1_G","","Caminau Kaolinwerk",,"51.337202000000","14.342205000000",0,,0,"",""
"de:14625:7507:0:1_G","","Bautzen Fiedlerstraße",,"51.181100000000","14.415014000000",0,,0,"",""
"de:14625:7652:0:1_G","","Kleinwelka Gasthof",,"51.213204000000","14.392987000000",0,,0,"",""
"de:14625:8041:0:1","","Hoyersw. Albert-Einstein-Str.",,"51.438769000000","14.255931000000",0,,0,"",""
"de:14625:7687:0:1_G","","Holscha B 96",,"51.266778000000","14.344802000000",0,,0,"",""

# calendar.txt
"service_id","monday","tuesday","wednesday","thursday","friday","saturday","sunday","start_date","end_date"
1171,1,1,1,1,1,0,0,20240805,20241214

# calendar_dates.txt
"service_id","date","exception_type"
1171,20240805,2
1171,20240812,2
1171,20240806,2
1171,20240813,2
1171,20240807,2
1171,20241120,2
1171,20240808,2
1171,20241003,2
1171,20241031,2
1171,20240809,2

)__");
}

}  // namespace

TEST(loader, merge_intra_src) {
  auto tt = timetable{};
  auto ctx = loader::import_context{tt};

  tt.date_range_ = {2024_y / August / 5, 2024_y / December / 14};
  register_special_stations(tt, ctx);
  load_timetable({}, source_idx_t{0}, rbo500_a_files(), tt, ctx);

  ASSERT_TRUE(!tt.bitfields_.empty() &&
              tt.bitfields_[bitfield_idx_t{0U}].none());

  finalize(tt, ctx, true, false);

  // merged duplicates are dropped, not left inactive
  for (auto t = transport_idx_t{0U}; t != tt.next_transport_idx(); ++t) {
    EXPECT_NE(kEmptyBitfieldIdx, tt.transport_traffic_days_[t]);
  }

  for (auto a = transport_idx_t{0U}; a != tt.next_transport_idx(); ++a) {
    for (auto b = transport_idx_t{0U}; b != tt.next_transport_idx(); ++b) {
      if (a != b) {
        EXPECT_TRUE((tt.bitfields_[tt.transport_traffic_days_[a]] &
                     tt.bitfields_[tt.transport_traffic_days_[b]])
                        .none());
      }
    }
  }

  auto td = transit_realtime::TripDescriptor();

  *td.mutable_trip_id() = "2593445697";
  auto const [r0, t0] = rt::gtfsrt_resolve_run(
      date::sys_days{2024_y / September / 3}, tt, nullptr, source_idx_t{0}, td);
  ASSERT_TRUE(r0.valid());

  *td.mutable_trip_id() = "2593399070";
  auto const [r1, t1] = rt::gtfsrt_resolve_run(
      date::sys_days{2024_y / September / 3}, tt, nullptr, source_idx_t{0}, td);
  ASSERT_TRUE(r1.valid());

  EXPECT_EQ(r0.t_, r1.t_);
  EXPECT_NE(t0, t1);

  for (auto [tr_range_a, tr_range_b] :
       utl::zip(tt.trip_transport_ranges_[trip_idx_t{0U}],
                tt.trip_transport_ranges_[trip_idx_t{1U}])) {
    EXPECT_EQ(tr_range_a.first, tr_range_b.first);
    EXPECT_EQ(tr_range_a.second, tr_range_b.second);
    EXPECT_FALSE(
        tt.bitfields_[tt.transport_traffic_days_[tr_range_a.first]].none());
  }
}

namespace {

mem_dir line1_2593432458_files() {
  return mem_dir::read(R"__(
# trips.txt
"route_id","service_id","trip_id","trip_headsign","trip_short_name","direction_id","block_id","shape_id","wheelchair_accessible","bikes_allowed"
"de:vvo:28-1_3",1194,2593432458,"Hoyerswerda Bahnhof","",0,,49500,0,0

# routes.txt
"route_id","agency_id","route_short_name","route_long_name","route_type","route_color","route_text_color","route_desc"
"de:vvo:28-1_3",8198,"1 (Hoyerswerda)","",3,"","",""

# agency.txt
"agency_id","agency_name","agency_url","agency_timezone","agency_lang","agency_phone"
8198,"VGH Busverkehr","https://www.delfi.de","Europe/Berlin","",""

# stop_times.txt
"trip_id","arrival_time","departure_time","stop_id","stop_sequence","pickup_type","drop_off_type","stop_headsign"
2593432458,12:56:00,12:56:00,"de:14625:8090:0:1",0,0,0,""
2593432458,12:58:00,12:58:00,"de:14625:8089:0:1",1,0,0,""
2593432458,12:59:00,12:59:00,"de:14625:8088:1:1",2,0,0,""
2593432458,13:01:00,13:01:00,"de:14625:8087:1:1",3,0,0,""
2593432458,13:02:00,13:02:00,"de:14625:8086:1:1",4,0,0,""
2593432458,13:04:00,13:04:00,"de:14625:8077:0:1",5,0,0,""
2593432458,13:06:00,13:06:00,"de:14625:8075:0:1",6,0,0,""
2593432458,13:08:00,13:08:00,"de:14625:8091:0:1",7,0,0,""
2593432458,13:10:00,13:12:00,"de:14625:8044:0:3",8,0,0,""
2593432458,13:14:00,13:14:00,"de:14625:8041:1:1",9,0,0,""
2593432458,13:16:00,13:16:00,"de:14625:8040:0:2",10,0,0,""
2593432458,13:17:00,13:17:00,"de:14625:8021:0:1",11,0,0,""
2593432458,13:18:00,13:18:00,"de:14625:8023:0:1",12,0,0,""
2593432458,13:20:00,13:20:00,"de:14625:8022:0:1",13,0,0,""
2593432458,13:21:00,13:21:00,"de:14625:8020:0:1",14,0,0,""
2593432458,13:22:00,13:22:00,"de:14625:8000:3:1",15,0,0,""

# stops.txt
"stop_id","stop_code","stop_name","stop_desc","stop_lat","stop_lon","location_type","parent_station","wheelchair_boarding","platform_code","level_id"
"de:14625:8000:3:1","","Hoyerswerda Bahnhof","Bus","51.433343000000","14.231317000000",0,,0,"1","2"
"de:14625:8020:0:1","","Hoyerswerda Am Bahnhofsvorpl.",,"51.435051000000","14.232809000000",0,,0,"",""
"de:14625:8022:0:1","","Hoyerswerda Heinrich-Heine-Str",,"51.435566000000","14.238675000000",0,,0,"",""
"de:14625:8023:0:1","","HY Lessinghaus",,"51.436501000000","14.244963000000",0,,0,"",""
"de:14625:8021:0:1","","Hoyerswerda Zoo",,"51.439480000000","14.247496000000",0,,0,"",""
"de:14625:8040:0:2","","Hoyerswerda Am Elsterbogen","Hoyerswerda Am Elsterbogen","51.439637000000","14.251044000000",0,,0,"2","2"
"de:14625:8087:1:1","","Hoyerswerda Cottbuser Tor","Haltestelle","51.453175000000","14.267726000000",0,,0,"1","2"
"de:14625:8089:0:1","","Hoyerswerda Mittelweg",,"51.456679000000","14.261824000000",0,,0,"",""
"de:14625:8041:1:1","","Hoyersw. Albert-Einstein-Str.",,"51.438769000000","14.255931000000",0,,0,"",""
"de:14625:8091:0:1","","Hoyerswerda E.-Weinert-Straße",,"51.438892000000","14.268984000000",0,,0,"",""
"de:14625:8044:0:3","","Hoyerswerda Lausitzer Platz","Hoyerswerda Lausitzer Platz","51.438724000000","14.262983000000",0,,0,"3","2"
"de:14625:8075:0:1","","Hoyersw. von-Stauffenberg-Str.",,"51.443613000000","14.269109000000",0,,0,"",""
"de:14625:8077:0:1","","Hoyerswerda Kühnichter Heide",,"51.447487000000","14.267834000000",0,,0,"",""
"de:14625:8086:1:1","","Hoyerswerda Thomas-Müntzer-Str",,"51.449878000000","14.271831000000",0,,0,"",""
"de:14625:8088:1:1","","Hoyerswerda Käthe-Kollwitz-Str","Haltestelle","51.454977000000","14.263872000000",0,,0,"1","2"
"de:14625:8090:0:1","","Hoyerswerda Am Speicher",,"51.457177000000","14.267205000000",0,,0,"",""

# calendar.txt
"service_id","monday","tuesday","wednesday","thursday","friday","saturday","sunday","start_date","end_date"
1194,1,1,1,1,1,1,0,20240805,20241214

# calendar_dates.txt
"service_id","date","exception_type"
1194,20240805,2
1194,20240812,2
1194,20240806,2
1194,20240813,2
1194,20240807,2
1194,20241120,2
1194,20240808,2
1194,20241003,2
1194,20241031,2
1194,20240809,2
1194,20240810,2

)__");
}

mem_dir line1_2593402613_files() {
  return mem_dir::read(R"__(
# trips.txt
"route_id","service_id","trip_id","trip_headsign","trip_short_name","direction_id","block_id","shape_id","wheelchair_accessible","bikes_allowed"
"de:vvo:28-1_D_3",1194,2593402613,"Hoyerswerda Bahnhof","",0,,89918,0,0

# routes.txt
"route_id","agency_id","route_short_name","route_long_name","route_type","route_color","route_text_color","route_desc"
"de:vvo:28-1_D_3",14223,"1","",3,"","",""

# agency.txt
"agency_id","agency_name","agency_url","agency_timezone","agency_lang","agency_phone"
14223,"VGH-Verkehrsgesellschaft Hoyerswerda","https://www.delfi.de","Europe/Berlin","",""

# stop_times.txt
"trip_id","arrival_time","departure_time","stop_id","stop_sequence","pickup_type","drop_off_type","stop_headsign"
2593402613,12:56:00,12:56:00,"de:14625:8090:0:1_G",0,0,0,""
2593402613,12:58:00,12:58:00,"de:14625:8089:0:1_G",1,0,0,""
2593402613,12:59:00,12:59:00,"de:14625:8088:1:1",2,0,0,""
2593402613,13:01:00,13:01:00,"de:14625:8087:1:1",3,0,0,""
2593402613,13:03:00,13:03:00,"de:14625:8086:0:1",4,0,0,""
2593402613,13:04:00,13:04:00,"de:14625:8077:0:1_G",5,0,0,""
2593402613,13:06:00,13:06:00,"de:14625:8075:0:1_G",6,0,0,""
2593402613,13:08:00,13:08:00,"de:14625:8091:0:1_G",7,0,0,""
2593402613,13:10:00,13:12:00,"de:14625:8044:0:3",8,0,0,""
2593402613,13:14:00,13:14:00,"de:14625:8041:0:1",9,0,0,""
2593402613,13:16:00,13:16:00,"de:14625:8040:0:1",10,0,0,""
2593402613,13:17:00,13:17:00,"de:14625:8021:0:1_G",11,0,0,""
2593402613,13:18:00,13:18:00,"de:14625:8023:0:1_G",12,0,0,""
2593402613,13:20:00,13:20:00,"de:14625:8022:0:1_G",13,0,0,""
2593402613,13:21:00,13:21:00,"de:14625:8020:0:1_G",14,0,0,""
2593402613,13:22:00,13:22:00,"de:14625:8000:3:1",15,0,0,""

# stops.txt
"stop_id","stop_code","stop_name","stop_desc","stop_lat","stop_lon","location_type","parent_station","wheelchair_boarding","platform_code","level_id"
"de:14625:8000:3:1","","Hoyerswerda Bahnhof","Bus","51.433343000000","14.231317000000",0,,0,"1","2"
"de:14625:8020:0:1_G","","Hoyerswerda Am Bahnhofsvorpl.",,"51.435084000000","14.232755000000",0,,0,"",""
"de:14625:8023:0:1_G","","HY Lessinghaus",,"51.436501000000","14.244954000000",0,,0,"",""
"de:14625:8021:0:1_G","","Hoyerswerda Zoo",,"51.439480000000","14.247496000000",0,,0,"",""
"de:14625:8091:0:1_G","","Hoyerswerda E.-Weinert-Straße",,"51.438892000000","14.268984000000",0,,0,"",""
"de:14625:8077:0:1_G","","Hoyerswerda Kühnichter Heide",,"51.447481000000","14.267834000000",0,,0,"",""
"de:14625:8040:0:1","","Hoyerswerda Am Elsterbogen","Hoyerswerda Am Elsterbogen","51.439816000000","14.250425000000",0,,0,"1","2"
"de:14625:8022:0:1_G","","Hoyerswerda Heinrich-Heine-Str",,"51.435583000000","14.238693000000",0,,0,"",""
"de:14625:8090:0:1_G","","Hoyerswerda Am Speicher",,"51.457177000000","14.267205000000",0,,0,"",""
"de:14625:8044:0:3","","Hoyerswerda Lausitzer Platz","Hoyerswerda Lausitzer Platz","51.438724000000","14.262983000000",0,,0,"3","2"
"de:14625:8075:0:1_G","","Hoyersw. von-Stauffenberg-Str.",,"51.443613000000","14.269109000000",0,,0,"",""
"de:14625:8041:0:1","","Hoyersw. Albert-Einstein-Str.",,"51.438769000000","14.255931000000",0,,0,"",""
"de:14625:8087:1:1","","Hoyerswerda Cottbuser Tor","Haltestelle","51.453175000000","14.267726000000",0,,0,"1","2"
"de:14625:8086:0:1","","Hoyerswerda Thomas-Müntzer-Str",,"51.449878000000","14.271831000000",0,,0,"",""
"de:14625:8088:1:1","","Hoyerswerda Käthe-Kollwitz-Str","Haltestelle","51.454977000000","14.263872000000",0,,0,"1","2"
"de:14625:8089:0:1_G","","Hoyerswerda Mittelweg",,"51.456701000000","14.261788000000",0,,0,"",""

# calendar.txt
"service_id","monday","tuesday","wednesday","thursday","friday","saturday","sunday","start_date","end_date"
1194,1,1,1,0,1,1,0,20240805,20241214

# calendar_dates.txt
"service_id","date","exception_type"
1194,20240805,2
1194,20240812,2
1194,20240806,2
1194,20240813,2
1194,20240807,2
1194,20241120,2
1194,20240808,2
1194,20241003,2
1194,20241031,2
1194,20240809,2
1194,20240810,2

)__");
}

}  // namespace

TEST(loader, merge_inter_src) {
  auto const load = [](timetable& x, import_context& x_ctx) {
    x.date_range_ = {2024_y / August / 5, 2024_y / December / 14};
    register_special_stations(x, x_ctx);
    // 2593432458 and 2593402613 are mostly the same as, except no trips on
    // Thursdays for 2593402613
    load_timetable({}, source_idx_t{0}, line1_2593432458_files(), x, x_ctx);
    load_timetable({}, source_idx_t{1}, line1_2593402613_files(), x, x_ctx);
  };
  auto tt = timetable{};
  auto ctx = loader::import_context{tt};
  load(tt, ctx);

  ASSERT_TRUE(!tt.bitfields_.empty() &&
              tt.bitfields_[bitfield_idx_t{0U}].none());

  // {0}: the second feed's transport days, {1}: routes (merging drops the
  // route left without transports). Feeds and routes only: merging duplicates
  // does not touch the footpaths.
  constexpr auto const kMetricTemplate = std::string_view{
      R"({{"feeds":[)"
      R"({{"idx":0,"firstDay":"2024-08-14","lastDay":"2024-12-13","noLocations":16,"noTrips":1,"transportsXDays":102}},)"
      R"({{"idx":1,"firstDay":"2024-08-14","lastDay":"2024-12-13","noLocations":16,"noTrips":1,"transportsXDays":{0}}})"
      R"(],"noRoutes":{1},"profiles":[]}})"};
  auto const metrics = [](timetable const& x) {
    auto m = get_metrics(x);
    m.profiles_ = {};
    return to_str(m, x);
  };
  // No duplicates removed; No transfers on Thursdays for 2593402613
  auto unmerged = timetable{};
  auto unmerged_ctx = loader::import_context{unmerged};
  load(unmerged, unmerged_ctx);
  finalize(unmerged, unmerged_ctx, false, false);
  EXPECT_EQ(fmt::format(kMetricTemplate, 86, 2), metrics(unmerged));
  finalize(tt, ctx, false, true);
  // With duplicates removed; With transfers on Thursdays for both trips
  EXPECT_EQ(fmt::format(kMetricTemplate, 102, 1), metrics(tt));

  for (auto a = transport_idx_t{0U}; a != tt.next_transport_idx(); ++a) {
    for (auto b = transport_idx_t{0U}; b != tt.next_transport_idx(); ++b) {
      if (a != b) {
        EXPECT_TRUE((tt.bitfields_[tt.transport_traffic_days_[a]] &
                     tt.bitfields_[tt.transport_traffic_days_[b]])
                        .none());
      }
    }
  }

  auto td = transit_realtime::TripDescriptor();

  *td.mutable_trip_id() = "2593432458";
  auto const [r0, t0] = rt::gtfsrt_resolve_run(
      date::sys_days{2024_y / September / 3}, tt, nullptr, source_idx_t{0}, td);
  ASSERT_TRUE(r0.valid());

  *td.mutable_trip_id() = "2593402613";
  auto const [r1, t1] = rt::gtfsrt_resolve_run(
      date::sys_days{2024_y / September / 3}, tt, nullptr, source_idx_t{1}, td);
  ASSERT_TRUE(r1.valid());

  EXPECT_EQ(r0.t_, r1.t_);
  EXPECT_NE(t0, t1);

  for (auto [tr_range_a, tr_range_b] :
       utl::zip(tt.trip_transport_ranges_[trip_idx_t{0U}],
                tt.trip_transport_ranges_[trip_idx_t{1U}])) {
    EXPECT_EQ(tr_range_a.first, tr_range_b.first);
    EXPECT_EQ(tr_range_a.second, tr_range_b.second);
    EXPECT_FALSE(
        tt.bitfields_[tt.transport_traffic_days_[tr_range_a.first]].none());
  }
}

namespace {

// two feeds publishing the same stay-seated service: one block of two trips
// joined at S3, so the resulting transport spans five stops while each trip
// covers only its own half of it
mem_dir stay_seated_files(std::string_view const tag,
                          std::string_view const dates) {
  auto const t = std::string{tag};
  auto const d = std::string{dates};
  return mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
AG_)__" + t + R"__(,Agency )__" +
                       t + R"__(,https://example.com,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
)__" + d + R"__(

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
R_)__" + t + R"__(,AG_)__" +
                       t + R"__(,1,,3

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
S1_)__" + t + R"__(,Stop 1,49.880015,8.664131
S2_)__" + t + R"__(,Stop 2,49.878166,8.661501
S3_)__" + t + R"__(,Stop 3,49.875208,8.658878
S4_)__" + t + R"__(,Stop 4,49.872985,8.655666
S5_)__" + t + R"__(,Stop 5,49.872714,8.650961

# trips.txt
route_id,service_id,trip_id,block_id
R_)__" + t + R"__(,SVC,T1_)__" +
                       t + R"__(,BLK
R_)__" + t + R"__(,SVC,T2_)__" +
                       t + R"__(,BLK

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T1_)__" + t + R"__(,09:00:00,09:00:00,S1_)__" +
                       t + R"__(,1
T1_)__" + t + R"__(,09:10:00,09:10:00,S2_)__" +
                       t + R"__(,2
T1_)__" + t + R"__(,09:20:00,09:20:00,S3_)__" +
                       t + R"__(,3
T2_)__" + t + R"__(,09:20:00,09:20:00,S3_)__" +
                       t + R"__(,1
T2_)__" + t + R"__(,09:30:00,09:30:00,S4_)__" +
                       t + R"__(,2
T2_)__" + t + R"__(,09:40:00,09:40:00,S5_)__" +
                       t + R"__(,3
)__");
}

// the same five-stop run published as a single trip instead of a block, so the
// two feeds disagree about where the run is split
mem_dir unsplit_files(std::string_view const tag,
                      std::string_view const dates) {
  auto const t = std::string{tag};
  auto const d = std::string{dates};
  return mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
AG_)__" + t + R"__(,Agency )__" +
                       t + R"__(,https://example.com,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
)__" + d + R"__(

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
R_)__" + t + R"__(,AG_)__" +
                       t + R"__(,1,,3

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
S1_)__" + t + R"__(,Stop 1,49.880015,8.664131
S2_)__" + t + R"__(,Stop 2,49.878166,8.661501
S3_)__" + t + R"__(,Stop 3,49.875208,8.658878
S4_)__" + t + R"__(,Stop 4,49.872985,8.655666
S5_)__" + t + R"__(,Stop 5,49.872714,8.650961

# trips.txt
route_id,service_id,trip_id,block_id
R_)__" + t + R"__(,SVC,U_)__" +
                       t + R"__(,

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
U_)__" + t + R"__(,09:00:00,09:00:00,S1_)__" +
                       t + R"__(,1
U_)__" + t + R"__(,09:10:00,09:10:00,S2_)__" +
                       t + R"__(,2
U_)__" + t + R"__(,09:20:00,09:20:00,S3_)__" +
                       t + R"__(,3
U_)__" + t + R"__(,09:30:00,09:30:00,S4_)__" +
                       t + R"__(,4
U_)__" + t + R"__(,09:40:00,09:40:00,S5_)__" +
                       t + R"__(,5
)__");
}

// two identical trips in one feed, only the attributes of the second differ
mem_dir attr_split_files(std::string_view const bikes_b,
                         std::string_view const pickup_b) {
  auto const b = std::string{bikes_b};
  auto const p = std::string{pickup_b};
  return mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
AG,Agency,https://example.com,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
SVC,20240902,1

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
R,AG,1,,3

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
S1,Stop 1,49.880015,8.664131
S2,Stop 2,49.878166,8.661501
S3,Stop 3,49.875208,8.658878

# trips.txt
route_id,service_id,trip_id,bikes_allowed
R,SVC,T_A,0
R,SVC,T_B,)__" + b + R"__(

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type
T_A,09:00:00,09:00:00,S1,1,0
T_A,09:10:00,09:10:00,S2,2,0
T_A,09:20:00,09:20:00,S3,3,0
T_B,09:00:00,09:00:00,S1,1,0
T_B,09:10:00,09:10:00,S2,2,)__" +
                       p + R"__(
T_B,09:20:00,09:20:00,S3,3,0
)__");
}

mem_dir rbo500_b_files() {
  return mem_dir::read(R"__(
# trips.txt
"route_id","service_id","trip_id","trip_headsign","trip_short_name","direction_id","block_id","shape_id","wheelchair_accessible","bikes_allowed"
"de:vvo:27-500_3",1171,2593445670,"Bautzen Bahnhof","",1,,50186,0,0
"de:von:27-500_3",1171,2593399038,"Bautzen Bahnhof","",1,,89025,0,0

# routes.txt
"route_id","agency_id","route_short_name","route_long_name","route_type","route_color","route_text_color","route_desc"
"de:vvo:27-500_3",8197,"500","",3,"","",""
"de:von:27-500_3",7874,"500","",3,"","",""

# agency.txt
"agency_id","agency_name","agency_url","agency_timezone","agency_lang","agency_phone"
8197,"RBO-Busverkehr","https://www.delfi.de","Europe/Berlin","",""
7874,"RBO-Bus","https://www.delfi.de","Europe/Berlin","",""

# stop_times.txt
"trip_id","arrival_time","departure_time","stop_id","stop_sequence","pickup_type","drop_off_type","stop_headsign"
2593445670,12:32:00,12:32:00,"de:14625:8000:3:3",0,0,0,""
2593445670,12:34:00,12:34:00,"de:14625:8010:1:1",1,0,0,""
2593445670,12:36:00,12:36:00,"de:14625:8041:1:2",2,0,0,""
2593445670,12:38:00,12:38:00,"de:14625:8044:0:8",3,0,0,""
2593445670,12:42:00,12:42:00,"de:14625:8063:0:2",4,0,0,""
2593445670,12:48:00,12:48:00,"de:14625:6954:1:2",5,0,0,""
2593445670,12:53:00,12:53:00,"de:14625:6967:1:2",6,0,0,""
2593445670,12:56:00,12:56:00,"de:14625:6969:1:2",7,0,0,""
2593445670,12:58:00,12:58:00,"de:14625:7721:0:2",8,0,0,""
2593445670,13:00:00,13:00:00,"de:14625:7720:0:2",9,0,0,""
2593445670,13:03:00,13:03:00,"de:14625:7733:0:2",10,0,0,""
2593445670,13:05:00,13:05:00,"de:14625:7692:0:2",11,0,0,""
2593445670,13:07:00,13:07:00,"de:14625:7689:0:2",12,0,0,""
2593445670,13:08:00,13:08:00,"de:14625:7687:0:2",13,0,0,""
2593445670,13:11:00,13:11:00,"de:14625:7685:0:2",14,0,0,""
2593445670,13:13:00,13:13:00,"de:14625:7770:0:2",15,0,0,""
2593445670,13:15:00,13:15:00,"de:14625:7661:0:2",16,0,0,""
2593445670,13:17:00,13:17:00,"de:14625:7652:0:2",17,0,0,""
2593445670,13:19:00,13:19:00,"de:14625:7577:0:2",18,0,0,""
2593445670,13:20:00,13:20:00,"de:14625:7578:0:2",19,0,0,""
2593445670,13:23:00,13:23:00,"de:14625:7507:0:2",20,0,0,""
2593445670,13:26:00,13:26:00,"de:14625:7502:0:2",21,0,0,""
2593445670,13:28:00,13:28:00,"de:14625:7555:0:2",22,0,0,""
2593445670,13:30:00,13:30:00,"de:14625:7501:0:9",23,0,0,""
2593445670,13:31:00,13:31:00,"de:14625:7500:3:1",24,0,0,""
2593399038,12:32:00,12:32:00,"de:14625:8000:3:3",0,0,0,""
2593399038,12:34:00,12:34:00,"de:14625:8010:1:1",1,0,0,""
2593399038,12:36:00,12:36:00,"de:14625:8041:0:2",2,0,0,""
2593399038,12:38:00,12:38:00,"de:14625:8044:0:8",3,0,0,""
2593399038,12:42:00,12:42:00,"de:14625:8063:0:2_G",4,0,0,""
2593399038,12:48:00,12:48:00,"de:14625:6954:1:2_G",5,0,0,""
2593399038,12:53:00,12:53:00,"de:14625:6967:1:2",6,0,0,""
2593399038,12:56:00,12:56:00,"de:14625:6969:1:2",7,0,0,""
2593399038,12:58:00,12:58:00,"de:14625:7721:0:2_G",8,0,0,""
2593399038,13:00:00,13:00:00,"de:14625:7720:0:2_G",9,0,0,""
2593399038,13:03:00,13:03:00,"de:14625:7733:0:2",10,0,0,""
2593399038,13:05:00,13:05:00,"de:14625:7692:0:2_G",11,0,0,""
2593399038,13:07:00,13:07:00,"de:14625:7689:0:2_G",12,0,0,""
2593399038,13:08:00,13:08:00,"de:14625:7687:0:2_G",13,0,0,""
2593399038,13:11:00,13:11:00,"de:14625:7685:0:2_G",14,0,0,""
2593399038,13:13:00,13:13:00,"de:14625:7770:0:2_G",15,0,0,""
2593399038,13:15:00,13:15:00,"de:14625:7661:0:4",16,0,0,""
2593399038,13:17:00,13:17:00,"de:14625:7652:0:2_G",17,0,0,""
2593399038,13:19:00,13:19:00,"de:14625:7577:0:2_G",18,0,0,""
2593399038,13:20:00,13:20:00,"de:14625:7578:0:2_G",19,0,0,""
2593399038,13:23:00,13:23:00,"de:14625:7507:0:2_G",20,0,0,""
2593399038,13:26:00,13:26:00,"de:14625:7502:0:2_G",21,0,0,""
2593399038,13:28:00,13:28:00,"de:14625:7555:0:2_G",22,0,0,""
2593399038,13:30:00,13:30:00,"de:14625:7501:0:9_G",23,0,0,""
2593399038,13:31:00,13:31:00,"de:14625:7500:3:1",24,0,0,""

# stops.txt
"stop_id","stop_code","stop_name","stop_desc","stop_lat","stop_lon","location_type","parent_station","wheelchair_boarding","platform_code","level_id"
"de:14625:7500:3:1","","Bautzen Bahnhof","Bus","51.173723000000","14.429764000000",0,,0,"1","2"
"de:14625:7501:0:9","","Bautzen August-Bebel-Pl (ZOB)",,"51.177017000000","14.433968000000",0,,0,"",""
"de:14625:7507:0:2","","Bautzen Fiedlerstraße",,"51.180633000000","14.415202000000",0,,0,"",""
"de:14625:7577:0:2","","Bautzen Hoyerswerdaer Straße",,"51.196189000000","14.409480000000",0,,0,"",""
"de:14625:7652:0:2","","Kleinwelka Gasthof",,"51.212827000000","14.393418000000",0,,0,"",""
"de:14625:7661:0:2","","Cölln Goldene Höhe",,"51.223225000000","14.388289000000",0,,0,"",""
"de:14625:7770:0:2","","Schwarzadler",,"51.235145000000","14.372020000000",0,,0,"",""
"de:14625:7555:0:2","","Bautzen Taucherstraße/Friedhof",,"51.180492000000","14.437436000000",0,,0,"",""
"de:14625:7502:0:2","","Bautzen Lauengraben",,"51.179698000000","14.425955000000",0,,0,"",""
"de:14625:7685:0:2","","Luga (b Neschwitz) B 96",,"51.247967000000","14.356273000000",0,,0,"",""
"de:14625:7687:0:2","","Holscha B 96",,"51.266941000000","14.344837000000",0,,0,"",""
"de:14625:7689:0:2","","Neudorf (b Neschwitz) B96",,"51.275427000000","14.339807000000",0,,0,"",""
"de:14625:7733:0:2","","Königswartha Kirchplatz","Königswartha Kirchplatz","51.309672000000","14.328452000000",0,,0,"2","2"
"de:14625:8041:1:2","","Hoyersw. Albert-Einstein-Str.",,"51.438741000000","14.256093000000",0,,0,"",""
"de:14625:8010:1:1","","Hoyerswerda Behördenpark","Haltestelle","51.435135000000","14.246202000000",0,,0,"1","2"
"de:14625:6969:1:2","","Wartha (b Königswartha) B 96","Haltestelle","51.350254000000","14.326395000000",0,,0,"2","2"
"de:14625:7578:0:2","","Bautzen Abzw Seidau",,"51.192108000000","14.411555000000",0,,0,"",""
"de:14625:7721:0:2","","Caminau Kaolinwerk",,"51.336983000000","14.342116000000",0,,0,"",""
"de:14625:6954:1:2","","Maukendorf, B96",,"51.396848000000","14.294685000000",0,,0,"",""
"de:14625:7720:0:2","","Caminau Dorf",,"51.327851000000","14.341118000000",0,,0,"",""
"de:14625:6967:1:2","","Groß Särchen Cafe","Haltestelle","51.365288000000","14.310243000000",0,,0,"2","2"
"de:14625:8063:0:2","","Hoyerswerda Straße E",,"51.430806000000","14.285944000000",0,,0,"",""
"de:14625:8044:0:8","","Hoyerswerda Lausitzer Platz","Hoyerswerda Lausitzer Platz","51.438416000000","14.263486000000",0,,0,"8","2"
"de:14625:7692:0:2","","Zescha B 96",,"51.292294000000","14.328138000000",0,,0,"",""
"de:14625:8000:3:3","","Hoyerswerda Bahnhof","Bus","51.433460000000","14.231371000000",0,,0,"3","2"
"de:14625:7501:0:9_G","","Bautzen August-Bebel-Pl (ZOB)",,"51.177006000000","14.433986000000",0,,0,"",""
"de:14625:7507:0:2_G","","Bautzen Fiedlerstraße",,"51.180734000000","14.415077000000",0,,0,"",""
"de:14625:7577:0:2_G","","Bautzen Hoyerswerdaer Straße",,"51.196330000000","14.409372000000",0,,0,"",""
"de:14625:7652:0:2_G","","Kleinwelka Gasthof",,"51.212832000000","14.393337000000",0,,0,"",""
"de:14625:7661:0:4","","Cölln Goldene Höhe",,"51.223630000000","14.387202000000",0,,0,"",""
"de:14625:8041:0:2","","Hoyersw. Albert-Einstein-Str.",,"51.438696000000","14.256057000000",0,,0,"",""
"de:14625:6954:1:2_G","","Maukendorf, B96",,"51.396848000000","14.294685000000",0,,0,"",""
"de:14625:7685:0:2_G","","Luga (b Neschwitz) B 96",,"51.248051000000","14.356183000000",0,,0,"",""
"de:14625:7502:0:2_G","","Bautzen Lauengraben",,"51.179692000000","14.425848000000",0,,0,"",""
"de:14625:7687:0:2_G","","Holscha B 96",,"51.266963000000","14.344748000000",0,,0,"",""
"de:14625:7689:0:2_G","","Neudorf (b Neschwitz) B96",,"51.275545000000","14.339726000000",0,,0,"",""
"de:14625:7578:0:2_G","","Bautzen Abzw Seidau",,"51.192114000000","14.411474000000",0,,0,"",""
"de:14625:7692:0:2_G","","Zescha B 96",,"51.292396000000","14.328066000000",0,,0,"",""
"de:14625:7721:0:2_G","","Caminau Kaolinwerk",,"51.337006000000","14.342080000000",0,,0,"",""
"de:14625:7770:0:2_G","","Schwarzadler",,"51.235207000000","14.371913000000",0,,0,"",""
"de:14625:7720:0:2_G","","Caminau Dorf",,"51.327896000000","14.341029000000",0,,0,"",""
"de:14625:7555:0:2_G","","Bautzen Taucherstraße/Friedhof",,"51.180503000000","14.437472000000",0,,0,"",""
"de:14625:8063:0:2_G","","Hoyerswerda Straße E",,"51.430806000000","14.285944000000",0,,0,"",""

# calendar.txt
"service_id","monday","tuesday","wednesday","thursday","friday","saturday","sunday","start_date","end_date"
1171,1,1,1,1,1,0,0,20240805,20241214

# calendar_dates.txt
"service_id","date","exception_type"
1171,20240805,2
1171,20240812,2
1171,20240806,2
1171,20240813,2
1171,20240807,2
1171,20241120,2
1171,20240808,2
1171,20241003,2
1171,20241031,2
1171,20240809,2

)__");
}

}  // namespace

TEST(loader, merge_reflexive_matching) {
  timetable tt;
  auto ctx = loader::import_context{tt};
  register_special_stations(tt, ctx);
  tt.date_range_ = {2024_y / August / 5, 2024_y / December / 14};
  auto const src_idx = source_idx_t{0};
  load_timetable({}, src_idx, rbo500_b_files(), tt, ctx);

  ASSERT_TRUE(!tt.bitfields_.empty() &&
              tt.bitfields_[bitfield_idx_t{0U}].none());

  finalize(tt, ctx, true, false);

  for (auto a = transport_idx_t{0U}; a != tt.next_transport_idx(); ++a) {
    for (auto b = transport_idx_t{0U}; b != tt.next_transport_idx(); ++b) {
      if (a != b) {
        EXPECT_TRUE((tt.bitfields_[tt.transport_traffic_days_[a]] &
                     tt.bitfields_[tt.transport_traffic_days_[b]])
                        .none());
      }
    }
  }

  auto td = transit_realtime::TripDescriptor();

  *td.mutable_trip_id() = "2593445670";
  auto const [r0, t0] = rt::gtfsrt_resolve_run(
      date::sys_days{2024_y / September / 3}, tt, nullptr, source_idx_t{0}, td);
  ASSERT_TRUE(r0.valid());

  *td.mutable_trip_id() = "2593399038";
  auto const [r1, t1] = rt::gtfsrt_resolve_run(
      date::sys_days{2024_y / September / 3}, tt, nullptr, source_idx_t{0}, td);
  ASSERT_TRUE(r1.valid());

  EXPECT_EQ(r0.t_, r1.t_);
  EXPECT_NE(t0, t1);

  for (auto [tr_range_a, tr_range_b] :
       utl::zip(tt.trip_transport_ranges_[trip_idx_t{0U}],
                tt.trip_transport_ranges_[trip_idx_t{1U}])) {
    EXPECT_EQ(tr_range_a.first, tr_range_b.first);
    EXPECT_EQ(tr_range_a.second, tr_range_b.second);
    EXPECT_FALSE(
        tt.bitfields_[tt.transport_traffic_days_[tr_range_a.first]].none());
  }
}

// merging must not rewrite a trip's stop range: a stay-seated trip covers only
// part of the transport, and gtfsrt_resolve_run identifies it by the departure
// at stop_range.from_
TEST(loader, merge_stay_seated_keeps_stop_range) {
  auto tt = timetable{};
  auto ctx = loader::import_context{tt};
  tt.date_range_ = {2024_y / September / 1, 2024_y / September / 6};
  register_special_stations(tt, ctx);
  load_timetable({}, source_idx_t{0},
                 stay_seated_files("a", "SVC,20240902,1\nSVC,20240903,1"), tt,
                 ctx);
  load_timetable({}, source_idx_t{1},
                 stay_seated_files("b", "SVC,20240903,1\nSVC,20240904,1"), tt,
                 ctx);

  // the fixture is only meaningful if a trip really starts mid-transport
  auto n_mid_route = 0U;
  for (auto trp = trip_idx_t{0U}; trp != ctx.trip_transport_ranges_.size();
       ++trp) {
    for (auto const& [t, r] : ctx.trip_transport_ranges_[trp]) {
      if (r.from_ != 0U) {
        ++n_mid_route;
      }
    }
  }
  ASSERT_NE(0U, n_mid_route) << "fixture did not produce a stay-seated block";

  finalize(tt, ctx, false, true);

  auto n_extra = 0U;
  for (auto trp = trip_idx_t{0U}; trp != tt.trip_transport_ranges_.size();
       ++trp) {
    n_extra +=
        static_cast<unsigned>(tt.trip_transport_ranges_[trp].size()) - 1U;
  }
  ASSERT_NE(0U, n_extra) << "no trip was pointed at a second transport";

  for (auto trp = trip_idx_t{0U}; trp != tt.trip_transport_ranges_.size();
       ++trp) {
    auto const ranges = tt.trip_transport_ranges_[trp];
    if (ranges.empty()) {
      continue;
    }
    auto const expected = ranges[0].second;
    for (auto const& [t, r] : ranges) {
      EXPECT_EQ(expected, r)
          << "trip " << to_idx(trp) << " points at transport " << to_idx(t)
          << " with a different part of the run";
    }
  }
}

// one feed splits the run into a stay-seated block, the other publishes it
// whole. the stop ranges are indices into a stop sequence both transports
// share, so each trip keeps its own part no matter how the other feed splits.
TEST(loader, merge_stay_seated_different_split) {
  auto tt = timetable{};
  auto ctx = loader::import_context{tt};
  tt.date_range_ = {2024_y / September / 1, 2024_y / September / 6};
  register_special_stations(tt, ctx);
  load_timetable({}, source_idx_t{0},
                 stay_seated_files("a", "SVC,20240902,1\nSVC,20240903,1"), tt,
                 ctx);
  load_timetable({}, source_idx_t{1},
                 unsplit_files("b", "SVC,20240903,1\nSVC,20240904,1"), tt, ctx);

  auto const range_of = [&](trip_idx_t const trp) {
    return ctx.trip_transport_ranges_[trp][0].second;
  };
  auto const before = utl::to_vec(
      interval{trip_idx_t{0U}, trip_idx_t{ctx.trip_transport_ranges_.size()}},
      range_of);

  finalize(tt, ctx, false, true);

  // the merge has to have actually pointed a trip at the other transport,
  // otherwise this proves nothing
  auto n_extra = 0U;
  for (auto trp = trip_idx_t{0U}; trp != tt.trip_transport_ranges_.size();
       ++trp) {
    n_extra +=
        static_cast<unsigned>(tt.trip_transport_ranges_[trp].size()) - 1U;
  }
  ASSERT_NE(0U, n_extra) << "no trip was pointed at a second transport";

  for (auto trp = trip_idx_t{0U}; trp != tt.trip_transport_ranges_.size();
       ++trp) {
    for (auto const& [t, r] : tt.trip_transport_ranges_[trp]) {
      EXPECT_EQ(before[to_idx(trp)], r)
          << "trip " << to_idx(trp) << " changed its part of the run";
    }
  }
}

// the JSON dump has to be valid and carry the per-feed and per-agency numbers
TEST(loader, merge_stats_json) {
  auto tt = timetable{};
  auto ctx = loader::import_context{tt};
  tt.date_range_ = {2024_y / September / 1, 2024_y / September / 6};
  register_special_stations(tt, ctx);
  load_timetable({}, source_idx_t{0},
                 stay_seated_files("a", "SVC,20240902,1\nSVC,20240903,1"), tt,
                 ctx);
  load_timetable({}, source_idx_t{1},
                 unsplit_files("b", "SVC,20240903,1\nSVC,20240904,1"), tt, ctx);

  // relative to the test's working directory: a fixed name in the shared
  // temp dir is owned by whoever runs the suite on this machine first
  auto const dir = std::filesystem::path{"nigiri_merge_stats"};
  std::filesystem::remove_all(dir);

  auto opt = finalize_options{};
  opt.merge_dupes_intra_src_ = false;
  opt.merge_dupes_inter_src_ = true;
  opt.merge_stats_dir_ = dir;
  opt.src_tags_ = {"feed-a", "feed-b"};
  finalize(tt, ctx, opt);

  auto const out = dir / "merge_stats.json";
  ASSERT_TRUE(std::filesystem::exists(out));
  ASSERT_TRUE(std::filesystem::exists(dir / "merge_stats.html"));
  auto const doc = boost::json::parse(
      std::string{std::istreambuf_iterator<char>{
                      *std::make_unique<std::ifstream>(out).get()},
                  std::istreambuf_iterator<char>{}});
  auto const& o = doc.as_object();
  EXPECT_TRUE(o.contains("merges"));
  EXPECT_TRUE(o.contains("sources"));
  EXPECT_TRUE(o.contains("source_pairs"));
  EXPECT_TRUE(o.contains("providers"));
  EXPECT_TRUE(o.contains("provider_pairs"));
  EXPECT_NE(0U, o.at("merges").to_number<std::uint32_t>());
  EXPECT_EQ(2U, o.at("sources").as_array().size());
  EXPECT_FALSE(o.at("source_pairs").as_array().empty());
  EXPECT_FALSE(o.at("providers").as_array().empty());

  // feeds are named by their tag, never by a bare index
  EXPECT_EQ("feed-a", o.at("sources").as_array()[0].at("src").as_string());
  EXPECT_EQ("feed-b", o.at("sources").as_array()[1].at("src").as_string());
  for (auto const& e : o.at("source_pairs").as_array()) {
    EXPECT_TRUE(e.at("a").as_string() == "feed-a" ||
                e.at("a").as_string() == "feed-b");
  }
}

TEST(loader, merge_intra_src_attrs_differ) {
  // merged transports are dropped
  auto const n_transports = [](std::string_view const bikes_b,
                               std::string_view const pickup_b) {
    return loader::load(attr_split_files(bikes_b, pickup_b),
                        {2024_y / September / 1, 2024_y / September / 6},
                        {.merge_dupes_intra_src_ = true,
                         .merge_dupes_inter_src_ = false})
        .transport_traffic_days_.size();
  };

  // control: identical attributes -> merged
  EXPECT_EQ(1U, n_transports("0", "0"));

  // bikes_allowed / pickup_type differ -> kept apart
  EXPECT_EQ(2U, n_transports("1", "0"));
  EXPECT_EQ(2U, n_transports("0", "1"));
}

TEST(loader, merge_identical_on_other_days) {
  // T1 and T2: same times on different days (a trip per date), T3 later
  auto const tt =
      loader::load(mem_dir::read(test::feed(
                       {{"A", 50.0, 6.0}, {"B", 50.0, 6.5}},
                       {{"T1", "R", {{"A", "09:00"}, {"B", "09:20"}}},
                        {"T2", "R", {{"A", "09:00"}, {"B", "09:20"}}, {}, 1U},
                        {"T3", "R", {{"A", "10:00"}, {"B", "10:20"}}, {}, 1U}},
                       "")),
                   {test::kDay, test::kDay + date::days{2}},
                   {.merge_dupes_intra_src_ = true,
                    .merge_dupes_inter_src_ = false,
                    .merge_identical_ = true});

  // T1 + T2 -> one transport running on both days, T3 stays; the absorbed
  // transport is dropped
  ASSERT_EQ(2U, tt.transport_traffic_days_.size());

  auto td = transit_realtime::TripDescriptor();
  auto const resolve = [&](char const* id, date::sys_days const day) {
    *td.mutable_trip_id() = id;
    return rt::gtfsrt_resolve_run(day, tt, nullptr, source_idx_t{0}, td).first;
  };
  auto const t1 = resolve("T1", test::kDay);
  auto const t2 = resolve("T2", test::kDay + date::days{1});
  auto const t3 = resolve("T3", test::kDay + date::days{1});
  ASSERT_TRUE(t1.valid() && t2.valid() && t3.valid());
  EXPECT_EQ(t1.t_.t_idx_, t2.t_.t_idx_);
  EXPECT_NE(t1.t_.day_, t2.t_.day_);
  EXPECT_NE(t2.t_.t_idx_, t3.t_.t_idx_);
}

// Transfer rules hang on the transport's own trips: the duplicate dropped on
// the shared days copies its rules to the one keeping them (B2 = B: same stop).
// (transfer_type 3: a ban is never folded into the stop pair's default, unlike
// a min_transfer_time held by the majority)
TEST(loader, merge_keeps_transfer_rules) {
  struct test_case {
    std::string_view t2_stop_;
    std::string_view transfers_;
    unsigned n_transports_;  // T1 + T2 (merged or not), T3
    unsigned n_rules_;  // trip rules of all of them (own and copies)
  };
  for (auto const& [t2_stop, transfers, n_transports, n_rules] :
       {// T2 is dropped on the shared days: its rules are copied to T1 (T1 gets
        // them as its own)
        test_case{"B", "B,B,3,,,,T1,T3\n", 2U, 2U},
        test_case{"B", "B,B,3,,,,T2,T3\n", 2U, 2U},
        test_case{"B", "B,B,3,,,,T1,T3\nB,B,3,,,,T2,T3\n", 2U, 4U},
        // B2 = B: a copy of T2@B2-T3@B at B for T1 (+ T3)
        test_case{"B2", "B,B,3,,,,T1,T3\nB2,B,3,,,,T2,T3\n", 2U, 5U}}) {
    auto const tt = loader::load(
        mem_dir::read(
            test::feed({{"A", 50.0, 6.0},
                        {"B", 50.0, 6.5},
                        {"B2", 50.0, 6.5005},
                        {"C", 50.0, 7.0}},
                       {{"T1", "R", {{"A", "10:00"}, {"B", "10:30"}}},
                        {"T2", "R", {{"A", "10:00"}, {t2_stop, "10:30"}}},
                        {"T3", "R3", {{"B", "10:40"}, {"C", "11:00"}}}},
                       transfers)),
        {test::kDay, test::kDay + date::days{1}},
        {.merge_dupes_intra_src_ = true, .merge_dupes_inter_src_ = false});

    auto n = 0U;
    auto n_trip_rules = std::size_t{0U};
    for (auto t = transport_idx_t{0U}; t != tt.next_transport_idx(); ++t) {
      if (tt.bitfields_[tt.transport_traffic_days_[t]].any()) {
        ++n;
        EXPECT_TRUE(has_transfer_rules(tt, t)) << transfers << t;
        n_trip_rules +=
            get_trip_rules(
                tt, tt.merged_trips_[tt.transport_to_trip_section_[t].front()]
                        .front())
                .trip_.size();
      }
    }
    EXPECT_EQ(n_transports, n) << transfers;
    EXPECT_EQ(n_rules, n_trip_rules) << transfers;
  }
}

// Duplicates from two feeds stop at different stops of the same station:
// merged, their stops are the same stops for transfer rules. Feed 0 bans the
// walk X0 -> B0 from T0 to U0 (trip rule) or for all trips (stop rule), feed 1
// has no ban. Feed 1 has two stops for B0 (U1 at B1, U1b at B1b): B0 = B1 and
// B0 = B1b. Feed 1's trips also run the next day: they keep the shared day.
TEST(loader, merge_transfer_rules_across_feeds) {
  struct test_case {
    std::string_view f0_transfers_;
    std::string_view f1_transfers_;
    std::optional<unixtime_t> merged_;  // arrival with merging
  };
  for (auto const& [f0_transfers, f1_transfers, merged] :
       {// t@A-u@B: the rules of T0 and U0 are copied to T1 and U1 (feed 1's
        // timed transfers make them have rules). U0b has no ban: T1 -> U1b.
        test_case{"X0,B0,3,,,,T0,U0\n", "X1,X1,1,,,,T1,V1\nB1,B1,1,,,,W1,U1\n",
                  test::at("11:20")},
        // A-B, no rule in feed 1: no walk X1 -> B1, X1 -> B1b.
        test_case{"X0,B0,3,,,,,\n", "", std::nullopt}}) {
    auto const f0 = mem_dir::read(
        test::feed({{"A0", 50.0, 6.0},
                    {"X0", 50.0, 6.5},
                    {"B0", 50.0, 6.5005},
                    {"C0", 50.0, 7.0}},
                   {{"T0", "R0", {{"A0", "10:05"}, {"X0", "10:30"}}},
                    {"U0", "R0U", {{"B0", "10:40"}, {"C0", "11:00"}}},
                    {"U0b", "R0U", {{"B0", "11:00"}, {"C0", "11:20"}}}},
                   f0_transfers));
    auto const f1 = mem_dir::read(test::feed(
        {{"A1", 50.0, 6.0001},
         {"X1", 50.0, 6.5001},
         {"B1", 50.0, 6.5006},
         {"B1b", 50.0, 6.5004},
         {"C1", 50.0, 7.0001},
         {"D1", 51.0, 7.5},
         {"E1", 49.0, 6.5}},
        {{"T1", "R1", {{"A1", "10:05"}, {"X1", "10:30"}}, {}, 0U, 2U},
         {"U1", "R1U", {{"B1", "10:40"}, {"C1", "11:00"}}, {}, 0U, 2U},
         {"U1b", "R1U", {{"B1b", "11:00"}, {"C1", "11:20"}}, {}, 0U, 2U},
         {"V1", "R1V", {{"X1", "10:45"}, {"D1", "11:10"}}},
         {"W1", "R1W", {{"E1", "10:00"}, {"B1", "10:20"}}}},
        f1_transfers));

    auto const arrival_at_c = [&](bool const merge) {
      auto const tt = loader::load(
          std::vector<loader::dir_source>{{f0, {}}, {f1, {}}},
          {test::kDay, test::kDay + date::days{2}},
          {.merge_dupes_intra_src_ = merge, .merge_dupes_inter_src_ = merge});
      return test::arrival(test::raptor_search(
          tt, nullptr,
          routing::query{
              .start_time_ = test::at("10:00"),
              .start_ = {{test::lidx(tt, "A0"), 0_minutes, 0U}},
              .destination_ = {
                  {test::lidx(tt, "C0"), 0_minutes, 0U},
                  {test::lidx(tt, "C1", source_idx_t{1U}), 0_minutes, 0U}}}));
    };
    EXPECT_EQ(test::at("11:00"), arrival_at_c(false))  // X0 -> B1: no ban
        << f0_transfers;
    EXPECT_EQ(merged, arrival_at_c(true)) << f0_transfers;
  }
}

// A route rule of a dropped transport, copied to the survivor of another feed:
// R0@X0 -> R0U@B0 (10 min, more specific than the 2 min default) for T1 at X1
// -> U1 at B1. It holds for the transfer time after routing, too: the walk X1
// -> B1 takes 10 min (the default copied to X1 -> B1: 2 min).
TEST(loader, merge_copies_route_rule_for_transfer_time) {
  auto const f0 = mem_dir::read(
      test::feed({{"A0", 50.0, 6.0},
                  {"X0", 50.0, 6.5},
                  {"B0", 50.0, 6.5005},
                  {"C0", 50.0, 7.0}},
                 {{"T0", "R0", {{"A0", "10:05"}, {"X0", "10:30"}}},
                  {"U0", "R0U", {{"B0", "10:40"}, {"C0", "11:00"}}}},
                 "X0,B0,2,120,,,,\nX0,B0,2,600,R0,R0U,,\n"));
  auto const f1 = mem_dir::read(test::feed(
      {{"A1", 50.0, 6.0001},
       {"X1", 50.0, 6.5001},
       {"B1", 50.0, 6.5006},
       {"C1", 50.0, 7.0001}},
      {{"T1", "R1", {{"A1", "10:05"}, {"X1", "10:30"}}, {}, 0U, 2U},
       {"U1", "R1U", {{"B1", "10:40"}, {"C1", "11:00"}}, {}, 0U, 2U}},
      ""));
  auto const tt = loader::load(
      std::vector<loader::dir_source>{{f0, {}}, {f1, {}}},
      {test::kDay, test::kDay + date::days{2}},
      {.merge_dupes_intra_src_ = true, .merge_dupes_inter_src_ = true});

  auto const res = test::raptor_search(
      tt, nullptr,
      routing::query{
          .start_time_ = test::at("10:00"),
          .start_ = {{test::lidx(tt, "A1", source_idx_t{1U}), 0_minutes, 0U}},
          .destination_ = {
              {test::lidx(tt, "C1", source_idx_t{1U}), 0_minutes, 0U}}});
  ASSERT_EQ(1U, res.size());
  auto const& legs = begin(res)->legs_;
  ASSERT_EQ(3U, legs.size());  // T1, walk X1 -> B1, U1
  auto const* walk = std::get_if<footpath>(&legs[1].uses_);
  ASSERT_NE(nullptr, walk);
  EXPECT_EQ(duration_t{10}, walk->duration());
}

// The same trip T<i> in feed i, at slightly shifted stops, on the days
// [day, day + n_days).
mem_dir same_trip_feed(unsigned const i,
                       unsigned const day,
                       unsigned const n_days) {
  auto const a = fmt::format("A{}", i);
  auto const b = fmt::format("B{}", i);
  auto const trip = fmt::format("T{}", i);
  auto const d = 0.0001 * i;
  return mem_dir::read(test::feed(
      {{a, 50.0, 6.0 + d}, {b, 50.0, 6.5 + d}},
      {{trip, "R", {{a, "09:00"}, {b, "09:20"}}, {}, day, n_days}}, ""));
}

timetable load_same_trip(mem_dir const& f0,
                         mem_dir const& f1,
                         mem_dir const& f2) {
  return loader::load(
      std::vector<loader::dir_source>{{f0, {}}, {f1, {}}, {f2, {}}},
      {test::kDay, test::kDay + date::days{3}},
      {.merge_dupes_intra_src_ = true, .merge_dupes_inter_src_ = true});
}

// Whether a realtime update for T<i> on the day finds a transport.
bool resolves(timetable const& tt, unsigned const i, unsigned const day) {
  auto td = transit_realtime::TripDescriptor();
  *td.mutable_trip_id() = fmt::format("T{}", i);
  return rt::gtfsrt_resolve_run(test::kDay + date::days{day}, tt, nullptr,
                                source_idx_t{i}, td)
      .first.valid();
}

// T0 merged into T1, then T1 into T2: T0 moves on to T2.
TEST(loader, merge_chain_moves_trips_to_survivor) {
  auto const f0 = same_trip_feed(0U, 0U, 1U);
  auto const f1 = same_trip_feed(1U, 0U, 1U);
  auto const f2 = same_trip_feed(2U, 0U, 1U);
  auto const tt = load_same_trip(f0, f1, f2);
  EXPECT_TRUE(resolves(tt, 0U, 0U));
  EXPECT_TRUE(resolves(tt, 1U, 0U));
  EXPECT_TRUE(resolves(tt, 2U, 0U));
}

// T0 (day 1) merged into T1 (days 0-1), then T1 and T2 (days 1-2) share
// day 1: T0 follows day 1 too.
TEST(loader, merge_overlap_moves_merged_trips) {
  auto const f0 = same_trip_feed(0U, 1U, 1U);
  auto const f1 = same_trip_feed(1U, 0U, 2U);
  auto const f2 = same_trip_feed(2U, 1U, 2U);
  auto const tt = load_same_trip(f0, f1, f2);
  EXPECT_TRUE(resolves(tt, 0U, 1U));
  EXPECT_TRUE(resolves(tt, 1U, 0U));
  EXPECT_TRUE(resolves(tt, 1U, 1U));
  EXPECT_TRUE(resolves(tt, 2U, 1U));
  EXPECT_TRUE(resolves(tt, 2U, 2U));
}

// Transitous issue 2848: gondola feed i, a cabin every 30 s from 08:30 to 08:40
// (frequencies.txt, one trip T<i> with an 8 min ride, stops shifted by
// 0.0001 * i degrees). The loader rounds the headway to 1 min: ten runs of
// the same trip at 08:30, 08:31, .., 08:39, each one an own transport.
mem_dir gondola_feed(unsigned const i) {
  auto const d = 0.0001 * i;
  return mem_dir::read(fmt::format(R"(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
A{0},Gondola,https://example.com,Europe/Berlin

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
S{0},1,1,1,1,1,1,1,20190501,20190501

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
R{0},A{0},,Gondola,6

# stops.txt
stop_id,stop_name,stop_lat,stop_lon
BOTTOM{0},Bottom,45.126026,{1}
TOP{0},Top,45.127320,{2}

# trips.txt
route_id,service_id,trip_id
R{0},S{0},T{0}

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
T{0},08:30:00,08:30:00,BOTTOM{0},1
T{0},08:38:00,08:38:00,TOP{0},2

# frequencies.txt
trip_id,start_time,end_time,headway_secs,exact_times
T{0},08:30:00,08:40:00,30,0
)",
                                   i, 6.038039 + d, 6.072457 + d));
}

// Whether a realtime update for T<i> with start_time hh:mm finds a run that
// departs at hh:mm (Europe/Berlin) on kDay.
bool resolves_run(timetable const& tt,
                  unsigned const i,
                  std::string_view const hhmm) {
  auto td = transit_realtime::TripDescriptor();
  *td.mutable_trip_id() = fmt::format("T{}", i);
  *td.mutable_start_date() = "20190501";
  *td.mutable_start_time() = fmt::format("{}:00", hhmm);
  auto const r =
      rt::gtfsrt_resolve_run(test::kDay, tt, nullptr, source_idx_t{i}, td)
          .first;
  return r.valid() && tt.event_time(r.t_, r.stop_range_.from_,
                                    event_type::kDep) == test::at(hhmm);
}

constexpr auto const kGondolaRuns =
    std::array{"08:30", "08:31", "08:32", "08:33", "08:34",
               "08:35", "08:36", "08:37", "08:38", "08:39"};

// One feed: neighbouring runs differ by exactly 1 min at every event, which is
// within the merge threshold. They are still no duplicates of each other:
// they are different runs of the same trip. Before the fix, 08:30 was merged
// into 08:31, that one into 08:32, and so on: only 08:39 was left (in the
// issue: only the last run of the day, 17:59).
TEST(loader, merge_keeps_frequency_runs) {
  auto const tt =
      loader::load(gondola_feed(0U), {test::kDay, test::kDay + date::days{1}},
                   {.merge_dupes_intra_src_ = true});

  // All ten runs are left, one transport each, and the trip finds each one.
  EXPECT_EQ(10U, tt.transport_traffic_days_.size());
  for (auto const hhmm : kGondolaRuns) {
    EXPECT_TRUE(resolves_run(tt, 0U, hhmm)) << hhmm;
  }
}

// Two feeds with the same gondola: run k of T0 is a duplicate of run k of T1
// (same times), but also within the threshold of runs k - 1 and k + 1. Once
// 08:30 of T0 is merged into 08:30 of T1, that transport carries T0: 08:31 of
// T0 must not be merged into it as well (it would be two runs of T0 on one
// transport), but into 08:31 of T1.
TEST(loader, merge_frequency_runs_across_feeds) {
  auto const tt = loader::load(
      std::vector<loader::dir_source>{{gondola_feed(0U), {}},
                                      {gondola_feed(1U), {}}},
      {test::kDay, test::kDay + date::days{1}},
      {.merge_dupes_intra_src_ = true, .merge_dupes_inter_src_ = true});

  // Both feeds collapse into one set of ten runs.
  EXPECT_EQ(10U, tt.transport_traffic_days_.size());

  // Each run of both trips is found at its own time.
  for (auto const i : {0U, 1U}) {
    for (auto const hhmm : kGondolaRuns) {
      EXPECT_TRUE(resolves_run(tt, i, hhmm)) << "T" << i << " " << hhmm;
    }
  }
}

timetable load_merged(std::string const& feed) {
  auto const dir = mem_dir::read(feed);
  return loader::load(
      std::vector<loader::dir_source>{{dir, {}}},
      {test::kDay, test::kDay + date::days{1}},
      {.merge_dupes_intra_src_ = true, .merge_dupes_inter_src_ = true});
}

// Departures of the transports that start at the stop.
std::vector<unixtime_t> departures_at(timetable const& tt,
                                   std::string_view const stop_id) {
  auto const l = test::lidx(tt, stop_id);
  auto deps = std::vector<unixtime_t>{};
  for (auto r = route_idx_t{0U}; r != tt.n_routes(); ++r) {
    if (stop{tt.route_location_seq_[r].front()}.location_idx() != l) {
      continue;
    }
    for (auto const t : tt.route_transport_ranges_[r]) {
      auto const& days = tt.bitfields_[tt.transport_traffic_days_[t]];
      for (auto d = day_idx_t{0U}; d != day_idx_t{kMaxDays}; ++d) {
        if (days.test(to_idx(d))) {
          deps.push_back(tt.event_time({t, d}, 0U, event_type::kDep));
        }
      }
    }
  }
  utl::sort(deps);
  return deps;
}

// T0 ~ T1 ~ ... ~ T9 (one minute apart each) but not T0 ~ T9: every trip
// keeps a run within the merge threshold of its own departure.
TEST(loader, merge_is_not_transitive) {
  auto trips = std::vector<test::trip_def>{};
  auto ids = std::vector<std::string>{};
  auto times = std::vector<std::pair<std::string, std::string>>{};
  for (auto i = 0U; i != 10U; ++i) {
    ids.push_back(fmt::format("T{}", i));
    times.emplace_back(fmt::format("08:{:02}", i),
                       fmt::format("08:{:02}", 10U + i));
  }
  for (auto i = 0U; i != 10U; ++i) {
    trips.push_back(
        {ids[i], "R", {{"A", times[i].first}, {"B", times[i].second}}});
  }
  auto const tt = load_merged(
      test::feed({{"A", 50.0, 6.0}, {"B", 50.0, 6.5}}, trips, ""));
  for (auto i = 0U; i != 10U; ++i) {
    auto td = transit_realtime::TripDescriptor();
    *td.mutable_trip_id() = ids[i];
    auto const [r, t] = rt::gtfsrt_resolve_run(test::kDay, tt, nullptr,
                                               source_idx_t{0}, td);
    ASSERT_TRUE(r.valid()) << ids[i];
    auto const dep = tt.event_time(r.t_, 0U, event_type::kDep);
    EXPECT_LE(std::chrono::abs(dep - test::at(times[i].first)), duration_t{1})
        << ids[i];
  }
}

// A -> B and B -> A at the same times, the stops ~90m apart: both directions
// stay.
TEST(loader, merge_keeps_opposite_direction) {
  auto const tt = load_merged(test::feed(
      {{"A", 47.497874, 19.039737}, {"B", 47.497649, 19.038591}},
      {{"UP", "R", {{"A", "08:10"}, {"B", "08:12"}}},
       {"DOWN", "R", {{"B", "08:10"}, {"A", "08:12"}}}},
      ""));
  EXPECT_EQ(std::vector{test::at("08:10")}, departures_at(tt, "A"));
  EXPECT_EQ(std::vector{test::at("08:10")}, departures_at(tt, "B"));
}
