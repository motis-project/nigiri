#include "gtest/gtest.h"

#include "fmt/format.h"

#include "pugixml.hpp"

#include "utl/helpers/algorithm.h"

#include "nigiri/loader/dir.h"
#include "nigiri/loader/gtfs/load_timetable.h"
#include "nigiri/loader/load.h"
#include "nigiri/rt/create_rt_timetable.h"
#include "nigiri/rt/frun.h"
#include "nigiri/rt/gtfsrt_resolve_run.h"
#include "nigiri/rt/rt_timetable.h"
#include "nigiri/rt/vdv_aus.h"
#include "nigiri/special_stations.h"
#include "nigiri/timetable.h"

using namespace nigiri;
using namespace nigiri::loader;
using namespace nigiri::loader::gtfs;
using namespace nigiri::rt;
using namespace date;
using namespace std::chrono_literals;

namespace {

mem_dir siri_test_files() {
  return mem_dir::read(R"__(
# agency.txt
"agency_id","agency_name","agency_url","agency_timezone","agency_lang","agency_phone"
10446,"DB Regio AG Bayern","https://www.delfi.de","Europe/Berlin","",""

# calendar.txt
"service_id","monday","tuesday","wednesday","thursday","friday","saturday","sunday","start_date","end_date"
9782,1,1,1,1,1,0,0,20250614,20251213

# calendar_dates.txt
"service_id","date","exception_type"
9782,20250804,2
9782,20250811,2
9782,20250818,2
9782,20250825,2
9782,20250901,2
9782,20250908,2
9782,20250805,2
9782,20250812,2
9782,20250819,2
9782,20250826,2
9782,20250902,2
9782,20250909,2
9782,20250806,2
9782,20250813,2
9782,20250820,2
9782,20250827,2
9782,20250903,2
9782,20250910,2
9782,20250619,2
9782,20250807,2
9782,20250814,2
9782,20250821,2
9782,20250828,2
9782,20250904,2
9782,20250911,2
9782,20250808,2
9782,20250815,2
9782,20250822,2
9782,20250829,2
9782,20250905,2
9782,20250912,2
9782,20251003,2

# stops.txt
"stop_id","stop_code","stop_name","stop_desc","stop_lat","stop_lon","location_type","parent_station","wheelchair_boarding","platform_code","level_id"
"de:09565:4410","","Schwabach-Limbach",,"49.338212000000","11.044580000000",1,,0,"",""
"de:09565:4411","","Schwabach",,"49.326200000000","11.035354000000",1,,0,"",""
"de:09574:7040","","Lauf West",,"49.501127000000","11.277998000000",1,,0,"",""
"de:09565:4410:2:2","","Schwabach-Limbach","Zug","49.338013000000","11.044490000000",0,"de:09565:4410",0,"1","2"
"de:09564:510","","Nürnberg Hbf",,"49.445615000000","11.082992000000",1,,0,"",""
"de:09564:1431","","Nürnberg-Mögeldorf",,"49.459210000000","11.133863000000",1,,0,"",""
"de:09564:1912","","Nürnberg-Reichelsdorf",,"49.382116000000","11.038858000000",1,,0,"",""
"de:09564:1913","","Nürnberg-Eibach",,"49.409606000000","11.047751000000",1,,0,"",""
"de:09564:427:3:N","","Nürnberg-Dürrenhof","Bus","49.448185000000","11.097356000000",0,,0,"1","2"
"de:09564:451:3:1","","Nürnberg-Ostring","Bus","49.454562000000","11.119679000000",0,,0,"1","2"
"de:09564:620:3:4","","Nürnberg-Steinbühl","Bus","49.442952000000","11.068304000000",0,,0,"2","1"
"de:09564:1912:2:2","","Nürnberg-Reichelsdorf","Zug","49.382221000000","11.038956000000",0,"de:09564:1912",0,"2","2"
"de:09574:7700:3:3","","Röthenbach (Pegnitz)","Bus","49.479928000000","11.230369000000",0,,0,"3","2"
"de:09574:7850:3:2","","Schwaig","Bus","49.471716000000","11.199126000000",0,,0,"2","2"
"de:09564:510:2:3","","Nürnberg Hbf","Gleis 2+3","49.445691000000","11.082156000000",0,"de:09564:510",0,"3","5"
"de:09564:1810:2:1","","Katzwang","Zug","49.355500000000","11.042577000000",0,"de:09564:1810",0,"1","5"
"de:09574:7000:3:2","","Lauf a.d.Pegnitz Bahnhof links der Pegnitz","Bus Eckertstr.","49.507130000000","11.285283000000",0,,0,"2","2"
"de:09574:7040:2:2","","Lauf West","Zug->LAU","49.501507000000","11.278160000000",0,"de:09574:7040",0,"2","2"
"de:09564:1913:2:2","","Nürnberg-Eibach","Zug->Nürnberg","49.409314000000","11.047625000000",0,"de:09564:1913",0,"2","5"
"de:09564:1412:2:2","","Nürnberg-Laufamholz","Zug->Lauf","49.462894000000","11.168413000000",0,"de:09564:1412",0,"2","2"
"de:09564:1431:2:2","","Nürnberg-Mögeldorf","Zug","49.459169000000","11.133989000000",0,"de:09564:1431",0,"2","2"
"de:09564:611:2:1","","Nürnberg-Sandreuth","Zug","49.429574000000","11.054803000000",0,"de:09564:611",0,"1","2"
"de:09564:1411:2:2","","Nürnberg-Rehhof","Zug->Lauf","49.462632000000","11.154614000000",0,"de:09564:1411",0,"2","2"
"de:09564:1911:2:1","","Reichelsdorfer Keller","Zug","49.368400000000","11.039971000000",0,"de:09564:1911",0,"1","5"
"de:09574:7720:2:2","","Röthenbach-Steinberg","Zug->Hartmannshof","49.483185000000","11.245928000000",0,"de:09574:7720",0,"2","2"
"de:09574:7710:2:2","","Röthenbach-Seespitze","Zug->Hartrmannsh.","49.491553000000","11.261613000000",0,"de:09574:7710",0,"2","5"
"de:09565:4411:56:6","","Schwabach","Gleis 5+6 (S-B)","49.326586000000","11.035660000000",0,"de:09565:4411",0,"6","2"
"de:09564:1810","","Katzwang",,"49.355254000000","11.042720000000",1,,0,"",""
"de:09564:1412","","Nürnberg-Laufamholz",,"49.462947000000","11.168475000000",1,,0,"",""
"de:09564:611","","Nürnberg-Sandreuth",,"49.429586000000","11.054650000000",1,,0,"",""
"de:09564:1911","","Reichelsdorfer Keller",,"49.368137000000","11.040214000000",1,,0,"",""
"de:09574:7710","","Röthenbach-Seespitze",,"49.491524000000","11.261487000000",1,,0,"",""
"de:09574:7720","","Röthenbach-Steinberg",,"49.483366000000","11.246162000000",1,,0,"",""
"de:09564:1411","","Nürnberg-Rehhof",,"49.462620000000","11.154758000000",1,,0,"",""
8005439,,,,"49.326200000000","11.035354000000"
8005440,,,,"49.338212000000","11.044580000000"
8003214,,,,"49.355254000000","11.042720000000"
8004994,,,,"49.368137000000","11.040214000000"
8004483,,,,"49.382221000000","11.038956000000"
8004477,,,,"49.409606000000","11.047751000000"
8004484,,,,"49.429574000000","11.054803000000"
8004487,,,,"49.442952000000","11.068304000000"
8000284,,,,"49.445691000000","11.082156000000"
8004442,,,,"49.448185000000","11.097356000000"
8004470,,,,"49.454562000000","11.119679000000"
8004481,,,,"49.459210000000","11.133863000000"
8004491,,,,"49.462620000000","11.154758000000"
8004480,,,,"49.462894000000","11.168413000000"
8005451,,,,"49.471716000000","11.199126000000"
8005140,,,,"49.479928000000","11.230369000000"
8005141,,,,"49.483185000000","11.245928000000"
8005142,,,,"49.491553000000","11.261613000000"
8003587,,,,"49.501127000000","11.277998000000"
8003580,,,,"49.507130000000","11.285283000000"
"de:13003:1489:2:2","","Rostock Hauptbahnhof","Gleis 1+2 SBahn","54.078725000000","12.130823000000","0","de:13003:1489","0","2","2"
"de:13003:1489:3:6","","Rostock Hauptbahnhof","Gleis 3-7","54.079115000000","12.129736000000","0","de:13003:1489","0","6","2"
"de:13003:1489:3:3","","Rostock Hauptbahnhof","Gleis 3-7","54.078261000000","12.131398000000","0","de:13003:1489","0","3","2"
"de:13003:1489","","Rostock Hauptbahnhof","","54.078177000000","12.130724000000","1","","0","",""
"de:13003:853:3:1","","Rostock S Parkstraße","Gleis 1 + 2","54.085407000000","12.107835000000","0","de:13003:853","0","1","2"
"de:13003:791:3:1","","Rostock S Holbeinplatz","Bahn","54.093258000000","12.099633000000","0","de:13003:791","0","3","5"
"de:13003:1504:2:1","","Rostock S Bramow","Bahn","54.101633000000","12.090641000000","0","de:13003:1504","0","1","2"
"de:13003:827:2:1","","Rostock S Marienehe","Bahn","54.111556000000","12.080364000000","0","de:13003:827","0","1","2"
"de:13003:794:2:1","","Rostock S Evershagen","Gleis 1 + 2","54.123571000000","12.068632000000","0","de:13003:794","0","1","2"
"de:13003:796:2:1","","Rostock, S Lütten Klein","Gleis 1","54.138162000000","12.065102000000","0","de:13003:796","0","1","2"
"de:13003:840:1:1","","Rostock S Lichtenhagen","Gleis 1 + 2","54.152331000000","12.070941000000","0","de:13003:795","0","1","2"
"de:13003:926:2:1","","Warnemünde, S Warnemünde, Werft","Gleis 1","54.169368000000","12.085961000000","0","de:13003:926","0","1","2"
"de:13003:1500:2:2","","Warnemünde","Gleis 1+2","54.176934000000","12.090470000000","0","de:13003:1500","0","2","2"
"de:13003:1500:3:3","","Warnemünde","Gleis 3","54.176961000000","12.090677000000","0","de:13003:1500","0","3","2"
"de:13003:1500","","Warnemünde","","54.177108000000","12.090839000000","1","","0","",""
"8010304","","Rostock Hbf","","54.078246","12.131079","0","","0","",""
"8012801","","Rostock Parkstraße","","54.085243","12.10789","0","","0","",""
"8012805","","Rostock Holbeinplatz","","54.0933","12.099466","0","","0","",""
"8012803","","Rostock-Bramow","","54.101746","12.090548","0","","0","",""
"8012807","","Rostock-Marienehe","","54.111774","12.080072","0","","0","",""
"8011523","","Rostock-Evershagen","","54.123552","12.068507","0","","0","",""
"8012271","","Rostock-Lütten Klein","","54.138222","12.064985","0","","0","",""
"8012221","","Rostock-Lichtenhagen","","54.152403","12.070866","0","","0","",""
"8013237","","Warnemünde Werft","","54.16932","12.085638","0","","0","",""
"8013236","","Warnemünde","","54.176852","12.091271","0","","0","",""


# routes.txt
"route_id","agency_id","route_short_name","route_long_name","route_type","route_color","route_text_color","route_desc"
"162465_109",10446,"S2","",109,"","",""
"162770_109",10434,"S1","",109,"","",""

# trips.txt
"route_id","service_id","trip_id","trip_headsign","trip_short_name","direction_id","block_id","shape_id","wheelchair_accessible","bikes_allowed"
"162465_109",9782,2867631759,"Lauf a.d.Pegnitz Bahnhof links der Pegnitz","39611",0,,40080,0,0
"162465_109",9782,2867631759_twin,"Lauf a.d.Pegnitz Bahnhof links der Pegnitz","39611",0,,40080,0,0
"162770_109",9782,2879065600,"Warnemünde","33374",1,,53439,0,0
"162770_109",9782,2879065754,"Warnemünde","75812",1,,53439,0,0
"162770_109",9782,2879065589,"Warnemünde","33524",1,,53439,0,0
"162770_109",9782,2879065551,"Warnemünde","33376",1,,53439,0,0

# stop_times.txt
"trip_id","arrival_time","departure_time","stop_id","stop_sequence","pickup_type","drop_off_type","stop_headsign"
2867631759,10:39:00,10:39:00,"de:09565:4411:56:6",0,0,0,""
2867631759,10:41:00,10:41:00,"de:09565:4410:2:2",1,0,0,""
2867631759,10:43:00,10:44:00,"de:09564:1810:2:1",2,0,0,""
2867631759,10:45:00,10:46:00,"de:09564:1911:2:1",3,0,0,""
2867631759,10:48:00,10:48:00,"de:09564:1912:2:2",4,0,0,""
2867631759,10:50:00,10:51:00,"de:09564:1913:2:2",5,0,0,""
2867631759,10:53:00,10:53:00,"de:09564:611:2:1",6,0,0,""
2867631759,10:55:00,10:56:00,"de:09564:620:3:4",7,0,0,""
2867631759,10:58:00,11:03:00,"de:09564:510:2:3",8,0,0,""
2867631759,11:04:00,11:05:00,"de:09564:427:3:N",9,0,0,""
2867631759,11:07:00,11:07:00,"de:09564:451:3:1",10,0,0,""
2867631759,11:09:00,11:09:00,"de:09564:1431:2:2",11,0,0,""
2867631759,11:11:00,11:11:00,"de:09564:1411:2:2",12,0,0,""
2867631759,11:12:00,11:13:00,"de:09564:1412:2:2",13,0,0,""
2867631759,11:15:00,11:15:00,"de:09574:7850:3:2",14,0,0,""
2867631759,11:17:00,11:18:00,"de:09574:7700:3:3",15,0,0,""
2867631759,11:19:00,11:20:00,"de:09574:7720:2:2",16,0,0,""
2867631759,11:21:00,11:22:00,"de:09574:7710:2:2",17,0,0,""
2867631759,11:23:00,11:24:00,"de:09574:7040:2:2",18,0,0,""
2867631759,11:26:00,11:26:00,"de:09574:7000:3:2",19,0,0,""
2867631759_twin,10:39:00,10:39:00,"de:09565:4411:56:6",0,0,0,""
2867631759_twin,10:41:00,10:41:00,"de:09565:4410:2:2",1,0,0,""
2867631759_twin,10:43:00,10:44:00,"de:09564:1810:2:1",2,0,0,""
2867631759_twin,10:45:00,10:46:00,"de:09564:1911:2:1",3,0,0,""
2867631759_twin,10:48:00,10:48:00,"de:09564:1912:2:2",4,0,0,""
2867631759_twin,10:50:00,10:51:00,"de:09564:1913:2:2",5,0,0,""
2867631759_twin,10:53:00,10:53:00,"de:09564:611:2:1",6,0,0,""
2867631759_twin,10:55:00,10:56:00,"de:09564:620:3:4",7,0,0,""
2867631759_twin,10:58:00,11:03:00,"de:09564:510:2:3",8,0,0,""
2867631759_twin,11:04:00,11:05:00,"de:09564:427:3:N",9,0,0,""
2867631759_twin,11:07:00,11:07:00,"de:09564:451:3:1",10,0,0,""
2867631759_twin,11:09:00,11:09:00,"de:09564:1431:2:2",11,0,0,""
2867631759_twin,11:11:00,11:11:00,"de:09564:1411:2:2",12,0,0,""
2867631759_twin,11:12:00,11:13:00,"de:09564:1412:2:2",13,0,0,""
2867631759_twin,11:15:00,11:15:00,"de:09574:7850:3:2",14,0,0,""
2867631759_twin,11:17:00,11:18:00,"de:09574:7700:3:3",15,0,0,""
2867631759_twin,11:19:00,11:20:00,"de:09574:7720:2:2",16,0,0,""
2867631759_twin,11:21:00,11:22:00,"de:09574:7710:2:2",17,0,0,""
2867631759_twin,11:23:00,11:24:00,"de:09574:7040:2:2",18,0,0,""
2867631759_twin,11:26:00,11:26:00,"de:09574:7000:3:2",19,0,0,""
2879065600,14:26:00,14:26:00,"de:13003:1489:2:2",0,0,0,""
2879065600,14:28:00,14:29:00,"de:13003:853:3:1",1,0,0,""
2879065600,14:31:00,14:32:00,"de:13003:791:3:1",2,0,0,""
2879065600,14:35:00,14:36:00,"de:13003:1504:2:1",3,0,0,""
2879065600,14:37:00,14:38:00,"de:13003:827:2:1",4,0,0,""
2879065600,14:41:00,14:41:00,"de:13003:794:2:1",5,0,0,""
2879065600,14:42:00,14:43:00,"de:13003:796:2:1",6,0,0,""
2879065600,14:44:00,14:45:00,"de:13003:840:1:1",7,0,0,""
2879065600,14:48:00,14:48:00,"de:13003:926:2:1",8,0,0,""
2879065600,14:50:00,14:50:00,"de:13003:1500:2:2",9,0,0,""
2879065754,14:36:00,14:36:00,"de:13003:1489:2:2",0,0,0,""
2879065754,14:38:00,14:39:00,"de:13003:853:3:1",1,0,0,""
2879065754,14:41:00,14:42:00,"de:13003:791:3:1",2,0,0,""
2879065754,14:45:00,14:46:00,"de:13003:1504:2:1",3,0,0,""
2879065754,14:47:00,14:48:00,"de:13003:827:2:1",4,0,0,""
2879065754,14:50:00,14:51:00,"de:13003:794:2:1",5,0,0,""
2879065754,14:52:00,14:53:00,"de:13003:796:2:1",6,0,0,""
2879065754,14:54:00,14:55:00,"de:13003:840:1:1",7,0,0,""
2879065754,14:57:00,14:58:00,"de:13003:926:2:1",8,0,0,""
2879065754,15:00:00,15:00:00,"de:13003:1500:3:3",9,0,0,""
2879065589,14:46:00,14:46:00,"de:13003:1489:3:6",0,0,0,""
2879065589,14:48:00,14:49:00,"de:13003:853:3:1",1,0,0,""
2879065589,14:51:00,14:52:00,"de:13003:791:3:1",2,0,0,""
2879065589,14:55:00,14:56:00,"de:13003:1504:2:1",3,0,0,""
2879065589,14:57:00,14:58:00,"de:13003:827:2:1",4,0,0,""
2879065589,15:01:00,15:01:00,"de:13003:794:2:1",5,0,0,""
2879065589,15:02:00,15:03:00,"de:13003:796:2:1",6,0,0,""
2879065589,15:04:00,15:05:00,"de:13003:840:1:1",7,0,0,""
2879065589,15:08:00,15:08:00,"de:13003:926:2:1",8,0,0,""
2879065589,15:10:00,15:10:00,"de:13003:1500:2:2",9,0,0,""
2879065551,14:56:00,14:56:00,"de:13003:1489:3:3",0,0,0,""
2879065551,14:58:00,14:59:00,"de:13003:853:3:1",1,0,0,""
2879065551,15:01:00,15:02:00,"de:13003:791:3:1",2,0,0,""
2879065551,15:05:00,15:06:00,"de:13003:1504:2:1",3,0,0,""
2879065551,15:07:00,15:08:00,"de:13003:827:2:1",4,0,0,""
2879065551,15:11:00,15:11:00,"de:13003:794:2:1",5,0,0,""
2879065551,15:13:00,15:13:00,"de:13003:796:2:1",6,0,0,""
2879065551,15:15:00,15:15:00,"de:13003:840:1:1",7,0,0,""
2879065551,15:18:00,15:18:00,"de:13003:926:2:1",8,0,0,""
2879065551,15:20:00,15:20:00,"de:13003:1500:2:2",9,0,0,""
)__");
}

constexpr auto const kMsg =
    R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Siri xmlns:datex="http://datex2.eu/schema/2_0RC1/2_0" xmlns="http://www.siri.org.uk/siri" xmlns:acsb="http://www.ifopt.org.uk/acsb" xmlns:ifopt="http://www.ifopt.org.uk/ifopt" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xs="http://www.w3.org/2001/XMLSchema" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>2025-07-03T08:39:50.880Z</ResponseTimestamp>
    <ProducerRef>rcsued-siri-spnv</ProducerRef>
    <RequestMessageRef>fa3138de-6e2f-435b-884c-92d029740a51</RequestMessageRef>
    <EstimatedTimetableDelivery version="2.0">
      <ResponseTimestamp>2025-07-03T08:39:50.880Z</ResponseTimestamp>
      <RequestMessageRef>fa3138de-6e2f-435b-884c-92d029740a51</RequestMessageRef>
      <EstimatedJourneyVersionFrame>
        <RecordedAtTime>2025-07-03T08:39:50.880Z</RecordedAtTime>
        <EstimatedVehicleJourney>
          <LineRef>2</LineRef>
          <DirectionRef>Schwabach#Lauf(links Pegnitz)</DirectionRef>
          <FramedVehicleJourneyRef>
            <DataFrameRef>2025-07-03</DataFrameRef>
            <DatedVehicleJourneyRef>39611-800721-8005439-103900_x35__x33_ADD_x33__x35_DB-s</DatedVehicleJourneyRef>
          </FramedVehicleJourneyRef>
          <PublishedLineName>S2</PublishedLineName>
          <DirectionName>Lauf(links Pegnitz)</DirectionName>
          <OriginRef>8005439</OriginRef>
          <OriginName>Schwabach</OriginName>
          <DestinationRef>8003580</DestinationRef>
          <OperatorRef>800721</OperatorRef>
          <ProductCategoryRef>S</ProductCategoryRef>
          <Monitored>true</Monitored>
          <PredictionInaccurate>false</PredictionInaccurate>
          <VehicleJourneyRef>39611-800721-8005439-103900#!ADD!#DB-s</VehicleJourneyRef>
          <RecordedCalls>
            <RecordedCall>
              <StopPointRef>8005439</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedDepartureTime>2025-07-03T10:39:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:39:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>6</DeparturePlatformName>
            </RecordedCall>
          </RecordedCalls>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>8005440</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:41:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:40:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:41:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:41:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8003214</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:43:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:43:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:44:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:44:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004994</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:45:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:45:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:46:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:46:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004483</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:48:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:47:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:48:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:48:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004477</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:50:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:50:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:51:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:51:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004484</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:53:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:53:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:53:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:53:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004487</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:55:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:55:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:56:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:56:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8000284</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:58:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:57:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>3</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:03:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:03:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>3</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004442</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:04:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:05:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:05:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:05:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004470</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:07:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:07:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:07:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:08:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004481</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:09:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:09:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:09:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:09:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004491</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:11:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:11:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:11:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:11:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8004480</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:12:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:13:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:13:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:13:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8005451</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:15:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:15:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:15:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:16:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8005140</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:17:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:18:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>3</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:18:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:18:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>3</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8005141</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:19:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:19:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:20:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:20:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8005142</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:21:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:21:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:22:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:22:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8003587</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:23:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:23:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T11:24:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T11:25:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8003580</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T11:26:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T11:26:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
            </EstimatedCall>
          </EstimatedCalls>
          <IsCompleteStopSequence>true</IsCompleteStopSequence>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>)";

constexpr auto const kMultipleMatchesMsg1 =
    R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Siri xmlns:datex="http://datex2.eu/schema/2_0RC1/2_0" xmlns="http://www.siri.org.uk/siri" xmlns:acsb="http://www.ifopt.org.uk/acsb" xmlns:ifopt="http://www.ifopt.org.uk/ifopt" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xs="http://www.w3.org/2001/XMLSchema" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>2025-07-21T12:58:55.126Z</ResponseTimestamp>
    <ProducerRef>rcsued-siri-spnv</ProducerRef>
    <RequestMessageRef>49758e6c-ac3b-4778-aaca-5921ef0834d2</RequestMessageRef>
    <EstimatedTimetableDelivery version="2.0">
      <ResponseTimestamp>2025-07-21T12:58:55.126Z</ResponseTimestamp>
      <RequestMessageRef>49758e6c-ac3b-4778-aaca-5921ef0834d2</RequestMessageRef>
      <EstimatedJourneyVersionFrame>

    <EstimatedVehicleJourney>
      <LineRef>1</LineRef>
      <DirectionRef>Rostock Hbf#Warnemünde</DirectionRef>
      <FramedVehicleJourneyRef>
        <DataFrameRef>2025-07-21</DataFrameRef>
        <DatedVehicleJourneyRef>33374-800156-8010304-142600_x35__x33_ADD_x33__x35_DB-s</DatedVehicleJourneyRef>
      </FramedVehicleJourneyRef>
      <PublishedLineName>S1</PublishedLineName>
      <DirectionName>Warnemünde</DirectionName>
      <OriginRef>8010304</OriginRef>
      <OriginName>Rostock Hbf</OriginName>
      <DestinationRef>8013236</DestinationRef>
      <OperatorRef>800156</OperatorRef>
      <ProductCategoryRef>S</ProductCategoryRef>
      <Monitored>true</Monitored>
      <PredictionInaccurate>false</PredictionInaccurate>
      <VehicleJourneyRef>33374-800156-8010304-142600#!ADD!#DB-s</VehicleJourneyRef>
      <RecordedCalls>
        <RecordedCall>
          <StopPointRef>8010304</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedDepartureTime>2025-07-21T14:26:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:30:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8012801</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:28:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:32:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:29:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:33:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8012805</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:31:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:35:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:32:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:36:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8012803</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:35:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:38:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:36:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:39:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8012807</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:37:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:40:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:38:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:41:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8011523</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:41:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:43:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:41:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:45:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8012271</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:42:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:46:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:43:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:47:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8012221</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:44:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:49:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:45:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:50:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8013237</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:48:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:53:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>1</ArrivalPlatformName>
          <AimedDepartureTime>2025-07-21T14:48:00+02:00</AimedDepartureTime>
          <ExpectedDepartureTime>2025-07-21T14:54:00+02:00</ExpectedDepartureTime>
          <DeparturePlatformName>1</DeparturePlatformName>
        </RecordedCall>
        <RecordedCall>
          <StopPointRef>8013236</StopPointRef>
          <VisitNumber>100</VisitNumber>
          <PredictionInaccurate>false</PredictionInaccurate>
          <AimedArrivalTime>2025-07-21T14:50:00+02:00</AimedArrivalTime>
          <ExpectedArrivalTime>2025-07-21T14:55:00+02:00</ExpectedArrivalTime>
          <ArrivalPlatformName>3</ArrivalPlatformName>
        </RecordedCall>
      </RecordedCalls>
      <EstimatedCalls/>
      <IsCompleteStopSequence>true</IsCompleteStopSequence>
    </EstimatedVehicleJourney>


    <EstimatedVehicleJourney>
          <LineRef>1</LineRef>
          <DirectionRef>Rostock Hbf#Warnemünde</DirectionRef>
          <FramedVehicleJourneyRef>
            <DataFrameRef>2025-07-21</DataFrameRef>
            <DatedVehicleJourneyRef>75812-800156-8010304-143600_x35__x33_ADD_x33__x35_DB-s</DatedVehicleJourneyRef>
          </FramedVehicleJourneyRef>
          <PublishedLineName>S1</PublishedLineName>
          <DirectionName>Warnemünde</DirectionName>
          <OriginRef>8010304</OriginRef>
          <OriginName>Rostock Hbf</OriginName>
          <DestinationRef>8013236</DestinationRef>
          <OperatorRef>800156</OperatorRef>
          <ProductCategoryRef>S</ProductCategoryRef>
          <Monitored>true</Monitored>
          <PredictionInaccurate>false</PredictionInaccurate>
          <VehicleJourneyRef>75812-800156-8010304-143600#!ADD!#DB-s</VehicleJourneyRef>
          <RecordedCalls>
            <RecordedCall>
              <StopPointRef>8010304</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedDepartureTime>2025-07-21T14:36:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:37:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>3</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012801</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:38:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:39:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:39:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:40:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012805</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:41:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:41:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:42:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:43:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012803</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:45:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:47:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:46:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:47:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012807</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:47:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:49:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:48:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:49:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8011523</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:50:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:51:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:51:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:52:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012271</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:52:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:53:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:53:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:54:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012221</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:54:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:56:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:55:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:57:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
          </RecordedCalls>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>8013237</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:57:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:59:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:58:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:00:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8013236</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:00:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:01:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>3</ArrivalPlatformName>
            </EstimatedCall>
          </EstimatedCalls>
          <IsCompleteStopSequence>true</IsCompleteStopSequence>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>)";

constexpr auto const kMultipleMatchesMsg2 =
    R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Siri xmlns:datex="http://datex2.eu/schema/2_0RC1/2_0" xmlns="http://www.siri.org.uk/siri" xmlns:acsb="http://www.ifopt.org.uk/acsb" xmlns:ifopt="http://www.ifopt.org.uk/ifopt" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xmlns:xs="http://www.w3.org/2001/XMLSchema" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>2025-07-21T12:58:55.126Z</ResponseTimestamp>
    <ProducerRef>rcsued-siri-spnv</ProducerRef>
    <RequestMessageRef>49758e6c-ac3b-4778-aaca-5921ef0834d2</RequestMessageRef>
    <EstimatedTimetableDelivery version="2.0">
      <ResponseTimestamp>2025-07-21T12:58:55.126Z</ResponseTimestamp>
      <RequestMessageRef>49758e6c-ac3b-4778-aaca-5921ef0834d2</RequestMessageRef>
      <EstimatedJourneyVersionFrame>

        <EstimatedVehicleJourney>
          <LineRef>1</LineRef>
          <DirectionRef>Rostock Hbf#Warnemünde</DirectionRef>
          <FramedVehicleJourneyRef>
            <DataFrameRef>2025-07-21</DataFrameRef>
            <DatedVehicleJourneyRef>33376-800156-8010304-145600_x35__x33_ADD_x33__x35_DB-s</DatedVehicleJourneyRef>
          </FramedVehicleJourneyRef>
          <PublishedLineName>S1</PublishedLineName>
          <DirectionName>Warnemünde</DirectionName>
          <OriginRef>8010304</OriginRef>
          <OriginName>Rostock Hbf</OriginName>
          <DestinationRef>8013236</DestinationRef>
          <OperatorRef>800156</OperatorRef>
          <ProductCategoryRef>S</ProductCategoryRef>
          <Monitored>true</Monitored>
          <PredictionInaccurate>false</PredictionInaccurate>
          <VehicleJourneyRef>33376-800156-8010304-145600#!ADD!#DB-s</VehicleJourneyRef>
          <RecordedCalls>
            <RecordedCall>
              <StopPointRef>8010304</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedDepartureTime>2025-07-21T14:56:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:57:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>3</DeparturePlatformName>
            </RecordedCall>
          </RecordedCalls>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>8012801</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:58:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:59:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:59:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:00:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8012805</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:01:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:01:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:02:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:02:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8012803</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:05:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:03:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>2</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:06:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:06:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>2</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8012807</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:07:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:08:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:08:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:08:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8011523</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:11:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:10:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:11:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:11:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8012271</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:13:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:13:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:13:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:13:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8012221</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:15:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:15:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:15:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:15:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8013237</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:18:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:18:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:18:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:18:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8013236</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:20:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:20:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>3</ArrivalPlatformName>
            </EstimatedCall>
          </EstimatedCalls>
          <IsCompleteStopSequence>true</IsCompleteStopSequence>
        </EstimatedVehicleJourney>

        <EstimatedVehicleJourney>
          <LineRef>1</LineRef>
          <DirectionRef>Rostock Hbf#Warnemünde</DirectionRef>
          <FramedVehicleJourneyRef>
            <DataFrameRef>2025-07-21</DataFrameRef>
            <DatedVehicleJourneyRef>33524-800156-8010304-144600_x35__x33_ADD_x33__x35_DB-s</DatedVehicleJourneyRef>
          </FramedVehicleJourneyRef>
          <PublishedLineName>S1</PublishedLineName>
          <DirectionName>Warnemünde</DirectionName>
          <OriginRef>8010304</OriginRef>
          <OriginName>Rostock Hbf</OriginName>
          <DestinationRef>8013236</DestinationRef>
          <OperatorRef>800156</OperatorRef>
          <ProductCategoryRef>S</ProductCategoryRef>
          <Monitored>true</Monitored>
          <PredictionInaccurate>false</PredictionInaccurate>
          <VehicleJourneyRef>33524-800156-8010304-144600#!ADD!#DB-s</VehicleJourneyRef>
          <RecordedCalls>
            <RecordedCall>
              <StopPointRef>8010304</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedDepartureTime>2025-07-21T14:46:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:46:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012801</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:48:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:48:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:49:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:49:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012805</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:51:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:51:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:52:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:53:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012803</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:55:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:55:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:56:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:56:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
            <RecordedCall>
              <StopPointRef>8012807</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T14:57:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T14:57:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T14:58:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T14:58:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </RecordedCall>
          </RecordedCalls>
         <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>8011523</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:01:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:00:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:01:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:01:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8012271</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:02:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:03:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:03:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:03:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8012221</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:04:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:05:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:05:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:06:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8013237</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:08:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:08:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-21T15:08:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-21T15:08:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>8013236</StopPointRef>
              <VisitNumber>100</VisitNumber>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-21T15:10:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-21T15:10:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>3</ArrivalPlatformName>
            </EstimatedCall>
          </EstimatedCalls>
          <IsCompleteStopSequence>true</IsCompleteStopSequence>
        </EstimatedVehicleJourney>        

      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>)";

}  // namespace

TEST(siri_update, matching) {
  auto const src_idx = source_idx_t{0};
  auto tt =
      loader::load(siri_test_files(), {2025_y / July / 1, 2025_y / July / 31});

  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2025_y / July / 3});

  auto u = rt::vdv_aus::updater{tt, src_idx,
                                rt::vdv_aus::updater::xml_format::kSiri};

  auto doc = pugi::xml_document{};
  doc.load_string(kMsg);
  u.update(rtt, doc);

  auto td = transit_realtime::TripDescriptor{};
  td.set_trip_id("2867631759");
  td.set_start_date("20250703");
  td.set_start_time("10:39:00");
  auto const [r, trip] =
      gtfsrt_resolve_run(date::sys_days{2025_y / July / 3}, tt, &rtt, {}, td);
  ASSERT_TRUE(r.valid());
  ASSERT_TRUE(r.is_rt());

  constexpr auto const kExpected =
      R"(   0: de:09565:4411:56:6 Schwabach.......................................                                                             d: 03.07 08:39 [03.07 10:39]  RT 03.07 08:39 [03.07 10:39]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   1: de:09565:4410:2:2 Schwabach-Limbach............................... a: 03.07 08:41 [03.07 10:41]  RT 03.07 08:40 [03.07 10:40]  d: 03.07 08:41 [03.07 10:41]  RT 03.07 08:41 [03.07 10:41]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   2: de:09564:1810:2:1 Katzwang........................................ a: 03.07 08:43 [03.07 10:43]  RT 03.07 08:43 [03.07 10:43]  d: 03.07 08:44 [03.07 10:44]  RT 03.07 08:44 [03.07 10:44]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   3: de:09564:1911:2:1 Reichelsdorfer Keller........................... a: 03.07 08:45 [03.07 10:45]  RT 03.07 08:45 [03.07 10:45]  d: 03.07 08:46 [03.07 10:46]  RT 03.07 08:46 [03.07 10:46]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   4: de:09564:1912:2:2 Nürnberg-Reichelsdorf........................... a: 03.07 08:48 [03.07 10:48]  RT 03.07 08:47 [03.07 10:47]  d: 03.07 08:48 [03.07 10:48]  RT 03.07 08:48 [03.07 10:48]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   5: de:09564:1913:2:2 Nürnberg-Eibach................................. a: 03.07 08:50 [03.07 10:50]  RT 03.07 08:50 [03.07 10:50]  d: 03.07 08:51 [03.07 10:51]  RT 03.07 08:51 [03.07 10:51]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   6: de:09564:611:2:1 Nürnberg-Sandreuth.............................. a: 03.07 08:53 [03.07 10:53]  RT 03.07 08:53 [03.07 10:53]  d: 03.07 08:53 [03.07 10:53]  RT 03.07 08:53 [03.07 10:53]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   7: de:09564:620:3:4 Nürnberg-Steinbühl.............................. a: 03.07 08:55 [03.07 10:55]  RT 03.07 08:55 [03.07 10:55]  d: 03.07 08:56 [03.07 10:56]  RT 03.07 08:56 [03.07 10:56]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   8: de:09564:510:2:3 Nürnberg Hbf.................................... a: 03.07 08:58 [03.07 10:58]  RT 03.07 08:57 [03.07 10:57]  d: 03.07 09:03 [03.07 11:03]  RT 03.07 09:03 [03.07 11:03]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
   9: de:09564:427:3:N Nürnberg-Dürrenhof.............................. a: 03.07 09:04 [03.07 11:04]  RT 03.07 09:05 [03.07 11:05]  d: 03.07 09:05 [03.07 11:05]  RT 03.07 09:05 [03.07 11:05]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  10: de:09564:451:3:1 Nürnberg-Ostring................................ a: 03.07 09:07 [03.07 11:07]  RT 03.07 09:07 [03.07 11:07]  d: 03.07 09:07 [03.07 11:07]  RT 03.07 09:08 [03.07 11:08]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  11: de:09564:1431:2:2 Nürnberg-Mögeldorf.............................. a: 03.07 09:09 [03.07 11:09]  RT 03.07 09:09 [03.07 11:09]  d: 03.07 09:09 [03.07 11:09]  RT 03.07 09:09 [03.07 11:09]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  12: de:09564:1411:2:2 Nürnberg-Rehhof................................. a: 03.07 09:11 [03.07 11:11]  RT 03.07 09:11 [03.07 11:11]  d: 03.07 09:11 [03.07 11:11]  RT 03.07 09:11 [03.07 11:11]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  13: de:09564:1412:2:2 Nürnberg-Laufamholz............................. a: 03.07 09:12 [03.07 11:12]  RT 03.07 09:13 [03.07 11:13]  d: 03.07 09:13 [03.07 11:13]  RT 03.07 09:13 [03.07 11:13]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  14: de:09574:7850:3:2 Schwaig......................................... a: 03.07 09:15 [03.07 11:15]  RT 03.07 09:15 [03.07 11:15]  d: 03.07 09:15 [03.07 11:15]  RT 03.07 09:16 [03.07 11:16]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  15: de:09574:7700:3:3 Röthenbach (Pegnitz)............................ a: 03.07 09:17 [03.07 11:17]  RT 03.07 09:18 [03.07 11:18]  d: 03.07 09:18 [03.07 11:18]  RT 03.07 09:18 [03.07 11:18]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  16: de:09574:7720:2:2 Röthenbach-Steinberg............................ a: 03.07 09:19 [03.07 11:19]  RT 03.07 09:19 [03.07 11:19]  d: 03.07 09:20 [03.07 11:20]  RT 03.07 09:20 [03.07 11:20]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  17: de:09574:7710:2:2 Röthenbach-Seespitze............................ a: 03.07 09:21 [03.07 11:21]  RT 03.07 09:21 [03.07 11:21]  d: 03.07 09:22 [03.07 11:22]  RT 03.07 09:22 [03.07 11:22]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  18: de:09574:7040:2:2 Lauf West....................................... a: 03.07 09:23 [03.07 11:23]  RT 03.07 09:23 [03.07 11:23]  d: 03.07 09:24 [03.07 11:24]  RT 03.07 09:25 [03.07 11:25]  [{name=S2, day=2025-07-03, id=2867631759, src=0}]
  19: de:09574:7000:3:2 Lauf a.d.Pegnitz Bahnhof links der Pegnitz...... a: 03.07 09:26 [03.07 11:26]  RT 03.07 09:26 [03.07 11:26]
)";
  EXPECT_EQ(kExpected, (std::stringstream{} << rt::frun{tt, &rtt, r}).str());

  // RecordedCall -> observed, EstimatedCall -> predicted.
  auto const fr = rt::frun{tt, &rtt, r};
  EXPECT_EQ(rt_data_state::kObserved, fr[0].data_state(event_type::kDep));
  for (auto i = stop_idx_t{1U}; i != fr.size(); ++i) {
    EXPECT_EQ(rt_data_state::kPredicted, fr[i].data_state(event_type::kArr))
        << "i=" << i;
    if (i != fr.size() - 1U) {
      EXPECT_EQ(rt_data_state::kPredicted, fr[i].data_state(event_type::kDep))
          << "i=" << i;
    }
  }

  auto msg = std::string{kMsg};
  auto const db_ref = std::string_view{
      "39611-800721-8005439-103900_x35__x33_ADD_x33__x35_DB-s"};
  msg.replace(msg.find(db_ref), db_ref.size(), "2867631759");

  auto rtt_by_id =
      rt::create_rt_timetable(tt, date::sys_days{2025_y / July / 3});
  auto u_by_id = rt::vdv_aus::updater{tt, src_idx,
                                      rt::vdv_aus::updater::xml_format::kSiri};
  auto doc_by_id = pugi::xml_document{};
  doc_by_id.load_string(msg.c_str());
  u_by_id.update(rtt_by_id, doc_by_id);

  auto const is_rt = [&](char const* trip_id) {
    auto x = td;
    x.set_trip_id(trip_id);
    return gtfsrt_resolve_run(date::sys_days{2025_y / July / 3}, tt, &rtt_by_id,
                              {}, x)
        .first.is_rt();
  };
  EXPECT_TRUE(is_rt("2867631759"));

  auto msg_s3 = std::string{kMsg};
  msg_s3.replace(msg_s3.find("<PublishedLineName>S2"), 21U,
                 "<PublishedLineName>S3");
  auto rtt_s3 = rt::create_rt_timetable(tt, date::sys_days{2025_y / July / 3});
  auto u_s3 = rt::vdv_aus::updater{tt, src_idx,
                                   rt::vdv_aus::updater::xml_format::kSiri};
  auto doc_s3 = pugi::xml_document{};
  doc_s3.load_string(msg_s3.c_str());
  u_s3.update(rtt_s3, doc_s3);
  EXPECT_TRUE(
      gtfsrt_resolve_run(date::sys_days{2025_y / July / 3}, tt, &rtt_s3, {}, td)
          .first.is_rt());
}

TEST(siri_update, observed_arrival_only) {
  auto const src_idx = source_idx_t{0};
  auto tt =
      loader::load(siri_test_files(), {2025_y / July / 1, 2025_y / July / 31});

  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2025_y / July / 3});

  auto u = rt::vdv_aus::updater{tt, src_idx,
                                rt::vdv_aus::updater::xml_format::kSiri};

  // Same as kMsg, but the second stop is a RecordedCall with arrival only.
  constexpr auto const kSecondStop =
      R"(            <EstimatedCall>
              <StopPointRef>8005440</StopPointRef>
              <PredictionInaccurate>false</PredictionInaccurate>
              <AimedArrivalTime>2025-07-03T10:41:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2025-07-03T10:40:00+02:00</ExpectedArrivalTime>
              <ArrivalPlatformName>1</ArrivalPlatformName>
              <AimedDepartureTime>2025-07-03T10:41:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2025-07-03T10:41:00+02:00</ExpectedDepartureTime>
              <DeparturePlatformName>1</DeparturePlatformName>
            </EstimatedCall>
)";
  constexpr auto const kSecondStopRecorded =
      R"(            <RecordedCall>
              <StopPointRef>8005440</StopPointRef>
              <AimedArrivalTime>2025-07-03T10:41:00+02:00</AimedArrivalTime>
              <ActualArrivalTime>2025-07-03T10:40:00+02:00</ActualArrivalTime>
            </RecordedCall>
          </RecordedCalls>)";
  auto msg = std::string{kMsg};
  auto const second_stop_pos = msg.find(kSecondStop);
  ASSERT_NE(std::string::npos, second_stop_pos);
  msg.erase(second_stop_pos, std::string_view{kSecondStop}.size());
  auto const recorded_end_pos = msg.find("          </RecordedCalls>");
  ASSERT_NE(std::string::npos, recorded_end_pos);
  msg.replace(recorded_end_pos,
              std::string_view{"          </RecordedCalls>"}.size(),
              kSecondStopRecorded);

  auto doc = pugi::xml_document{};
  doc.load_string(msg.c_str());
  u.update(rtt, doc);

  auto td = transit_realtime::TripDescriptor{};
  td.set_trip_id("2867631759");
  td.set_start_date("20250703");
  td.set_start_time("10:39:00");
  auto const [r, trip] =
      gtfsrt_resolve_run(date::sys_days{2025_y / July / 3}, tt, &rtt, {}, td);
  ASSERT_TRUE(r.valid());
  ASSERT_TRUE(r.is_rt());

  auto const fr = rt::frun{tt, &rtt, r};
  EXPECT_EQ(rt_data_state::kObserved, fr[0].data_state(event_type::kDep));

  // Arrival observed, departure propagated.
  EXPECT_EQ(date::sys_days{2025_y / July / 3} + 8h + 40min,
            fr[1].time(event_type::kArr));
  EXPECT_EQ(date::sys_days{2025_y / July / 3} + 8h + 40min,
            fr[1].time(event_type::kDep));
  EXPECT_EQ(rt_data_state::kObserved, fr[1].data_state(event_type::kArr));
  EXPECT_EQ(rt_data_state::kPropagated, fr[1].data_state(event_type::kDep));

  EXPECT_EQ(rt_data_state::kPredicted, fr[2].data_state(event_type::kArr));
}

TEST(siri_update, matching_multiple) {
  auto const src_idx = source_idx_t{0};
  auto tt =
      loader::load(siri_test_files(), {2025_y / July / 1, 2025_y / July / 31});

  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2025_y / July / 21});

  auto u = rt::vdv_aus::updater{tt, src_idx,
                                rt::vdv_aus::updater::xml_format::kSiri};

  {
    auto doc = pugi::xml_document{};
    doc.load_string(kMultipleMatchesMsg1);
    u.update(rtt, doc);
  }
  {
    auto doc = pugi::xml_document{};
    doc.load_string(kMultipleMatchesMsg2);
    u.update(rtt, doc);
  }

  {
    auto td = transit_realtime::TripDescriptor{};
    td.set_trip_id("2879065600");
    td.set_start_date("20250721");
    td.set_start_time("14:26:00");
    auto const [r, trip] = gtfsrt_resolve_run(
        date::sys_days{2025_y / July / 21}, tt, &rtt, {}, td);
    ASSERT_TRUE(r.valid());
    EXPECT_TRUE(r.is_rt());
    auto const fr = rt::frun{tt, &rtt, r};
    EXPECT_EQ(4, fr[0].delay(nigiri::event_type::kDep).count());
  }
  {
    auto td = transit_realtime::TripDescriptor{};
    td.set_trip_id("2879065754");
    td.set_start_date("20250721");
    td.set_start_time("14:36:00");
    auto const [r, trip] = gtfsrt_resolve_run(
        date::sys_days{2025_y / July / 21}, tt, &rtt, {}, td);
    ASSERT_TRUE(r.valid());
    EXPECT_TRUE(r.is_rt());
    auto const fr = rt::frun{tt, &rtt, r};
    EXPECT_EQ(1, fr[0].delay(nigiri::event_type::kDep).count());
  }
  {
    auto td = transit_realtime::TripDescriptor{};
    td.set_trip_id("2879065589");
    td.set_start_date("20250721");
    td.set_start_time("14:46:00");
    auto const [r, trip] = gtfsrt_resolve_run(
        date::sys_days{2025_y / July / 21}, tt, &rtt, {}, td);
    ASSERT_TRUE(r.valid());
    EXPECT_TRUE(r.is_rt());
    auto const fr = rt::frun{tt, &rtt, r};
    EXPECT_EQ(0, fr[0].delay(nigiri::event_type::kDep).count());
  }
  {
    auto td = transit_realtime::TripDescriptor{};
    td.set_trip_id("2879065551");
    td.set_start_date("20250721");
    td.set_start_time("14:56:00");
    auto const [r, trip] = gtfsrt_resolve_run(
        date::sys_days{2025_y / July / 21}, tt, &rtt, {}, td);
    ASSERT_TRUE(r.valid());
    EXPECT_TRUE(r.is_rt());
    auto const fr = rt::frun{tt, &rtt, r};
    EXPECT_EQ(1, fr[0].delay(nigiri::event_type::kDep).count());
  }
}

mem_dir nearby_stops_files() {
  return mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
RPM,regiobus Potsdam Mittelmark,https://example.org,Europe/Berlin

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
DAILY,1,1,1,1,1,1,1,20250701,20250731
FRI,0,0,0,0,1,0,0,20250701,20250731

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
de:11000:900049251,Machnower Str./Berlepschstr.,52.429424,13.256863,1,
de:11000:900049251::4,Machnower Str./Berlepschstr.,52.429424,13.256863,0,de:11000:900049251
de:11000:900049251::1,Machnower Str./Berlepschstr.,52.429500,13.256700,0,de:11000:900049251
de:11000:900049201,S Zehlendorf,52.431210,13.259227,1,
de:11000:900049201::1,S Zehlendorf,52.431760,13.259046,0,de:11000:900049201
de:11000:900049201::2,S Zehlendorf,52.432278,13.258904,0,de:11000:900049201
de:11000:900049271,Zehlendorf Eiche [112 Telt. Damm 5],52.434410,13.260235,1,
de:11000:900049271::2,Zehlendorf Eiche [112 Telt. Damm 5],52.434410,13.260235,0,de:11000:900049271
de:11000:900049241,Zehlendorf Eiche,52.435314,13.259691,1,
de:11000:900049241::3,Zehlendorf Eiche,52.435314,13.259691,0,de:11000:900049241
rbl:4711,S Zehlendorf (RBL),52.431800,13.259100,0,
b,B,52.500000,13.400000,1,
b::1,B,52.500000,13.400100,0,b
b::2,B,52.500050,13.400100,0,b
d,D,52.502000,13.400000,0,
f,F,52.501000,13.400000,0,
p,P,52.600000,13.400000,0,
p2,P2,52.600900,13.400000,0,
q,Q,52.610000,13.400000,0,
x1,X1,52.620000,13.400000,0,
x2,X2,52.630000,13.400000,0,
x3,X3,52.640000,13.400000,0,
r,R,52.590000,13.400000,0,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
623,RPM,623,,3
X,RPM,X,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,direction_id
623,DAILY,fwd,Zehlendorf Eiche,0
623,FRI,rev,Stahnsdorf Waldschänke,1
623,DAILY,loop,S Zehlendorf,0
X,DAILY,fwd2,F,0
X,FRI,rev2,B,1
X,DAILY,dp,R,0

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
fwd,20:42:30,20:42:30,de:11000:900049251::4,0
fwd,20:44:00,20:44:00,de:11000:900049201::1,1
fwd,20:45:00,20:45:00,de:11000:900049271::2,2
fwd,20:46:00,20:46:00,de:11000:900049241::3,3
rev,20:47:00,20:47:00,de:11000:900049241::3,0
rev,20:48:00,20:48:00,de:11000:900049201::2,1
rev,20:50:00,20:50:00,de:11000:900049251::1,2
loop,21:30:00,21:30:00,de:11000:900049251::4,0
loop,21:33:00,21:33:00,de:11000:900049271::2,1
loop,21:34:00,21:34:00,de:11000:900049241::3,2
loop,21:50:00,21:50:00,de:11000:900049251::1,3
loop,22:00:00,22:00:00,de:11000:900049201::2,4
fwd2,10:00:00,10:00:00,b::1,0
fwd2,10:02:00,10:02:00,d,1
fwd2,10:04:00,10:04:00,f,2
rev2,10:03:00,10:03:00,d,0
rev2,10:05:00,10:05:00,b::2,1
dp,12:00:00,12:00:00,p,0
dp,12:04:00,12:04:00,q,1
dp,12:05:00,12:05:00,x1,2
dp,12:05:00,12:05:00,x2,3
dp,12:06:00,12:06:00,x3,4
dp,12:06:00,12:06:00,p2,5
dp,12:08:00,12:08:00,r,6
)__");
}

std::string siri_journey(std::string_view date,
                         std::string_view line,
                         std::string_view ref,
                         std::string_view calls) {
  auto msg = fmt::format(R"(<?xml version="1.0" encoding="UTF-8"?>
<Siri xmlns="http://www.siri.org.uk/siri" version="2.0">
  <ServiceDelivery>
    <ResponseTimestamp>{0}T20:40:00+02:00</ResponseTimestamp>
    <EstimatedTimetableDelivery version="2.0">
      <EstimatedJourneyVersionFrame>
        <EstimatedVehicleJourney>
          <FramedVehicleJourneyRef>
            <DataFrameRef>{0}</DataFrameRef>
            <DatedVehicleJourneyRef>{1}</DatedVehicleJourneyRef>
          </FramedVehicleJourneyRef>
          {3}
          <Monitored>true</Monitored>
          <EstimatedCalls>{2}</EstimatedCalls>
          <IsCompleteStopSequence>false</IsCompleteStopSequence>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>)",
                         date, ref, calls,
                         line.empty() ? std::string{}
                                      : fmt::format("<PublishedLineName>{}"
                                                    "</PublishedLineName>",
                                                    line));
  for (auto pos = msg.find("DATE"); pos != std::string::npos;
       pos = msg.find("DATE", pos)) {
    msg.replace(pos, 4U, date);
  }
  return msg;
}

constexpr auto const kReverseCalls = R"(
            <EstimatedCall>
              <StopPointRef>de:11000:900049241</StopPointRef>
              <AimedDepartureTime>DATET20:47:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET20:47:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>de:11000:900049201</StopPointRef>
              <AimedArrivalTime>DATET20:48:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET20:48:00+02:00</ExpectedArrivalTime>
              <AimedDepartureTime>DATET20:48:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET20:48:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>)";

constexpr auto const kForwardRblCalls = R"(
            <EstimatedCall>
              <StopPointRef>de:11000:900049251</StopPointRef>
              <AimedDepartureTime>DATET20:42:30+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET20:43:30+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>rbl:4711</StopPointRef>
              <AimedArrivalTime>DATET20:44:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET20:45:00+02:00</ExpectedArrivalTime>
              <AimedDepartureTime>DATET20:44:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET20:45:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>de:11000:900049241</StopPointRef>
              <AimedArrivalTime>DATET20:46:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET20:47:00+02:00</ExpectedArrivalTime>
            </EstimatedCall>)";

constexpr auto const kForwardExtraStopCalls = R"(
            <EstimatedCall>
              <StopPointRef>de:11000:900049251</StopPointRef>
              <AimedDepartureTime>DATET20:42:30+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET20:43:30+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>rbl:4711</StopPointRef>
              <AimedArrivalTime>DATET20:43:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET20:44:00+02:00</ExpectedArrivalTime>
              <AimedDepartureTime>DATET20:43:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET20:44:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>de:11000:900049201</StopPointRef>
              <AimedArrivalTime>DATET20:44:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET20:47:00+02:00</ExpectedArrivalTime>
              <AimedDepartureTime>DATET20:44:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET20:47:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>de:11000:900049241</StopPointRef>
              <AimedArrivalTime>DATET20:46:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET20:49:00+02:00</ExpectedArrivalTime>
            </EstimatedCall>)";

constexpr auto const kReverseOwnStopBeforeCalls = R"(
            <EstimatedCall>
              <StopPointRef>d</StopPointRef>
              <AimedDepartureTime>DATET10:03:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET10:03:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>b::2</StopPointRef>
              <AimedArrivalTime>DATET10:05:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET10:05:00+02:00</ExpectedArrivalTime>
            </EstimatedCall>)";

constexpr auto const kAlignmentCalls = R"(
            <EstimatedCall>
              <StopPointRef>p</StopPointRef>
              <AimedDepartureTime>DATET12:04:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET12:04:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>q</StopPointRef>
              <AimedArrivalTime>DATET12:05:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET12:07:00+02:00</ExpectedArrivalTime>
              <AimedDepartureTime>DATET12:05:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET12:07:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>r</StopPointRef>
              <AimedArrivalTime>DATET12:08:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET12:10:00+02:00</ExpectedArrivalTime>
            </EstimatedCall>)";

constexpr auto const kLoopCalls = R"(
            <EstimatedCall>
              <StopPointRef>de:11000:900049201</StopPointRef>
              <AimedDepartureTime>DATET21:30:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET21:32:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>de:11000:900049271</StopPointRef>
              <AimedDepartureTime>DATET21:33:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET21:35:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>de:11000:900049241</StopPointRef>
              <AimedDepartureTime>DATET21:34:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET21:36:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>)";

struct siri_fixture {
  explicit siri_fixture(mem_dir files)
      : files_{std::move(files)},
        tt_{loader::load(
            std::vector<loader::dir_source>{
                {.dir_ = files_,
                 .loader_config_ = {.link_stop_distance_ = 500U}}},
            {2025_y / July / 1, 2025_y / July / 31})} {}

  rt_timetable update(date::sys_days const day,
                      std::string_view line,
                      std::string_view ref,
                      std::string_view calls) const {
    auto rtt = rt::create_rt_timetable(tt_, day);
    auto u = rt::vdv_aus::updater{tt_, source_idx_t{0},
                                  rt::vdv_aus::updater::xml_format::kSiri};
    auto const msg = siri_journey(date::format("%F", day), line, ref, calls);
    auto doc = pugi::xml_document{};
    doc.load_string(msg.c_str());
    u.update(rtt, doc);
    return rtt;
  }

  run resolve(rt_timetable const& rtt,
              date::sys_days const day,
              char const* trip_id,
              char const* start_time) const {
    auto td = transit_realtime::TripDescriptor{};
    td.set_trip_id(trip_id);
    td.set_start_date(date::format("%Y%m%d", day));
    td.set_start_time(start_time);
    return gtfsrt_resolve_run(day, tt_, &rtt, {}, td).first;
  }

  mem_dir files_;
  timetable tt_;
};

TEST(siri_update, nearby_stops_no_opposite_direction_match) {
  auto const t = siri_fixture{nearby_stops_files()};

  auto const thursday = date::sys_days{2025_y / July / 3};
  auto const rtt_thu =
      t.update(thursday, "623", "10120_623_2_1_4#BVG#", kReverseCalls);
  auto const fwd_thu = t.resolve(rtt_thu, thursday, "fwd", "20:42:30");
  ASSERT_TRUE(fwd_thu.valid());
  EXPECT_FALSE(fwd_thu.is_rt());

  auto const friday = date::sys_days{2025_y / July / 4};
  auto const rtt_fri =
      t.update(friday, "623", "10120_623_2_1_4#BVG#", kReverseCalls);
  auto const rev_fri = t.resolve(rtt_fri, friday, "rev", "20:47:00");
  ASSERT_TRUE(rev_fri.valid());
  EXPECT_TRUE(rev_fri.is_rt());
  EXPECT_FALSE(t.resolve(rtt_fri, friday, "fwd", "20:42:30").is_rt());

  auto const rtt2_thu =
      t.update(thursday, "X", "rev2#RPM#", kReverseOwnStopBeforeCalls);
  EXPECT_FALSE(t.resolve(rtt2_thu, thursday, "fwd2", "10:00:00").is_rt());

  auto const rtt2_fri =
      t.update(friday, "X", "rev2#RPM#", kReverseOwnStopBeforeCalls);
  EXPECT_TRUE(t.resolve(rtt2_fri, friday, "rev2", "10:03:00").is_rt());
  EXPECT_FALSE(t.resolve(rtt2_fri, friday, "fwd2", "10:00:00").is_rt());
}

TEST(siri_update, nearby_stops_unknown_stop_id_match) {
  auto const t = siri_fixture{nearby_stops_files()};

  auto const thursday = date::sys_days{2025_y / July / 3};
  auto const rtt =
      t.update(thursday, "623", "623-22190#RPM#", kForwardRblCalls);
  auto const r = t.resolve(rtt, thursday, "fwd", "20:42:30");
  ASSERT_TRUE(r.valid());
  ASSERT_TRUE(r.is_rt());
  auto const fr = rt::frun{t.tt_, &rtt, r};
  EXPECT_EQ(1, fr[1].delay(event_type::kArr).count());
  EXPECT_EQ(1, fr[3].delay(event_type::kArr).count());

  auto const rtt_extra =
      t.update(thursday, "623", "623-22191#RPM#", kForwardExtraStopCalls);
  auto const r_extra = t.resolve(rtt_extra, thursday, "fwd", "20:42:30");
  ASSERT_TRUE(r_extra.is_rt());
  auto const fr_extra = rt::frun{t.tt_, &rtt_extra, r_extra};
  EXPECT_EQ(3, fr_extra[1].delay(event_type::kArr).count());
  EXPECT_EQ(3, fr_extra[1].delay(event_type::kDep).count());

  auto const rtt_m32 =
      t.update(thursday, "M32", "623-22190#RPM#", kForwardRblCalls);
  EXPECT_FALSE(t.resolve(rtt_m32, thursday, "fwd", "20:42:30").is_rt());
}

TEST(siri_update, nearby_stops_in_order_alignment) {
  auto const t = siri_fixture{nearby_stops_files()};

  auto const thursday = date::sys_days{2025_y / July / 3};
  auto const rtt = t.update(thursday, "X", "dp#RPM#", kAlignmentCalls);
  auto const r = t.resolve(rtt, thursday, "dp", "12:00:00");
  ASSERT_TRUE(r.valid());
  ASSERT_TRUE(r.is_rt());
  auto const fr = rt::frun{t.tt_, &rtt, r};
  EXPECT_EQ(3, fr[1].delay(event_type::kArr).count());
}

TEST(siri_update, nearby_stops_own_stop_served_later) {
  auto const t = siri_fixture{nearby_stops_files()};

  auto const thursday = date::sys_days{2025_y / July / 3};
  auto const rtt = t.update(thursday, "623", "623-155#RPM#", kLoopCalls);
  auto const r = t.resolve(rtt, thursday, "loop", "21:30:00");
  ASSERT_TRUE(r.valid());
  ASSERT_TRUE(r.is_rt());
  auto const fr = rt::frun{t.tt_, &rtt, r};
  EXPECT_EQ(2, fr[0].delay(event_type::kDep).count());
  EXPECT_EQ(2, fr[2].delay(event_type::kDep).count());
}

mem_dir line_change_block_files() {
  return mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
RPM,regiobus Potsdam Mittelmark,https://example.org,Europe/Berlin

# calendar.txt
service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date
DAILY,1,1,1,1,1,1,1,20250701,20250731

# stops.txt
stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station
s1,S1,52.700000,13.400000,0,
s2,S2,52.710000,13.400000,0,
s3,S3,52.720000,13.400000,0,
s4,S4,52.730000,13.400000,0,
s5,S5,52.740000,13.400000,0,
s6,S6,52.750000,13.400000,0,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_type
X,RPM,X,,3
Y,RPM,Y,,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
X,DAILY,blk_x,S3,B1
Y,DAILY,blk_y,S6,B1
Y,DAILY,pre_b2,S2,B2
Y,DAILY,end_b2,S4,B2

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence
blk_x,13:00:00,13:00:00,s1,0
blk_x,13:05:00,13:05:00,s2,1
blk_x,13:10:00,13:10:00,s3,2
blk_y,13:12:00,13:12:00,s3,0
blk_y,13:15:00,13:15:00,s4,1
blk_y,13:18:00,13:18:00,s5,2
blk_y,13:21:00,13:21:00,s6,3
pre_b2,13:01:00,13:01:00,s1,0
pre_b2,13:06:00,13:06:00,s2,1
end_b2,13:07:00,13:07:00,s2,0
end_b2,13:15:00,13:15:00,s4,1
)__");
}

constexpr auto const kLineChangeBlockCalls = R"(
            <EstimatedCall>
              <StopPointRef>s4</StopPointRef>
              <AimedArrivalTime>DATET13:15:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET13:16:00+02:00</ExpectedArrivalTime>
              <AimedDepartureTime>DATET13:15:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET13:16:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>s5</StopPointRef>
              <AimedDepartureTime>DATET13:18:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>DATET13:19:00+02:00</ExpectedDepartureTime>
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>s6</StopPointRef>
              <AimedArrivalTime>DATET13:21:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>DATET13:22:00+02:00</ExpectedArrivalTime>
            </EstimatedCall>)";

TEST(siri_update, line_match_only_on_matched_trip) {
  auto const t = siri_fixture{line_change_block_files()};

  auto const thursday = date::sys_days{2025_y / July / 3};
  auto const rtt_x = t.update(thursday, "X", "blk#RPM#", kLineChangeBlockCalls);
  EXPECT_FALSE(t.resolve(rtt_x, thursday, "blk_y", "13:12:00").is_rt());

  auto const rtt_y = t.update(thursday, "Y", "blk#RPM#", kLineChangeBlockCalls);
  EXPECT_TRUE(t.resolve(rtt_y, thursday, "blk_y", "13:12:00").is_rt());
}

mem_dir platforms_files() {
  return mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
MTA,MOTIS Transit Authority,https://motis-project.de/,Europe/Berlin
OTHER,Other Transit Authority,https://motis-project.de/,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
D,20240710,1

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station,platform_code
A,A,,49.0,8.0,,,,
P,P,,49.1,8.1,,1,,
P1,P,,49.1,8.1,,0,P,1
P2_NO_ROUTES,P,,49.1001,8.1,,0,P,2
P3_OTHER_PROVIDER,P,,49.1002,8.1,,0,P,3
P8_NO_PARENT,P,,49.0998,8.1,,0,,8
R7_OTHER_NAME,R,,49.1002,8.1002,,0,,7
Q,Q,,49.1003,8.1,,1,,
Q4_OTHER_STATION,Q,,49.1003,8.1,,0,Q,4
C,C,,49.2,8.2,,1,,
C1,C,,49.2,8.2,,0,C,1
C2_NO_ROUTES,C,,49.2001,8.2,,0,C,2

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
AC,MTA,AC,AC,A -> C,2
BUS,OTHER,BUS,BUS,P3 -> C,3
RE,MTA,RE,RE,P8 -> C,2

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
AC,D,AC_TRIP,AC_TRIP,1
BUS,D,BUS_TRIP,BUS_TRIP,2
RE,D,RE_P8_TRIP,RE_P8_TRIP,3
RE,D,RE_R7_TRIP,RE_R7_TRIP,4

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
AC_TRIP,00:00,00:00,A,0,0,0
AC_TRIP,01:00,01:00,P1,1,0,0
AC_TRIP,02:00,02:00,C1,2,0,0
BUS_TRIP,05:00,05:00,P3_OTHER_PROVIDER,0,0,0
BUS_TRIP,06:00,06:00,C1,1,0,0
RE_P8_TRIP,11:00,11:00,P8_NO_PARENT,0,0,0
RE_P8_TRIP,12:00,12:00,C1,1,0,0
RE_R7_TRIP,13:00,13:00,R7_OTHER_NAME,0,0,0
RE_R7_TRIP,14:00,14:00,C1,1,0,0

# transfers.txt
from_stop_id,to_stop_id,transfer_type,min_transfer_time,from_route_id,to_route_id,from_trip_id,to_trip_id
P1,P1,2,120,,,,
P1,P1,2,600,AC,,,
)__");
}

mem_dir stops_only_files() {
  return mem_dir::read(R"__(
# agency.txt
agency_id,agency_name,agency_url,agency_timezone
MTA,MOTIS Transit Authority,https://motis-project.de/,Europe/Berlin

# calendar_dates.txt
service_id,date,exception_type
D,20240710,1

# stops.txt
stop_id,stop_name,stop_desc,stop_lat,stop_lon,stop_url,location_type,parent_station,platform_code
P,P,,49.1,8.1,,1,,
P5_OTHER_DATASET,P,,49.1,8.1001,,0,P,5
X,X,,50.0,9.0,,,,
Y,Y,,50.1,9.0,,,,

# routes.txt
route_id,agency_id,route_short_name,route_long_name,route_desc,route_type
XY,MTA,XY,XY,X -> Y,3

# trips.txt
route_id,service_id,trip_id,trip_headsign,block_id
XY,D,XY_TRIP,XY_TRIP,1

# stop_times.txt
trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type
XY_TRIP,10:00,10:00,X,0,0,0
XY_TRIP,11:00,11:00,Y,1,0,0
)__");
}

std::string siri_ac_msg(std::string_view const p1_arrival_platform,
                        std::string_view const p1_departure_platform,
                        std::string_view const c1_arrival_platform) {
  auto const platform = [](std::string_view const tag,
                           std::string_view const name) {
    return name.empty() ? std::string{}
                        : fmt::format("<{0}>{1}</{0}>", tag, name);
  };
  return fmt::format(
      R"(<?xml version="1.0" encoding="UTF-8"?>
<Siri xmlns="http://www.siri.org.uk/siri" version="2.0">
  <ServiceDelivery>
    <EstimatedTimetableDelivery version="2.0">
      <EstimatedJourneyVersionFrame>
        <EstimatedVehicleJourney>
          <LineRef>AC</LineRef>
          <DatedVehicleJourneyRef>AC-1</DatedVehicleJourneyRef>
          <PublishedLineName>AC</PublishedLineName>
          <IsCompleteStopSequence>true</IsCompleteStopSequence>
          <RecordedCalls>
            <RecordedCall>
              <StopPointRef>A</StopPointRef>
              <AimedDepartureTime>2024-07-10T00:00:00+02:00</AimedDepartureTime>
              <ActualDepartureTime>2024-07-10T00:05:00+02:00</ActualDepartureTime>
            </RecordedCall>
          </RecordedCalls>
          <EstimatedCalls>
            <EstimatedCall>
              <StopPointRef>P1</StopPointRef>
              <AimedArrivalTime>2024-07-10T01:00:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2024-07-10T01:05:00+02:00</ExpectedArrivalTime>
              {0}
              <AimedDepartureTime>2024-07-10T01:00:00+02:00</AimedDepartureTime>
              <ExpectedDepartureTime>2024-07-10T01:05:00+02:00</ExpectedDepartureTime>
              {1}
            </EstimatedCall>
            <EstimatedCall>
              <StopPointRef>C1</StopPointRef>
              <AimedArrivalTime>2024-07-10T02:00:00+02:00</AimedArrivalTime>
              <ExpectedArrivalTime>2024-07-10T02:05:00+02:00</ExpectedArrivalTime>
              {2}
            </EstimatedCall>
          </EstimatedCalls>
        </EstimatedVehicleJourney>
      </EstimatedJourneyVersionFrame>
    </EstimatedTimetableDelivery>
  </ServiceDelivery>
</Siri>
)",
      platform("ArrivalPlatformName", p1_arrival_platform),
      platform("DeparturePlatformName", p1_departure_platform),
      platform("ArrivalPlatformName", c1_arrival_platform));
}

TEST(siri_update, track_change) {
  auto const timetable_dir = platforms_files();
  auto const stops_only_dir = stops_only_files();
  auto const tt = loader::load({{timetable_dir}, {stops_only_dir}},
                               {2024_y / July / 1, 2024_y / July / 31});
  auto const get_loc = [&](std::string_view id,
                           source_idx_t const src = source_idx_t{0}) {
    return tt.locations_.location_id_to_idx_.at({id, src});
  };
  auto const is_equivalent_to_p1 = [&](location_idx_t const l) {
    return utl::find(tt.locations_.equivalences_[get_loc("P1")], l) !=
           end(tt.locations_.equivalences_[get_loc("P1")]);
  };
  ASSERT_TRUE(is_equivalent_to_p1(get_loc("Q4_OTHER_STATION")));
  ASSERT_TRUE(is_equivalent_to_p1(get_loc("R7_OTHER_NAME")));
  ASSERT_TRUE(
      is_equivalent_to_p1(get_loc("P5_OTHER_DATASET", source_idx_t{1})));

  auto scheduled_p1_virtual = location_idx_t::invalid();
  tt.locations_.for_each_virt(
      get_loc("P1"), [&](location_idx_t const v) { scheduled_p1_virtual = v; });
  ASSERT_NE(location_idx_t::invalid(), scheduled_p1_virtual);
  auto const scheduled = std::pair{scheduled_p1_virtual, get_loc("C1")};

  auto rtt = rt::create_rt_timetable(tt, date::sys_days{2024_y / July / 10});
  auto u = rt::vdv_aus::updater{tt, source_idx_t{0},
                                rt::vdv_aus::updater::xml_format::kSiri};

  auto const update_platforms =
      [&](std::string_view const p1_arrival_platform,
          std::string_view const p1_departure_platform,
          std::string_view const c1_arrival_platform) {
        auto doc = pugi::xml_document{};
        doc.load_string(siri_ac_msg(p1_arrival_platform, p1_departure_platform,
                                    c1_arrival_platform)
                            .c_str());
        EXPECT_EQ(1U, u.update(rtt, doc).found_runs_);
        auto const fr = rt::frun::from_rt(tt, &rtt, rt_transport_idx_t{0});
        EXPECT_EQ(3U, fr.size());
        return std::pair{fr[1].get_stop().location_idx(),
                         fr[2].get_stop().location_idx()};
      };

  EXPECT_EQ(scheduled, update_platforms("1", "1", "1"));

  EXPECT_EQ(std::pair(get_loc("P2_NO_ROUTES"), get_loc("C2_NO_ROUTES")),
            update_platforms("1", "2", "2"));
  {
    auto const fr = rt::frun::from_rt(tt, &rtt, rt_transport_idx_t{0});
    EXPECT_EQ("1", fr[1].get_track_override(event_type::kArr));
    EXPECT_EQ("2", fr[1].get_track_override(event_type::kDep));
    EXPECT_EQ("2", fr[2].get_track_override(event_type::kArr));
  }

  EXPECT_EQ(scheduled, update_platforms("1", "3", "1"));

  EXPECT_EQ(std::pair(get_loc("P2_NO_ROUTES"), get_loc("C1")),
            update_platforms("2", "", "1"));

  EXPECT_EQ(scheduled, update_platforms("1", "9", "9"));

  EXPECT_EQ(std::pair(get_loc("P8_NO_PARENT"), get_loc("C1")),
            update_platforms("1", "8", "1"));

  EXPECT_EQ(scheduled, update_platforms("1", "7", "1"));
  EXPECT_EQ(scheduled, update_platforms("1", "4", "1"));
  EXPECT_EQ(scheduled, update_platforms("1", "5", "1"));
}
