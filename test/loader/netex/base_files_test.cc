#include "gtest/gtest.h"

#include "utl/helpers/algorithm.h"

#include "nigiri/loader/load.h"
#include "nigiri/timetable.h"

using namespace date;
using namespace nigiri;

// Line L in the second base file has no category/operator reference: it points
// to that file's "" defaults, which base already has from the first base file.
constexpr auto kBaseFilesNetex = R"(
# SITE.xml
<PublicationDelivery>
<dataObjects>
<CompositeFrame>
  <FrameDefaults>
    <DefaultLocale><TimeZone>Europe/Zurich</TimeZone></DefaultLocale>
  </FrameDefaults>
</CompositeFrame>
</dataObjects>
</PublicationDelivery>

# SERVICE.xml
<PublicationDelivery>
<dataObjects>
<CompositeFrame>
  <FrameDefaults>
    <DefaultLocale><TimeZone>Europe/Zurich</TimeZone></DefaultLocale>
  </FrameDefaults>
  <frames>
    <ServiceFrame>
      <lines>
        <Line id="L"><Name>Line L</Name><ShortName>L1</ShortName></Line>
      </lines>
      <scheduledStopPoints>
        <ScheduledStopPoint id="A"><Name>A</Name><Location><Longitude>8.50</Longitude><Latitude>47.3</Latitude></Location></ScheduledStopPoint>
        <ScheduledStopPoint id="B"><Name>B</Name><Location><Longitude>8.51</Longitude><Latitude>47.3</Latitude></Location></ScheduledStopPoint>
      </scheduledStopPoints>
      <journeyPatterns>
        <ServiceJourneyPattern id="JP">
          <RouteView><LineRef ref="L"/></RouteView>
          <pointsInSequence>
            <StopPointInJourneyPattern id="SP_A"><ScheduledStopPointRef ref="A"/></StopPointInJourneyPattern>
            <StopPointInJourneyPattern id="SP_B"><ScheduledStopPointRef ref="B"/></StopPointInJourneyPattern>
          </pointsInSequence>
        </ServiceJourneyPattern>
      </journeyPatterns>
    </ServiceFrame>
  </frames>
</CompositeFrame>
</dataObjects>
</PublicationDelivery>

# TIMETABLE.xml
<PublicationDelivery>
<dataObjects>
<CompositeFrame>
  <FrameDefaults>
    <DefaultLocale><TimeZone>Europe/Zurich</TimeZone></DefaultLocale>
  </FrameDefaults>
  <frames>
    <ServiceCalendarFrame>
      <validityConditions>
        <AvailabilityCondition id="AC">
          <FromDate>2025-12-14T00:00:00</FromDate>
          <ToDate>2025-12-14T00:00:00</ToDate>
          <ValidDayBits>1</ValidDayBits>
        </AvailabilityCondition>
      </validityConditions>
    </ServiceCalendarFrame>
    <TimetableFrame>
      <vehicleJourneys>
        <ServiceJourney id="T">
          <keyList><KeyValue><Key>TripNr</Key><Value>1</Value></KeyValue></keyList>
          <validityConditions><AvailabilityConditionRef ref="AC"/></validityConditions>
          <LineRef ref="L"/>
          <ServiceJourneyPatternRef ref="JP"/>
          <passingTimes>
            <TimetabledPassingTime><StopPointInJourneyPatternRef ref="SP_A"/><DepartureTime>10:00:00</DepartureTime></TimetabledPassingTime>
            <TimetabledPassingTime><StopPointInJourneyPatternRef ref="SP_B"/><ArrivalTime>10:10:00</ArrivalTime></TimetabledPassingTime>
          </passingTimes>
        </ServiceJourney>
      </vehicleJourneys>
    </TimetableFrame>
  </frames>
</CompositeFrame>
</dataObjects>
</PublicationDelivery>
)";

TEST(netex, base_file_line_without_refs) {
  auto const tt = loader::load(
      {{.tag_ = "test",
        .path_ = kBaseFilesNetex,
        .loader_config_ = {.base_paths_ = {"SITE.xml", "SERVICE.xml"}}}},
      {.merge_dupes_intra_src_ = false, .merge_dupes_inter_src_ = false},
      {2025_y / December / 14, 2025_y / December / 15});

  EXPECT_TRUE(utl::any_of(tt.trip_id_strings_,
                          [](auto&& id) { return id.view() == "T"; }));
  EXPECT_TRUE(utl::any_of(
      tt.route_ids_[source_idx_t{0}].route_id_short_names_,
      [&](auto const t) { return tt.get_default_translation(t) == "L1"; }));
}
