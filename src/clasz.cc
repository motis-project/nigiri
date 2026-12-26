#include "nigiri/clasz.h"

#include "cista/hash.h"

#include "utl/verify.h"

namespace nigiri {

clasz to_clasz(std::string_view s) {
  switch (cista::hash(s)) {
    case cista::hash("AIR"): return clasz::kAir;
    case cista::hash("HIGHSPEED"): return clasz::kHighSpeed;
    case cista::hash("LONGDISTANCE"): return clasz::kLongDistance;
    case cista::hash("COACH"): return clasz::kCoach;
    case cista::hash("NIGHT"): return clasz::kNight;
    case cista::hash("RIDE_SHARING"): return clasz::kRideSharing;
    case cista::hash("RIDESHARING"): return clasz::kRideSharing;
    case cista::hash("REGIONALFAST"): return clasz::kRegional;
    case cista::hash("REGIONAL"): return clasz::kRegional;
    case cista::hash("METRO"): return clasz::kSuburban;
    case cista::hash("SUBURBAN"): return clasz::kSuburban;
    case cista::hash("SUBWAY"): return clasz::kSubway;
    case cista::hash("TRAM"): return clasz::kTram;
    case cista::hash("BUS"): return clasz::kBus;
    case cista::hash("SHIP"): return clasz::kShip;
    case cista::hash("ODM"): return clasz::kODM;
    case cista::hash("FUNICULAR"): return clasz::kODM;
    case cista::hash("AERIALLIFT"): return clasz::kAerialLift;
    case cista::hash("OTHER"): return clasz::kOther;
  }
  throw utl::fail("{} is not a valid clasz", s);
}

}  // namespace nigiri
