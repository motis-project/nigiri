cmake_minimum_required(VERSION 3.22)
project(nigiri)

option(NIGIRI_CUDA "enable CUDA functions" OFF)

if (NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
  if (NIGIRI_MIMALLOC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
  else ()
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  endif ()
endif ()

include(cmake/buildcache.cmake)

if (NOT DEFINED PROJECT_IS_TOP_LEVEL OR PROJECT_IS_TOP_LEVEL)
  # minizip-ng (added by pkg) needs these options and the shim configs below
  # so its package discovery resolves the pinned in-tree dependencies.
  set(MZ_ZLIB ON CACHE BOOL "Enables ZLIB compression")
  set(MZ_ZLIB_FLAVOR "zlib" CACHE STRING
      "Select the preferred zlib flavor - auto searches for zlib-ng then zlib")
  set(MZ_BZIP2 OFF CACHE BOOL "Enables BZIP2 compression")
  set(MZ_LZMA OFF CACHE BOOL "Enables LZMA & XZ compression")
  set(MZ_PPMD OFF CACHE BOOL "Enables PPMD compression")
  set(MZ_ZSTD ON CACHE BOOL "Enables ZSTD compression")
  set(MZ_FETCH_LIBS OFF CACHE BOOL "Enables fetching third-party libraries if not found")
  set(MZ_FORCE_FETCH_LIBS OFF CACHE BOOL "Enables fetching third-party libraries always")
  set(MZ_PKCRYPT OFF CACHE BOOL "Enables PKWARE traditional encryption")
  set(MZ_WZAES OFF CACHE BOOL "Enables WinZIP AES encryption")
  set(MZ_OPENSSL OFF CACHE BOOL "Enables OpenSSL for encryption")
  set(MZ_LIBBSD OFF CACHE BOOL "Builds with libbsd crypto random")
  set(MZ_DECOMPRESS_ONLY ON CACHE BOOL "Builds only the decompression code")
  include(cmake/minizip-ng-deps.cmake)
endif ()

include(cmake/pkg.cmake)
include(cmake/minizip-ng-vendored-zstd.cmake)


# --- GTFS-RT PROTOBUF ---
add_custom_command(
      OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/gtfsrt/gtfs-realtime.pb.h
      OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/gtfsrt/gtfs-realtime.pb.cc
      COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:protoc>
      --cpp_out=${CMAKE_CURRENT_BINARY_DIR}/generated/gtfsrt
      --proto_path=${CMAKE_CURRENT_SOURCE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/gtfs-realtime.proto
      DEPENDS protoc
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gtfs-realtime.proto
      COMMENT "Generating GTFS RT protocol buffers C++ code"
)
add_library(gtfsrt ${CMAKE_CURRENT_BINARY_DIR}/generated/gtfsrt/gtfs-realtime.pb.cc)
target_compile_features(gtfsrt PUBLIC cxx_std_23)
target_include_directories(gtfsrt SYSTEM PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(gtfsrt protobuf::libprotobuf)


# --- LINT ---
option(NIGIRI_LINT "Run clang-tidy with the compiler." OFF)
if (NIGIRI_LINT)
  # clang-tidy will be run on all targets defined hereafter
  include(cmake/clang-tidy.cmake)
endif ()

set(CMAKE_COMPILE_WARNING_AS_ERROR ON)
if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
  set(nigiri-compile-options
        -Weverything
        -Wno-c++98-compat
        -Wno-c++98-compat-pedantic
        -Wno-newline-eof
        -Wno-missing-prototypes
        -Wno-padded
        -Wno-double-promotion
        -Wno-undef
        -Wno-undefined-reinterpret-cast
        -Wno-float-conversion
        -Wno-global-constructors
        -Wno-exit-time-destructors
        -Wno-switch-enum
        -Wno-c99-designator
        -Wno-zero-as-null-pointer-constant
        -Wno-missing-noreturn
        -Wno-undefined-func-template
        -Wno-unsafe-buffer-usage
        -Wno-c++20-compat
        -Wno-reserved-macro-identifier
        -Wno-documentation-unknown-command
        -Wno-duplicate-enum
        -Wno-switch-default
        -Wno-ctad-maybe-unsupported
        -Wno-nrvo
        -Wno-thread-safety-negative
        -Wno-unused-private-field)
elseif ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang")
  set(nigiri-compile-options -Wall -Wextra)
elseif (NOT MSVC)
  set(nigiri-compile-options
        -Wall
        -Wextra
        -Wno-maybe-uninitialized)
endif ()


# --- LIB ---
file(GLOB_RECURSE nigiri-files src/*.cc)
add_library(nigiri ${nigiri-files})
target_include_directories(nigiri PUBLIC include)
target_link_libraries(
  nigiri
  PUBLIC
  cista
  geo
  utl
  fmt
  date
  MINIZIP::minizip
  date-tz
  wyhash
  unordered_dense
  gtfsrt
  oh
  opentelemetry_api
  pugixml
  boost-json
  sol2
  libluajit
  proj
  PRIVATE
  boost-iostreams
  zlibstatic
)
target_compile_features(nigiri PUBLIC cxx_std_23)
target_compile_options(nigiri PRIVATE ${nigiri-compile-options})
target_compile_definitions(nigiri PUBLIC PUGIXML_COMPACT=1)

# --- IMPORTER ---
file(GLOB_RECURSE nigiri-import-files exe/import.cc)
add_executable(nigiri-import ${nigiri-import-files})
target_link_libraries(nigiri-import PRIVATE nigiri boost-program_options ianatzdb-res)
target_compile_features(nigiri-import PUBLIC cxx_std_23)

# --- BENCHMARK ---
file(GLOB_RECURSE nigiri-benchmark-files exe/benchmark.cc)
add_executable(nigiri-benchmark ${nigiri-benchmark-files})
target_link_libraries(nigiri-benchmark PRIVATE nigiri boost-program_options ianatzdb-res)
target_compile_features(nigiri-benchmark PUBLIC cxx_std_23)

# --- QA ---
file(GLOB_RECURSE nigiri-qa-files exe/qa.cc)
add_executable(nigiri-qa ${nigiri-qa-files})
target_link_libraries(nigiri-qa PRIVATE nigiri boost-program_options)
target_compile_features(nigiri-qa PUBLIC cxx_std_23)

# --- TEST ---
add_library(nigiri-generated INTERFACE)
target_include_directories(nigiri-generated INTERFACE ${CMAKE_CURRENT_BINARY_DIR}/generated)
configure_file(
      ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dir.h.in
      ${CMAKE_CURRENT_BINARY_DIR}/generated/test_dir.h
)
file(GLOB_RECURSE nigiri-test-files test/*.cc)
add_executable(nigiri-test ${nigiri-test-files})
target_include_directories(nigiri-test PRIVATE include)
target_link_libraries(nigiri-test nigiri gmock ianatzdb-res nigiri-generated)
target_compile_features(nigiri-test PUBLIC cxx_std_23)
target_compile_options(nigiri-test PRIVATE ${nigiri-compile-options})


# MacOS fix for LuaJIT
if ("${CMAKE_CXX_COMPILER_ID}" STREQUAL "AppleClang")
  target_link_options(nigiri-import PRIVATE -Wl,-no_deduplicate)
  target_link_options(nigiri-test PRIVATE -Wl,-no_deduplicate)
  target_link_options(nigiri-benchmark PRIVATE -Wl,-no_deduplicate)
endif()

# CUDA Support
if (NIGIRI_CUDA)
  if (MSVC)
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
  else()
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -lineinfo")
  endif()
  enable_language(CUDA)

  find_package(CUDAToolkit REQUIRED)
  file(GLOB_RECURSE nigiri-gpu-files src/*.cu)
  add_library(nigiri-gpu STATIC ${nigiri-gpu-files})
  if (CMAKE_CXX_FLAGS MATCHES "-fsanitize")
    # Keep device assertions when using host sanitizer. They push per thread
    # register usage past what the launch configuration can satisfy, so cap it
    # here - this build checks correctness, it is not measured.
    set(nigiri-gpu-compile-options "-O3;-maxrregcount=64")
  else()
    set(nigiri-gpu-compile-options "-O3;-DNDEBUG")
  endif()
  set_target_properties(nigiri-gpu PROPERTIES
          COMPILE_OPTIONS "${nigiri-gpu-compile-options}"
          WINDOWS_EXPORT_ALL_SYMBOLS ON
          CUDA_STANDARD 20
          COMPILE_WARNING_AS_ERROR OFF
          RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
          LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
          INSTALL_RPATH "$ORIGIN/../lib:$ORIGIN/"
  )
  target_include_directories(nigiri-gpu PUBLIC include ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(nigiri-gpu PRIVATE cista fmt date unordered_dense geo utl)
  target_link_libraries(nigiri-gpu PUBLIC CUDA::cudart)

  target_compile_definitions(nigiri-gpu PUBLIC NIGIRI_CUDA)
  target_compile_definitions(nigiri PUBLIC NIGIRI_CUDA)

  # propagate the GPU implementations to every consumer of nigiri (motis, tools,
  # tests) so pong.cc's gpu_raptor instantiations resolve at link time
  target_link_libraries(nigiri PUBLIC nigiri-gpu)
  target_link_libraries(nigiri-test nigiri-gpu)
  target_link_libraries(nigiri-benchmark PRIVATE nigiri-gpu)
endif()