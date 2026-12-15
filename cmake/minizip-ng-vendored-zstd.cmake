# When nigiri is built as a subdirectory, the parent project's pkg-generated
# deps/CMakeLists.txt adds zstd and minizip-ng before nigiri's CMakeLists.txt is
# processed. minizip-ng's find_package(zstd) therefore cannot use the shims in
# cmake/minizip-ng-deps.cmake and picks up a system zstd or none at all.
# Patch the already-created minizip target to use the zstd vendored by pkg
# (deps/zstd).

if (NOT TARGET MINIZIP::minizip AND NOT TARGET minizip)
  return()
endif ()

if (TARGET MINIZIP::minizip)
  get_target_property(_nigiri_minizip MINIZIP::minizip ALIASED_TARGET)
  if (NOT _nigiri_minizip)
    set(_nigiri_minizip MINIZIP::minizip)
  endif ()
else ()
  set(_nigiri_minizip minizip)
endif ()

if (NOT TARGET libzstd_static)
  return()
endif ()

get_target_property(_nigiri_minizip_defs ${_nigiri_minizip} COMPILE_DEFINITIONS)
if (NOT _nigiri_minizip_defs)
  set(_nigiri_minizip_defs "")
endif ()

if (NOT "HAVE_ZSTD" IN_LIST _nigiri_minizip_defs)
  # minizip-ng was configured without zstd: add its zstd stream implementation.
  get_target_property(_nigiri_minizip_src_dir ${_nigiri_minizip} SOURCE_DIR)
  if (_nigiri_minizip_src_dir)
    target_sources(${_nigiri_minizip} PRIVATE
      "${_nigiri_minizip_src_dir}/mz_strm_zstd.c")
    target_include_directories(${_nigiri_minizip} PRIVATE
      "${_nigiri_minizip_src_dir}")
  endif ()

  # If minizip-ng found no codecs at all, it marked both compression and
  # decompression unsupported. Enabling zstd makes both available.
  list(REMOVE_ITEM _nigiri_minizip_defs
    MZ_ZIP_NO_DECOMPRESSION MZ_ZIP_NO_COMPRESSION)
  list(APPEND _nigiri_minizip_defs HAVE_ZSTD)
  set_target_properties(${_nigiri_minizip} PROPERTIES
    COMPILE_DEFINITIONS "${_nigiri_minizip_defs}")
endif ()

# Replace any system zstd target from minizip-ng's find_package with the
# vendored target. For static minizip, also rewrite its transitive link
# interface so consumers pick up the vendored zstd as well.
get_target_property(_nigiri_minizip_type ${_nigiri_minizip} TYPE)
foreach (_prop LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
  if (_prop STREQUAL "INTERFACE_LINK_LIBRARIES"
      AND NOT _nigiri_minizip_type STREQUAL "STATIC_LIBRARY")
    continue()
  endif ()

  get_target_property(_nigiri_minizip_libs ${_nigiri_minizip} ${_prop})
  if (NOT _nigiri_minizip_libs)
    set(_nigiri_minizip_libs "")
  endif ()

  set(_nigiri_minizip_libs_new "")
  set(_nigiri_minizip_has_vendored_zstd FALSE)
  foreach (_lib IN LISTS _nigiri_minizip_libs)
    if (_lib STREQUAL "libzstd_static" OR _lib STREQUAL "$<LINK_ONLY:libzstd_static>")
      set(_nigiri_minizip_has_vendored_zstd TRUE)
      list(APPEND _nigiri_minizip_libs_new "${_lib}")
    elseif (_lib MATCHES "zstd::" OR _lib MATCHES "libzstd")
      string(REGEX REPLACE "zstd::[A-Za-z0-9_]+" "libzstd_static" _mapped "${_lib}")
      if (_mapped MATCHES "libzstd_static")
        set(_nigiri_minizip_has_vendored_zstd TRUE)
        list(APPEND _nigiri_minizip_libs_new "${_mapped}")
      endif ()
    else ()
      list(APPEND _nigiri_minizip_libs_new "${_lib}")
    endif ()
  endforeach ()

  if (NOT _nigiri_minizip_has_vendored_zstd)
    if (_prop STREQUAL "INTERFACE_LINK_LIBRARIES")
      list(APPEND _nigiri_minizip_libs_new "$<LINK_ONLY:libzstd_static>")
    else ()
      list(APPEND _nigiri_minizip_libs_new libzstd_static)
    endif ()
  endif ()

  set_target_properties(${_nigiri_minizip} PROPERTIES
    ${_prop} "${_nigiri_minizip_libs_new}")
endforeach ()
