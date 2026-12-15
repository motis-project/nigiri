# Shim package-config files that redirect minizip-ng's find_package() calls to
# the pinned in-tree dependency builds. They are found via CMAKE_PREFIX_PATH:
# layout "cmake/minizip-ng-deps/<name>/cmake/<name>Config.cmake" matches one of
# the standard config-search patterns for prefix <dirname>.
#
# The zstd shim must come before any system zstd package so that builds always
# use the zstd vendored by pkg (deps/zstd), not a machine-specific system one.

set(_minizip_deps_prefix ${CMAKE_CURRENT_LIST_DIR}/minizip-ng-deps)
list(PREPEND CMAKE_PREFIX_PATH ${_minizip_deps_prefix})
list(PREPEND CMAKE_MODULE_PATH ${_minizip_deps_prefix}/zlib-modules)

# Pin zstd_DIR as well: a previous configure may have cached a system zstd.
set(zstd_DIR ${_minizip_deps_prefix}/zstd/cmake CACHE PATH
    "Path to the vendored zstd CMake package" FORCE)
