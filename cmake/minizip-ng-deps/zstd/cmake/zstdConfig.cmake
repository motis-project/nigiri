# Redirects minizip-ng's find_package(zstd QUIET CONFIG) to the zstd vendored
# in .pkg (deps/zstd), which pkg adds via deps/CMakeLists.txt.

set(zstd_VERSION 1.5.8)
set(zstd_FOUND ON)

# zstd only defines these aliases inside its export sets, so create the ones
# minizip-ng links against
add_library(zstd::libzstd_static ALIAS libzstd_static)
if(TARGET libzstd_shared)
    add_library(zstd::libzstd_shared ALIAS libzstd_shared)
endif()
