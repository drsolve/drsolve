cmake_minimum_required(VERSION 3.16)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" DRSOLVE_VERSION
  LIMIT_COUNT 1)
string(REGEX MATCH "^[0-9]+\\.[0-9]+\\.[0-9]+" DRSOLVE_PROJECT_VERSION
  "${DRSOLVE_VERSION}")
if(NOT DRSOLVE_PROJECT_VERSION)
  message(FATAL_ERROR "VERSION must start with MAJOR.MINOR.PATCH")
endif()

project(drsolve
  VERSION ${DRSOLVE_PROJECT_VERSION}
  DESCRIPTION "DRsolve: Dixon Resultant & Polynomial System Solver"
  LANGUAGES C
)

# ============================================================
# Build options
# ============================================================
option(DRSOLVE_ENABLE_PML       "Use bundled pml_det when available" ON)
option(DRSOLVE_ENABLE_OPENMP    "Enable OpenMP if available"              ON)
option(DRSOLVE_ENABLE_LTO       "Enable Link Time Optimization (-flto)"   ON)
option(DRSOLVE_ENABLE_ASAN      "Enable AddressSanitizer"                 OFF)
option(DRSOLVE_STATIC           "Link FLINT/PML statically into binary"   OFF)
option(DRSOLVE_BUILD_SHARED_LIB "Build libdrsolve as a shared library"      ON)
option(DRSOLVE_BUILD_STATIC_LIB "Build libdrsolve as a static library"      ON)
option(DRSOLVE_BUILD_GUI        "Build Windows GUI targets (Windows only)" ON)
option(DRSOLVE_BUILD_ATTACK     "Build programs in ../Attack if present"  ON)
option(DRSOLVE_USE_BUNDLED_DEPS "Use bundled third-party dependencies (cross-compile only)" OFF)

# Hint paths exposed to the user  (override via -DFLINT_ROOT=... etc.)
set(FLINT_ROOT ""   CACHE PATH "Root directory of FLINT installation")

# ============================================================
# Default build type
# ============================================================
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
    Release Debug RelWithDebInfo MinSizeRel)
endif()

# ============================================================
# Standard modules
# ============================================================
include(GNUInstallDirs)
include(CheckIPOSupported)
include(CheckCCompilerFlag)
include(CTest)

# Include our custom MSYS2 package fetcher
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")

# ============================================================
# Platform detection
# ============================================================
if(WIN32 OR MINGW OR CMAKE_SYSTEM_NAME STREQUAL "Windows")
  set(DRSOLVE_WINDOWS TRUE)
else()
  set(DRSOLVE_WINDOWS FALSE)
endif()

# Detect if we're cross-compiling vs native Windows build
if(DRSOLVE_WINDOWS AND CMAKE_CROSSCOMPILING)
  set(DRSOLVE_WINDOWS_CROSS TRUE)
  message(STATUS "Windows: cross-compiling from ${CMAKE_HOST_SYSTEM_NAME}")
elseif(DRSOLVE_WINDOWS)
  set(DRSOLVE_WINDOWS_NATIVE TRUE)
  message(STATUS "Windows: native build (MSYS2/MINGW64)")
else()
  set(DRSOLVE_WINDOWS_CROSS FALSE)
  set(DRSOLVE_WINDOWS_NATIVE FALSE)
endif()

# When cross-compiling for Windows from Linux/macOS:
#   - Optionally use bundled mingw/ and pml_det/ directories, OR
#   - Use system-installed cross-compiler libraries
# Native Windows builds (MSYS2) should use pacman-installed packages.
if(DRSOLVE_WINDOWS_CROSS AND DRSOLVE_USE_BUNDLED_DEPS AND NOT FLINT_ROOT)
  if(EXISTS "${CMAKE_SOURCE_DIR}/mingw/include/flint/flint.h")
    set(FLINT_ROOT "${CMAKE_SOURCE_DIR}/mingw")
  elseif(EXISTS "${CMAKE_SOURCE_DIR}/flint/include/flint/flint.h")
    set(FLINT_ROOT "${CMAKE_SOURCE_DIR}/flint")
  endif()
endif()


# ============================================================
# Fetch MSYS2 packages for cross-compilation (when not using bundled deps)
# ============================================================
if(DRSOLVE_WINDOWS_CROSS AND NOT DRSOLVE_USE_BUNDLED_DEPS)
  include(FetchMSYS2Package)
  
  message(STATUS "Fetching MSYS2 packages for cross-compilation...")
  
  # MSYS2 package definitions - update these as needed
  # You can find latest versions and SHA256 at https://packages.msys2.org/
  set(MSYS2_PACKAGES)
  
  # FLINT (Fast Library for Number Theory)
  list(APPEND MSYS2_PACKAGES
    "mingw-w64-x86_64-flint"
    "3.6.0-3"
    "d1addcf78ff723cb34f2e29a50ec538e4dd5d26318431473fbaea45f09d985d6"
  )
  
  # GMP (GNU Multiple Precision Arithmetic Library)
  list(APPEND MSYS2_PACKAGES
    "mingw-w64-x86_64-gmp"
    "6.3.0-2"
    "8924433974c4add46cb46ea4f6ef283b5c5139d3f552375115b5580f855015cc"
  )
  
  # MPFR (GNU Multiple Precision Floating-Point Library)
  list(APPEND MSYS2_PACKAGES
    "mingw-w64-x86_64-mpfr"
    "4.2.2-1"
    "d774caec6c1655970fb9908b1b9521ce398ea394da62aab48fb2f050845dcd3c"
  )
  
  # OpenBLAS (Optimized BLAS library)
  list(APPEND MSYS2_PACKAGES
    "mingw-w64-x86_64-openblas"
    "0.3.31-1"
    "744ec919b71ce7e148678bc67426af03a78f20a383390330a6d94a4fc4f7675d"
  )
  
  # GCC runtime libraries
  list(APPEND MSYS2_PACKAGES
    "mingw-w64-x86_64-gcc-libs"
    "15.2.0-13"
    "5ccdbb9cbc1356f92cb77c22429c67b8d7ab0976e84293c8297548284826fb72"
  )
  
  # WinPthread
  list(APPEND MSYS2_PACKAGES
    "mingw-w64-x86_64-libwinpthread"
    "13.0.0.r560.g3197fc7d6-1"
    "b12bd011c79bcac1c742a94a8222d782913dcdebd0298aebb08ae90556405c0f"
  )
  
  # Download and extract all packages
  set(ALL_FETCHED_PACKAGES "")
  list(LENGTH MSYS2_PACKAGES NUM_PKG_ENTRIES)
  math(EXPR NUM_PKGS "${NUM_PKG_ENTRIES} / 3")
  
  set(PKG_INDEX 0)
  while(PKG_INDEX LESS NUM_PKGS)
    math(EXPR NAME_INDEX "${PKG_INDEX} * 3")
    math(EXPR VERSION_INDEX "${NAME_INDEX} + 1")
    math(EXPR SHA256_INDEX "${NAME_INDEX} + 2")
    
    list(GET MSYS2_PACKAGES ${NAME_INDEX} PKG_NAME)
    list(GET MSYS2_PACKAGES ${VERSION_INDEX} PKG_VERSION)
    list(GET MSYS2_PACKAGES ${SHA256_INDEX} PKG_SHA256)
    
    # Skip placeholder SHA256 values (all hex digits but length might be wrong)
    string(LENGTH "${PKG_SHA256}" SHA256_LEN)
    if(NOT SHA256_LEN EQUAL 64)
      message(WARNING "Skipping ${PKG_NAME}: invalid SHA256 length (${SHA256_LEN}, expected 64)")
      message(WARNING "  Get correct SHA256 from https://packages.msys2.org/package/${PKG_NAME}")
      math(EXPR PKG_INDEX "${PKG_INDEX} + 1")
      continue()
    endif()
    
    fetch_msys2_package(
      PACKAGE_NAME "${PKG_NAME}"
      VERSION "${PKG_VERSION}"
      SHA256 "${PKG_SHA256}"
      DESTINATION "${CMAKE_BINARY_DIR}/third_party_msys2"
    )
    
    list(APPEND ALL_FETCHED_PACKAGES "${PKG_NAME}")
    
    math(EXPR PKG_INDEX "${PKG_INDEX} + 1")
  endwhile()
  
  # Set up FLINT_ROOT from downloaded package if available
  if(ALL_FETCHED_PACKAGES AND "mingw-w64-x86_64-flint" IN_LIST ALL_FETCHED_PACKAGES)
    if(NOT FLINT_ROOT)
      set(FLINT_ROOT "${mingw-w64-x86_64-flint_SOURCE_DIR}/mingw64" CACHE PATH "FLINT root from MSYS2" FORCE)
      message(STATUS "Set FLINT_ROOT to: ${FLINT_ROOT}")
    endif()
  endif()
  
  # Collect all DLLs and copy to dll/ directory
  if(ALL_FETCHED_PACKAGES)
    add_custom_target(copy_msys2_dlls ALL
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/dll"
      COMMENT "Preparing DLL directory..."
    )
    
    foreach(PKG_NAME IN LISTS ALL_FETCHED_PACKAGES)
      if(DEFINED ${PKG_NAME}_DLLS)
        add_custom_command(TARGET copy_msys2_dlls POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
                  ${${PKG_NAME}_DLLS}
                  "${CMAKE_BINARY_DIR}/dll/"
          COMMENT "Copying DLLs from ${PKG_NAME}..."
        )
      endif()
    endforeach()
  endif()
  

endif()

# ============================================================
# C standard
# ============================================================
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)     # GNU extensions used by FLINT headers

# ============================================================
# LTO
# ============================================================
if(DRSOLVE_ENABLE_LTO)
  check_ipo_supported(RESULT _ipo_ok OUTPUT _ipo_msg)
  if(_ipo_ok)
    # Applied per-target below
    message(STATUS "LTO: supported")
  else()
    set(DRSOLVE_ENABLE_LTO OFF)
    message(STATUS "LTO: not supported (${_ipo_msg})")
  endif()
endif()

# ============================================================
# Arch / tuning flags
# ============================================================
if(NOT CMAKE_CROSSCOMPILING)
  check_c_compiler_flag(-march=native _march_native)
  if(_march_native)
    add_compile_options($<$<CONFIG:Release>:-march=native>)
  endif()
else()
  # MinGW cross-build: mirror the flags from Makefile-windows
  add_compile_options(-msse4.1 -mpclmul)
endif()

# ============================================================
# AddressSanitizer
# ============================================================
if(DRSOLVE_ENABLE_ASAN)
  check_c_compiler_flag(-fsanitize=address _asan_ok)
  if(_asan_ok)
    add_compile_options(-fsanitize=address)
    add_link_options(-fsanitize=address)
    message(STATUS "ASan: enabled")
  else()
    message(WARNING "ASan requested but -fsanitize=address is not supported; disabling.")
    set(DRSOLVE_ENABLE_ASAN OFF)
  endif()
endif()

# ============================================================
# Find FLINT  (required)
# ============================================================
set(_flint_include_hints
  "${FLINT_ROOT}/include"
)
set(_flint_lib_hints
  "${FLINT_ROOT}/lib"
)
if(DRSOLVE_WINDOWS AND DRSOLVE_USE_BUNDLED_DEPS)
  # Keep repository-local headers out of normal Windows builds.  Cross builds
  # with bundled dependencies explicitly opt in via DRSOLVE_USE_BUNDLED_DEPS.
  list(PREPEND _flint_include_hints
    "${CMAKE_SOURCE_DIR}/mingw/include"
  )
  list(PREPEND _flint_lib_hints
    "${CMAKE_SOURCE_DIR}/mingw/lib"
  )
endif()
list(APPEND _flint_include_hints
  /usr/local/include
  /opt/homebrew/include
  /opt/local/include
)
list(APPEND _flint_lib_hints
  /usr/local/lib
  /opt/homebrew/lib
  /opt/local/lib
)
# Pull in lib dirs from all MSYS2-fetched packages so that GMP/MPFR/etc. are found
foreach(_msys2_dep
    "mingw-w64-x86_64-gmp"
    "mingw-w64-x86_64-mpfr"
    "mingw-w64-x86_64-openblas"
    "mingw-w64-x86_64-gcc-libs"
    "mingw-w64-x86_64-libwinpthread")
  if(DEFINED ${_msys2_dep}_SOURCE_DIR)
    list(APPEND _flint_lib_hints     "${${_msys2_dep}_SOURCE_DIR}/mingw64/lib")
    list(APPEND _flint_include_hints "${${_msys2_dep}_SOURCE_DIR}/mingw64/include")
  endif()
endforeach()

# 1. Try the official CMake config installed by FLINT >= 3.x
find_package(FLINT CONFIG QUIET
  HINTS "${FLINT_ROOT}" "${FLINT_ROOT}/lib/cmake/flint"
)

if(FLINT_FOUND AND TARGET FLINT::flint)
  message(STATUS "FLINT: found via CMake config (${FLINT_VERSION})")
  # Alias to our internal name
  if(NOT TARGET FLINT::FLINT)
    add_library(FLINT::FLINT ALIAS FLINT::flint)
  endif()
else()
  # 2. Manual detection
  if(DRSOLVE_WINDOWS AND FLINT_INCLUDE_DIR)
    if(NOT EXISTS "${FLINT_INCLUDE_DIR}/flint/flint.h")
      unset(FLINT_INCLUDE_DIR CACHE)
    endif()
  endif()

  find_path(FLINT_INCLUDE_DIR
    NAMES flint/flint.h
    HINTS ${_flint_include_hints}
  )

  if(DRSOLVE_STATIC)
    find_library(FLINT_LIBRARY
      NAMES libflint.a
      HINTS ${_flint_lib_hints}
    )
  else()
    find_library(FLINT_LIBRARY
      NAMES flint
      HINTS ${_flint_lib_hints}
    )
  endif()

  if(NOT FLINT_INCLUDE_DIR)
    message(FATAL_ERROR
      "FLINT header (flint/flint.h) not found.\n"
      "Install FLINT or set -DFLINT_ROOT=/path/to/flint")
  endif()
  if(NOT FLINT_LIBRARY)
    message(FATAL_ERROR
      "FLINT library not found.\n"
      "Install FLINT or set -DFLINT_ROOT=/path/to/flint")
  endif()

  message(STATUS "FLINT: ${FLINT_LIBRARY}")

  add_library(FLINT::FLINT UNKNOWN IMPORTED GLOBAL)
  set_target_properties(FLINT::FLINT PROPERTIES
    IMPORTED_LOCATION             "${FLINT_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${FLINT_INCLUDE_DIR}"
  )
endif()

# ============================================================
# Find GMP and MPFR  (FLINT runtime deps)
# ============================================================
find_path(GMP_INCLUDE_DIR
  NAMES gmp.h
  HINTS ${_flint_include_hints}
)
find_path(MPFR_INCLUDE_DIR
  NAMES mpfr.h
  HINTS ${_flint_include_hints}
)
find_library(GMP_LIBRARY   NAMES gmp
  HINTS ${_flint_lib_hints})
find_library(MPFR_LIBRARY  NAMES mpfr
  HINTS ${_flint_lib_hints})

if(NOT GMP_INCLUDE_DIR)
  message(FATAL_ERROR "gmp.h not found (required by FLINT).")
endif()
if(NOT MPFR_INCLUDE_DIR)
  message(FATAL_ERROR "mpfr.h not found (required by FLINT).")
endif()
if(NOT GMP_LIBRARY)
  message(FATAL_ERROR "libgmp not found (required by FLINT).")
endif()
if(NOT MPFR_LIBRARY)
  message(FATAL_ERROR "libmpfr not found (required by FLINT).")
endif()

# FLINT's public headers include GMP/MPFR headers directly.  Carry their
# include directories through the imported FLINT target so consumers such as
# the bundled PML sources see them as well.
if(TARGET FLINT::flint)
  set(_flint_target FLINT::flint)
else()
  set(_flint_target FLINT::FLINT)
endif()
target_compile_definitions(${_flint_target} INTERFACE HAVE_FLINT)
target_include_directories(${_flint_target} INTERFACE
  "${GMP_INCLUDE_DIR}"
  "${MPFR_INCLUDE_DIR}"
)

# ============================================================
# Find OpenBLAS  (Windows only, optional on others)
# ============================================================
if(DRSOLVE_WINDOWS)
  set(_openblas_hints "")
  if(DEFINED mingw-w64-x86_64-openblas_SOURCE_DIR)
    list(APPEND _openblas_hints "${mingw-w64-x86_64-openblas_SOURCE_DIR}/mingw64/lib")
  endif()
  list(APPEND _openblas_hints "${FLINT_ROOT}/lib")
  
  find_library(OPENBLAS_LIBRARY NAMES openblas
    HINTS ${_openblas_hints})
  if(NOT OPENBLAS_LIBRARY)
    message(WARNING "OpenBLAS not found; linking may fail on Windows.")
  else()
    message(STATUS "OpenBLAS found: ${OPENBLAS_LIBRARY}")
  endif()
endif()

# ============================================================
# Build bundled PML only (optional)
# ============================================================
set(PML_AVAILABLE FALSE)
set(PML_STATUS "disabled")

if(DRSOLVE_ENABLE_PML)
  set(PML_SOURCE_DIR "${CMAKE_SOURCE_DIR}/pml_det")

  if(EXISTS "${PML_SOURCE_DIR}/src/pml.h")
    message(STATUS "PML: using bundled determinant subset from ${PML_SOURCE_DIR}")

    set(PML_FILTERED_SOURCES
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/nmod_poly_mat_det.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/nmod_poly_mat_weak_popov.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/nmod_poly_mat_utils.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/degrees_pivots_leadingmatrix.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/kernel.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/approximant_basis.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/interpolant_basis.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/interpolant_basis_geometric.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/nmod_mat_poly_mintbasis.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/mul_sd_fft_direct.c"
      "${PML_SOURCE_DIR}/src/nmod_poly_mat_extra/middle_product.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/nmod_mat_poly_mbasis.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/nmod_mat_poly_mbasis_resupdate.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/nmod_mat_poly_mem.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/nmod_mat_poly_arith.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/transpose.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/nmod_mat_poly_set_from.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_poly_extra/nmod_mat_poly_shift.c"
      "${PML_SOURCE_DIR}/src/nmod_mat_extra/left_nullspace.c"
      "${PML_SOURCE_DIR}/src/nmod_extra/nmod_find_root.c"
      "${PML_SOURCE_DIR}/src/nmod_vec_extra/nmod_vec_dot_product.c"
    )

    # Create PML library target
    add_library(pml STATIC ${PML_FILTERED_SOURCES})
    set_target_properties(pml PROPERTIES POSITION_INDEPENDENT_CODE ON)

    # PML include directories
    target_include_directories(pml PUBLIC
      "${PML_SOURCE_DIR}"
      "${PML_SOURCE_DIR}/src"
    )

    # Link PML with FLINT, GMP, MPFR, and pthread
    target_link_libraries(pml PUBLIC FLINT::FLINT ${GMP_LIBRARY} ${MPFR_LIBRARY})
    if(NOT DRSOLVE_WINDOWS)
      target_link_libraries(pml PUBLIC pthread)
    endif()

    option(DRSOLVE_ENABLE_PML_FFT "Enable supported FLINT FFT matrix backend" ON)
    if(DRSOLVE_ENABLE_PML_FFT)
      include(CheckCSourceCompiles)
      include(CMakePushCheckState)
      cmake_push_check_state(RESET)
      set(CMAKE_REQUIRED_LIBRARIES FLINT::FLINT ${GMP_LIBRARY} ${MPFR_LIBRARY})
      if(NOT DRSOLVE_WINDOWS)
        list(APPEND CMAKE_REQUIRED_LIBRARIES m pthread)
      endif()
      # Match the ISA used for the actual PML target.
      if(_march_native AND CMAKE_BUILD_TYPE STREQUAL "Release")
        set(CMAKE_REQUIRED_FLAGS "-march=native")
      endif()
      file(READ "${PML_SOURCE_DIR}/fft_small_probe.c" _pml_fft_probe)
      unset(DRSOLVE_HAVE_PML_FFT_SMALL CACHE)
      check_c_source_compiles("${_pml_fft_probe}" DRSOLVE_HAVE_PML_FFT_SMALL)
      cmake_pop_check_state()
      if(DRSOLVE_HAVE_PML_FFT_SMALL)
        target_compile_definitions(pml PUBLIC HAVE_DRSOLVE_PML_FFT_SMALL)
      endif()
    endif()

    # PML compile definitions - avoid conflicting with FLINT's macros
    target_compile_definitions(pml PUBLIC
      HAVE_PML
      HAVE_DRSOLVE_PML_NTT
      PACKAGE_NAME="PML"
      PACKAGE_VERSION="0.0.5-dev"
      PACKAGE_STRING="PML 0.0.5-dev"
      PACKAGE_BUGREPORT="https://github.com/vneiger/pml/issues/"
      STDC_HEADERS=1
      FLINT_UNROLL_LOOPS=1
      PML_USES_PTHREAD=1
      PML_USES_TLS=1
      PML_WANT_GMP_INTERNALS=1
      PML_WANT_PRETTY_TESTS=1
      PML_HAVE_MACHINE_VECTORS=0
    )

    # Platform-specific definitions
    if(DRSOLVE_WINDOWS)
      target_compile_definitions(pml PUBLIC HAVE_WINDOWS_H=1)
    else()
      target_compile_definitions(pml PUBLIC
        HAVE_ALLOCA_H=1
        HAVE_DLFCN_H=1
        HAVE_MALLOC_H=1
        HAVE_SYS_PARAM_H=1
        HAVE_UNISTD_H=1
        HAVE_ALIGNED_ALLOC=1
      )
    endif()

    # Create alias target
    add_library(PML::PML ALIAS pml)
    set(PML_AVAILABLE TRUE)
    set(PML_STATUS "bundled subset: ${PML_SOURCE_DIR}")
  else()
    message(FATAL_ERROR "Bundled pml_det is missing; restore it or set DRSOLVE_ENABLE_PML=OFF")
  endif()
endif()

# ============================================================
# Find OpenMP
# ============================================================
if(DRSOLVE_ENABLE_OPENMP)
  find_package(OpenMP COMPONENTS C)
  if(OpenMP_C_FOUND)
    message(STATUS "OpenMP: ${OpenMP_C_FLAGS}")
    if(TARGET pml)
      target_link_libraries(pml PUBLIC OpenMP::OpenMP_C)
    endif()
  else()
    message(STATUS "OpenMP: not found")
  endif()
endif()

# ============================================================
# System libraries list  (per platform)
# ============================================================
set(_sys_libs "")
if(APPLE)
  list(APPEND _sys_libs ${MPFR_LIBRARY} ${GMP_LIBRARY} m)
elseif(DRSOLVE_WINDOWS)
  list(APPEND _sys_libs ${MPFR_LIBRARY} ${GMP_LIBRARY} m pthread)
  if(OPENBLAS_LIBRARY)
    list(APPEND _sys_libs ${OPENBLAS_LIBRARY})
  endif()
else()  # Linux
  list(APPEND _sys_libs ${MPFR_LIBRARY} ${GMP_LIBRARY} m pthread stdc++)
endif()

# ============================================================
# Common link-library list  (shared between all targets)
# ============================================================
set(_drsolve_deps)
if(PML_AVAILABLE)
  list(APPEND _drsolve_deps PML::PML)
endif()
list(APPEND _drsolve_deps FLINT::FLINT)
if(OpenMP_C_FOUND)
  list(APPEND _drsolve_deps OpenMP::OpenMP_C)
endif()
list(APPEND _drsolve_deps ${_sys_libs})

# Verify that FLINT actually exports the fft_small sd_fft symbols before
# enabling mq_flag's sd_fft backend (FLINT installs fft_small.h even when
# built without FLINT_HAVE_FFT_SMALL, and future FLINT snapshots may refactor
# internal sd_fft entry points).
include(CheckCSourceCompiles)
include(CMakePushCheckState)
cmake_push_check_state()
set(CMAKE_REQUIRED_LIBRARIES FLINT::FLINT ${_sys_libs})
if(OpenMP_C_FOUND)
  list(APPEND CMAKE_REQUIRED_LIBRARIES OpenMP::OpenMP_C)
endif()
if(CMAKE_CROSSCOMPILING)
  set(CMAKE_REQUIRED_FLAGS "${CMAKE_C_FLAGS} -msse4.1 -mpclmul")
elseif(_march_native)
  set(CMAKE_REQUIRED_FLAGS "${CMAKE_C_FLAGS} -march=native")
endif()
unset(DRSOLVE_HAVE_FLINT_SD_FFT CACHE)
check_c_source_compiles("
  #include <flint/flint.h>
  #if !defined(FLINT_HAVE_FFT_SMALL)
  #error FLINT_HAVE_FFT_SMALL not enabled
  #endif
  #include <flint/fft_small.h>
  #include <flint/machine_vectors.h>
  static void (*volatile req[])(void) = {
      (void (*)(void)) sd_fft_trunc,
      (void (*)(void)) sd_ifft_trunc,
      (void (*)(void)) get_default_mpn_ctx,
      (void (*)(void)) sd_fft_ctx_fit_depth_with_lock
  };
  int main(void) {
      for (unsigned i = 0; i < sizeof(req) / sizeof(req[0]); ++i)
          if (!req[i]) return 1;
      return 0;
  }
" DRSOLVE_HAVE_FLINT_SD_FFT)
cmake_pop_check_state()

# ============================================================
# Math source list  (shared between library and exe targets)
# ============================================================
# Included implementation fragments; shared by all math targets and kept
# visible to CMake/IDE source lists without compiling them independently.
set(MATH_INTERNAL_HEADERS
  src/solver/native_cache.h
  src/gf2n_inline.h
  src/determinant/gf2n_minor_dp.h
  src/determinant/gf2n_minor_dp_template.h
  src/determinant/gf2n_minor_dynamic.h
  src/determinant/gf28_poly_mat_det.h
  src/determinant/mq_fq_layout.h
  src/determinant/mq_gf2n_layout.h
  src/determinant/mq_gf2n_template.h
  src/dixon_rank_predictor.h
  src/dixon/dixon_exterior.h
  src/dixon/dixon_fq_projection.h
  src/dixon/dixon_fq_schur.h
  src/dixon/dixon_gf2n_projection.h
  src/dixon/dixon_schur_seed.h
  src/dixon/dixon_schur_seed_byte.h
  src/dixon/dixon_schur_seed_native.h
  src/dixon/dixon_schur_seed_native_template.h
  src/dixon/dixon_schur_seed_template.h
  src/dixon/dixon_recursive_extension_schur.h
  src/dixon/dixon_gf2n_schur.h
  src/dixon/dixon_gf2n_schur_template.h
  src/field/gf2n_mpoly_sparse.h
  src/mq_fq_coeffs.h
  src/solver/mq_flag_ntt2d.h
  src/solver/mq_split_afft16.h
  src/solver/mq_split_gf2n.h
  src/solver/quotient_byte.h
  src/solver/quotient_gf2n.h
  src/solver/quotient_gf2n_template.h
)

set(MATH_SOURCES
  src/f4_complexity/exact.c
  src/f4_complexity/budgets.c
  src/f4_complexity/costs.c
  src/f4_complexity/routes.c
  src/f4_complexity/report.c
  src/dixon/dixon_rank_predictor.c
  src/dixon/dixon_exterior.c
  src/dixon/dixon_complexity.c
  src/dixon/dixon_recursive.c
  src/dixon/dixon_flint.c
  src/dixon/dixon_grid.c
  src/dixon/dixon_interface_flint.c
  src/dixon/unified_dixon.c
  src/test/dixon/dixon_test.c
  src/test/solver/polynomial_system_solver_test.c
  src/dixon/dixon_with_ideal_reduction.c
  src/determinant/fq_mat_det.c
  src/determinant/fq_mpoly_mat_det.c
  src/determinant/fq_multivariate_interpolation.c
  src/determinant/fq_poly_mat_det.c
  src/determinant/mq_poly_mat_det.c
  src/determinant/inverse_block_det.c
  src/determinant/mq_quotient.c
  src/determinant/degree_quotient.c
  src/determinant/extension_quotient.c
  src/determinant/mq_extension_quotient.c
  src/determinant/mq_simplex_det.c
  src/determinant/mq_pencil_det.c
  src/determinant/fq_sparse_interpolation.c
  src/determinant/unified_mpoly_det.c
  src/field/dr_mpoly.c
  src/field/fq_unified_interface.c
  src/matrix/unified_mat_poly.c
  src/matrix/unified_inverse_block.h
  src/matrix/unified_inverse_block_template.h
  src/determinant/unified_hnf.c
  src/field/gf2n_field.c
  src/field/gf2n_native.c
  src/field/gf2n_mpoly.c
  src/field/gf2n_poly.c
  src/field/unified_mpoly_interface.c
  src/resultant/macaulay_flint.c
  src/resultant/resultant_with_ideal_reduction.c
  src/resultant/bezout_prefix.c
  src/resultant/bezout_block.c
  src/solver/arithmetic_circuit.c
  src/resultant/unified_mpoly_resultant.c
  src/solver/complex_solver.c
  src/solver/fmpq_acb_roots.c
  src/solver/fq_nmod_roots.c
  src/solver/mq_flag.c
  src/solver/mq_split.c
  src/solver/large_prime_system_solver.c
  src/solver/polynomial_system_solver.c
  src/solver/quotient_solver.c
  src/solver/quotient_extension.c
  src/solver/quotient_large_prime.c
  src/solver/rational_system_solver.c
  ${MATH_INTERNAL_HEADERS}
)

# Convenience function: apply standard settings to a drsolve target
function(drsolve_target_common _tgt)
  target_include_directories(${_tgt} PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/pml_det>
  )
  target_link_libraries(${_tgt} PUBLIC ${_drsolve_deps})
  if(NOT DRSOLVE_HAVE_FLINT_SD_FFT)
    target_compile_definitions(${_tgt} PRIVATE DRSOLVE_NO_FLINT_SD_FFT=1)
  endif()
  target_compile_options(${_tgt} PRIVATE
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:Debug>:-O0 -g>
  )
  if(DRSOLVE_ENABLE_LTO)
    set_property(TARGET ${_tgt} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
  endif()
endfunction()

# ============================================================
# Static library: libdrsolve.a  (libdrsolve-1.a on Windows)
# ============================================================
if(DRSOLVE_BUILD_STATIC_LIB OR DRSOLVE_STATIC)
  add_library(drsolve_static STATIC ${MATH_SOURCES})
  drsolve_target_common(drsolve_static)
  if(DRSOLVE_WINDOWS)
    set_target_properties(drsolve_static PROPERTIES OUTPUT_NAME "libdrsolve-1")
  else()
    set_target_properties(drsolve_static PROPERTIES OUTPUT_NAME "drsolve")
  endif()
  set_target_properties(drsolve_static PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
  )
endif()

# ============================================================
# Shared library: libdrsolve.so / .dylib / libdrsolve-1.dll
# ============================================================
if(DRSOLVE_BUILD_SHARED_LIB AND NOT DRSOLVE_STATIC)
  add_library(drsolve_shared SHARED ${MATH_SOURCES})
  drsolve_target_common(drsolve_shared)

  if(DRSOLVE_WINDOWS)
    # Windows DLL with import library
    set_target_properties(drsolve_shared PROPERTIES
      OUTPUT_NAME            "libdrsolve-1"
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/dll"
      ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"   # .dll.a import lib
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    )
  else()
    set_target_properties(drsolve_shared PROPERTIES
      OUTPUT_NAME            "drsolve"
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
      VERSION                "${PROJECT_VERSION}"
      SOVERSION              "1"
    )
  endif()

  # macOS: set install name so binaries find the dylib at runtime
  if(APPLE)
    set_target_properties(drsolve_shared PROPERTIES
      INSTALL_NAME_DIR "@rpath"
      BUILD_WITH_INSTALL_RPATH FALSE
    )
  endif()
endif()

# ============================================================
# Main executable: drsolve
# On Windows it lives in bin/ as drsolve_cli_real.exe;
# the top-level drsolve.exe is a thin launcher (built below).
# ============================================================
set(CLI_SOURCES
  apps/drsolve.c
  apps/drsolve_cli.c
  apps/f4_complexity_cli.c
)

# Keep CLI sources outside libdrsolve; direct compilation remains the default.

set(DRSOLVE_CLI_LINK_MODE "direct" CACHE STRING "CLI math linkage: direct, static, shared")
set_property(CACHE DRSOLVE_CLI_LINK_MODE PROPERTY STRINGS direct static shared)
add_executable(drsolve_exe ${CLI_SOURCES})
if(DRSOLVE_CLI_LINK_MODE STREQUAL "direct")
  target_sources(drsolve_exe PRIVATE ${MATH_SOURCES})
elseif(DRSOLVE_CLI_LINK_MODE MATCHES "^(static|shared)$")
  if(NOT TARGET drsolve_${DRSOLVE_CLI_LINK_MODE})
    message(FATAL_ERROR "DRSOLVE_CLI_LINK_MODE requires the corresponding library to be enabled")
  endif()
  target_link_libraries(drsolve_exe PRIVATE drsolve_${DRSOLVE_CLI_LINK_MODE})
else()
  message(FATAL_ERROR "DRSOLVE_CLI_LINK_MODE must be direct, static, or shared")
endif()
drsolve_target_common(drsolve_exe)
target_include_directories(drsolve_exe PRIVATE ${CMAKE_SOURCE_DIR}/apps)
target_compile_definitions(drsolve_exe PRIVATE
  PROGRAM_VERSION="${DRSOLVE_VERSION}"
)

if(DRSOLVE_WINDOWS)
  set_target_properties(drsolve_exe PROPERTIES
    OUTPUT_NAME              "drsolve_cli_real"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
  )
else()
  set_target_properties(drsolve_exe PROPERTIES
    OUTPUT_NAME "drsolve"
  )

  # RPATH: find shared libs relative to binary and from install prefix
  if(APPLE)
    set_target_properties(drsolve_exe PROPERTIES
      INSTALL_RPATH "@loader_path/../lib"
      BUILD_WITH_INSTALL_RPATH FALSE
      BUILD_RPATH "${CMAKE_BINARY_DIR}/lib"
    )
  else()
    # Keep a stale LD_LIBRARY_PATH library from overriding the matching build.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
      target_link_options(drsolve_exe PRIVATE -Wl,--disable-new-dtags)
    endif()
    # Linux: embed RPATH to bundled lib dir and FLINT/PML locations
    set(_rpath_dirs "${CMAKE_BINARY_DIR}/lib;\$ORIGIN/../lib")
    get_filename_component(_flint_lib_dir "${FLINT_LIBRARY}" DIRECTORY)
    list(APPEND _rpath_dirs "${_flint_lib_dir}")
    string(REPLACE ";" ":" _rpath_str "${_rpath_dirs}")
    set_target_properties(drsolve_exe PROPERTIES
      INSTALL_RPATH           "\$ORIGIN/../lib"
      BUILD_RPATH             "${_rpath_str}"
      BUILD_WITH_INSTALL_RPATH FALSE
    )
  endif()
endif()

# Static-link mode: add linker flags for duplicate-symbol tolerance
# (FLINT and PML share some symbol names intentionally)
if(DRSOLVE_STATIC)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(drsolve_exe PRIVATE
      -Wl,--allow-multiple-definition
      -no-pie
    )
  endif()
  # macOS: Apple ld resolves duplicates by first-definition-wins; no flag needed.
  # (In CI, nmedit is used to localise FLINT symbols before linking.)
endif()

# ============================================================
# Windows: launcher (drsolve.exe) and GUI (drsolve_win_gui.exe)
# ============================================================
if(DRSOLVE_WINDOWS AND DRSOLVE_BUILD_GUI)

  # Thin launcher: sets DLL path then spawns bin/drsolve_cli_real.exe
  add_executable(drsolve_launcher apps/win_gui/dixon_launcher.c)
  target_compile_definitions(drsolve_launcher PRIVATE _WIN32_WINNT=0x0601)
  set_target_properties(drsolve_launcher PROPERTIES
    OUTPUT_NAME              "drsolve"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  # Windows GUI frontend
  add_executable(drsolve_win_gui WIN32
    apps/win_gui/dixon_gui.c
    apps/win_gui/dixon_wrapper.c
  )
  target_compile_definitions(drsolve_win_gui PRIVATE _WIN32_WINNT=0x0601 PROGRAM_VERSION="${DRSOLVE_VERSION}")
  target_link_libraries(drsolve_win_gui PRIVATE comctl32 comdlg32 shlwapi)
  set_target_properties(drsolve_win_gui PROPERTIES
    OUTPUT_NAME              "drsolve_win_gui"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  # Copy runtime DLLs:
  # - For native MSYS2 builds: don't copy (deps come from pacman)
  # - For cross-compile with bundled deps: copy from runtime/
  # - For cross-compile without bundled deps: DLLs are copied via copy_msys2_dlls target
  if(DRSOLVE_USE_BUNDLED_DEPS)
    file(GLOB _runtime_dlls "${CMAKE_SOURCE_DIR}/runtime/*.dll")
    if(_runtime_dlls)
      add_custom_command(TARGET drsolve_exe POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_BINARY_DIR}/dll"
        COMMENT "Copying bundled runtime DLLs → dll/"
        VERBATIM
      )
      add_custom_command(TARGET drsolve_exe POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${_runtime_dlls} "${CMAKE_BINARY_DIR}/dll/"
        COMMENT "Copying runtime DLLs..."
        VERBATIM
      )
    endif()
  elseif(TARGET copy_msys2_dlls)
    # Make sure copy_msys2_dlls runs before building drsolve_exe
    add_dependencies(drsolve_exe copy_msys2_dlls)
    message(STATUS "Using MSYS2-fetched DLLs (via copy_msys2_dlls)")
  else()
    message(STATUS "Native/cross build: runtime DLLs will be provided by system/toolchain")
  endif()
endif()

# ============================================================
# Attack programs  (optional, ../Attack directory)
# ============================================================
if(DRSOLVE_BUILD_ATTACK)
  cmake_path(GET CMAKE_SOURCE_DIR PARENT_PATH _attack_parent)
  set(_attack_dir "${_attack_parent}/Attack")
  if(EXISTS "${_attack_dir}" AND IS_DIRECTORY "${_attack_dir}")
    file(GLOB_RECURSE _attack_srcs CONFIGURE_DEPENDS "${_attack_dir}/*.c")
    foreach(_src IN LISTS _attack_srcs)
      # Skip Jupyter checkpoint directories
      if(_src MATCHES "\\.ipynb_checkpoints/")
        continue()
      endif()
      cmake_path(GET _src STEM   _aname)
      cmake_path(GET _src PARENT_PATH _adir)
      set(_tgt "attack_${_aname}")
      add_executable(${_tgt} EXCLUDE_FROM_ALL ${_src} ${MATH_SOURCES})
      drsolve_target_common(${_tgt})
      set_target_properties(${_tgt} PROPERTIES
        OUTPUT_NAME              "${_aname}"
        RUNTIME_OUTPUT_DIRECTORY "${_adir}"
      )
    endforeach()
    message(STATUS "Attack programs: found at ${_attack_dir}")
  else()
    message(STATUS "Attack programs: ${_attack_dir} not found -- skipping")
  endif()
endif()

# ============================================================
# Install rules
# ============================================================

# Executable
install(TARGETS drsolve_exe
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# Static library
if(DRSOLVE_BUILD_STATIC_LIB OR DRSOLVE_STATIC)
  install(TARGETS drsolve_static
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  )
endif()

# Shared library
if(DRSOLVE_BUILD_SHARED_LIB AND NOT DRSOLVE_STATIC)
  install(TARGETS drsolve_shared
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}   # Windows DLL → bin/
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}   # Windows import lib → lib/
  )
  # Linux: run ldconfig after install
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    install(CODE "
      execute_process(
        COMMAND ldconfig \"${CMAKE_INSTALL_FULL_LIBDIR}\"
        ERROR_QUIET
      )")
  endif()
endif()

# Headers in src/ are internal implementation details and are not installed.

# ============================================================
# CTest
# ============================================================

if(BUILD_TESTING)
  if(DRSOLVE_WINDOWS AND DRSOLVE_BUILD_GUI)
    add_executable(win_gui_wrapper_test
      src/test/cli/win_gui_wrapper_test.c apps/win_gui/dixon_wrapper.c)
    target_include_directories(win_gui_wrapper_test PRIVATE apps/win_gui)
    target_compile_definitions(win_gui_wrapper_test PRIVATE _WIN32_WINNT=0x0601)
    target_compile_options(win_gui_wrapper_test PRIVATE -UNDEBUG)
    target_link_libraries(win_gui_wrapper_test PRIVATE shlwapi)
    add_test(NAME drsolve_win_gui_wrapper COMMAND win_gui_wrapper_test)
  endif()
  add_executable(dixon_scalar_screen_test src/test/dixon/dixon_scalar_screen_test.c)
  drsolve_target_common(dixon_scalar_screen_test)
  target_compile_options(dixon_scalar_screen_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(dixon_scalar_screen_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(dixon_scalar_screen_test PRIVATE drsolve_shared)
  else()
    target_sources(dixon_scalar_screen_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_scalar_screen COMMAND dixon_scalar_screen_test)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME drsolve_input_pipeline
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/input_pipeline_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_scalar_screen_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/dixon_scalar_screen_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
  endif()

  if(Python3_Interpreter_FOUND)
    add_test(NAME drsolve_mq_flag_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/mq_flag_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_quotient_mode_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/quotient_mode_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
  endif()

  add_executable(poly_mat_interpolation_test src/test/matrix/poly_mat_interpolation_test.c)
  drsolve_target_common(poly_mat_interpolation_test)
  target_compile_options(poly_mat_interpolation_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(poly_mat_interpolation_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(poly_mat_interpolation_test PRIVATE drsolve_shared)
  else()
    target_sources(poly_mat_interpolation_test PRIVATE ${MATH_SOURCES})
  endif()
  foreach(_eval_mode auto scalar batch)
    add_test(NAME drsolve_poly_mat_interpolation_${_eval_mode} COMMAND poly_mat_interpolation_test)
    set_tests_properties(drsolve_poly_mat_interpolation_${_eval_mode} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=4;DRSOLVE_INTERP_EVAL=${_eval_mode}")
  endforeach()

  if(TARGET pml)
    add_executable(pml_fft_test src/test/matrix/pml_fft_test.c)
    drsolve_target_common(pml_fft_test)
    target_compile_options(pml_fft_test PRIVATE -UNDEBUG)
    target_link_libraries(pml_fft_test PRIVATE pml)
    add_test(NAME drsolve_pml_fft COMMAND pml_fft_test)
    set_tests_properties(drsolve_pml_fft PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
    add_executable(pml_upstream_test src/test/matrix/pml_upstream_test.c)
    drsolve_target_common(pml_upstream_test)
    target_compile_options(pml_upstream_test PRIVATE -UNDEBUG)
    target_link_libraries(pml_upstream_test PRIVATE pml)
    add_test(NAME drsolve_pml_upstream COMMAND pml_upstream_test)
    set_tests_properties(drsolve_pml_upstream PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    add_executable(pml_interpolant_test src/test/matrix/pml_interpolant_test.c)
    drsolve_target_common(pml_interpolant_test)
    target_compile_options(pml_interpolant_test PRIVATE -UNDEBUG)
    target_link_libraries(pml_interpolant_test PRIVATE pml)
    add_test(NAME drsolve_pml_interpolant COMMAND pml_interpolant_test)
    set_tests_properties(drsolve_pml_interpolant PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
    add_executable(pml_prime_step4_test src/test/matrix/pml_prime_step4_test.c)
    drsolve_target_common(pml_prime_step4_test)
    target_compile_options(pml_prime_step4_test PRIVATE -UNDEBUG)
    if(TARGET drsolve_static)
      target_link_libraries(pml_prime_step4_test PRIVATE drsolve_static)
    elseif(TARGET drsolve_shared)
      target_link_libraries(pml_prime_step4_test PRIVATE drsolve_shared)
    else()
      target_sources(pml_prime_step4_test PRIVATE ${MATH_SOURCES})
    endif()
    add_test(NAME drsolve_prime_step4 COMMAND pml_prime_step4_test)
    set_tests_properties(drsolve_prime_step4 PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;DRSOLVE_PML_MUL=ntt;DRSOLVE_PML_DET_ROW_ORDER=degree")
  endif()

  add_executable(mq_flag_test src/test/mq/mq_flag_test.c)
  drsolve_target_common(mq_flag_test)
  target_compile_options(mq_flag_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(mq_flag_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(mq_flag_test PRIVATE drsolve_shared)
  else()
    target_sources(mq_flag_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_mq_flag COMMAND mq_flag_test)

  add_executable(quotient_solver_test src/test/solver/quotient_solver_test.c)
  drsolve_target_common(quotient_solver_test)
  target_compile_options(quotient_solver_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(quotient_solver_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(quotient_solver_test PRIVATE drsolve_shared)
  else()
    target_sources(quotient_solver_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_quotient COMMAND quotient_solver_test)
  add_executable(quotient_extension_test src/test/solver/quotient_extension_test.c)
  drsolve_target_common(quotient_extension_test)
  target_compile_options(quotient_extension_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(quotient_extension_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(quotient_extension_test PRIVATE drsolve_shared)
  else()
    target_sources(quotient_extension_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_quotient_extension COMMAND quotient_extension_test)
  add_executable(quotient_extension_sift_test src/test/solver/quotient_extension_sift_test.c)
  drsolve_target_common(quotient_extension_sift_test)
  target_compile_options(quotient_extension_sift_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(quotient_extension_sift_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(quotient_extension_sift_test PRIVATE drsolve_shared)
  else()
    target_sources(quotient_extension_sift_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_quotient_extension_sift COMMAND quotient_extension_sift_test)
  if(Python3_Interpreter_FOUND)
    add_test(NAME drsolve_quotient_extension_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/quotient_extension_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
  endif()
  add_executable(extension_quotient_api_test src/test/mq/extension_quotient_api_test.c)
  drsolve_target_common(extension_quotient_api_test)
  target_compile_options(extension_quotient_api_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(extension_quotient_api_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(extension_quotient_api_test PRIVATE drsolve_shared)
  else()
    target_sources(extension_quotient_api_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_extension_quotient_api COMMAND extension_quotient_api_test)
  if(Python3_Interpreter_FOUND)
    add_test(NAME drsolve_extension_schur_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/extension_schur_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_extension_quotient_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/extension_quotient_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
  endif()
  add_executable(quotient_sift_test src/test/solver/quotient_sift_test.c)
  drsolve_target_common(quotient_sift_test)
  target_compile_options(quotient_sift_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(quotient_sift_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(quotient_sift_test PRIVATE drsolve_shared)
  else()
    target_sources(quotient_sift_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_quotient_sift COMMAND quotient_sift_test)


  add_executable(dr_mpoly_test src/test/field/dr_mpoly_test.c)
  drsolve_target_common(dr_mpoly_test)
  target_compile_options(dr_mpoly_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(dr_mpoly_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(dr_mpoly_test PRIVATE drsolve_shared)
  else()
    target_sources(dr_mpoly_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_native_mpoly COMMAND dr_mpoly_test)

  add_executable(gf2n_sparse_mpoly_test src/test/field/gf2n_sparse_mpoly_test.c)
  drsolve_target_common(gf2n_sparse_mpoly_test)
  target_compile_options(gf2n_sparse_mpoly_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(gf2n_sparse_mpoly_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(gf2n_sparse_mpoly_test PRIVATE drsolve_shared)
  else()
    target_sources(gf2n_sparse_mpoly_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_gf2n_sparse_mpoly COMMAND gf2n_sparse_mpoly_test)

  add_executable(byte_poly_mat_det_test src/test/matrix/byte_poly_mat_det_test.c)
  drsolve_target_common(byte_poly_mat_det_test)
  target_compile_options(byte_poly_mat_det_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(byte_poly_mat_det_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(byte_poly_mat_det_test PRIVATE drsolve_shared)
  else()
    target_sources(byte_poly_mat_det_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_byte_poly_det COMMAND byte_poly_mat_det_test)

  add_executable(gf2n_native_test src/test/field/gf2n_native_test.c)
  drsolve_target_common(gf2n_native_test)
  target_compile_options(gf2n_native_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(gf2n_native_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(gf2n_native_test PRIVATE drsolve_shared)
  else()
    target_sources(gf2n_native_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_gf2n_native COMMAND gf2n_native_test)

  add_executable(gf2n_roots_test src/test/solver/gf2n_roots_test.c)
  drsolve_target_common(gf2n_roots_test)
  target_compile_options(gf2n_roots_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(gf2n_roots_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(gf2n_roots_test PRIVATE drsolve_shared)
  else()
    target_sources(gf2n_roots_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_gf2n_roots COMMAND gf2n_roots_test)
  add_executable(unified_hnf_test src/test/matrix/unified_hnf_test.c)
  drsolve_target_common(unified_hnf_test)
  target_compile_options(unified_hnf_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(unified_hnf_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(unified_hnf_test PRIVATE drsolve_shared)
  else()
    target_sources(unified_hnf_test PRIVATE ${MATH_SOURCES})
  endif()
  add_test(NAME drsolve_unified_hnf COMMAND unified_hnf_test)


  add_executable(mq_gf2n_test src/test/mq/mq_gf2n_test.c)
  drsolve_target_common(mq_gf2n_test)
  target_compile_options(mq_gf2n_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(mq_gf2n_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(mq_gf2n_test PRIVATE drsolve_shared)
  else()
    set(MQ_GF2N_TEST_SOURCES ${MATH_SOURCES})
    list(REMOVE_ITEM MQ_GF2N_TEST_SOURCES src/dixon/dixon_flint.c)
    target_sources(mq_gf2n_test PRIVATE ${MQ_GF2N_TEST_SOURCES})
  endif()
  add_test(NAME drsolve_mq_gf2n COMMAND mq_gf2n_test)

  add_executable(mq_fq_test src/test/mq/mq_fq_test.c)
  drsolve_target_common(mq_fq_test)
  target_compile_options(mq_fq_test PRIVATE -UNDEBUG)
  if(TARGET drsolve_static)
    target_link_libraries(mq_fq_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(mq_fq_test PRIVATE drsolve_shared)
  else()
    set(MQ_FQ_TEST_SOURCES ${MATH_SOURCES})
    list(REMOVE_ITEM MQ_FQ_TEST_SOURCES src/dixon/dixon_flint.c)
    target_sources(mq_fq_test PRIVATE ${MQ_FQ_TEST_SOURCES})
  endif()
  add_test(NAME drsolve_mq_fq COMMAND mq_fq_test)

  # Observe actual backend scheduling; normal libraries omit the callbacks.
  set(DET_MINOR_TEST_BACKENDS
    src/determinant/unified_mpoly_det.c
    src/determinant/fq_mpoly_mat_det.c)
  add_executable(det_minor_dp_test src/test/matrix/det_minor_dp.c ${DET_MINOR_TEST_BACKENDS})
  target_compile_definitions(det_minor_dp_test PRIVATE DRSOLVE_DET_TESTING)
  drsolve_target_common(det_minor_dp_test)
  if(TARGET drsolve_static)
    target_link_libraries(det_minor_dp_test PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(det_minor_dp_test PRIVATE drsolve_shared)
  else()
    set(_minor_test_math_sources ${MATH_SOURCES})
    list(REMOVE_ITEM _minor_test_math_sources ${DET_MINOR_TEST_BACKENDS})
    target_sources(det_minor_dp_test PRIVATE ${_minor_test_math_sources})
  endif()
  add_test(NAME drsolve_minor_dp COMMAND det_minor_dp_test)

  add_executable(component_tests
    src/test/component_tests.c
    src/test/matrix/unified_mpoly_det_test.c
    src/test/solver/fq_nmod_roots_test.c
    src/test/solver/rational_system_solver_test.c
    src/test/dixon/dixon_complexity_test.c
    src/test/dixon/dixon_ideal_test.c
    src/test/dixon/resultant_ideal_test.c
    src/test/matrix/fq_sparse_interpolation_test.c
  )
  drsolve_target_common(component_tests)
  if(TARGET drsolve_static)
    target_link_libraries(component_tests PRIVATE drsolve_static)
  elseif(TARGET drsolve_shared)
    target_link_libraries(component_tests PRIVATE drsolve_shared)
  else()
    target_sources(component_tests PRIVATE ${MATH_SOURCES})
  endif()
  foreach(_component determinant roots complexity)
    add_test(NAME drsolve_component_${_component} COMMAND component_tests ${_component})
    set_tests_properties(drsolve_component_${_component} PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=4"
      FAIL_REGULAR_EXPRESSION "ERROR:;Error:;do not match")
  endforeach()

  # Tests that include implementation .c files must not compile those files twice
  # when neither library is enabled. Keep instrumentation local to each target.
  function(drsolve_add_test_program name source)
    add_executable(${name} ${source})
    drsolve_target_common(${name})
    target_compile_options(${name} PRIVATE -UNDEBUG)
    if(TARGET drsolve_static)
      target_link_libraries(${name} PRIVATE drsolve_static)
    elseif(TARGET drsolve_shared)
      target_link_libraries(${name} PRIVATE drsolve_shared)
    else()
      set(_sources ${MATH_SOURCES})
      list(REMOVE_ITEM _sources ${ARGN})
      target_sources(${name} PRIVATE ${_sources})
    endif()
  endfunction()

  drsolve_add_test_program(degree_quotient_experiment src/test/mq/degree_quotient_experiment.c)
  set_target_properties(degree_quotient_experiment PROPERTIES EXCLUDE_FROM_ALL TRUE)
  drsolve_add_test_program(dixon_mq_filter_test src/test/dixon/dixon_mq_filter_test.c
    src/dixon/dixon_flint.c)
  add_test(NAME drsolve_dixon_mq_filter COMMAND dixon_mq_filter_test)
  set_tests_properties(drsolve_dixon_mq_filter PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(dixon_mq_step4_test src/test/dixon/dixon_mq_step4_test.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c)
  add_test(NAME drsolve_dixon_mq_step4 COMMAND dixon_mq_step4_test)
  set_tests_properties(drsolve_dixon_mq_step4 PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(dixon_grid_test src/test/dixon/dixon_grid_test.c)
  add_test(NAME drsolve_dixon_grid COMMAND dixon_grid_test)
  set_tests_properties(drsolve_dixon_grid PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
  drsolve_add_test_program(dixon_pipeline_test src/test/dixon/dixon_pipeline_test.c
    src/dixon/dixon_recursive.c
    src/test/dixon/dixon_recursive_native_test.c)
  add_test(NAME drsolve_dixon_pipeline COMMAND dixon_pipeline_test)
  set_tests_properties(drsolve_dixon_pipeline PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(dixon_projected_matrix_test src/test/dixon/dixon_projected_matrix_test.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c)
  add_test(NAME drsolve_dixon_projected_matrix COMMAND dixon_projected_matrix_test)
  set_tests_properties(drsolve_dixon_projected_matrix PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(dixon_recursive_native_test src/test/dixon/dixon_recursive_native_test.c
    src/dixon/dixon_recursive.c)
  add_test(NAME drsolve_dixon_recursive_native COMMAND dixon_recursive_native_test)
  set_tests_properties(drsolve_dixon_recursive_native PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(dixon_schur_repair_test src/test/dixon/dixon_schur_repair_test.c
    src/dixon/dixon_flint.c)
  add_test(NAME drsolve_dixon_schur_repair COMMAND dixon_schur_repair_test)
  set_tests_properties(drsolve_dixon_schur_repair PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(fmpz_mat_poly_test src/test/matrix/fmpz_mat_poly_test.c)
  add_test(NAME drsolve_fmpz_mat_poly COMMAND fmpz_mat_poly_test)
  set_tests_properties(drsolve_fmpz_mat_poly PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(fmpz_unified_test src/test/field/fmpz_unified_test.c)
  drsolve_add_test_program(bezout_prefix_test src/test/field/bezout_prefix_test.c)
  add_test(NAME drsolve_bezout_prefix COMMAND bezout_prefix_test)
  drsolve_add_test_program(unified_inverse_block_test src/test/matrix/unified_inverse_block_test.c)
  add_test(NAME drsolve_unified_inverse_block COMMAND unified_inverse_block_test)
  if(TARGET pml)
    drsolve_add_test_program(inverse_block_test src/test/matrix/inverse_block_test.c)
    add_test(NAME drsolve_inverse_block COMMAND inverse_block_test)
    drsolve_add_test_program(bezout_block_test src/test/field/bezout_block_test.c)
    add_test(NAME drsolve_bezout_block COMMAND bezout_block_test)
    set_tests_properties(drsolve_bezout_block PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
  endif()
  drsolve_add_test_program(bezout_fast_test src/test/field/bezout_fast_test.c)
  add_test(NAME drsolve_bezout_fast COMMAND bezout_fast_test)
  set_tests_properties(drsolve_bezout_fast PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  add_test(NAME drsolve_fmpz_unified COMMAND fmpz_unified_test)
  set_tests_properties(drsolve_fmpz_unified PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_compact_test src/test/mq/mq_compact_test.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c)
  add_test(NAME drsolve_mq_compact COMMAND mq_compact_test)
  set_tests_properties(drsolve_mq_compact PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_core_interpolation_test src/test/mq/mq_core_interpolation_test.c
    src/determinant/mq_poly_mat_det.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c
    src/test/mq/mq_direct_core_test.c
    src/test/mq/mq_shared_core_test.c)
  set_target_properties(mq_core_interpolation_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
  drsolve_add_test_program(mq_dag_core_test src/test/mq/mq_dag_core_test.c
    src/determinant/fq_mpoly_mat_det.c
    src/determinant/mq_poly_mat_det.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c
    src/test/mq/mq_direct_core_test.c
    src/test/mq/mq_shared_core_test.c)
  set_target_properties(mq_dag_core_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
  drsolve_add_test_program(mq_direct_core_test src/test/mq/mq_direct_core_test.c
    src/determinant/mq_poly_mat_det.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c)
  add_test(NAME drsolve_mq_direct_core COMMAND mq_direct_core_test)
  set_tests_properties(drsolve_mq_direct_core PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_filter_kernel_test src/test/mq/mq_filter_kernel_test.c
    src/determinant/fq_mpoly_mat_det.c)
  add_test(NAME drsolve_mq_filter_kernel COMMAND mq_filter_kernel_test)
  set_tests_properties(drsolve_mq_filter_kernel PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_overdetermined_rank_test src/test/mq/mq_overdetermined_rank_test.c)
  set_target_properties(mq_overdetermined_rank_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
  drsolve_add_test_program(mq_pencil_test src/test/mq/mq_pencil_test.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c)
  add_test(NAME drsolve_mq_pencil COMMAND mq_pencil_test)
  set_tests_properties(drsolve_mq_pencil PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_poly_mat_det_test src/test/mq/mq_poly_mat_det_test.c)
  add_test(NAME drsolve_mq_poly_mat_det COMMAND mq_poly_mat_det_test)
  set_tests_properties(drsolve_mq_poly_mat_det PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_quotient_api_test src/test/mq/mq_quotient_api_test.c)
  add_test(NAME drsolve_mq_quotient_api COMMAND mq_quotient_api_test)
  set_tests_properties(drsolve_mq_quotient_api PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_quotient_bezout_test src/test/mq/mq_quotient_bezout_test.c)
  set_target_properties(mq_quotient_bezout_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
  drsolve_add_test_program(mq_quotient_extra_equation_test src/test/mq/mq_quotient_extra_equation_test.c)
  set_target_properties(mq_quotient_extra_equation_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
  drsolve_add_test_program(mq_rank_kernel_test src/test/mq/mq_rank_kernel_test.c
    src/determinant/fq_mpoly_mat_det.c)
  add_test(NAME drsolve_mq_rank_kernel COMMAND mq_rank_kernel_test)
  set_tests_properties(drsolve_mq_rank_kernel PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(mq_shared_core_test src/test/mq/mq_shared_core_test.c
    src/determinant/mq_poly_mat_det.c
    src/dixon/dixon_flint.c
    src/test/dixon/dixon_mq_filter_test.c
    src/test/mq/mq_direct_core_test.c)
  set_target_properties(mq_shared_core_test PROPERTIES EXCLUDE_FROM_ALL TRUE)
  if(TARGET pml)
    drsolve_add_test_program(pml_kernel_certificate_test src/test/matrix/pml_kernel_certificate_test.c
      pml_det/src/nmod_poly_mat_extra/kernel.c)
    add_test(NAME drsolve_pml_kernel_certificate COMMAND pml_kernel_certificate_test)
    set_tests_properties(drsolve_pml_kernel_certificate PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  endif()
  drsolve_add_test_program(quotient_back_substitution_test src/test/solver/quotient_back_substitution_test.c)
  add_test(NAME drsolve_quotient_back_substitution COMMAND quotient_back_substitution_test)
  set_tests_properties(drsolve_quotient_back_substitution PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(quotient_large_prime_test src/test/solver/quotient_large_prime_test.c)
  add_test(NAME drsolve_quotient_large_prime COMMAND quotient_large_prime_test)
  set_tests_properties(drsolve_quotient_large_prime PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  drsolve_add_test_program(unified_dixon_matrix_test src/test/dixon/unified_dixon_matrix_test.c)
  add_test(NAME drsolve_unified_dixon_matrix COMMAND unified_dixon_matrix_test)
  set_tests_properties(drsolve_unified_dixon_matrix PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
  add_library(mq_dag_backend OBJECT EXCLUDE_FROM_ALL src/determinant/fq_mpoly_mat_det.c)
  drsolve_target_common(mq_dag_backend)
  target_compile_definitions(mq_dag_backend PRIVATE DRSOLVE_MQ_DAG_TEST)
  target_compile_options(mq_dag_backend PRIVATE
    -include ${CMAKE_CURRENT_SOURCE_DIR}/src/test/mq/mq_dag_hook.h)
  target_sources(mq_dag_core_test PRIVATE $<TARGET_OBJECTS:mq_dag_backend>)

  if(Python3_Interpreter_FOUND)
    add_test(NAME drsolve_dixon_grid_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/dixon_grid_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_mq_quotient_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/mq_quotient_cli_test.py
              --binary $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_degree_quotient_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/degree_quotient_cli_test.py
              --binary $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_degree_quotient_parallel
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/degree_quotient_parallel_test.py
              --binary $<TARGET_FILE:drsolve_exe> --seeds 1 --threads 1 4 --cases "[3]*3" "[2,3,4]")
    add_test(NAME drsolve_large_prime_schur_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/large_prime_schur_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    if(TARGET pml)
      add_test(NAME drsolve_circuit_cli
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/src/test/cli/circuit_cli_test.py" "$<TARGET_FILE:drsolve_exe>")
      add_test(NAME drsolve_unified_inverse_block_cli
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/src/test/cli/unified_inverse_block_cli_test.py" "$<TARGET_FILE:drsolve_exe>")
      add_test(NAME drsolve_inverse_block_cli
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/src/test/cli/inverse_block_cli_test.py" "$<TARGET_FILE:drsolve_exe>")
      add_test(NAME drsolve_bezout_block_cli
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/src/test/cli/bezout_block_cli_test.py" "$<TARGET_FILE:drsolve_exe>")
    endif()
    add_test(NAME drsolve_bivariate_ntt_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/bivariate_ntt_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_large_prime_subres_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/large_prime_subres_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_pair_dispatch_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/pair_dispatch_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_quotient_large_prime_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/quotient_large_prime_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
    add_test(NAME drsolve_quotient_sift_cli
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/quotient_sift_cli_test.py
              $<TARGET_FILE:drsolve_exe>)
  endif()
  find_program(SAGE_EXECUTABLE sage)
  if(SAGE_EXECUTABLE)
    add_test(NAME drsolve_quotient_sift_sage
      COMMAND ${SAGE_EXECUTABLE} -python
        ${CMAKE_CURRENT_SOURCE_DIR}/src/test/cli/quotient_sift_sage_test.py
        $<TARGET_FILE:drsolve_exe>)
  endif()

# Helper to register a test and route output files to a tmp dir
set(_test_wd "${CMAKE_BINARY_DIR}")

add_test(NAME drsolve_help
  COMMAND drsolve_exe --help
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_help PROPERTIES PASS_REGULAR_EXPRESSION ".")

add_test(NAME drsolve_basic
  COMMAND drsolve_exe "x+y+z, x*y+y*z+z*x, x*y*z+1" "x,y" 257
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_basic_rational
  COMMAND drsolve_exe "x^2+y^2+z^2-1, x^2+y^2-2*z^2, x+y+z" "x,y" 0
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_rational_resultant_only
  COMMAND drsolve_exe --silent --resultant-only "x+y, x-y" "x" 0
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_rational_resultant_only PROPERTIES
  PASS_REGULAR_EXPRESSION "y"
  FAIL_REGULAR_EXPRESSION "Roots in|Approximate real roots|Rational roots"
)
add_test(NAME drsolve_finite_resultant_only
  COMMAND drsolve_exe --silent --resultant-only "x+y, x-y" "x" 257
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_finite_resultant_only PROPERTIES
  PASS_REGULAR_EXPRESSION "y"
  FAIL_REGULAR_EXPRESSION "Roots in|Found roots|Root"
)
add_test(NAME drsolve_rational_prime_parallel
  COMMAND drsolve_exe --threads 16 --resultant-only
          "x+y+z-6, x*y+y*z+z*x-11, x*y*z-6" "x,y" 0
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_rational_prime_parallel PROPERTIES
  PASS_REGULAR_EXPRESSION "z\\^6 - 12\\*z\\^5 \\+ 58\\*z\\^4 - 144\\*z\\^3 \\+ 193\\*z\\^2 - 132\\*z \\+ 36"
)
add_test(NAME drsolve_rational_compressed_negative_root
  COMMAND drsolve_exe "x+y+z, x*y+y*z+z*x, x*y*z+1" "x,y" 0
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_rational_compressed_negative_root PROPERTIES
  PASS_REGULAR_EXPRESSION "Root 1: -1.*Multiplicity: 2"
  FAIL_REGULAR_EXPRESSION "nan|\\+inf"
)
add_test(NAME drsolve_rational_approx_roots
  COMMAND drsolve_exe --approx-roots --root-precision 128 "x+y, x-y^2+2" "x" 0
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_rational_approx_roots PROPERTIES
  PASS_REGULAR_EXPRESSION "Normalized residual interval"
  FAIL_REGULAR_EXPRESSION "Rational roots:|Forcing exhaustive rational-root scan"
)
add_test(NAME drsolve_rational_repeated_real_root
  COMMAND drsolve_exe "x, x+y^2+2*y+1" "x" 0
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_rational_repeated_real_root PROPERTIES
  PASS_REGULAR_EXPRESSION "Root 1: -1.*Multiplicity: 2"
  FAIL_REGULAR_EXPRESSION "\\+/- \\+inf"
)
add_test(NAME drsolve_solve
  COMMAND drsolve_exe --solve "x^2+y^2+z^2-6, x+y+z-4, x*y*z-x-1" 257
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_solve_linear
  COMMAND drsolve_exe --solve "x+y-3, x-y+1" 257
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_rational_numeric_backsolve
  COMMAND drsolve_exe --solve "x^2-2, y-x" 0
  WORKING_DIRECTORY ${_test_wd}
)
set_tests_properties(drsolve_rational_numeric_backsolve PROPERTIES
  PASS_REGULAR_EXPRESSION "Found 2 approximate real solution set\\(s\\)"
)
add_test(NAME drsolve_comp
  COMMAND drsolve_exe --comp "x+y+z, x*y+y*z+z*x, x*y*z+1" "x,y" 257
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_comp_omega
  COMMAND drsolve_exe --comp --omega 2.81
    "x^4+y^4+z^4+w^4+1, x^3*y+z+1, x+y^3+z^2+w, x*y*z*w+1"
    "x,y,z" 65537
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_random
  COMMAND drsolve_exe --random "[3,3,2]" 257
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_random_solve
  COMMAND drsolve_exe -r --solve "[2]*3" 257
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_random_comp
  COMMAND drsolve_exe -r --comp "[3,2]*2" 65537
  WORKING_DIRECTORY ${_test_wd}
)
add_test(NAME drsolve_extension_field
  COMMAND drsolve_exe --silent "x+y^2+t, x*y+t*y+1" "x" "2^8"
  WORKING_DIRECTORY ${_test_wd}
)

endif() # BUILD_TESTING

# ============================================================
# Configuration summary
# ============================================================
message(STATUS "")
message(STATUS "=== DRsolve ${PROJECT_VERSION} — Build Configuration ===")
message(STATUS "  Platform        : ${CMAKE_SYSTEM_NAME} (${CMAKE_SYSTEM_PROCESSOR})")
message(STATUS "  Build type      : ${CMAKE_BUILD_TYPE}")
message(STATUS "  Compiler        : ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}")
message(STATUS "  FLINT           : ${FLINT_LIBRARY}")
if(PML_AVAILABLE)
  message(STATUS "  PML             : ${PML_STATUS}")
else()
  message(STATUS "  PML             : disabled")
endif()
if(OpenMP_C_FOUND)
  message(STATUS "  OpenMP          : ${OpenMP_C_VERSION}")
else()
  message(STATUS "  OpenMP          : not found")
endif()
message(STATUS "  LTO             : ${DRSOLVE_ENABLE_LTO}")
message(STATUS "  ASan            : ${DRSOLVE_ENABLE_ASAN}")
message(STATUS "  Static linking  : ${DRSOLVE_STATIC}")
message(STATUS "  Install prefix  : ${CMAKE_INSTALL_PREFIX}")
message(STATUS "==============================================")

add_executable(dixon_rank_predictor EXCLUDE_FROM_ALL
  src/dixon/dixon_rank_predictor_cli.c src/dixon/dixon_rank_predictor.c src/dixon/dixon_exterior.c)
target_include_directories(dixon_rank_predictor PRIVATE src)
target_link_libraries(dixon_rank_predictor PRIVATE FLINT::FLINT ${GMP_LIBRARY})
