cmake_minimum_required(VERSION 3.18)
project(MagnetosphereReconnectionSim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── Options ──────────────────────────────────────────────────────────────────
option(USE_CUDA   "Build with CUDA/cuSPARSE sparse solver" OFF)
option(USE_OPENMP "Build with OpenMP thread parallelism"   ON)

# ── MPI (required) ───────────────────────────────────────────────────────────
find_package(MPI REQUIRED)

# ── OpenMP ───────────────────────────────────────────────────────────────────
if(USE_OPENMP)
    find_package(OpenMP REQUIRED)
endif()

# ── CUDA ─────────────────────────────────────────────────────────────────────
if(USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    # Adjust for your GPU architecture:
    #   sm_70 = Volta (V100), sm_80 = Ampere (A100), sm_86 = RTX 30xx
    set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

# ── Main executable ───────────────────────────────────────────────────────────
if(USE_CUDA)
    set_source_files_properties(src/magnetosphere_sim.cpp
                                PROPERTIES LANGUAGE CUDA)
endif()

add_executable(magnetosphere_sim
    src/magnetosphere_sim.cpp
)

target_include_directories(magnetosphere_sim PRIVATE
    ${MPI_CXX_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(magnetosphere_sim PRIVATE
    MPI::MPI_CXX
    m
)

if(USE_OPENMP)
    target_link_libraries(magnetosphere_sim PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(magnetosphere_sim PRIVATE _OPENMP)
endif()

if(USE_CUDA)
    target_link_libraries(magnetosphere_sim PRIVATE
        CUDA::cusparse
        CUDA::cusolver
        CUDA::cublas
        CUDA::cudart
    )
    target_compile_definitions(magnetosphere_sim PRIVATE HAVE_CUDA=1)
else()
    target_compile_definitions(magnetosphere_sim PRIVATE USE_CPU_ONLY=1)
endif()

target_compile_options(magnetosphere_sim PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
)

# ── Install targets ───────────────────────────────────────────────────────────
install(TARGETS magnetosphere_sim DESTINATION bin)
install(PROGRAMS scripts/visualize.py DESTINATION bin)

# ── Print configuration summary ───────────────────────────────────────────────
message(STATUS "")
message(STATUS "=== Magnetosphere Reconnection Simulation ===")
message(STATUS "  MPI:    ${MPI_CXX_COMPILER}")
message(STATUS "  OpenMP: ${USE_OPENMP}")
message(STATUS "  CUDA:   ${USE_CUDA}")
message(STATUS "  Build:  ${CMAKE_BUILD_TYPE}")
message(STATUS "=============================================")
message(STATUS "")
