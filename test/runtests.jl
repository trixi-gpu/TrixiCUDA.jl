import Trixi, TrixiCUDA
using Test

import CUDA
CUDA.allowscalar(false)

function log_info_block(title, rows)
    width = maximum(row -> length(first(row)), rows) + 2 # longest label, colon and one space
    lines = ["  " * rpad(label * ":", width) * string(value) for (label, value) in rows]
    @info title * "\n" * join(lines, "\n")
end

@testset "TrixiCUDA.jl tests" begin
    # Package quality checks
    include("aqua.jl")

    # Trixi settings and CPU execution
    log_info_block("Trixi and CPU configuration",
                   ["Trixi version" => pkgversion(Trixi),
                       "CPU threads" => Threads.nthreads(),
                       "Log function" => Trixi._PREFERENCE_LOG,
                       "Square root function" => Trixi._PREFERENCE_SQRT,
                       "LoopVectorization" => Trixi._PREFERENCE_LOOPVECTORIZATION,
                       "Threading" => Trixi._PREFERENCE_THREADING,
                       "Timer bars" => Trixi._PREFERENCE_TIMER_BARS])
    println()
    # Maybe TrixiShallowWater configurations are also needed here.
    # This will be implemented in the future if necessary.

    # TrixiCUDA settings and GPU hardware
    device = CUDA.device()
    cc = CUDA.capability(device)
    log_info_block("TrixiCUDA and GPU information",
                   ["TrixiCUDA version" => pkgversion(TrixiCUDA),
                       "GPU" => CUDA.name(device),
                       "Compute capability" => "$(cc.major).$(cc.minor)",
                       "Streaming multiprocessors" => TrixiCUDA.MULTIPROCESSOR_COUNT,
                       "Max threads per block" => TrixiCUDA.STATIC_MAX_THREADS_PER_BLOCK,
                       "Max shared memory per block" => "$(TrixiCUDA.STATIC_MAX_SHARED_MEMORY_PER_BLOCK ÷ 1024) KB"])
    println()

    # CUDA driver, toolkit, Julia and device versions
    CUDA.versioninfo()

    # Run tests 
    @info "Starting TrixiCUDA test suite..."
    for (dim, path) in [("1D", "./tree_dgsem_1d/tree_dgsem_1d.jl"),
            ("2D", "./tree_dgsem_2d/tree_dgsem_2d.jl"),
            ("3D", "./tree_dgsem_3d/tree_dgsem_3d.jl")]
        @info "Running tests of $dim discontinuous Galerkin spectral element method with tree mesh on GPU..."
        @time include(path)
        @info "Completed tests of $dim discontinuous Galerkin spectral element method with tree mesh on GPU..."
    end
    @info "All TrixiCUDA tests completed successfully"
end
