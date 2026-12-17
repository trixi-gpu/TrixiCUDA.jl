import Trixi, TrixiCUDA
using Test

import CUDA
CUDA.allowscalar(false)

include("cases.jl")
include("rhs_stages.jl")

# Run a subset with `Pkg.test(test_args = ["euler", "2d"])`: only cases whose names contain every
# argument are tested. Without arguments, all cases run.
const SELECTED_CASES = filter(case -> all(arg -> occursin(arg, case.name), ARGS), TEST_CASES)
isempty(SELECTED_CASES) && error("No test case matches $(ARGS)")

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

    @info "Testing $(length(SELECTED_CASES)) of $(length(TEST_CASES)) cases: GPU RHS stages against Trixi on the CPU"
    @testset "$(case.name)" for case in SELECTED_CASES
        # Log each case so that a crash or hang in CI points to the case that caused it.
        @info "Testing $(case.name)"
        test_rhs(case)
        # Free the case's GPU memory before the next one.
        GC.gc(true)
        CUDA.reclaim()
    end
end
