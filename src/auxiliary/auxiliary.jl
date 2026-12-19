include("configurators.jl")
include("ptx_wrapper.jl")
include("timer.jl")

function init_device()
    try
        # Consider single GPU for now
        # TODO: Consider running the package on multiple GPUs later.
        device = CUDA.device()

        # Get the device properties
        global MULTIPROCESSOR_COUNT = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)

        # The kernels assume fixed launch limits (see `STATIC_WARP_SIZE`, `STATIC_MAX_THREADS_PER_BLOCK`
        # and `STATIC_MAX_SHARED_MEMORY_PER_BLOCK`); warn if the device reports different ones.
        warp_size = CUDA.warpsize(device)
        if warp_size != STATIC_WARP_SIZE
            @warn "The device has a warp size of $warp_size, but the GPU kernels of TrixiCUDA " *
                  "assume $STATIC_WARP_SIZE. Kernels still run correctly, but their blocks may " *
                  "use the warp lanes less fully than intended."
        end
        max_threads = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
        if max_threads != STATIC_MAX_THREADS_PER_BLOCK
            @warn "The device supports at most $max_threads threads per block, but the GPU kernels " *
                  "of TrixiCUDA assume $STATIC_MAX_THREADS_PER_BLOCK. Kernel launches may fail, or " *
                  "some cases may run on slower fallback kernels."
        end
        max_shmem = CUDA.attribute(device, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
        if max_shmem != STATIC_MAX_SHARED_MEMORY_PER_BLOCK
            @warn "The device supports at most $max_shmem bytes of shared memory per block, but the GPU " *
                  "kernels of TrixiCUDA assume $STATIC_MAX_SHARED_MEMORY_PER_BLOCK. Kernel launches may " *
                  "fail, or some cases may run on slower fallback kernels."
        end
    catch e
        if e isa CUDA.CuError
            println("Error initializing device: ", e.msg)
            println("Ensure a CUDA-enabled GPU is available and properly configured.")
        else
            println("An unexpected error occurred: ", e)
        end
    end
end

Base.@assume_effects :foldable function shmem_elements(nodes, nvars, nslabs, RealT, max_layout)
    bytes = nvars * nodes * nslabs * sizeof(RealT) # shared memory per element
    max_E = min(fld(STATIC_MAX_THREADS_PER_BLOCK, nodes), # threads per block
                fld(STATIC_MAX_SHARED_MEMORY_PER_BLOCK, bytes), # shared memory per block
                max(1, fld(STATIC_MAX_PACKED_THREADS_PER_BLOCK, nodes)), # block size (never below one element)
                max_layout) # thread shape
    max_E >= 1 || return nothing # not even one element fits

    best_E, best_use = 1, 0.0
    for E in 1:max_E
        lanes = STATIC_WARP_SIZE * cld(nodes * E, STATIC_WARP_SIZE) # lanes per block
        use = nodes * E / lanes
        lanes >= STATIC_MIN_THREADS_PER_BLOCK && use >= MIN_LANE_USE && return E
        use > best_use && ((best_E, best_use) = (E, use))
    end
    return best_E
end

# Compute init + a[1] * b(1) + ... + a[N] * b(N) as one chain of fused multiply-adds, in this order
# (the order of `@muladd` on the CPU). Pass the result of one call as `init` of the next to continue
# the chain: a sum over several directions then needs no extra additions.
@generated function unrolled_muladd(a, b, ::Val{N}, init) where {N}
    steps = [:(acc = muladd.(a[$j], b($j), acc)) for j in 1:N]
    return quote
        $(Expr(:meta, :inline))
        acc = init
        $(steps...)
        return acc
    end
end

# Start a chain from -0.0: muladd(a, b, -0.0) is exactly a * b, also for a zero product.
@inline unrolled_muladd(a, b, n::Val) = unrolled_muladd(a, b, n, -zero(a[1] * b(1)))

# ----------------------------- Needs review!
# Number of values of type `RealT` in one row of shared-memory banks. A buffer dimension whose
# stride is a whole number of rows starts each of its slices in bank 0.
Base.@assume_effects :foldable function shmem_bank_row(RealT)
    return STATIC_SHARED_MEMORY_BANK_ROW_BYTES ÷ sizeof(RealT)
end

# `n` values rounded up to whole rows of shared-memory banks
Base.@assume_effects :foldable function shmem_bank_padded(n, RealT)
    row = shmem_bank_row(RealT)
    return cld(n, row) * row
end

# Elements per block for the 1D flux-differencing kernels, or `nothing` if one element does not
# fit. Per element, the kernels keep the states (one slab) and the two-point fluxes of every pair of
# target and source nodes (N slabs) in shared memory. The lane dimension of the flux buffer is padded
# to whole rows of banks, which `shmem_elements` does not know about, so the exact size is checked
# here and fewer elements are taken if the padded buffers do not fit.
Base.@assume_effects :foldable function flux_differencing_elements_1d(N, nvars, RealT)
    E = shmem_elements(N, nvars, N + 1, RealT, 1024)
    E === nothing && return nothing
    for E_fit in E:-1:1
        bytes = (N * E_fit + shmem_bank_padded(N * E_fit, RealT) * N) * nvars * sizeof(RealT)
        bytes <= STATIC_MAX_SHARED_MEMORY_PER_BLOCK && return E_fit
    end
    return nothing
end

# Product and sum rounded to nearest, which the compiler does not contract into a fused multiply-add
@inline mul_rn(x, y) = CUDA.mul_rn(promote(x, y)...)
@inline add_rn(x, y) = CUDA.add_rn(promote(x, y)...)

# Compute init + a[1] * b(1) + ... + a[N] * b(N) in this order, with every product and every sum
# rounded separately (no fused multiply-adds). This is how Trixi's CPU kernels round where they add
# up node vectors: `@muladd` turns `acc + a * b` into `muladd(a, b, acc)`, which falls back to
# `a * b + acc` for SVectors. The GPU compiler would contract the same code into fused multiply-adds.
@generated function unrolled_mul_add(a, b, ::Val{N}, init) where {N}
    steps = [:(acc = add_rn.(acc, mul_rn.(a[$j], b($j)))) for j in 1:N]
    return quote
        $(Expr(:meta, :inline))
        acc = init
        $(steps...)
        return acc
    end
end
# -----------------------------

# TODO: This is going to be deprecated once all the kernels are updated to use 
# `get_node_vars_inbounds` instead of `get_node_vars`.
@inline function get_node_vars(u, equations, indices...)
    return SVector(ntuple(@inline(v->u[v, indices...]), Val(nvariables(equations))))
end
# Similar to `get_node_vars` in Trixi.jl, but without bounds checks on the loads.
@inline function get_node_vars_inbounds(u, equations, indices...)
    return SVector(ntuple(@inline(v -> @inbounds(u[v, indices...])), Val(nvariables(equations))))
end

# Similar to `get_node_coords(x, equations, solver::DG, indices...)` in Trixi.jl, but we
# avoid using `solver::DG` as it is not stable on GPU.
# Note that it also serves a way to allocate array per thread in GPU kernels.
@inline function get_node_coords(x, equations, indices...)
    return SVector(ntuple(@inline(idx -> ldg_nc(x, idx, indices...)), Val(ndims(equations))))
end

# Similar to `get_surface_node_vars(u, equations, solver::DG, indices...)` in Trixi.jl,
# but we avoid using `solver::DG` as it is not stable on GPU.
# Note that it also serves a way to allocate array per thread in GPU kernels.
@inline function get_surface_node_vars(u, equations, indices...)
    u_ll = SVector(ntuple(@inline(v->u[1, v, indices...]), Val(nvariables(equations))))
    u_rr = SVector(ntuple(@inline(v->u[2, v, indices...]), Val(nvariables(equations))))

    return u_ll, u_rr
end

# To be used outside GPU kernels, accepts both GPU and CPU arrays
@inline function get_node_vars_view(u::Union{CuArray, Array}, equations, solver::DGSEM, indices...)
    return @view u[:, indices...]
end

# Callable function to replace the `boundary_condition_periodic` from Trixi.jl
@inline function boundary_condition_periodic_callable(u_inner, orientation,
                                                      direction, x, t, surface_flux, equations)
    return nothing
end

# Replace the `boundary_condition_periodic` from Trixi.jl with a callable one
function replace_boundary_conditions(boundary_conditions::NamedTuple)
    keys_ = keys(boundary_conditions)
    values_ = (func == boundary_condition_periodic ? boundary_condition_periodic_callable : func
               for func in values(boundary_conditions))
    return NamedTuple{keys_}(values_)
end
