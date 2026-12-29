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

Base.@assume_effects :foldable function shmem_elements(nodes, nvars, nslabs, RealT, max_layout,
                                                       element_step = false)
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
        # In a step with one thread per element, only E threads work.
        element_step && (use = min(use, E / (STATIC_WARP_SIZE * cld(E, STATIC_WARP_SIZE))))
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

# Flux differencing in one direction, for a block with L lines of N nodes. The thread at position i
# takes the pairs (i, i + s) (mod N), s = 1, ..., (N - 1) ÷ 2: it adds each flux to its own sum and
# sends it to node i + s, in slot s. For even N, the N/2 pairs (a, a + N/2) left per line are
# numbered across all lines: thread t takes pair t and sends the flux to both nodes, in slot N/2.
@inline function volume_flux_pairs_packed!(send!, u_at, node, derivative_split, u_i, i, line,
                                           orientation, equations, volume_flux::Any, ::Val{N},
                                           ::Val{L}, acc) where {N, L}
    for s in 1:((N - 1) ÷ 2)
        l = i + s > N ? i + s - N : i + s # partner node

        # The thread's own state always comes first, so that the compiler can reuse calculations
        # on `u_i` for all pairs. Two-point volume fluxes are symmetric, so the order of the
        # states only affects rounding.
        flux_pair = volume_flux(u_i, u_at(node(l, line)), orientation, equations)

        send!(node(l, line), s, flux_pair) # node l receives it in slot s
        d_il = @inbounds derivative_split[i, l]
        acc = muladd.(d_il, flux_pair, acc)
    end

    if iseven(N)
        t = i + (line - 1) * N # thread number, counted along the lines
        if t <= L * (N ÷ 2)
            line_pair = (t - 1) ÷ (N ÷ 2) + 1 # line of pair t
            a = (t - 1) % (N ÷ 2) + 1 # its nodes are a and a + N/2
            node_a, node_b = node(a, line_pair), node(a + N ÷ 2, line_pair)
            flux_pair = volume_flux(u_at(node_a), u_at(node_b), orientation, equations)
            send!(node_a, N ÷ 2, flux_pair)
            send!(node_b, N ÷ 2, flux_pair)
        end
    end

    return acc
end

# Add the fluxes that thread i received from the nodes i - s (mod N), s = 1, ..., N ÷ 2.
@inline function add_received_fluxes_line(acc, received, derivative_split, i,
                                          ::Val{N}) where {N}
    for s in 1:(N ÷ 2)
        l = i - s < 1 ? i - s + N : i - s # the node that sent slot s
        d_il = @inbounds derivative_split[i, l]
        acc = muladd.(d_il, received(s), acc)
    end
    return acc
end

# FV flux from node i to its right neighbour in one direction. Returns the left-sided flux and sends
# the right-sided one to the neighbour, in the last slot N ÷ 2 + 1 (zero for i = N). The index of the
# neighbour is written as in the pair loop, so that the compiler can reuse calculations.
@inline function fv_flux_right!(send!, u_at, node, u_i, i, line, orientation, equations,
                                volume_flux_fv::Any, ::Val{N}) where {N}
    l = i + 1 > N ? i + 1 - N : i + 1 # right neighbour
    fstar_L = zero(u_i)
    if i < N
        fstar_L = volume_flux_fv(u_i, u_at(node(l, line)), orientation, equations)
    end
    send!(node(l, line), N ÷ 2 + 1, fstar_L) # the same flux on both sides
    return fstar_L
end

# Same with nonconservative terms, where the two sides differ.
@inline function fv_flux_right!(send!, u_at, node, u_i, i, line, orientation, equations,
                                volume_flux_fv::Any, noncons_flux_fv::Any, ::Val{N}) where {N}
    l = i + 1 > N ? i + 1 - N : i + 1 # right neighbour
    fstar_L, fstar_R = zero(u_i), zero(u_i)
    if i < N
        u_rr = u_at(node(l, line))
        flux_fv = volume_flux_fv(u_i, u_rr, orientation, equations)
        fstar_L = muladd.(0.5f0, noncons_flux_fv(u_i, u_rr, orientation, equations), flux_fv)
        fstar_R = muladd.(0.5f0, noncons_flux_fv(u_rr, u_i, orientation, equations), flux_fv)
    end
    send!(node(l, line), N ÷ 2 + 1, fstar_R)
    return fstar_L
end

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
