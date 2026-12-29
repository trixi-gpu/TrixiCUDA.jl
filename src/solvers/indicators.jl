# Part of the indicator functions for degraded `DG` type.
# Note that maybe we should consider optimizing these original CPU code to
# get it better run on GPU.

# Compute the raw indicator values on the host. This is only the fallback for elements that do not
# fit into a block, see `calc_raw_indicator_gpu!`. The smoothing step from Trixi.jl is applied on the
# GPU afterwards, see `apply_smoothing_gpu!`.
function (indicator_hg::IndicatorHennemannGassner)(u, mesh, equations, dg::DGSEM{<:LobattoLegendreBasisGPU}, cache;
                                                   kwargs...)
    (; alpha) = indicator_hg.cache
    # TODO: Taal refactor, when to `resize!` stuff changed possibly by AMR?
    #       Shall we implement `resize!(semi::AbstractSemidiscretization, new_size)`
    #       or just `resize!` whenever we call the relevant methods as we do now?
    resize!(alpha, nelements(dg, cache))

    # magic parameters
    # TODO: Are there better values for Float32?
    RealT = real(dg)
    threshold = 0.5f0 * 10^(convert(RealT, -1.8) * nnodes(dg)^convert(RealT, 0.25))
    o_0001 = convert(RealT, 0.0001)
    parameter_s = log((1 - o_0001) / o_0001)

    # Degrade to single thread here (origin calls `@threaded` in Trixi.jl)
    for element in eachelement(dg, cache)
        # This is dispatched by mesh dimension.
        # Use this function barrier and unpack inside to avoid passing closures to
        # Polyester.jl with `@batch` (`@threaded`).
        # Otherwise, `@threaded` does not work here with Julia ARM on macOS.
        # See https://github.com/JuliaSIMD/Polyester.jl/issues/88.
        calc_indicator_hennemann_gassner!(indicator_hg, threshold, parameter_s, u,
                                          element, mesh, equations, dg, cache)
    end

    return alpha
end

function calc_indicator_gpu!(indicator_hg::IndicatorHennemannGassner, u, mesh, equations,
                             dg::DGSEM, cache)
    (; alpha, alpha_tmp) = cache

    calc_raw_indicator_gpu!(alpha, indicator_hg, u, mesh, equations, dg, cache)
    if indicator_hg.alpha_smooth
        apply_smoothing_gpu!(mesh, alpha, alpha_tmp, dg, cache)
    end

    return alpha
end

# Raw indicator values, before the smoothing
function calc_raw_indicator_gpu!(alpha, indicator_hg, u, mesh::TreeMesh{NDIMS}, equations,
                                 dg::DGSEM, cache) where {NDIMS}
    (; alpha_max, alpha_min, variable) = indicator_hg
    (; inverse_vandermonde_legendre_gpu) = dg.basis
    RealT = eltype(alpha)

    # TODO: Are there better values for Float32?
    threshold = 0.5f0 * 10^(convert(RealT, -1.8) * nnodes(dg)^convert(RealT, 0.25))
    o_0001 = convert(RealT, 0.0001)
    parameter_s = log((1 - o_0001) / o_0001)

    # Shape: threads (N, E, 1) in 1D, (N, N, E) in 2D and (N, N, N * E) in 3D. Shared memory per node:
    # two values, the indicator variable and its mode.
    N = nnodes(dg.basis) # nodes per element per direction
    max_layout = NDIMS == 1 ? 1024 : (NDIMS == 2 ? 64 : fld(64, N))
    E = shmem_elements(N^NDIMS, 1, 2, RealT, max_layout, true) # elements per block

    if E !== nothing
        threads = NDIMS == 1 ? (N, E, 1) : (NDIMS == 2 ? (N, N, E) : (N, N, N * E))
        @cuda(threads=threads, blocks=cld(size(u, NDIMS+2), E), maxthreads=N^NDIMS*E,
              indicator_hennemann_gassner_kernel!(alpha, u, inverse_vandermonde_legendre_gpu,
                                                  -parameter_s/threshold, threshold,
                                                  convert(RealT, alpha_min), convert(RealT, alpha_max),
                                                  equations, variable, Val(N), Val(E)))
    else
        @warn "One element with N = $N nodes per direction does not fit into a block; " *
              "computing the indicator on the CPU." maxlog = 1

        copyto!(alpha, indicator_hg(Array(u), mesh, equations, dg, cache))
    end

    return nothing
end

function apply_smoothing_gpu!(mesh::TreeMesh{1}, alpha, alpha_tmp, dg::DGSEM, cache)
    # Copy alpha values such that smoothing is independent of the element access order
    copyto!(alpha_tmp, alpha)

    smooth_interfaces_gpu!(alpha, alpha_tmp, cache.interfaces.neighbor_ids)

    return nothing
end

function apply_smoothing_gpu!(mesh::Union{TreeMesh{2}, TreeMesh{3}}, alpha, alpha_tmp, dg::DGSEM, cache)
    # Copy alpha values such that smoothing is independent of the element access order
    copyto!(alpha_tmp, alpha)

    smooth_interfaces_gpu!(alpha, alpha_tmp, cache.interfaces.neighbor_ids)
    smooth_mortars_gpu!(alpha, alpha_tmp, cache.mortars.neighbor_ids)

    return nothing
end

function smooth_interfaces_gpu!(alpha, alpha_tmp, neighbor_ids)
    isempty(neighbor_ids) && return nothing

    smoothing_interfaces_kernel = @cuda launch=false smoothing_interfaces_kernel!(alpha, alpha_tmp, neighbor_ids)
    smoothing_interfaces_kernel(alpha, alpha_tmp, neighbor_ids;
                                kernel_configurator_1d(smoothing_interfaces_kernel, size(neighbor_ids, 2))...)

    return nothing
end

function smooth_mortars_gpu!(alpha, alpha_tmp, neighbor_ids)
    isempty(neighbor_ids) && return nothing

    smoothing_mortars_kernel = @cuda launch=false smoothing_mortars_kernel!(alpha, alpha_tmp, neighbor_ids)
    smoothing_mortars_kernel(alpha, alpha_tmp, neighbor_ids;
                             kernel_configurator_1d(smoothing_mortars_kernel, size(neighbor_ids, 2))...)

    return nothing
end

# Blending factor of an element from the energies of its modes: all modes, without the highest mode,
# and without the two highest modes (in each direction).
@inline function hennemann_gassner_alpha(total_energy, total_energy_clip1, total_energy_clip2, slope,
                                         threshold, alpha_min, alpha_max)
    # Share of the energy in the highest modes.
    energy_frac_1 = ifelse(iszero(total_energy), zero(total_energy),
                           (total_energy - total_energy_clip1) / total_energy)
    energy_frac_2 = ifelse(iszero(total_energy_clip1), zero(total_energy),
                           (total_energy_clip1 - total_energy_clip2) / total_energy_clip1)
    energy = max(energy_frac_1, energy_frac_2)

    alpha = 1 / (1 + exp(slope * (energy - threshold)))

    # Pure DG and pure FV if the value is close to them, then clip to the allowed maximum.
    alpha = ifelse(alpha < alpha_min, zero(alpha), alpha)
    alpha = ifelse(alpha > 1 - alpha_min, one(alpha), alpha)
    return min(alpha_max, alpha)
end

# Kernel for the raw Hennemann-Gassner indicator using shared memory.
# Shape: one thread per node, multiple elements per block.
function indicator_hennemann_gassner_kernel!(alpha, u, inverse_vandermonde, slope, threshold,
                                             alpha_min, alpha_max, equations::AbstractEquations{1},
                                             variable::Any, ::Val{N}, ::Val{E}) where {N, E}
    # N: nodes per element per direction, E: elements per block.
    RealT = eltype(alpha)

    shmem_value = CuStaticSharedArray(RealT, (N * E,)) # indicator variable at each node
    shmem_modal = CuStaticSharedArray(RealT, (N * E,)) # its Legendre modes

    i, e = threadIdx().x, threadIdx().y # node, element slot in the block
    k = min((blockIdx().x - 1) * E + e, size(u, 3)) # global element, extra slots repeat the last one

    # Number of node l in the block (in 1D, a line is an element slot).
    @inline node_x(l, line) = l + (line - 1) * N
    n = node_x(i, e) # own node

    # Evaluate the indicator variable once per node and share it within the element.
    u_node = get_node_vars_inbounds(u, equations, i, k)
    @inbounds shmem_value[n] = variable(u_node, equations)
    sync_threads()

    # Convert to modal representation: thread i computes mode i.
    row_i = SVector(ntuple(@inline(l -> @inbounds(inverse_vandermonde[i, l])), Val(N)))
    @inline value_at(l) = @inbounds shmem_value[node_x(l, e)]
    @inbounds shmem_modal[n] = unrolled_muladd(row_i, value_at, Val(N), zero(RealT))
    sync_threads()

    # One thread per element does the rest. These are the first E threads of the block, so that the
    # other warps skip the divisions and the exponential.
    element = (blockIdx().x - 1) * E + n
    if n <= E && element <= size(u, 3)
        @inline modal_at(l) = @inbounds shmem_modal[node_x(l, n)]

        # Energies without the two highest modes, without the highest mode, and of all modes.
        total_energy_clip2 = zero(RealT)
        for l in 1:(N - 2)
            total_energy_clip2 = muladd(modal_at(l), modal_at(l), total_energy_clip2)
        end
        total_energy_clip1 = muladd(modal_at(N - 1), modal_at(N - 1), total_energy_clip2)
        total_energy = muladd(modal_at(N), modal_at(N), total_energy_clip1)

        @inbounds alpha[element] = hennemann_gassner_alpha(total_energy, total_energy_clip1, total_energy_clip2,
                                                           slope, threshold, alpha_min, alpha_max)
    end

    return nothing
end

function indicator_hennemann_gassner_kernel!(alpha, u, inverse_vandermonde, slope, threshold,
                                             alpha_min, alpha_max, equations::AbstractEquations{2},
                                             variable::Any, ::Val{N}, ::Val{E}) where {N, E}
    # N: nodes per element per direction, E: elements per block.
    RealT = eltype(alpha)

    # Each step reads one buffer and writes the other one.
    shmem_a = CuStaticSharedArray(RealT, (N^2 * E,)) # indicator variable, in the end its Legendre modes
    shmem_b = CuStaticSharedArray(RealT, (N^2 * E,)) # converted in x-direction

    i, j, e = threadIdx().x, threadIdx().y, threadIdx().z # node (i, j), element slot in the block
    k = min((blockIdx().x - 1) * E + e, size(u, 4)) # global element, extra slots repeat the last one

    # Number of node (l, m) of an element slot in the block.
    @inline node(l, m, slot) = l + (m - 1) * N + (slot - 1) * N^2
    n = node(i, j, e) # own node

    # Evaluate the indicator variable once per node and share it within the element.
    u_node = get_node_vars_inbounds(u, equations, i, j, k)
    @inbounds shmem_a[n] = variable(u_node, equations)
    sync_threads()

    # Convert to modal representation, one direction after the other: thread (i, j) computes mode (i, j).
    row_i = SVector(ntuple(@inline(l -> @inbounds(inverse_vandermonde[i, l])), Val(N)))
    @inline a_x(l) = @inbounds shmem_a[node(l, j, e)]
    @inbounds shmem_b[n] = unrolled_muladd(row_i, a_x, Val(N), zero(RealT)) # x-direction
    sync_threads()

    row_j = SVector(ntuple(@inline(l -> @inbounds(inverse_vandermonde[j, l])), Val(N)))
    @inline b_y(l) = @inbounds shmem_b[node(i, l, e)]
    @inbounds shmem_a[n] = unrolled_muladd(row_j, b_y, Val(N), zero(RealT)) # y-direction
    sync_threads()

    # One thread per element does the rest. These are the first E threads of the block, so that the
    # other warps skip the divisions and the exponential.
    element = (blockIdx().x - 1) * E + n
    if n <= E && element <= size(u, 4)
        @inline modal_at(l, m) = @inbounds shmem_a[node(l, m, n)]

        # Add the energies of the modes whose highest index is M.
        @inline function add_energy(energy, M)
            for l in 1:M
                energy = muladd(modal_at(l, M), modal_at(l, M), energy)
            end
            for m in 1:(M - 1)
                energy = muladd(modal_at(M, m), modal_at(M, m), energy)
            end
            return energy
        end

        # Energies without the two highest modes, without the highest mode, and of all modes.
        total_energy_clip2 = zero(RealT)
        for M in 1:(N - 2)
            total_energy_clip2 = add_energy(total_energy_clip2, M)
        end
        total_energy_clip1 = add_energy(total_energy_clip2, N - 1)
        total_energy = add_energy(total_energy_clip1, N)

        @inbounds alpha[element] = hennemann_gassner_alpha(total_energy, total_energy_clip1, total_energy_clip2,
                                                           slope, threshold, alpha_min, alpha_max)
    end

    return nothing
end

function indicator_hennemann_gassner_kernel!(alpha, u, inverse_vandermonde, slope, threshold,
                                             alpha_min, alpha_max, equations::AbstractEquations{3},
                                             variable::Any, ::Val{N}, ::Val{E}) where {N, E}
    # N: nodes per element per direction, E: elements per block.
    RealT = eltype(alpha)

    # Each step reads one buffer and writes the other one.
    shmem_a = CuStaticSharedArray(RealT, (N^3 * E,)) # indicator variable, then converted in x and y
    shmem_b = CuStaticSharedArray(RealT, (N^3 * E,)) # converted in x, in the end the Legendre modes

    # Node (i, j, k) and element slot e in the block, the thread index z carries both k and e.
    i, j = threadIdx().x, threadIdx().y
    k = (threadIdx().z - 1) % N + 1
    e = (threadIdx().z - 1) ÷ N + 1
    element = min((blockIdx().x - 1) * E + e, size(u, 5)) # global element, extra slots repeat the last one

    # Number of node (l, m, o) of an element slot in the block.
    @inline node(l, m, o, slot) = l + (m - 1) * N + (o - 1) * N^2 + (slot - 1) * N^3
    n = node(i, j, k, e) # own node

    # Evaluate the indicator variable once per node and share it within the element.
    u_node = get_node_vars_inbounds(u, equations, i, j, k, element)
    @inbounds shmem_a[n] = variable(u_node, equations)
    sync_threads()

    # Convert to modal representation, one direction after the other: thread (i, j, k) computes
    # mode (i, j, k).
    row_i = SVector(ntuple(@inline(l -> @inbounds(inverse_vandermonde[i, l])), Val(N)))
    @inline a_x(l) = @inbounds shmem_a[node(l, j, k, e)]
    @inbounds shmem_b[n] = unrolled_muladd(row_i, a_x, Val(N), zero(RealT)) # x-direction
    sync_threads()

    row_j = SVector(ntuple(@inline(l -> @inbounds(inverse_vandermonde[j, l])), Val(N)))
    @inline b_y(l) = @inbounds shmem_b[node(i, l, k, e)]
    @inbounds shmem_a[n] = unrolled_muladd(row_j, b_y, Val(N), zero(RealT)) # y-direction
    sync_threads()

    row_k = SVector(ntuple(@inline(l -> @inbounds(inverse_vandermonde[k, l])), Val(N)))
    @inline a_z(l) = @inbounds shmem_a[node(i, j, l, e)]
    @inbounds shmem_b[n] = unrolled_muladd(row_k, a_z, Val(N), zero(RealT)) # z-direction
    sync_threads()

    # One thread per element does the rest. These are the first E threads of the block, so that the
    # other warps skip the divisions and the exponential.
    element = (blockIdx().x - 1) * E + n
    if n <= E && element <= size(u, 5)
        @inline modal_at(l, m, o) = @inbounds shmem_b[node(l, m, o, n)]

        # Add the energies of the modes whose highest index is M.
        @inline function add_energy(energy, M)
            for m in 1:M, l in 1:M
                energy = muladd(modal_at(l, m, M), modal_at(l, m, M), energy)
            end
            for o in 1:(M - 1), l in 1:M
                energy = muladd(modal_at(l, M, o), modal_at(l, M, o), energy)
            end
            for o in 1:(M - 1), m in 1:(M - 1)
                energy = muladd(modal_at(M, m, o), modal_at(M, m, o), energy)
            end
            return energy
        end

        # Energies without the two highest modes, without the highest mode, and of all modes.
        total_energy_clip2 = zero(RealT)
        for M in 1:(N - 2)
            total_energy_clip2 = add_energy(total_energy_clip2, M)
        end
        total_energy_clip1 = add_energy(total_energy_clip2, N - 1)
        total_energy = add_energy(total_energy_clip1, N)

        @inbounds alpha[element] = hennemann_gassner_alpha(total_energy, total_energy_clip1, total_energy_clip2,
                                                           slope, threshold, alpha_min, alpha_max)
    end

    return nothing
end

# Kernel for smoothing across interfaces.
function smoothing_interfaces_kernel!(alpha, alpha_tmp, neighbor_ids)
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if k <= size(neighbor_ids, 2)
        @inbounds left = ldg_nc(neighbor_ids, 1, k)
        @inbounds right = ldg_nc(neighbor_ids, 2, k)

        from_right = 0.5f0 * @inbounds(alpha_tmp[right])
        from_left = 0.5f0 * @inbounds(alpha_tmp[left])

        if from_right > @inbounds(alpha_tmp[left])
            @inbounds CUDA.@atomic alpha[left] = max(alpha[left], from_right)
        end
        if from_left > @inbounds(alpha_tmp[right])
            @inbounds CUDA.@atomic alpha[right] = max(alpha[right], from_left)
        end
    end

    return nothing
end

# Kernel for smoothing across L2 mortars.
function smoothing_mortars_kernel!(alpha, alpha_tmp, neighbor_ids)
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if k <= size(neighbor_ids, 2)
        n_small = size(neighbor_ids, 1) - 1
        @inbounds large = ldg_nc(neighbor_ids, n_small + 1, k)

        for s in 1:n_small
            @inbounds small = ldg_nc(neighbor_ids, s, k)

            @inbounds CUDA.@atomic alpha[small] = max(alpha[small], 0.5f0 * alpha_tmp[large])
            @inbounds CUDA.@atomic alpha[large] = max(alpha[large], 0.5f0 * alpha_tmp[small])
        end
    end

    return nothing
end
