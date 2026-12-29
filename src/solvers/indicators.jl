# Part of the indicator functions for degraded `DG` type.
# Note that maybe we should consider optimizing these original CPU code to
# get it better run on GPU.

# Compute the raw indicator values on the host (2D and 3D). The smoothing step from Trixi.jl is
# applied on the GPU afterwards, see `calc_indicator_gpu!` and `apply_smoothing_gpu!`.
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
function calc_raw_indicator_gpu!(alpha, indicator_hg, u, mesh::TreeMesh{1}, equations, 
                                 dg::DGSEM, cache)
    (; alpha_max, alpha_min, variable) = indicator_hg
    (; inverse_vandermonde_legendre_gpu) = dg.basis
    RealT = eltype(alpha)

    # TODO: Are there better values for Float32?
    threshold = 0.5f0 * 10^(convert(RealT, -1.8) * nnodes(dg)^convert(RealT, 0.25))
    o_0001 = convert(RealT, 0.0001)
    parameter_s = log((1 - o_0001) / o_0001)

    # 1D shape: threads (N, E, 1). Shared memory per node: the indicator variable and its mode,
    # so one element always fits into a block.
    N = nnodes(dg.basis) # nodes per element per direction
    E = shmem_elements(N, 1, 2, RealT, 1024, true) # elements per block

    @cuda(threads=(N, E, 1), blocks=cld(size(u, 3), E), maxthreads=N*E,
          indicator_hennemann_gassner_kernel!(alpha, u, inverse_vandermonde_legendre_gpu,
                                              -parameter_s / threshold, threshold,
                                              convert(RealT, alpha_min), convert(RealT, alpha_max),
                                              equations, variable, Val(N), Val(E)))

    return nothing
end

function calc_raw_indicator_gpu!(alpha, indicator_hg, u, mesh::Union{TreeMesh{2}, TreeMesh{3}}, equations,
                                 dg::DGSEM, cache)
    # TODO: The indicator values are computed on the host, so `u` is copied to the host
    # (with a new allocation) on every RHS call. Compute them on the GPU instead, as in 1D.
    copyto!(alpha, indicator_hg(Array(u), mesh, equations, dg, cache))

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

        # Share of the energy in the highest modes.
        energy_frac_1 = ifelse(iszero(total_energy), zero(RealT),
                               (total_energy - total_energy_clip1) / total_energy)
        energy_frac_2 = ifelse(iszero(total_energy_clip1), zero(RealT),
                               (total_energy_clip1 - total_energy_clip2) / total_energy_clip1)
        energy = max(energy_frac_1, energy_frac_2)

        alpha_element = 1 / (1 + exp(slope * (energy - threshold)))

        # Pure DG and pure FV if the value is close to them, then clip to the allowed maximum.
        alpha_element = ifelse(alpha_element < alpha_min, zero(RealT), alpha_element)
        alpha_element = ifelse(alpha_element > 1 - alpha_min, one(RealT), alpha_element)
        @inbounds alpha[element] = min(alpha_max, alpha_element)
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
