# Hennemann-Gassner indicator: blending factor `alpha` of each element for shock capturing.

function calc_indicator_gpu!(indicator_hg::IndicatorHennemannGassner, u, mesh, equations,
                             dg::DGSEM, cache)
    (; alpha, alpha_tmp) = cache

    calc_raw_indicator_gpu!(alpha, alpha_tmp, indicator_hg, u, mesh, equations, dg, cache)
    if indicator_hg.alpha_smooth
        apply_smoothing_gpu!(mesh, alpha, alpha_tmp, dg, cache)
    end

    return alpha
end

function calc_raw_indicator_gpu!(alpha, alpha_tmp, indicator_hg, u, mesh::TreeMesh{NDIMS}, equations,
                                 dg::DGSEM, cache) where {NDIMS}
    (; alpha_max, alpha_min, variable) = indicator_hg
    (; inverse_vandermonde_legendre) = dg.basis
    RealT = eltype(alpha)
    N = nnodes(dg.basis) # nodes per element per direction

    # TODO: are there better values for Float32?
    threshold = 0.5f0 * 10^(convert(RealT, -1.8) * N^convert(RealT, 0.25))
    o_0001 = convert(RealT, 0.0001)
    slope = log((1 - o_0001) / o_0001) / threshold
    blending = (; threshold, slope, alpha_min = convert(RealT, alpha_min), alpha_max = convert(RealT, alpha_max))

    # Shape: threads (N, E, 1) in 1D, (N, N, E) in 2D and (N, N, N * E) in 3D.
    # Shared memory: two values per node.
    max_layout = NDIMS == 1 ? 1024 : (NDIMS == 2 ? 64 : fld(64, N))
    E = shmem_elements(N^NDIMS, 1, 2, RealT, max_layout, true) # elements per block

    # TODO: support any size of problem?
    if E !== nothing
        threads = NDIMS == 1 ? (N, E, 1) : (NDIMS == 2 ? (N, N, E) : (N, N, N * E))
        @cuda(threads=threads, blocks=cld(size(u, NDIMS+2), E), maxthreads=N^NDIMS*E,
              indicator_hennemann_gassner_kernel!(alpha, alpha_tmp, u, inverse_vandermonde_legendre, blending,
                                                  equations, variable, Val(N), Val(E)))
    elseif N^(NDIMS - 1) <= STATIC_MAX_THREADS_PER_BLOCK &&
           N^NDIMS * sizeof(RealT) <= STATIC_MAX_SHARED_MEMORY_PER_BLOCK
        @warn "One element with N = $N nodes per direction has too many nodes for a block; " *
              "using the indicator kernel with one thread per line." maxlog = 1

        @cuda(threads=N^(NDIMS-1), blocks=size(u, NDIMS+2), maxthreads=N^(NDIMS-1),
              indicator_hennemann_gassner_line_kernel!(alpha, alpha_tmp, u, inverse_vandermonde_legendre, blending,
                                                       equations, variable, Val(N)))
    else
        error("The Hennemann-Gassner indicator does not support N = $N nodes per direction in $(NDIMS)D.")
    end

    return nothing
end

function apply_smoothing_gpu!(mesh::TreeMesh{NDIMS}, alpha, alpha_tmp, dg::DGSEM, cache) where {NDIMS}
    # job for the interfaces
    neighbor_ids = cache.interfaces.neighbor_ids
    if !isempty(neighbor_ids)
        smoothing_kernel = @cuda launch=false smoothing_kernel!(alpha, alpha_tmp, neighbor_ids, Val(1))
        smoothing_kernel(alpha, alpha_tmp, neighbor_ids, Val(1);
                         kernel_configurator_1d(smoothing_kernel, size(neighbor_ids, 2))...)
    end

    # same job for the mortars (1D has none)
    if NDIMS > 1
        neighbor_ids = cache.mortars.neighbor_ids
        n_small = Val(NDIMS == 2 ? 2 : 4)
        if !isempty(neighbor_ids)
            smoothing_kernel = @cuda launch=false smoothing_kernel!(alpha, alpha_tmp, neighbor_ids, n_small)
            smoothing_kernel(alpha, alpha_tmp, neighbor_ids, n_small;
                             kernel_configurator_1d(smoothing_kernel, size(neighbor_ids, 2))...)
        end
    end

    return nothing
end

# Legendre mode `i` of a line with the nodal values `value_at(1), ..., value_at(N)`.
@inline function legendre_mode(value_at, inverse_vandermonde, i, ::Val{N}) where {N}
    row_i = SVector(ntuple(@inline(l -> @inbounds(inverse_vandermonde[i, l])), Val(N)))
    return unrolled_muladd(row_i, value_at, Val(N), zero(eltype(inverse_vandermonde)))
end

# Add the energy of a mode to `energies = (low, second, highest)`: modes whose highest 
# index in any direction is below N - 1, equal to N - 1, and equal to N.
@inline function add_mode_energy(energies, mode, highest_index, ::Val{N}) where {N}
    low, second, highest = energies
    if highest_index == N
        highest = muladd(mode, mode, highest)
    elseif highest_index == N - 1
        second = muladd(mode, mode, second)
    else
        low = muladd(mode, mode, low)
    end
    return (low, second, highest)
end

# Blending factor of an element from the energies of its modes.
@inline function hennemann_gassner_alpha(energies, blending)
    (; threshold, slope, alpha_min, alpha_max) = blending
    low, second, highest = energies

    # Share of the highest modes in the total energy, with and without the modes of index N.
    total_clip = low + second
    total = total_clip + highest
    share = max(ifelse(iszero(total), zero(total), highest / total),
                ifelse(iszero(total_clip), zero(total), second / total_clip))

    alpha = 1 / (1 + exp(-slope * (share - threshold)))

    # Pure DG and pure FV if the value is close to them, then clip to the allowed maximum.
    alpha = ifelse(alpha < alpha_min, zero(alpha), alpha)
    alpha = ifelse(alpha > 1 - alpha_min, one(alpha), alpha)
    return min(alpha_max, alpha)
end

# Atomic `alpha[element] = max(alpha[element], value)` for values >= 0. These have the same order as
# their bits read as integers, and the hardware has an atomic maximum only for integers.
@inline function atomic_max_nonnegative!(alpha::AbstractArray{RealT}, element, value::RealT) where {RealT}
    alpha_bits = reinterpret(Base.uinttype(RealT), alpha)
    value_bits = reinterpret(Base.uinttype(RealT), value)
    @inbounds CUDA.@atomic alpha_bits[element] = max(alpha_bits[element], value_bits)
    return nothing
end

# Kernels for computing the raw indicator in 1D.
# Shape: one thread per node, E elements per block, N nodes per element per direction.
function indicator_hennemann_gassner_kernel!(alpha, alpha_tmp, u, inverse_vandermonde, blending,
                                             equations::AbstractEquations{1}, variable::Any,
                                             ::Val{N}, ::Val{E}) where {N, E}
    RealT = eltype(alpha)
    shmem_a = CuStaticSharedArray(RealT, (N * E,)) # nodal values
    shmem_b = CuStaticSharedArray(RealT, (N * E,)) # modes

    # Node i of element slot e; the last block repeats the last element in its extra slots.
    i, e = threadIdx().x, threadIdx().y
    element = min((blockIdx().x - 1) * E + e, size(u, 3))

    @inline node(l, slot) = l + (slot - 1) * N # number of a node in the block
    n = node(i, e) # own node

    u_node = get_node_vars_inbounds(u, equations, i, element)
    @inbounds shmem_a[n] = variable(u_node, equations)
    sync_threads()

    @inline a_x(l) = @inbounds shmem_a[node(l, e)]
    @inbounds shmem_b[n] = legendre_mode(a_x, inverse_vandermonde, i, Val(N))
    sync_threads()

    element = (blockIdx().x - 1) * E + n
    if n <= E && element <= size(u, 3)
        energies = (zero(RealT), zero(RealT), zero(RealT))
        for l in 1:N
            mode = @inbounds shmem_b[node(l, n)]
            energies = add_mode_energy(energies, mode, l, Val(N))
        end

        alpha_element = hennemann_gassner_alpha(energies, blending)
        @inbounds alpha[element] = alpha_element
        @inbounds alpha_tmp[element] = alpha_element
    end

    return nothing
end

# Kernels for computing the raw indicator in 2D.
# Shape: one thread per node, E elements per block, N nodes per element per direction.
function indicator_hennemann_gassner_kernel!(alpha, alpha_tmp, u, inverse_vandermonde, blending,
                                             equations::AbstractEquations{2}, variable::Any,
                                             ::Val{N}, ::Val{E}) where {N, E}
    RealT = eltype(alpha)
    shmem_a = CuStaticSharedArray(RealT, (N^2 * E,)) # nodal values, in the end the modes
    shmem_b = CuStaticSharedArray(RealT, (N^2 * E,)) # converted in x

    # Node (i, j) of element slot e; the last block repeats the last element in its extra slots.
    i, j, e = threadIdx().x, threadIdx().y, threadIdx().z
    element = min((blockIdx().x - 1) * E + e, size(u, 4))

    @inline node(l, m, slot) = l + (m - 1) * N + (slot - 1) * N^2 # number of a node in the block
    n = node(i, j, e) # own node

    u_node = get_node_vars_inbounds(u, equations, i, j, element)
    @inbounds shmem_a[n] = variable(u_node, equations)
    sync_threads()

    @inline a_x(l) = @inbounds shmem_a[node(l, j, e)]
    @inbounds shmem_b[n] = legendre_mode(a_x, inverse_vandermonde, i, Val(N))
    sync_threads()

    @inline b_y(l) = @inbounds shmem_b[node(i, l, e)]
    @inbounds shmem_a[n] = legendre_mode(b_y, inverse_vandermonde, j, Val(N))
    sync_threads()

    element = (blockIdx().x - 1) * E + n
    if n <= E && element <= size(u, 4)
        energies = (zero(RealT), zero(RealT), zero(RealT))
        for m in 1:N, l in 1:N
            mode = @inbounds shmem_a[node(l, m, n)]
            energies = add_mode_energy(energies, mode, max(l, m), Val(N))
        end

        alpha_element = hennemann_gassner_alpha(energies, blending)
        @inbounds alpha[element] = alpha_element
        @inbounds alpha_tmp[element] = alpha_element
    end

    return nothing
end

# Kernels for computing the raw indicator in 3D.
# Shape: one thread per node, E elements per block, N nodes per element per direction.
function indicator_hennemann_gassner_kernel!(alpha, alpha_tmp, u, inverse_vandermonde, blending,
                                             equations::AbstractEquations{3}, variable::Any,
                                             ::Val{N}, ::Val{E}) where {N, E}
    RealT = eltype(alpha)
    shmem_a = CuStaticSharedArray(RealT, (N^3 * E,)) # nodal values, then converted in x and y
    shmem_b = CuStaticSharedArray(RealT, (N^3 * E,)) # converted in x, in the end the modes

    # Node (i, j, k) of element slot e, the thread index z carries both k and e; the last block 
    # repeats the last element in its extra slots.
    i, j = threadIdx().x, threadIdx().y
    k = (threadIdx().z - 1) % N + 1
    e = (threadIdx().z - 1) ÷ N + 1
    element = min((blockIdx().x - 1) * E + e, size(u, 5))

    # Number of a node in the block.
    @inline node(l, m, o, slot) = l + (m - 1) * N + (o - 1) * N^2 + (slot - 1) * N^3
    n = node(i, j, k, e) # own node

    u_node = get_node_vars_inbounds(u, equations, i, j, k, element)
    @inbounds shmem_a[n] = variable(u_node, equations)
    sync_threads()

    @inline a_x(l) = @inbounds shmem_a[node(l, j, k, e)]
    @inbounds shmem_b[n] = legendre_mode(a_x, inverse_vandermonde, i, Val(N))
    sync_threads()

    @inline b_y(l) = @inbounds shmem_b[node(i, l, k, e)]
    @inbounds shmem_a[n] = legendre_mode(b_y, inverse_vandermonde, j, Val(N))
    sync_threads()

    @inline a_z(l) = @inbounds shmem_a[node(i, j, l, e)]
    @inbounds shmem_b[n] = legendre_mode(a_z, inverse_vandermonde, k, Val(N))
    sync_threads()

    element = (blockIdx().x - 1) * E + n
    if n <= E && element <= size(u, 5)
        energies = (zero(RealT), zero(RealT), zero(RealT))
        for o in 1:N, m in 1:N, l in 1:N
            mode = @inbounds shmem_b[node(l, m, o, n)]
            energies = add_mode_energy(energies, mode, max(l, m, o), Val(N))
        end

        alpha_element = hennemann_gassner_alpha(energies, blending)
        @inbounds alpha[element] = alpha_element
        @inbounds alpha_tmp[element] = alpha_element
    end

    return nothing
end

# Fallback for any dimension if one element has too many nodes for the kernels above.
# Shape: one thread per line of nodes, one element per block. Same steps with one shared array.
function indicator_hennemann_gassner_line_kernel!(alpha, alpha_tmp, u, inverse_vandermonde, blending,
                                                  equations::AbstractEquations{NDIMS}, variable::Any,
                                                  ::Val{N}) where {NDIMS, N}
    RealT = eltype(alpha)
    shmem = CuStaticSharedArray(RealT, ntuple(_ -> N, Val(NDIMS))) # nodal values, in the end the modes

    line, element = threadIdx().x, blockIdx().x

    # Number of node l of the own line. The stride between its nodes is 1 in x, N in y, and N^2 in z.
    @inline node(l, stride) = 1 + (line - 1) % stride + (l - 1) * stride + (line - 1) ÷ stride * (N * stride)

    for l in 1:N
        n = node(l, 1)
        first_var = ((element - 1) * N^NDIMS + n - 1) * nvariables(equations)
        u_node = SVector(ntuple(@inline(v -> @inbounds(u[first_var + v])), Val(nvariables(equations))))
        @inbounds shmem[n] = variable(u_node, equations)
    end
    sync_threads()

    # Each thread loads its line first, so that it can write the modes to the same place.
    for dim in 1:NDIMS
        stride = dim == 1 ? 1 : (dim == 2 ? N : N^2)
        values = SVector(ntuple(@inline(l -> @inbounds(shmem[node(l, stride)])), Val(N)))
        for i in 1:N
            @inline row_i(l) = @inbounds inverse_vandermonde[i, l]
            @inbounds shmem[node(i, stride)] = unrolled_muladd(values, row_i, Val(N), zero(RealT))
        end
        sync_threads()
    end

    if line == 1
        energies = (zero(RealT), zero(RealT), zero(RealT))
        for n in 1:(N ^ NDIMS)
            # Highest index of the mode in any direction.
            highest_index, rest = 1, n - 1
            for _ in 1:NDIMS
                highest_index = max(highest_index, rest % N + 1)
                rest = rest ÷ N
            end

            mode = @inbounds shmem[n]
            energies = add_mode_energy(energies, mode, highest_index, Val(N))
        end

        alpha_element = hennemann_gassner_alpha(energies, blending)
        @inbounds alpha[element] = alpha_element
        @inbounds alpha_tmp[element] = alpha_element
    end

    return nothing
end

# Kernel for the smoothing across interfaces and L2 mortars.
# Shape: one thread per interface or mortar.
function smoothing_kernel!(alpha, alpha_tmp, neighbor_ids, ::Val{NSMALL}) where {NSMALL}
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if k <= size(neighbor_ids, 2)
        large = @inbounds ldg_nc(neighbor_ids, NSMALL + 1, k)
        alpha_large = @inbounds alpha_tmp[large]
        max_alpha_small = zero(alpha_large)

        # Several threads can write to the same element, so the writes are atomic. 
        # Most of them would not change anything and are skipped.
        for s in 1:NSMALL
            small = @inbounds ldg_nc(neighbor_ids, s, k)
            alpha_small = @inbounds alpha_tmp[small]
            max_alpha_small = max(max_alpha_small, alpha_small)

            if 0.5f0 * alpha_large > alpha_small
                atomic_max_nonnegative!(alpha, small, 0.5f0 * alpha_large)
            end
        end

        if 0.5f0 * max_alpha_small > alpha_large
            atomic_max_nonnegative!(alpha, large, 0.5f0 * max_alpha_small)
        end
    end

    return nothing
end
