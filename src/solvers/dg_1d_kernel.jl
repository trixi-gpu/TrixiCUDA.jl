# GPU kernels related to a DG semidiscretization in 1D.

# TODO: We choose to enable the read-only L1/TEX cache path for some data below but some 
# of them are fetched and read by each thread only once, the performance gain is not 
# significant, consider enabling data persistence in L2 cache might be a better option for 
# future optimization.

# Kernel for calculating fluxes along normal direction
function flux_kernel!(flux_arr, u, equations::AbstractEquations{1}, flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(u, 2) && k <= size(u, 3))
        u_node = get_node_vars(u, equations, j, k)
        flux_node = flux(u_node, 1, equations)

        for ii in axes(u, 1)
            @inbounds flux_arr[ii, j, k] = flux_node[ii]
        end
    end

    return nothing
end

# Kernel for calculating weak form
function weak_form_kernel!(du, derivative_hat, flux_arr)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2) && k <= size(du, 3))
        @inbounds du[i, j, k] = zero(eltype(du)) # initialize `du` with zeros 
        for ii in axes(du, 2)
            @inbounds du[i, j, k] += derivative_hat[j, ii] * flux_arr[i, ii, k]
        end
    end

    return nothing
end

# Kernel for calculating volume integrals with weak form using shared memory.
# Shape: one thread per node, multiple elements per block.
function volume_integral_weak_form_kernel!(du, u, derivative_hat,
                                           equations::AbstractEquations{1}, flux::Any,
                                           ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffer has a compile-time size.

    # Variable index last: neighbouring threads access neighbouring doubles,
    # so no bank conflicts arise from the number of variables.
    shmem_flux = CuStaticSharedArray(eltype(du), (N, E, nvariables(equations)))

    i, e = threadIdx().x, threadIdx().y # node i, element slot in the block
    k = (blockIdx().x - 1) * E + e # global element
    active = k <= size(du, 3) # the last block may be partially filled

    # Load early so that its latency overlaps the flux work.
    dhat_i = SVector(ntuple(@inline(l -> @inbounds(derivative_hat[i, l])), Val(N)))

    # Evaluate the flux once per node and share it within the element. Slots past the last
    # element repeat the last element: all threads take part, only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, min(k, size(du, 3)))
    flux_node1 = flux(u_node, 1, equations)
    for v in Base.OneTo(nvariables(equations))
        @inbounds shmem_flux[i, e, v] = flux_node1[v]
    end
    sync_threads()

    # Apply the derivative matrix to the shared fluxes of the element.
    @inline flux1_l(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_flux[l, e, v])),
                                        Val(nvariables(equations))))
    du_node = unrolled_muladd(dhat_i, flux1_l, Val(N)) # x-direction

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, k] = du_node[v]
        end
    end

    return nothing
end

# Kernel for flux-differencing volume integrals
function volume_flux_integral_fused_kernel!(du, u, derivative_split,
                                            equations::AbstractEquations{1},
                                            volume_flux::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2) * size(du, 3)
        j = rem(idx - 1, size(du, 2)) + 1  # node, changes fastest
        k = div(idx - 1, size(du, 2)) + 1  # element

        u_node = get_node_vars(u, equations, j, k)
        du_node = zero(u_node) # initialize with zeros

        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, k)
            volume_flux_node = volume_flux(u_node, u_node1, 1, equations)
            @inbounds du_node += derivative_split[j, ii] * (1 - isequal(j, ii)) * # set diagonal elements to zeros
                                 volume_flux_node
        end

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for nonconservative flux-differencing volume integrals
function volume_flux_integral_fused_kernel!(du, u, derivative_split,
                                            equations::AbstractEquations{1},
                                            symmetric_flux::Any, nonconservative_flux::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2) * size(du, 3)
        j = rem(idx - 1, size(du, 2)) + 1 # node
        k = div(idx - 1, size(du, 2)) + 1 # element

        u_node = get_node_vars(u, equations, j, k)
        du_node = zero(u_node) # initialize with zeros

        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, k)

            symmetric_flux_node = symmetric_flux(u_node, u_node1, 1, equations) *
                                  derivative_split[j, ii] * (1 - isequal(j, ii)) # set diagonal elements to zeros
            noncons_flux_node = nonconservative_flux(u_node, u_node1, 1, equations)

            @inbounds du_node += symmetric_flux_node +
                                 0.5f0 * derivative_split[j, ii] * noncons_flux_node
        end

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j, k] = du_node[ii]
        end
    end

    return nothing
end

# Thread i of element slot e takes the pairs (i, i + s) (mod N), s = 1, ..., (N - 1) ÷ 2: it adds
# each flux to its own sum and sends it to node l = i + s, in slot s. For even N, the N/2 pairs
# (a, a + N/2) per element remain: they are numbered across all E elements, and thread t of the
# block takes pair t and sends the flux to both nodes, in slot N/2.
@inline function volume_flux_pairs_packed!(send_at!, u_at, derivative_split, u_i, i, e, equations,
                                           volume_flux::Any, ::Val{N}, ::Val{E}, acc) where {N, E}
    for s in 1:((N - 1) ÷ 2)
        l = i + s > N ? i + s - N : i + s # partner node

        # The thread's own state always comes first, so that the compiler can reuse calculations
        # on `u_i` for all pairs. Two-point volume fluxes are symmetric, so the order of the
        # states only affects rounding.
        flux_pair = volume_flux(u_i, u_at(l, e), 1, equations)

        send_at!(l, e, s, flux_pair) # node l receives it in slot s
        d_il = @inbounds derivative_split[i, l]
        acc = muladd.(d_il, flux_pair, acc)
    end

    if iseven(N)
        t = i + (e - 1) * N # thread number in the block, consecutive within a warp
        if t <= E * (N ÷ 2)
            e_pair = (t - 1) ÷ (N ÷ 2) + 1 # element slot of pair t
            a = (t - 1) % (N ÷ 2) + 1 # its nodes are a and a + N/2
            flux_pair = volume_flux(u_at(a, e_pair), u_at(a + N ÷ 2, e_pair), 1, equations)
            send_at!(a, e_pair, N ÷ 2, flux_pair)
            send_at!(a + N ÷ 2, e_pair, N ÷ 2, flux_pair)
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

# Kernel for flux-differencing volume integrals using shared memory.
# Shape: one thread per node, multiple elements per block.
function volume_integral_flux_differencing_kernel!(du, u, derivative_split,
                                                   equations::AbstractEquations{1}, volume_flux::Any,
                                                   ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffers have compile-time sizes.
    RealT = eltype(du)

    # Thread slot (node, element slot) first and variable index last: neighbouring threads access
    # neighbouring values.
    shmem_u = CuStaticSharedArray(RealT, (N, E, nvariables(equations)))           # [node, element slot, var]
    shmem_recv = CuStaticSharedArray(RealT, (N, E, N ÷ 2, nvariables(equations))) # [node, element slot, receive slot, var]

    i, e = threadIdx().x, threadIdx().y # node i, element slot in the block
    k = (blockIdx().x - 1) * E + e # global element
    active = k <= size(du, 3) # the last block may be partially filled

    # Slots past the last element repeat the last element: all threads take part in every phase,
    # and only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, min(k, size(du, 3)))
    for v in Base.OneTo(nvariables(equations))
        @inbounds shmem_u[i, e, v] = u_node[v]
    end
    sync_threads()

    # Access to the shared buffers: any node l of any element slot of the block
    @inline u_at(l, e_l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[l, e_l, v])),
                                          Val(nvariables(equations))))
    @inline function send_at!(l, e_l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[l, e_l, s, v] = flux[v]
        end
    end
    @inline received(s) = SVector(ntuple(@inline(v -> @inbounds(shmem_recv[i, e, s, v])),
                                         Val(nvariables(equations))))

    # Compute the pairs: own pairs are summed here, everything else goes to the receive slots.
    du_node = volume_flux_pairs_packed!(send_at!, u_at, derivative_split, u_node, i, e, equations,
                                        volume_flux, Val(N), Val(E), zero(u_node))
    sync_threads()

    # Add the received fluxes.
    du_node = add_received_fluxes_line(du_node, received, derivative_split, i, Val(N))

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, k] = du_node[v]
        end
    end

    return nothing
end

# Kernel for nonconservative flux-differencing volume integrals using shared memory.
# Shape: one thread per node, multiple elements per block.
function volume_integral_flux_differencing_kernel!(du, u, derivative_split,
                                                   equations::AbstractEquations{1},
                                                   symmetric_flux::Any, nonconservative_flux::Any,
                                                   ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffers have compile-time sizes.
    RealT = eltype(du)

    # Thread slot (node, element slot) first and variable index last: neighbouring threads access
    # neighbouring values.
    shmem_u = CuStaticSharedArray(RealT, (N, E, nvariables(equations)))           # [node, element slot, var]
    shmem_recv = CuStaticSharedArray(RealT, (N, E, N ÷ 2, nvariables(equations))) # [node, element slot, receive slot, var]

    i, e = threadIdx().x, threadIdx().y # node i, element slot in the block
    k = (blockIdx().x - 1) * E + e # global element
    active = k <= size(du, 3) # the last block may be partially filled

    # Row i of `derivative_split` for the nonconservative sum (all source nodes in order)
    dsplit_i = SVector(ntuple(@inline(l -> @inbounds(derivative_split[i, l])), Val(N)))

    # Slots past the last element repeat the last element: all threads take part in every phase,
    # and only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, min(k, size(du, 3)))
    for v in Base.OneTo(nvariables(equations))
        @inbounds shmem_u[i, e, v] = u_node[v]
    end
    sync_threads()

    # Access to the shared buffers: any node l of any element slot of the block
    @inline u_at(l, e_l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[l, e_l, v])),
                                          Val(nvariables(equations))))
    @inline function send_at!(l, e_l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[l, e_l, s, v] = flux[v]
        end
    end
    @inline received(s) = SVector(ntuple(@inline(v -> @inbounds(shmem_recv[i, e, s, v])),
                                         Val(nvariables(equations))))

    # Symmetric part, compute the pairs: own pairs are summed here, everything else goes to the
    # receive slots.
    du_node = volume_flux_pairs_packed!(send_at!, u_at, derivative_split, u_node, i, e, equations,
                                        symmetric_flux, Val(N), Val(E), zero(u_node))
    sync_threads()

    # Symmetric part, add the received fluxes.
    du_node = add_received_fluxes_line(du_node, received, derivative_split, i, Val(N))

    # Nonconservative part: all source nodes l = 1, ..., N, including l = i, added to the same
    # fused multiply-add chain with half the coefficients.
    @inline noncons_flux_l(l) = nonconservative_flux(u_node, u_at(l, e), 1, equations)
    du_node = unrolled_muladd(0.5f0 .* dsplit_i, noncons_flux_l, Val(N), du_node)

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, k] = du_node[v]
        end
    end

    return nothing
end

# Kernel for DG-FV volume integrals
function volume_flux_integral_dgfv_fused_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                                 equations::AbstractEquations{1},
                                                 volume_flux_dg::Any, volume_flux_fv::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2) * size(du, 3)
        j = rem(idx - 1, size(du, 2)) + 1 # node
        k = div(idx - 1, size(du, 2)) + 1 # element

        @inbounds alpha_element = alpha[k]
        dg_only = isapprox(alpha_element, 0, atol = atol)

        u_node = get_node_vars(u, equations, j, k)
        du_node = zero(u_node) # initialize with zeros

        # DG part
        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, k)
            volume_flux_node = volume_flux_dg(u_node, u_node1, 1, equations)

            @inbounds du_node += derivative_split[j, ii] *
                                 (1 - isequal(j, ii)) * # set diagonal elements to zeros
                                 volume_flux_node * dg_only +
                                 (1 - alpha_element) * derivative_split[j, ii] *
                                 (1 - isequal(j, ii)) * # set diagonal elements to zeros
                                 volume_flux_node * (1 - dg_only)
        end

        # FV part
        fstar1_L_node = zero(u_node)
        fstar1_R_node = zero(u_node)
        if j < size(du, 2)
            u_rr = get_node_vars(u, equations, j + 1, k)
            fstar1_L_node = volume_flux_fv(u_node, u_rr, 1, equations) * (1 - dg_only)
        end
        if j > 1
            u_ll = get_node_vars(u, equations, j - 1, k)
            fstar1_R_node = volume_flux_fv(u_ll, u_node, 1, equations) * (1 - dg_only)
        end

        @inbounds du_node += alpha_element * inverse_weights[j] *
                             (fstar1_L_node - fstar1_R_node) * (1 - dg_only)

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for DG-FV volume integrals using shared memory
function volume_flux_integral_dgfv_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                           equations::AbstractEquations{1},
                                           volume_flux_dg::Any, volume_flux_fv::Any)
    # Set tile width
    tile_width = size(du, 2)
    offset = 0 # offset bytes for shared memory

    # Allocate dynamic shared memory
    shmem_split = CuDynamicSharedArray(eltype(du), (tile_width, tile_width))
    offset += sizeof(eltype(du)) * tile_width^2
    shmem_fstar1 = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width + 1), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * (tile_width + 1)
    shmem_value = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width), offset)

    # Get thread and block indices only we need to save registers
    ty = threadIdx().y
    k = blockIdx().x

    # Load global `derivative_split` into shared memory
    for ty2 in axes(du, 2)
        # Transposed load
        @inbounds shmem_split[ty2, ty] = derivative_split[ty, ty2]
    end

    # Get variables for computation
    @inbounds alpha_element = alpha[k]
    dg_only = isapprox(alpha_element, 0, atol = atol)

    # Compute FV volume fluxes
    u_node = get_node_vars(u, equations, ty, k)
    if ty + 1 <= tile_width
        flux_fv_node = volume_flux_fv(u_node,
                                      get_node_vars(u, equations, ty + 1, k),
                                      1, equations)
    end

    # Initialize the values
    for tx in axes(du, 1)
        @inbounds begin
            # Initialize `du` with zeros
            shmem_value[tx, ty] = zero(eltype(du))
            # Initialize `fstar` side columns with zeros 
            shmem_fstar1[tx, 1] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1] = zero(eltype(du))
        end

        if ty + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds shmem_fstar1[tx, ty + 1] = flux_fv_node[tx] * (1 - dg_only)
        end
    end

    sync_threads()

    # Contribute FV to the volume integrals
    for tx in axes(du, 1)
        @inbounds shmem_value[tx, ty] += alpha_element * inverse_weights[ty] *
                                         (shmem_fstar1[tx, ty + 1] - shmem_fstar1[tx, ty]) * (1 - dg_only)
    end

    # Compute DG volume fluxes
    for thread in 1:tile_width
        volume_flux_node = volume_flux_dg(u_node,
                                          get_node_vars(u, equations, thread, k),
                                          1, equations)

        # Contribute DG to the volume integrals
        for tx in axes(du, 1)
            @inbounds shmem_value[tx, ty] += shmem_split[thread, ty] *
                                             (1 - isequal(ty, thread)) * # set diagonal elements to zeros
                                             volume_flux_node[tx] * dg_only +
                                             (1 - alpha_element) * shmem_split[thread, ty] *
                                             (1 - isequal(ty, thread)) * # set diagonal elements to zeros
                                             volume_flux_node[tx] * (1 - dg_only)
        end
    end

    # Finalize the values
    for tx in axes(du, 1)
        @inbounds du[tx, ty, k] = shmem_value[tx, ty]
    end

    return nothing
end

# Kernel for nonconservative DG-FV volume integrals
function volume_flux_integral_dgfv_fused_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                                 equations::AbstractEquations{1},
                                                 volume_flux_dg::Any, noncons_flux_dg::Any,
                                                 volume_flux_fv::Any, noncons_flux_fv::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2) * size(du, 3)
        j = rem(idx - 1, size(du, 2)) + 1 # node
        k = div(idx - 1, size(du, 2)) + 1 # element

        @inbounds alpha_element = alpha[k]
        dg_only = isapprox(alpha_element, 0, atol = atol)

        u_node = get_node_vars(u, equations, j, k)
        du_node = zero(u_node) # initialize with zeros

        # DG part
        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, k)

            volume_flux_node = volume_flux_dg(u_node, u_node1, 1, equations) *
                               derivative_split[j, ii] * (1 - isequal(j, ii)) # set diagonal elements to zeros
            noncons_flux_node = noncons_flux_dg(u_node, u_node1, 1, equations)

            @inbounds du_node += (volume_flux_node +
                                  0.5f0 * derivative_split[j, ii] * noncons_flux_node) * dg_only +
                                 ((1 - alpha_element) * volume_flux_node +
                                  0.5f0 * (1 - alpha_element) *
                                  derivative_split[j, ii] * noncons_flux_node) * (1 - dg_only)
        end

        # FV part: fluxes at the subcell interfaces j + 1 (right) and j (left), zero at element edges
        fstar1_L_node = zero(u_node)
        fstar1_R_node = zero(u_node)
        if j < size(du, 2)
            u_rr = get_node_vars(u, equations, j + 1, k)
            f1_node = volume_flux_fv(u_node, u_rr, 1, equations)
            f1_L_node = noncons_flux_fv(u_node, u_rr, 1, equations)
            fstar1_L_node = (f1_node + 0.5f0 * f1_L_node) * (1 - dg_only)
        end
        if j > 1
            u_ll = get_node_vars(u, equations, j - 1, k)
            f1_node = volume_flux_fv(u_ll, u_node, 1, equations)
            f1_R_node = noncons_flux_fv(u_node, u_ll, 1, equations)
            fstar1_R_node = (f1_node + 0.5f0 * f1_R_node) * (1 - dg_only)
        end

        @inbounds du_node += alpha_element * inverse_weights[j] *
                             (fstar1_L_node - fstar1_R_node) * (1 - dg_only)

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for nonconservative DG-FV volume integrals using shared memory
function volume_flux_integral_dgfv_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                           equations::AbstractEquations{1},
                                           volume_flux_dg::Any, noncons_flux_dg::Any,
                                           volume_flux_fv::Any, noncons_flux_fv::Any)
    # Set tile width
    tile_width = size(du, 2)
    offset = 0 # offset bytes for shared memory

    # Allocate dynamic shared memory
    shmem_split = CuDynamicSharedArray(eltype(du), (tile_width, tile_width))
    offset += sizeof(eltype(du)) * tile_width^2
    shmem_fstar1 = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width + 1, 2), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * (tile_width + 1) * 2
    shmem_value = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width), offset)

    # Get thread and block indices only we need to save registers
    ty = threadIdx().y
    k = blockIdx().x

    # Load global `derivative_split` into shared memory
    for ty2 in axes(du, 2)
        # Transposed load
        @inbounds shmem_split[ty2, ty] = derivative_split[ty, ty2]
    end

    # Get variables for computation
    @inbounds alpha_element = alpha[k]
    dg_only = isapprox(alpha_element, 0, atol = atol)

    # Compute FV volume fluxes
    u_node = get_node_vars(u, equations, ty, k)
    if ty + 1 <= tile_width
        f1_node = volume_flux_fv(u_node,
                                 get_node_vars(u, equations, ty + 1, k),
                                 1, equations)
        f1_L_node = noncons_flux_fv(u_node,
                                    get_node_vars(u, equations, ty + 1, k),
                                    1, equations)
        f1_R_node = noncons_flux_fv(get_node_vars(u, equations, ty + 1, k),
                                    u_node,
                                    1, equations)
    end

    # Initialize the values
    for tx in axes(du, 1)
        @inbounds begin
            # Initialize `du` with zeros
            shmem_value[tx, ty] = zero(eltype(du))

            # TODO: Remove shared memory for `fstar` and use local memory

            # Initialize `fstar` side columns with zeros (1: left)
            shmem_fstar1[tx, 1, 1] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, 1] = zero(eltype(du))

            # Initialize `fstar` side columns with zeros (2: right)
            shmem_fstar1[tx, 1, 2] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, 2] = zero(eltype(du))
        end

        if ty + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds begin
                shmem_fstar1[tx, ty + 1, 1] = (f1_node[tx] + 0.5f0 * f1_L_node[tx]) * (1 - dg_only)
                shmem_fstar1[tx, ty + 1, 2] = (f1_node[tx] + 0.5f0 * f1_R_node[tx]) * (1 - dg_only)
            end
        end
    end

    sync_threads()

    # Contribute FV to the volume integrals
    for tx in axes(du, 1)
        @inbounds shmem_value[tx, ty] += alpha_element * inverse_weights[ty] *
                                         (shmem_fstar1[tx, ty + 1, 1] - shmem_fstar1[tx, ty, 2]) * (1 - dg_only)
    end

    # Compute DG volume fluxes
    for thread in 1:tile_width
        volume_flux_node = volume_flux_dg(u_node,
                                          get_node_vars(u, equations, thread, k),
                                          1, equations)
        noncons_flux_node = noncons_flux_dg(u_node,
                                            get_node_vars(u, equations, thread, k),
                                            1, equations)

        # Contribute DG to the volume integrals
        for tx in axes(du, 1)
            @inbounds shmem_value[tx, ty] += (volume_flux_node[tx] * shmem_split[thread, ty] *
                                              (1 - isequal(ty, thread)) + # set diagonal elements to zeros
                                              0.5f0 *
                                              shmem_split[thread, ty] * noncons_flux_node[tx]) * dg_only +
                                             ((1 - alpha_element) * volume_flux_node[tx] * shmem_split[thread, ty] *
                                              (1 - isequal(ty, thread)) + # set diagonal elements to zeros
                                              0.5f0 * (1 - alpha_element) *
                                              shmem_split[thread, ty] * noncons_flux_node[tx]) * (1 - dg_only)
        end
    end

    # Finalize the values
    for tx in axes(du, 1)
        @inbounds du[tx, ty, k] = shmem_value[tx, ty]
    end

    return nothing
end

# Kernel for prolonging two interfaces
function prolong_interfaces_kernel!(interfaces_u, u, neighbor_ids)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(interfaces_u, 2) && k <= size(interfaces_u, 3))
        @inbounds begin
            left_element = ldg_nc(neighbor_ids, 1, k)
            right_element = ldg_nc(neighbor_ids, 2, k)

            interfaces_u[1, j, k] = u[j, size(u, 2), left_element]
            interfaces_u[2, j, k] = u[j, 1, right_element]
        end
    end

    return nothing
end

# Kernel for calculating surface fluxes 
function surface_flux_kernel!(surface_flux_arr, interfaces_u, equations::AbstractEquations{1},
                              surface_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if (j <= size(surface_flux_arr, 2))
        u_ll, u_rr = get_surface_node_vars(interfaces_u, equations, j)

        surface_flux_node = surface_flux(u_ll, u_rr, 1, equations)

        for ii in axes(surface_flux_arr, 1)
            @inbounds surface_flux_arr[ii, j] = surface_flux_node[ii]
        end
    end

    return nothing
end

# Kernel for calculating surface and both nonconservative fluxes 
function surface_noncons_flux_kernel!(surface_flux_arr, noncons_left_arr, noncons_right_arr,
                                      interfaces_u, equations::AbstractEquations{1},
                                      surface_flux::Any, nonconservative_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if (j <= size(surface_flux_arr, 2))
        u_ll, u_rr = get_surface_node_vars(interfaces_u, equations, j)

        surface_flux_node = surface_flux(u_ll, u_rr, 1, equations)
        noncons_left_node = nonconservative_flux(u_ll, u_rr, 1, equations)
        noncons_right_node = nonconservative_flux(u_rr, u_ll, 1, equations)

        for ii in axes(surface_flux_arr, 1)
            @inbounds begin
                surface_flux_arr[ii, j] = surface_flux_node[ii]
                noncons_left_arr[ii, j] = noncons_left_node[ii]
                noncons_right_arr[ii, j] = noncons_right_node[ii]
            end
        end
    end

    return nothing
end

# Kernel for setting interface fluxes
function interface_flux_kernel!(surface_flux_values, surface_flux_arr, neighbor_ids)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_arr, 2))
        @inbounds begin
            left_id = ldg_nc(neighbor_ids, 1, j)
            right_id = ldg_nc(neighbor_ids, 2, j)

            surface_flux_values[i, 2, left_id] = surface_flux_arr[i, j]
            surface_flux_values[i, 1, right_id] = surface_flux_arr[i, j]
        end
    end

    return nothing
end

# Kernel for setting interface fluxes
function interface_flux_kernel!(surface_flux_values, surface_flux_arr, noncons_left_arr,
                                noncons_right_arr, neighbor_ids)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_arr, 2))
        @inbounds begin
            left_id = ldg_nc(neighbor_ids, 1, j)
            right_id = ldg_nc(neighbor_ids, 2, j)

            surface_flux_values[i, 2, left_id] = surface_flux_arr[i, j] +
                                                 0.5f0 * noncons_left_arr[i, j]
            surface_flux_values[i, 1, right_id] = surface_flux_arr[i, j] +
                                                  0.5f0 * noncons_right_arr[i, j]
        end
    end

    return nothing
end

# Kernel for prolonging two boundaries
function prolong_boundaries_kernel!(boundaries_u, u, neighbor_ids, neighbor_sides)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(boundaries_u, 2) && k <= size(boundaries_u, 3))
        @inbounds begin
            element = ldg_nc(neighbor_ids, k)
            side = ldg_nc(neighbor_sides, k)

            boundaries_u[1, j, k] = u[j, size(u, 2), element] * (2 - side) # set to 0 instead of NaN
            boundaries_u[2, j, k] = u[j, 1, element] * (side - 1) # set to 0 instead of NaN
        end
    end

    return nothing
end

# Kernel for calculating boundary fluxes
function boundary_flux_kernel!(surface_flux_values, boundaries_u, node_coordinates, t, boundary_arr,
                               indices_arr, neighbor_ids, neighbor_sides, orientations,
                               boundary_conditions::NamedTuple, equations::AbstractEquations{1},
                               surface_flux::Any)
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if (k <= length(boundary_arr))
        @inbounds begin
            boundary = boundary_arr[k]
            direction = (indices_arr[1] <= boundary) + (indices_arr[2] <= boundary)

            neighbor = ldg_nc(neighbor_ids, boundary)
            side = ldg_nc(neighbor_sides, boundary)
            orientation = ldg_nc(orientations, boundary)
        end

        u_ll, u_rr = get_surface_node_vars(boundaries_u, equations, boundary)
        u_inner = (2 - side) * u_ll + (side - 1) * u_rr
        x = get_node_coords(node_coordinates, equations, boundary)

        # TODO: Improve this part
        if direction == 1
            boundary_flux_node = boundary_conditions[1](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        else
            boundary_flux_node = boundary_conditions[2](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        end

        for ii in axes(surface_flux_values, 1)
            # `boundary_flux_node` can be nothing if periodic boundary condition is applied
            @inbounds surface_flux_values[ii, direction, neighbor] = isnothing(boundary_flux_node) ? # bad
                                                                     surface_flux_values[ii,
                                                                                         direction,
                                                                                         neighbor] :
                                                                     boundary_flux_node[ii]
        end
    end

    return nothing
end

# Kernel for calculating boundary fluxes
function boundary_flux_kernel!(surface_flux_values, boundaries_u, node_coordinates, t, boundary_arr,
                               indices_arr, neighbor_ids, neighbor_sides, orientations,
                               boundary_conditions::NamedTuple, equations::AbstractEquations{1},
                               surface_flux::Any, nonconservative_terms::True)
    k = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if (k <= length(boundary_arr))
        @inbounds begin
            boundary = boundary_arr[k]
            direction = (indices_arr[1] <= boundary) + (indices_arr[2] <= boundary)

            neighbor = ldg_nc(neighbor_ids, boundary)
            side = ldg_nc(neighbor_sides, boundary)
            orientation = ldg_nc(orientations, boundary)
        end

        u_ll, u_rr = get_surface_node_vars(boundaries_u, equations, boundary)
        u_inner = (2 - side) * u_ll + (side - 1) * u_rr
        x = get_node_coords(node_coordinates, equations, boundary)

        # TODO: Improve this part
        if direction == 1
            flux_node, noncons_flux_node = boundary_conditions[1](u_inner, orientation, direction,
                                                                  x, t, surface_flux, equations)
        else
            flux_node, noncons_flux_node = boundary_conditions[2](u_inner, orientation, direction,
                                                                  x, t, surface_flux, equations)
        end

        for ii in axes(surface_flux_values, 1)
            @inbounds surface_flux_values[ii, direction, neighbor] = flux_node[ii] +
                                                                     0.5f0 * noncons_flux_node[ii]
        end
    end

    return nothing
end

# Kernel for calculating surface integrals
function surface_integral_kernel!(du, inverse_weights, surface_flux_values,
                                  equations::AbstractEquations{1})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2) && k <= size(du, 3))
        @inbounds begin
            du[i, j, k] -= surface_flux_values[i, 1, k] * isequal(j, 1) * inverse_weights[1]
            du[i, j, k] += surface_flux_values[i, 2, k] * isequal(j, size(du, 2)) * inverse_weights[end]
        end
    end

    return nothing
end

# Kernel for applying inverse Jacobian 
function jacobian_kernel!(du, inverse_jacobian, equations::AbstractEquations{1})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2) && k <= size(du, 3))
        @inbounds du[i, j, k] *= -ldg_nc(inverse_jacobian, k)
    end

    return nothing
end

# Kernel for calculating source terms
function source_terms_kernel!(du, u, node_coordinates, t, equations::AbstractEquations{1},
                              source_terms::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(du, 2) && k <= size(du, 3))
        u_local = get_node_vars(u, equations, j, k)
        x_local = get_node_coords(node_coordinates, equations, j, k)

        source_terms_node = source_terms(u_local, x_local, t, equations)

        for ii in axes(du, 1)
            @inbounds du[ii, j, k] += source_terms_node[ii]
        end
    end

    return nothing
end
