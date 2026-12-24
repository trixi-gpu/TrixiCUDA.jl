# GPU kernels related to a DG semidiscretization in 2D.

# TODO: We choose to enable the read-only L1/TEX cache path for some data below but some 
# of them are fetched and read by each thread only once, the performance gain is not 
# significant, consider enabling data persistence in L2 cache might be a better option for 
# future optimization.

# Kernel for calculating fluxes along normal directions
function flux_kernel!(flux_arr1, flux_arr2, u, equations::AbstractEquations{2}, flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(u, 2)^2 && k <= size(u, 4))
        j1 = div(j - 1, size(u, 2)) + 1
        j2 = rem(j - 1, size(u, 2)) + 1

        u_node = get_node_vars(u, equations, j1, j2, k)

        flux_node1 = flux(u_node, 1, equations)
        flux_node2 = flux(u_node, 2, equations)

        for ii in axes(u, 1)
            @inbounds begin
                flux_arr1[ii, j1, j2, k] = flux_node1[ii]
                flux_arr2[ii, j1, j2, k] = flux_node2[ii]
            end
        end
    end

    return nothing
end

# Kernel for calculating weak form
function weak_form_kernel!(du, derivative_hat, flux_arr1, flux_arr2)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2)^2 && k <= size(du, 4))
        j1 = div(j - 1, size(du, 2)) + 1
        j2 = rem(j - 1, size(du, 2)) + 1

        @inbounds du[i, j1, j2, k] = zero(eltype(du)) # initialize `du` with zeros

        for ii in axes(du, 2)
            @inbounds du[i, j1, j2, k] += derivative_hat[j1, ii] * flux_arr1[i, ii, j2, k] +
                                          derivative_hat[j2, ii] * flux_arr2[i, j1, ii, k]
        end
    end

    return nothing
end

# Kernel for calculating volume integrals with weak form using shared memory.
# Shape: one thread per node, multiple elements per block (one element per block for large N).
function volume_integral_weak_form_kernel!(du, u, derivative_hat,
                                           equations::AbstractEquations{2}, flux::Any,
                                           ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffer has a compile-time size, one slab per flux direction (last index).

    # Variable index last: neighbouring threads access neighbouring doubles,
    # so no bank conflicts arise from the number of variables.
    shmem_flux = CuStaticSharedArray(eltype(du), (N, N, E, nvariables(equations), 2))

    i, j, e = threadIdx().x, threadIdx().y, threadIdx().z # node (i, j), element slot in the block
    k = (blockIdx().x - 1) * E + e # global element
    active = k <= size(du, 4) # the last block may be partially filled

    # Load early so that its latency overlaps the flux work.
    dhat_i = SVector(ntuple(@inline(l -> @inbounds(derivative_hat[i, l])), Val(N)))
    dhat_j = SVector(ntuple(@inline(l -> @inbounds(derivative_hat[j, l])), Val(N)))

    # Evaluate the fluxes once per node and share them within the element. Slots past the last
    # element repeat the last element: all threads take part, only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, j, min(k, size(du, 4)))
    flux_node1 = flux(u_node, 1, equations)
    flux_node2 = flux(u_node, 2, equations)
    for v in Base.OneTo(nvariables(equations))
        @inbounds begin
            shmem_flux[i, j, e, v, 1] = flux_node1[v]
            shmem_flux[i, j, e, v, 2] = flux_node2[v]
        end
    end
    sync_threads()

    # Apply the derivative matrix to the shared fluxes of the element in each direction.
    @inline flux1_l(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_flux[l, j, e, v, 1])),
                                        Val(nvariables(equations))))
    @inline flux2_l(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_flux[i, l, e, v, 2])),
                                        Val(nvariables(equations))))
    du_node = unrolled_muladd(dhat_i, flux1_l, Val(N))          # x-direction
    du_node = unrolled_muladd(dhat_j, flux2_l, Val(N), du_node) # y-direction

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, j, k] = du_node[v]
        end
    end

    return nothing
end

# Kernel for flux-differencing volume integrals
function volume_flux_integral_fused_kernel!(du, u, derivative_split,
                                            equations::AbstractEquations{2},
                                            volume_flux::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^2 * size(du, 4)
        j = rem(idx - 1, size(du, 2)^2)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = div(j, size(du, 2)) + 1 # node in y direction
        k = div(idx - 1, size(du, 2)^2) + 1 # element

        u_node = get_node_vars(u, equations, j1, j2, k)
        du_node = zero(u_node) # initialize with zeros

        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, k)
            u_node2 = get_node_vars(u, equations, j1, ii, k)

            volume_flux_node1 = volume_flux(u_node, u_node1, 1, equations)
            volume_flux_node2 = volume_flux(u_node, u_node2, 2, equations)

            @inbounds du_node += volume_flux_node1 * derivative_split[j1, ii] *
                                 (1 - isequal(j1, ii)) + # set diagonal elements to zeros
                                 volume_flux_node2 * derivative_split[j2, ii] *
                                 (1 - isequal(j2, ii)) # set diagonal elements to zeros
        end

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for nonconservative flux-differencing volume integrals
function volume_flux_integral_fused_kernel!(du, u, derivative_split,
                                            equations::AbstractEquations{2},
                                            symmetric_flux::Any, nonconservative_flux::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^2 * size(du, 4)
        j = rem(idx - 1, size(du, 2)^2)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = div(j, size(du, 2)) + 1 # node in y direction
        k = div(idx - 1, size(du, 2)^2) + 1 # element

        u_node = get_node_vars(u, equations, j1, j2, k)
        du_node = zero(u_node) # initialize with zeros

        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, k)
            u_node2 = get_node_vars(u, equations, j1, ii, k)

            symmetric_flux_node1 = symmetric_flux(u_node, u_node1, 1, equations) *
                                   derivative_split[j1, ii] * (1 - isequal(j1, ii)) # set diagonal elements to zeros
            symmetric_flux_node2 = symmetric_flux(u_node, u_node2, 2, equations) *
                                   derivative_split[j2, ii] * (1 - isequal(j2, ii)) # set diagonal elements to zeros

            noncons_flux_node1 = nonconservative_flux(u_node, u_node1, 1, equations)
            noncons_flux_node2 = nonconservative_flux(u_node, u_node2, 2, equations)

            @inbounds du_node += symmetric_flux_node1 + symmetric_flux_node2 +
                                 0.5f0 * derivative_split[j1, ii] * noncons_flux_node1 +
                                 0.5f0 * derivative_split[j2, ii] * noncons_flux_node2
        end

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for flux-differencing volume integrals using shared memory.
# Shape: one thread per node, multiple elements per block (one element per block for large N).
function volume_integral_flux_differencing_kernel!(du, u, derivative_split,
                                                   equations::AbstractEquations{2}, volume_flux::Any,
                                                   ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffers have compile-time sizes.
    RealT = eltype(du)

    # Node (numbered across the block) first and variable index last: neighbouring threads access
    # neighbouring values. The receive slots are reused by each direction in turn.
    shmem_u = CuStaticSharedArray(RealT, (N^2 * E, nvariables(equations)))           # [node, var]
    shmem_recv = CuStaticSharedArray(RealT, (N^2 * E, N ÷ 2, nvariables(equations))) # [node, receive slot, var]

    i, j, e = threadIdx().x, threadIdx().y, threadIdx().z # node (i, j), element slot in the block
    k = (blockIdx().x - 1) * E + e # global element
    active = k <= size(du, 4) # the last block may be partially filled

    # The thread's own lines: x-lines are numbered over (j, e), y-lines (with its own i) over e.
    line_x, line_y = j + (e - 1) * N, e

    # Node l of a line, numbered within the block
    @inline node_x(l, line) = l + (line - 1) * N
    @inline node_y(l, line) = i + (l - 1) * N + (line - 1) * N^2
    n = node_x(i, line_x) # the thread's own node

    # Slots past the last element repeat the last element: all threads take part in every phase,
    # and only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, j, min(k, size(du, 4)))
    for v in Base.OneTo(nvariables(equations))
        @inbounds shmem_u[n, v] = u_node[v]
    end
    sync_threads()

    # Access to the shared buffers by node number in the block
    @inline u_at(n_l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[n_l, v])),
                                       Val(nvariables(equations))))
    @inline function send_at!(n_l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[n_l, s, v] = flux[v]
        end
    end
    @inline received(s) = SVector(ntuple(@inline(v -> @inbounds(shmem_recv[n, s, v])),
                                         Val(nvariables(equations))))

    # x-direction: own pairs (summed here, sent to the partner nodes), then the received ones.
    du_node = volume_flux_pairs_packed!(send_at!, u_at, node_x, derivative_split, u_node, i, line_x,
                                        1, equations, volume_flux, Val(N), Val(N * E), zero(u_node))
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, i, Val(N))
    sync_threads() # all slots read before the y-direction overwrites them

    # y-direction
    du_node = volume_flux_pairs_packed!(send_at!, u_at, node_y, derivative_split, u_node, j, line_y,
                                        2, equations, volume_flux, Val(N), Val(E), du_node)
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, j, Val(N))

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, j, k] = du_node[v]
        end
    end

    return nothing
end

# Kernel for nonconservative flux-differencing volume integrals using shared memory.
# Shape: one thread per node, multiple elements per block (one element per block for large N).
function volume_integral_flux_differencing_kernel!(du, u, derivative_split,
                                                   equations::AbstractEquations{2},
                                                   symmetric_flux::Any, nonconservative_flux::Any,
                                                   ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffers have compile-time sizes.
    RealT = eltype(du)

    # Node (numbered across the block) first and variable index last: neighbouring threads access
    # neighbouring values. The receive slots are reused by each direction in turn.
    shmem_u = CuStaticSharedArray(RealT, (N^2 * E, nvariables(equations)))           # [node, var]
    shmem_recv = CuStaticSharedArray(RealT, (N^2 * E, N ÷ 2, nvariables(equations))) # [node, receive slot, var]

    i, j, e = threadIdx().x, threadIdx().y, threadIdx().z # node (i, j), element slot in the block
    k = (blockIdx().x - 1) * E + e # global element
    active = k <= size(du, 4) # the last block may be partially filled

    # The thread's own lines: x-lines are numbered over (j, e), y-lines (with its own i) over e.
    line_x, line_y = j + (e - 1) * N, e

    # Node l of a line, numbered within the block
    @inline node_x(l, line) = l + (line - 1) * N
    @inline node_y(l, line) = i + (l - 1) * N + (line - 1) * N^2
    n = node_x(i, line_x) # the thread's own node

    # Slots past the last element repeat the last element: all threads take part in every phase,
    # and only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, j, min(k, size(du, 4)))
    for v in Base.OneTo(nvariables(equations))
        @inbounds shmem_u[n, v] = u_node[v]
    end
    sync_threads()

    # Access to the shared buffers by node number in the block
    @inline u_at(n_l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[n_l, v])),
                                       Val(nvariables(equations))))
    @inline function send_at!(n_l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[n_l, s, v] = flux[v]
        end
    end
    @inline received(s) = SVector(ntuple(@inline(v -> @inbounds(shmem_recv[n, s, v])),
                                         Val(nvariables(equations))))

    # Symmetric part, x-direction: own pairs (summed here, sent to the partner nodes), then the
    # received ones.
    du_node = volume_flux_pairs_packed!(send_at!, u_at, node_x, derivative_split, u_node, i, line_x,
                                        1, equations, symmetric_flux, Val(N), Val(N * E),
                                        zero(u_node))
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, i, Val(N))
    sync_threads() # all slots read before the y-direction overwrites them

    # Symmetric part, y-direction
    du_node = volume_flux_pairs_packed!(send_at!, u_at, node_y, derivative_split, u_node, j, line_y,
                                        2, equations, symmetric_flux, Val(N), Val(E), du_node)
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, j, Val(N))

    # Rows i and j of `derivative_split`, loaded only here to save registers in the symmetric
    # part. The nonconservative fluxes below overlap the latency of these loads.
    dsplit_i = SVector(ntuple(@inline(l -> @inbounds(derivative_split[i, l])), Val(N)))
    dsplit_j = SVector(ntuple(@inline(l -> @inbounds(derivative_split[j, l])), Val(N)))

    # Nonconservative part: all source nodes of both lines, including the node itself, added to
    # the same fused multiply-add chain with half the coefficients. Reads only `shmem_u`, which no
    # thread writes after the first barrier.
    @inline noncons_x(l) = nonconservative_flux(u_node, u_at(node_x(l, line_x)), 1, equations)
    @inline noncons_y(l) = nonconservative_flux(u_node, u_at(node_y(l, line_y)), 2, equations)
    du_node = unrolled_muladd(0.5f0 .* dsplit_i, noncons_x, Val(N), du_node) # x-direction
    du_node = unrolled_muladd(0.5f0 .* dsplit_j, noncons_y, Val(N), du_node) # y-direction

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, j, k] = du_node[v]
        end
    end

    return nothing
end

# Kernel for DG-FV volume integrals
function volume_flux_integral_dgfv_fused_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                                 equations::AbstractEquations{2},
                                                 volume_flux_dg::Any, volume_flux_fv::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^2 * size(du, 4)
        j = rem(idx - 1, size(du, 2)^2)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = div(j, size(du, 2)) + 1 # node in y direction
        k = div(idx - 1, size(du, 2)^2) + 1 # element

        @inbounds alpha_element = alpha[k]
        dg_only = isapprox(alpha_element, 0, atol = atol)

        u_node = get_node_vars(u, equations, j1, j2, k)
        du_node = zero(u_node) # initialize with zeros

        # DG part
        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, k)
            u_node2 = get_node_vars(u, equations, j1, ii, k)

            volume_flux_node1 = volume_flux_dg(u_node, u_node1, 1, equations)
            volume_flux_node2 = volume_flux_dg(u_node, u_node2, 2, equations)

            @inbounds du_node += (derivative_split[j1, ii] *
                                  (1 - isequal(j1, ii)) * # set diagonal elements to zeros
                                  volume_flux_node1 +
                                  derivative_split[j2, ii] *
                                  (1 - isequal(j2, ii)) * # set diagonal elements to zeros
                                  volume_flux_node2) * dg_only +
                                 ((1 - alpha_element) * derivative_split[j1, ii] *
                                  (1 - isequal(j1, ii)) * # set diagonal elements to zeros
                                  volume_flux_node1 +
                                  (1 - alpha_element) * derivative_split[j2, ii] *
                                  (1 - isequal(j2, ii)) * # set diagonal elements to zeros
                                  volume_flux_node2) * (1 - dg_only)
        end

        # FV part: fluxes at the subcell interfaces on both sides, zero at element edges
        fstar1_L_node = zero(u_node)
        fstar1_R_node = zero(u_node)
        fstar2_L_node = zero(u_node)
        fstar2_R_node = zero(u_node)
        if j1 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1 + 1, j2, k)
            fstar1_L_node = volume_flux_fv(u_node, u_rr, 1, equations) * (1 - dg_only)
        end
        if j1 > 1
            u_ll = get_node_vars(u, equations, j1 - 1, j2, k)
            fstar1_R_node = volume_flux_fv(u_ll, u_node, 1, equations) * (1 - dg_only)
        end
        if j2 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1, j2 + 1, k)
            fstar2_L_node = volume_flux_fv(u_node, u_rr, 2, equations) * (1 - dg_only)
        end
        if j2 > 1
            u_ll = get_node_vars(u, equations, j1, j2 - 1, k)
            fstar2_R_node = volume_flux_fv(u_ll, u_node, 2, equations) * (1 - dg_only)
        end

        @inbounds du_node += alpha_element *
                             (inverse_weights[j1] * (fstar1_L_node - fstar1_R_node) +
                              inverse_weights[j2] * (fstar2_L_node - fstar2_R_node)) * (1 - dg_only)

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for DG-FV volume integrals using shared memory
function volume_flux_integral_dgfv_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                           equations::AbstractEquations{2},
                                           volume_flux_dg::Any, volume_flux_fv::Any)
    # Set tile width
    tile_width = size(du, 2)
    offset = 0 # offset bytes for shared memory

    # Allocate dynamic shared memory
    # TODO: Combine `fstar` into single allocation
    shmem_split = CuDynamicSharedArray(eltype(du), (tile_width, tile_width))
    offset += sizeof(eltype(du)) * tile_width^2
    shmem_fstar1 = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width + 1, tile_width), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * (tile_width + 1) * tile_width
    shmem_fstar2 = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width, tile_width + 1), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * tile_width * (tile_width + 1)
    shmem_value = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width, tile_width), offset)

    # Get thread and block indices only we need save registers
    ty = threadIdx().y
    k = blockIdx().x
    ty1 = div(ty - 1, tile_width) + 1
    ty2 = rem(ty - 1, tile_width) + 1

    # Load global `derivative_split` into shared memory
    # Transposed load
    @inbounds shmem_split[ty1, ty2] = derivative_split[ty2, ty1]

    # Get variables for computation
    @inbounds alpha_element = alpha[k]
    dg_only = isapprox(alpha_element, 0, atol = atol)

    # Compute FV volume fluxes
    u_node = get_node_vars(u, equations, ty1, ty2, k)
    if ty1 + 1 <= tile_width
        flux_fv_node1 = volume_flux_fv(u_node,
                                       get_node_vars(u, equations, ty1 + 1, ty2, k),
                                       1, equations)
    end
    if ty2 + 1 <= tile_width
        flux_fv_node2 = volume_flux_fv(u_node,
                                       get_node_vars(u, equations, ty1, ty2 + 1, k),
                                       2, equations)
    end

    # Initialize the values
    for tx in axes(du, 1)
        @inbounds begin
            # Initialize `du` with zeros
            shmem_value[tx, ty1, ty2] = zero(eltype(du))
            # Initialize `fstar` side columns with zeros 
            shmem_fstar1[tx, 1, ty2] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, ty2] = zero(eltype(du))
            shmem_fstar2[tx, ty1, 1] = zero(eltype(du))
            shmem_fstar2[tx, ty1, tile_width + 1] = zero(eltype(du))
        end

        if ty1 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds shmem_fstar1[tx, ty1 + 1, ty2] = flux_fv_node1[tx] * (1 - dg_only)
        end
        if ty2 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds shmem_fstar2[tx, ty1, ty2 + 1] = flux_fv_node2[tx] * (1 - dg_only)
        end
    end

    sync_threads()

    # Contribute FV to the volume integrals
    for tx in axes(du, 1)
        @inbounds shmem_value[tx, ty1, ty2] += alpha_element *
                                               (inverse_weights[ty1] *
                                                (shmem_fstar1[tx, ty1 + 1, ty2] - shmem_fstar1[tx, ty1, ty2]) +
                                                inverse_weights[ty2] *
                                                (shmem_fstar2[tx, ty1, ty2 + 1] - shmem_fstar2[tx, ty1, ty2])) *
                                               (1 - dg_only)
    end

    # Compute DG volume fluxes
    for thread in 1:tile_width
        volume_flux_node1 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, thread, ty2, k),
                                           1, equations)
        volume_flux_node2 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, ty1, thread, k),
                                           2, equations)

        # Contribute DG to the volume integrals
        for tx in axes(du, 1)
            @inbounds shmem_value[tx, ty1, ty2] += (shmem_split[thread, ty1] *
                                                    (1 - isequal(ty1, thread)) * # set diagonal elements to zeros
                                                    volume_flux_node1[tx] +
                                                    shmem_split[thread, ty2] *
                                                    (1 - isequal(ty2, thread)) * # set diagonal elements to zeros
                                                    volume_flux_node2[tx]) * dg_only +
                                                   ((1 - alpha_element) * shmem_split[thread, ty1] *
                                                    (1 - isequal(ty1, thread)) * # set diagonal elements to zeros
                                                    volume_flux_node1[tx] +
                                                    (1 - alpha_element) * shmem_split[thread, ty2] *
                                                    (1 - isequal(ty2, thread)) * # set diagonal elements to zeros
                                                    volume_flux_node2[tx]) * (1 - dg_only)
        end
    end

    # Finalize the values
    for tx in axes(du, 1)
        @inbounds du[tx, ty1, ty2, k] = shmem_value[tx, ty1, ty2]
    end

    return nothing
end

# Kernel for nonconservative DG-FV volume integrals
function volume_flux_integral_dgfv_fused_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                                 equations::AbstractEquations{2},
                                                 volume_flux_dg::Any, noncons_flux_dg::Any,
                                                 volume_flux_fv::Any, noncons_flux_fv::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^2 * size(du, 4)
        j = rem(idx - 1, size(du, 2)^2)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = div(j, size(du, 2)) + 1 # node in y direction
        k = div(idx - 1, size(du, 2)^2) + 1 # element

        @inbounds alpha_element = alpha[k]
        dg_only = isapprox(alpha_element, 0, atol = atol)

        u_node = get_node_vars(u, equations, j1, j2, k)
        du_node = zero(u_node) # initialize with zeros

        # DG part
        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, k)
            u_node2 = get_node_vars(u, equations, j1, ii, k)

            volume_flux_node1 = volume_flux_dg(u_node, u_node1, 1, equations) *
                                derivative_split[j1, ii] * (1 - isequal(j1, ii)) # set diagonal elements to zeros
            volume_flux_node2 = volume_flux_dg(u_node, u_node2, 2, equations) *
                                derivative_split[j2, ii] * (1 - isequal(j2, ii)) # set diagonal elements to zeros

            noncons_flux_node1 = noncons_flux_dg(u_node, u_node1, 1, equations)
            noncons_flux_node2 = noncons_flux_dg(u_node, u_node2, 2, equations)

            @inbounds du_node += (volume_flux_node1 + volume_flux_node2 +
                                  0.5f0 *
                                  (derivative_split[j1, ii] * noncons_flux_node1 +
                                   derivative_split[j2, ii] * noncons_flux_node2)) * dg_only +
                                 ((1 - alpha_element) * volume_flux_node1 +
                                  (1 - alpha_element) * volume_flux_node2 +
                                  0.5f0 * (1 - alpha_element) *
                                  (derivative_split[j1, ii] * noncons_flux_node1 +
                                   derivative_split[j2, ii] * noncons_flux_node2)) * (1 - dg_only)
        end

        # FV part: fluxes at the subcell interfaces on both sides, zero at element edges
        fstar1_L_node = zero(u_node)
        fstar1_R_node = zero(u_node)
        fstar2_L_node = zero(u_node)
        fstar2_R_node = zero(u_node)
        if j1 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1 + 1, j2, k)
            f1_node = volume_flux_fv(u_node, u_rr, 1, equations)
            f1_L_node = noncons_flux_fv(u_node, u_rr, 1, equations)
            fstar1_L_node = f1_node + 0.5f0 * f1_L_node * (1 - dg_only)
        end
        if j1 > 1
            u_ll = get_node_vars(u, equations, j1 - 1, j2, k)
            f1_node = volume_flux_fv(u_ll, u_node, 1, equations)
            f1_R_node = noncons_flux_fv(u_node, u_ll, 1, equations)
            fstar1_R_node = f1_node + 0.5f0 * f1_R_node * (1 - dg_only)
        end
        if j2 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1, j2 + 1, k)
            f2_node = volume_flux_fv(u_node, u_rr, 2, equations)
            f2_L_node = noncons_flux_fv(u_node, u_rr, 2, equations)
            fstar2_L_node = f2_node + 0.5f0 * f2_L_node * (1 - dg_only)
        end
        if j2 > 1
            u_ll = get_node_vars(u, equations, j1, j2 - 1, k)
            f2_node = volume_flux_fv(u_ll, u_node, 2, equations)
            f2_R_node = noncons_flux_fv(u_node, u_ll, 2, equations)
            fstar2_R_node = f2_node + 0.5f0 * f2_R_node * (1 - dg_only)
        end

        @inbounds du_node += alpha_element *
                             (inverse_weights[j1] * (fstar1_L_node - fstar1_R_node) +
                              inverse_weights[j2] * (fstar2_L_node - fstar2_R_node)) * (1 - dg_only)

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for nonconservative DG-FV volume integrals using shared memory
function volume_flux_integral_dgfv_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                           equations::AbstractEquations{2},
                                           volume_flux_dg::Any, noncons_flux_dg::Any,
                                           volume_flux_fv::Any, noncons_flux_fv::Any)
    # Set tile width
    tile_width = size(du, 2)
    offset = 0 # offset bytes for shared memory

    # Allocate dynamic shared memory
    shmem_split = CuDynamicSharedArray(eltype(du), (tile_width, tile_width))
    offset += sizeof(eltype(du)) * tile_width^2
    shmem_fstar1 = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width + 1, tile_width, 2), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * (tile_width + 1) * tile_width * 2
    shmem_fstar2 = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width, tile_width + 1, 2), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * tile_width * (tile_width + 1) * 2
    shmem_value = CuDynamicSharedArray(eltype(du), (size(du, 1), tile_width, tile_width), offset)

    # Get thread and block indices only we need save registers
    ty = threadIdx().y
    k = blockIdx().x
    ty1 = div(ty - 1, tile_width) + 1
    ty2 = rem(ty - 1, tile_width) + 1

    # Load global `derivative_split` into shared memory
    # Transposed load
    @inbounds shmem_split[ty1, ty2] = derivative_split[ty2, ty1]

    # Get variables for computation
    @inbounds alpha_element = alpha[k]
    dg_only = isapprox(alpha_element, 0, atol = atol)

    # Compute FV volume fluxes
    u_node = get_node_vars(u, equations, ty1, ty2, k)
    if ty1 + 1 <= tile_width
        f1_node = volume_flux_fv(u_node,
                                 get_node_vars(u, equations, ty1 + 1, ty2, k),
                                 1, equations)
        f1_L_node = noncons_flux_fv(u_node,
                                    get_node_vars(u, equations, ty1 + 1, ty2, k),
                                    1, equations)
        f1_R_node = noncons_flux_fv(get_node_vars(u, equations, ty1 + 1, ty2, k),
                                    u_node,
                                    1, equations)
    end
    if ty2 + 1 <= tile_width
        f2_node = volume_flux_fv(u_node,
                                 get_node_vars(u, equations, ty1, ty2 + 1, k),
                                 2, equations)
        f2_L_node = noncons_flux_fv(u_node,
                                    get_node_vars(u, equations, ty1, ty2 + 1, k),
                                    2, equations)
        f2_R_node = noncons_flux_fv(get_node_vars(u, equations, ty1, ty2 + 1, k),
                                    u_node,
                                    2, equations)
    end

    # Initialize the values
    for tx in axes(du, 1)
        @inbounds begin
            # Initialize `du` with zeros
            shmem_value[tx, ty1, ty2] = zero(eltype(du))

            # TODO: Remove shared memory for `fstar` and use local memory

            # Initialize `fstar` side columns with zeros (1: left)
            shmem_fstar1[tx, 1, ty2, 1] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, ty2, 1] = zero(eltype(du))
            shmem_fstar2[tx, ty1, 1, 1] = zero(eltype(du))
            shmem_fstar2[tx, ty1, tile_width + 1, 1] = zero(eltype(du))

            # Initialize `fstar` side columns with zeros (2: right)
            shmem_fstar1[tx, 1, ty2, 2] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, ty2, 2] = zero(eltype(du))
            shmem_fstar2[tx, ty1, 1, 2] = zero(eltype(du))
            shmem_fstar2[tx, ty1, tile_width + 1, 2] = zero(eltype(du))
        end

        if ty1 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds begin
                shmem_fstar1[tx, ty1 + 1, ty2, 1] = f1_node[tx] + 0.5f0 * f1_L_node[tx] * (1 - dg_only)
                shmem_fstar1[tx, ty1 + 1, ty2, 2] = f1_node[tx] + 0.5f0 * f1_R_node[tx] * (1 - dg_only)
            end
        end
        if ty2 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds begin
                shmem_fstar2[tx, ty1, ty2 + 1, 1] = f2_node[tx] + 0.5f0 * f2_L_node[tx] * (1 - dg_only)
                shmem_fstar2[tx, ty1, ty2 + 1, 2] = f2_node[tx] + 0.5f0 * f2_R_node[tx] * (1 - dg_only)
            end
        end
    end

    sync_threads()

    # Contribute FV to the volume integrals
    for tx in axes(du, 1)
        @inbounds shmem_value[tx, ty1, ty2] += alpha_element *
                                               (inverse_weights[ty1] *
                                                (shmem_fstar1[tx, ty1 + 1, ty2, 1] - shmem_fstar1[tx, ty1, ty2, 2]) +
                                                inverse_weights[ty2] *
                                                (shmem_fstar2[tx, ty1, ty2 + 1, 1] - shmem_fstar2[tx, ty1, ty2, 2])) * (1 - dg_only)
    end

    # Compute DG volume fluxes
    for thread in 1:tile_width
        volume_flux_node1 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, thread, ty2, k),
                                           1, equations)
        volume_flux_node2 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, ty1, thread, k),
                                           2, equations)

        noncons_flux_node1 = noncons_flux_dg(u_node,
                                             get_node_vars(u, equations, thread, ty2, k),
                                             1, equations)
        noncons_flux_node2 = noncons_flux_dg(u_node,
                                             get_node_vars(u, equations, ty1, thread, k),
                                             2, equations)

        # Contribute DG to the volume integrals
        for tx in axes(du, 1)
            @inbounds shmem_value[tx, ty1, ty2] += (volume_flux_node1[tx] * shmem_split[thread, ty1] *
                                                    (1 - isequal(ty1, thread)) + # set diagonal elements to zeros
                                                    volume_flux_node2[tx] * shmem_split[thread, ty2] *
                                                    (1 - isequal(ty2, thread)) +
                                                    0.5f0 *
                                                    (shmem_split[thread, ty1] * noncons_flux_node1[tx] +
                                                     shmem_split[thread, ty2] * noncons_flux_node2[tx])) * dg_only +
                                                   ((1 - alpha_element) *
                                                    volume_flux_node1[tx] * shmem_split[thread, ty1] *
                                                    (1 - isequal(ty1, thread)) + # set diagonal elements to zeros
                                                    (1 - alpha_element) *
                                                    volume_flux_node2[tx] * shmem_split[thread, ty2] *
                                                    (1 - isequal(ty2, thread)) + # set diagonal elements to zeros
                                                    0.5f0 * (1 - alpha_element) *
                                                    (shmem_split[thread, ty1] * noncons_flux_node1[tx] +
                                                     shmem_split[thread, ty2] * noncons_flux_node2[tx])) * (1 - dg_only)
        end
    end

    # Finalize the values
    for tx in axes(du, 1)
        @inbounds du[tx, ty1, ty2, k] = shmem_value[tx, ty1, ty2]
    end

    return nothing
end

# Kernel for prolonging two interfaces 
function prolong_interfaces_kernel!(interfaces_u, u, neighbor_ids, orientations,
                                    equations::AbstractEquations{2})
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(interfaces_u, 2) * size(interfaces_u, 3) && k <= size(interfaces_u, 4))
        u2 = size(u, 2) # size(interfaces_u, 3) == size(u, 2)

        j1 = div(j - 1, u2) + 1
        j2 = rem(j - 1, u2) + 1

        @inbounds begin
            orientation = ldg_nc(orientations, k)
            left_element = ldg_nc(neighbor_ids, 1, k)
            right_element = ldg_nc(neighbor_ids, 2, k)

            interfaces_u[1, j1, j2, k] = u[j1,
                                           (2 - orientation) * u2 + (orientation - 1) * j2,
                                           (2 - orientation) * j2 + (orientation - 1) * u2,
                                           left_element]
            interfaces_u[2, j1, j2, k] = u[j1,
                                           (2 - orientation) + (orientation - 1) * j2,
                                           (2 - orientation) * j2 + (orientation - 1),
                                           right_element]
        end
    end

    return nothing
end

# Kernel for calculating surface fluxes 
function surface_flux_kernel!(surface_flux_arr, interfaces_u, orientations,
                              equations::AbstractEquations{2}, surface_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(surface_flux_arr, 2) && k <= size(surface_flux_arr, 3))
        u_ll, u_rr = get_surface_node_vars(interfaces_u, equations, j, k)
        @inbounds orientation = ldg_nc(orientations, k)

        surface_flux_node = surface_flux(u_ll, u_rr, orientation, equations)

        for ii in axes(surface_flux_arr, 1)
            @inbounds surface_flux_arr[ii, j, k] = surface_flux_node[ii]
        end
    end

    return nothing
end

# Kernel for calculating surface and both nonconservative fluxes 
function surface_noncons_flux_kernel!(surface_flux_arr, noncons_left_arr, noncons_right_arr,
                                      interfaces_u, orientations, equations::AbstractEquations{2},
                                      surface_flux::Any, nonconservative_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(surface_flux_arr, 2) && k <= size(surface_flux_arr, 3))
        u_ll, u_rr = get_surface_node_vars(interfaces_u, equations, j, k)
        @inbounds orientation = ldg_nc(orientations, k)

        surface_flux_node = surface_flux(u_ll, u_rr, orientation, equations)
        noncons_left_node = nonconservative_flux(u_ll, u_rr, orientation, equations)
        noncons_right_node = nonconservative_flux(u_rr, u_ll, orientation, equations)

        for ii in axes(surface_flux_arr, 1)
            @inbounds begin
                surface_flux_arr[ii, j, k] = surface_flux_node[ii]
                noncons_left_arr[ii, j, k] = noncons_left_node[ii]
                noncons_right_arr[ii, j, k] = noncons_right_node[ii]
            end
        end
    end

    return nothing
end

# Kernel for setting interface fluxes
function interface_flux_kernel!(surface_flux_values, surface_flux_arr, neighbor_ids, orientations,
                                equations::AbstractEquations{2})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_arr, 2) &&
        k <= size(surface_flux_arr, 3))
        @inbounds begin
            left_id = ldg_nc(neighbor_ids, 1, k)
            right_id = ldg_nc(neighbor_ids, 2, k)

            left_direction = 2 * ldg_nc(orientations, k)
            right_direction = 2 * ldg_nc(orientations, k) - 1

            surface_flux_values[i, j, left_direction, left_id] = surface_flux_arr[i, j, k]
            surface_flux_values[i, j, right_direction, right_id] = surface_flux_arr[i, j, k]
        end
    end

    return nothing
end

# Kernel for setting interface fluxes
function interface_flux_kernel!(surface_flux_values, surface_flux_arr, noncons_left_arr,
                                noncons_right_arr, neighbor_ids, orientations,
                                equations::AbstractEquations{2})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_arr, 2) &&
        k <= size(surface_flux_arr, 3))
        @inbounds begin
            left_id = ldg_nc(neighbor_ids, 1, k)
            right_id = ldg_nc(neighbor_ids, 2, k)

            left_direction = 2 * ldg_nc(orientations, k)
            right_direction = 2 * ldg_nc(orientations, k) - 1

            surface_flux_values[i, j, left_direction, left_id] = surface_flux_arr[i, j, k] +
                                                                 0.5f0 *
                                                                 noncons_left_arr[i, j, k]
            surface_flux_values[i, j, right_direction, right_id] = surface_flux_arr[i, j, k] +
                                                                   0.5f0 *
                                                                   noncons_right_arr[i, j, k]
        end
    end

    return nothing
end

# Kernel for prolonging two boundaries
function prolong_boundaries_kernel!(boundaries_u, u, neighbor_ids, neighbor_sides, orientations,
                                    equations::AbstractEquations{2})
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(boundaries_u, 2) * size(boundaries_u, 3) && k <= size(boundaries_u, 4))
        u2 = size(u, 2) # size(boundaries_u, 3) == size(u, 2)

        j1 = div(j - 1, u2) + 1
        j2 = rem(j - 1, u2) + 1

        @inbounds begin
            element = ldg_nc(neighbor_ids, k)
            side = ldg_nc(neighbor_sides, k)
            orientation = ldg_nc(orientations, k)

            boundaries_u[1, j1, j2, k] = u[j1,
                                           (2 - orientation) * u2 + (orientation - 1) * j2,
                                           (2 - orientation) * j2 + (orientation - 1) * u2,
                                           element] * (2 - side) # Set to 0 instead of NaN
            boundaries_u[2, j1, j2, k] = u[j1,
                                           (2 - orientation) + (orientation - 1) * j2,
                                           (2 - orientation) * j2 + (orientation - 1),
                                           element] * (side - 1) # Set to 0 instead of NaN
        end
    end

    return nothing
end

# Kernel for calculating boundary fluxes
function boundary_flux_kernel!(surface_flux_values, boundaries_u, node_coordinates, t, boundary_arr,
                               indices_arr, neighbor_ids, neighbor_sides, orientations,
                               boundary_conditions::NamedTuple, equations::AbstractEquations{2},
                               surface_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(surface_flux_values, 2) && k <= length(boundary_arr))
        @inbounds begin
            boundary = boundary_arr[k]
            direction = (indices_arr[1] <= boundary) + (indices_arr[2] <= boundary) +
                        (indices_arr[3] <= boundary) + (indices_arr[4] <= boundary)

            neighbor = ldg_nc(neighbor_ids, boundary)
            side = ldg_nc(neighbor_sides, boundary)
            orientation = ldg_nc(orientations, boundary)
        end

        u_ll, u_rr = get_surface_node_vars(boundaries_u, equations, j, boundary)
        u_inner = (2 - side) * u_ll + (side - 1) * u_rr
        x = get_node_coords(node_coordinates, equations, j, boundary)

        # TODO: Improve this part
        if direction == 1
            boundary_flux_node = boundary_conditions[1](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        elseif direction == 2
            boundary_flux_node = boundary_conditions[2](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        elseif direction == 3
            boundary_flux_node = boundary_conditions[3](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        else
            boundary_flux_node = boundary_conditions[4](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        end

        for ii in axes(surface_flux_values, 1)
            # `boundary_flux_node` can be nothing if periodic boundary condition is applied
            @inbounds surface_flux_values[ii, j, direction, neighbor] = isnothing(boundary_flux_node) ? # bad
                                                                        surface_flux_values[ii, j,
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
                               boundary_conditions::NamedTuple, equations::AbstractEquations{2},
                               surface_flux::Any, nonconservative_terms::True)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(surface_flux_values, 2) && k <= length(boundary_arr))
        @inbounds begin
            boundary = boundary_arr[k]
            direction = (indices_arr[1] <= boundary) + (indices_arr[2] <= boundary) +
                        (indices_arr[3] <= boundary) + (indices_arr[4] <= boundary)

            neighbor = ldg_nc(neighbor_ids, boundary)
            side = ldg_nc(neighbor_sides, boundary)
            orientation = ldg_nc(orientations, boundary)
        end

        u_ll, u_rr = get_surface_node_vars(boundaries_u, equations, j, boundary)
        u_inner = (2 - side) * u_ll + (side - 1) * u_rr
        x = get_node_coords(node_coordinates, equations, j, boundary)

        # TODO: Improve this part
        if direction == 1
            flux_node, noncons_flux_node = boundary_conditions[1](u_inner, orientation, direction,
                                                                  x, t, surface_flux, equations)
        elseif direction == 2
            flux_node, noncons_flux_node = boundary_conditions[2](u_inner, orientation, direction,
                                                                  x, t, surface_flux, equations)
        elseif direction == 3
            flux_node, noncons_flux_node = boundary_conditions[3](u_inner, orientation, direction,
                                                                  x, t, surface_flux, equations)
        else
            flux_node, noncons_flux_node = boundary_conditions[4](u_inner, orientation, direction,
                                                                  x, t, surface_flux, equations)
        end

        for ii in axes(surface_flux_values, 1)
            @inbounds surface_flux_values[ii, j, direction, neighbor] = flux_node[ii] +
                                                                        0.5f0 * noncons_flux_node[ii]
        end
    end

    return nothing
end

# Kernel for copying data small to small on mortars
function prolong_mortars_small2small_kernel!(u_upper, u_lower, u, neighbor_ids, large_sides,
                                             orientations)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(u_upper, 2) && j <= size(u_upper, 3) && k <= size(u_upper, 4))
        @inbounds begin
            large_side = ldg_nc(large_sides, k)
            orientation = ldg_nc(orientations, k)

            lower_element = ldg_nc(neighbor_ids, 1, k)
            upper_element = ldg_nc(neighbor_ids, 2, k)
        end

        u2 = size(u, 2)

        @inbounds begin
            u_upper[2, i, j, k] = u[i,
                                    (2 - orientation) + (orientation - 1) * j,
                                    (2 - orientation) * j + (orientation - 1),
                                    upper_element] * (2 - large_side)

            u_lower[2, i, j, k] = u[i,
                                    (2 - orientation) + (orientation - 1) * j,
                                    (2 - orientation) * j + (orientation - 1),
                                    lower_element] * (2 - large_side)

            u_upper[1, i, j, k] = u[i,
                                    (2 - orientation) * u2 + (orientation - 1) * j,
                                    (2 - orientation) * j + (orientation - 1) * u2,
                                    upper_element] * (large_side - 1)

            u_lower[1, i, j, k] = u[i,
                                    (2 - orientation) * u2 + (orientation - 1) * j,
                                    (2 - orientation) * j + (orientation - 1) * u2,
                                    lower_element] * (large_side - 1)
        end
    end

    return nothing
end

# Kernel for interpolating data large to small on mortars
function prolong_mortars_large2small_kernel!(u_upper, u_lower, u, forward_upper, forward_lower,
                                             neighbor_ids, large_sides, orientations)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(u_upper, 2) && j <= size(u_upper, 3) && k <= size(u_upper, 4))
        @inbounds begin
            large_side = ldg_nc(large_sides, k)
            orientation = ldg_nc(orientations, k)
            large_element = ldg_nc(neighbor_ids, 3, k)
        end

        leftright = large_side
        u2 = size(u, 2)

        for jj in axes(forward_upper, 2)
            @inbounds begin
                u_upper[leftright, i, j, k] += forward_upper[j, jj] *
                                               u[i,
                                                 (2 - orientation) * u2 + (orientation - 1) * jj,
                                                 (2 - orientation) * jj + (orientation - 1) * u2,
                                                 large_element] * (2 - large_side)
                u_lower[leftright, i, j, k] += forward_lower[j, jj] *
                                               u[i,
                                                 (2 - orientation) * u2 + (orientation - 1) * jj,
                                                 (2 - orientation) * jj + (orientation - 1) * u2,
                                                 large_element] * (2 - large_side)
            end
        end

        for jj in axes(forward_lower, 2)
            @inbounds begin
                u_upper[leftright, i, j, k] += forward_upper[j, jj] *
                                               u[i,
                                                 (2 - orientation) + (orientation - 1) * jj,
                                                 (2 - orientation) * jj + (orientation - 1),
                                                 large_element] * (large_side - 1)
                u_lower[leftright, i, j, k] += forward_lower[j, jj] *
                                               u[i,
                                                 (2 - orientation) + (orientation - 1) * jj,
                                                 (2 - orientation) * jj + (orientation - 1),
                                                 large_element] * (large_side - 1)
            end
        end
    end

    return nothing
end

# Kernel for calculating mortar fluxes
function mortar_flux_kernel!(fstar_primary_upper, fstar_primary_lower, fstar_secondary_upper,
                             fstar_secondary_lower, u_upper, u_lower, orientations,
                             equations::AbstractEquations{2}, surface_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(u_upper, 3) && k <= length(orientations))
        u_upper_ll, u_upper_rr = get_surface_node_vars(u_upper, equations, j, k)
        u_lower_ll, u_lower_rr = get_surface_node_vars(u_lower, equations, j, k)
        @inbounds orientation = ldg_nc(orientations, k)

        flux_upper_node = surface_flux(u_upper_ll, u_upper_rr, orientation, equations)
        flux_lower_node = surface_flux(u_lower_ll, u_lower_rr, orientation, equations)

        for ii in axes(fstar_primary_upper, 1)
            @inbounds begin
                fstar_primary_upper[ii, j, k] = flux_upper_node[ii]
                fstar_primary_lower[ii, j, k] = flux_lower_node[ii]
                fstar_secondary_upper[ii, j, k] = flux_upper_node[ii]
                fstar_secondary_lower[ii, j, k] = flux_lower_node[ii]
            end
        end
    end

    return nothing
end

# Kernel for calculating mortar fluxes and adding nonconservative fluxes
function mortar_flux_kernel!(fstar_primary_upper, fstar_primary_lower, fstar_secondary_upper,
                             fstar_secondary_lower, u_upper, u_lower, orientations, large_sides,
                             equations::AbstractEquations{2}, surface_flux::Any,
                             nonconservative_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(u_upper, 3) && k <= length(orientations))
        u_upper_ll, u_upper_rr = get_surface_node_vars(u_upper, equations, j, k)
        u_lower_ll, u_lower_rr = get_surface_node_vars(u_lower, equations, j, k)

        @inbounds begin
            orientation = ldg_nc(orientations, k)
            large_side = ldg_nc(large_sides, k)
        end

        flux_upper_node = surface_flux(u_upper_ll, u_upper_rr, orientation, equations)
        flux_lower_node = surface_flux(u_lower_ll, u_lower_rr, orientation, equations)

        for ii in axes(fstar_primary_upper, 1)
            @inbounds begin
                fstar_primary_upper[ii, j, k] = flux_upper_node[ii]
                fstar_primary_lower[ii, j, k] = flux_lower_node[ii]
                fstar_secondary_upper[ii, j, k] = flux_upper_node[ii]
                fstar_secondary_lower[ii, j, k] = flux_lower_node[ii]
            end
        end

        u_upper1 = (2 - large_side) * u_upper_ll + (large_side - 1) * u_upper_rr
        u_upper2 = (large_side - 1) * u_upper_ll + (2 - large_side) * u_upper_rr

        u_lower1 = (2 - large_side) * u_lower_ll + (large_side - 1) * u_lower_rr
        u_lower2 = (large_side - 1) * u_lower_ll + (2 - large_side) * u_lower_rr

        # Nonconservative fluxes take the receiving element's state first.
        # Primary fluxes go to the small elements; secondary fluxes to the large element.
        noncons_flux_primary_upper = nonconservative_flux(u_upper2, u_upper1, orientation,
                                                          equations)
        noncons_flux_primary_lower = nonconservative_flux(u_lower2, u_lower1, orientation,
                                                          equations)
        noncons_flux_secondary_upper = nonconservative_flux(u_upper1, u_upper2, orientation,
                                                            equations)
        noncons_flux_secondary_lower = nonconservative_flux(u_lower1, u_lower2, orientation,
                                                            equations)

        for ii in axes(fstar_primary_upper, 1)
            @inbounds begin
                fstar_primary_upper[ii, j, k] += 0.5f0 * noncons_flux_primary_upper[ii]
                fstar_primary_lower[ii, j, k] += 0.5f0 * noncons_flux_primary_lower[ii]
                fstar_secondary_upper[ii, j, k] += 0.5f0 * noncons_flux_secondary_upper[ii]
                fstar_secondary_lower[ii, j, k] += 0.5f0 * noncons_flux_secondary_lower[ii]
            end
        end
    end

    return nothing
end

# Kernel for copying mortar fluxes small to small and small to large
function mortar_flux_copy_to_kernel!(surface_flux_values, tmp_surface_flux_values,
                                     fstar_primary_upper, fstar_primary_lower,
                                     fstar_secondary_upper, fstar_secondary_lower,
                                     reverse_upper, reverse_lower, neighbor_ids, large_sides,
                                     orientations)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_values, 2) &&
        k <= length(orientations))
        @inbounds begin
            large_element = ldg_nc(neighbor_ids, 3, k)
            upper_element = ldg_nc(neighbor_ids, 2, k)
            lower_element = ldg_nc(neighbor_ids, 1, k)

            large_side = ldg_nc(large_sides, k)
            orientation = ldg_nc(orientations, k)

            # Use math expression to enhance performance (against control flow), it is equivalent to,
            # `(2 - large_side) * (2 - orientation) * 1 + 
            #  (2 - large_side) * (orientation - 1) * 3 +
            #  (large_side - 1) * (2 - orientation) * 2 +
            #  (large_side - 1) * (orientation - 1) * 4`.
            direction = large_side + 2 * orientation - 2

            surface_flux_values[i, j, direction, upper_element] = fstar_primary_upper[i, j, k]
            surface_flux_values[i, j, direction, lower_element] = fstar_primary_lower[i, j, k]

            # Use math expression to enhance performance (against control flow), it is equivalent to,
            # `(2 - large_side) * (2 - orientation) * 2 + 
            #  (2 - large_side) * (orientation - 1) * 4 +
            #  (large_side - 1) * (2 - orientation) * 1 +
            #  (large_side - 1) * (orientation - 1) * 3`.
            direction = 2 * orientation - large_side + 1
        end

        for ii in axes(reverse_upper, 2) # i.e., ` for ii in axes(reverse_lower, 2)`
            @inbounds tmp_surface_flux_values[i, j, direction, large_element] += fstar_secondary_upper[i, ii, k] *
                                                                                 reverse_upper[j, ii] +
                                                                                 fstar_secondary_lower[i, ii, k] *
                                                                                 reverse_lower[j, ii]
        end

        @inbounds surface_flux_values[i, j, direction, large_element] = tmp_surface_flux_values[i, j,
                                                                                                direction,
                                                                                                large_element]
    end

    return nothing
end

# Kernel for calculating surface integrals
function surface_integral_kernel!(du, inverse_weights, surface_flux_values,
                                  equations::AbstractEquations{2})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2)^2 && k <= size(du, 4))
        u2 = size(du, 2)

        j1 = div(j - 1, u2) + 1
        j2 = rem(j - 1, u2) + 1

        @inbounds begin
            du[i, j1, j2, k] -= (surface_flux_values[i, j2, 1, k] * isequal(j1, 1) +
                                 surface_flux_values[i, j1, 3, k] * isequal(j2, 1)) * inverse_weights[1]
            du[i, j1, j2, k] += (surface_flux_values[i, j2, 2, k] * isequal(j1, u2) +
                                 surface_flux_values[i, j1, 4, k] * isequal(j2, u2)) * inverse_weights[end]
        end
    end

    return nothing
end

# Kernel for applying inverse Jacobian 
function jacobian_kernel!(du, inverse_jacobian, equations::AbstractEquations{2})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2)^2 && k <= size(du, 4))
        j1 = div(j - 1, size(du, 2)) + 1
        j2 = rem(j - 1, size(du, 2)) + 1

        @inbounds du[i, j1, j2, k] *= -ldg_nc(inverse_jacobian, k)
    end

    return nothing
end

# CUDA kernel for calculating source terms
function source_terms_kernel!(du, u, node_coordinates, t, equations::AbstractEquations{2},
                              source_terms::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(du, 2)^2 && k <= size(du, 4))
        j1 = div(j - 1, size(du, 2)) + 1
        j2 = rem(j - 1, size(du, 2)) + 1

        u_local = get_node_vars(u, equations, j1, j2, k)
        x_local = get_node_coords(node_coordinates, equations, j1, j2, k)

        source_terms_node = source_terms(u_local, x_local, t, equations)

        for ii in axes(du, 1)
            @inbounds du[ii, j1, j2, k] += source_terms_node[ii]
        end
    end

    return nothing
end
