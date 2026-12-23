# GPU kernels related to a DG semidiscretization in 3D.

# TODO: We choose to enable the read-only L1/TEX cache path for some data below but some 
# of them are fetched and read by each thread only once, the performance gain is not 
# significant, consider enabling data persistence in L2 cache might be a better option for 
# future optimization.

# Kernel for calculating fluxes along normal directions
function flux_kernel!(flux_arr1, flux_arr2, flux_arr3, u, equations::AbstractEquations{3},
                      flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(u, 2)^3 && k <= size(u, 5))
        u2 = size(u, 2)

        j1 = div(j - 1, u2^2) + 1
        j2 = div(rem(j - 1, u2^2), u2) + 1
        j3 = rem(rem(j - 1, u2^2), u2) + 1

        u_node = get_node_vars(u, equations, j1, j2, j3, k)

        flux_node1 = flux(u_node, 1, equations)
        flux_node2 = flux(u_node, 2, equations)
        flux_node3 = flux(u_node, 3, equations)

        for ii in axes(u, 1)
            @inbounds begin
                flux_arr1[ii, j1, j2, j3, k] = flux_node1[ii]
                flux_arr2[ii, j1, j2, j3, k] = flux_node2[ii]
                flux_arr3[ii, j1, j2, j3, k] = flux_node3[ii]
            end
        end
    end

    return nothing
end

# Kernel for calculating weak form
function weak_form_kernel!(du, derivative_hat, flux_arr1, flux_arr2, flux_arr3)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2)^3 && k <= size(du, 5))
        u2 = size(du, 2) # size(du, 2) == size(u, 2)

        j1 = div(j - 1, u2^2) + 1
        j2 = div(rem(j - 1, u2^2), u2) + 1
        j3 = rem(rem(j - 1, u2^2), u2) + 1

        @inbounds du[i, j1, j2, j3, k] = zero(eltype(du)) # initialize `du` with zeros

        for ii in axes(du, 2)
            @inbounds du[i, j1, j2, j3, k] += derivative_hat[j1, ii] * flux_arr1[i, ii, j2, j3, k] +
                                              derivative_hat[j2, ii] * flux_arr2[i, j1, ii, j3, k] +
                                              derivative_hat[j3, ii] * flux_arr3[i, j1, j2, ii, k]
        end
    end

    return nothing
end

# Kernel for calculating volume integrals with weak form using shared memory.
# Shape: one thread per node, multiple elements per block (one element per block for large N).
function volume_integral_weak_form_kernel!(du, u, derivative_hat,
                                           equations::AbstractEquations{3}, flux::Any,
                                           ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffer has a compile-time size, one slab per flux direction (last index).

    # Variable index last: neighbouring threads access neighbouring doubles,
    # so no bank conflicts arise from the number of variables.
    shmem_flux = CuStaticSharedArray(eltype(du), (N, N, N, E, nvariables(equations), 3))

    # Node (i, j, k) and element slot e in the block; thread index z carries both k and e
    i, j = threadIdx().x, threadIdx().y
    k = (threadIdx().z - 1) % N + 1
    e = (threadIdx().z - 1) ÷ N + 1
    element = (blockIdx().x - 1) * E + e # global element
    active = element <= size(du, 5) # the last block may be partially filled

    # Load early so that its latency overlaps the flux work.
    dhat_i = SVector(ntuple(@inline(l -> @inbounds(derivative_hat[i, l])), Val(N)))
    dhat_j = SVector(ntuple(@inline(l -> @inbounds(derivative_hat[j, l])), Val(N)))
    dhat_k = SVector(ntuple(@inline(l -> @inbounds(derivative_hat[k, l])), Val(N)))

    # Evaluate the fluxes once per node and share them within the element. Slots past the last
    # element repeat the last element: all threads take part, only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, j, k, min(element, size(du, 5)))
    flux_node1 = flux(u_node, 1, equations)
    flux_node2 = flux(u_node, 2, equations)
    flux_node3 = flux(u_node, 3, equations)
    for v in Base.OneTo(nvariables(equations))
        @inbounds begin
            shmem_flux[i, j, k, e, v, 1] = flux_node1[v]
            shmem_flux[i, j, k, e, v, 2] = flux_node2[v]
            shmem_flux[i, j, k, e, v, 3] = flux_node3[v]
        end
    end
    sync_threads()

    # Apply the derivative matrix to the shared fluxes of the element in each direction.
    @inline flux1_l(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_flux[l, j, k, e, v, 1])),
                                        Val(nvariables(equations))))
    @inline flux2_l(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_flux[i, l, k, e, v, 2])),
                                        Val(nvariables(equations))))
    @inline flux3_l(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_flux[i, j, l, e, v, 3])),
                                        Val(nvariables(equations))))
    du_node = unrolled_muladd(dhat_i, flux1_l, Val(N))          # x-direction
    du_node = unrolled_muladd(dhat_j, flux2_l, Val(N), du_node) # y-direction
    du_node = unrolled_muladd(dhat_k, flux3_l, Val(N), du_node) # z-direction

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, j, k, element] = du_node[v]
        end
    end

    return nothing
end

# Kernel for flux-differencing volume integrals
function volume_flux_integral_fused_kernel!(du, u, derivative_split,
                                            equations::AbstractEquations{3},
                                            volume_flux::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^3 * size(du, 5)
        j = rem(idx - 1, size(du, 2)^3)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = rem(div(j, size(du, 2)), size(du, 2)) + 1 # node in y direction
        j3 = div(j, size(du, 2)^2) + 1 # node in z direction
        k = div(idx - 1, size(du, 2)^3) + 1 # element

        u_node = get_node_vars(u, equations, j1, j2, j3, k)
        du_node = zero(u_node) # initialize with zeros

        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, j3, k)
            u_node2 = get_node_vars(u, equations, j1, ii, j3, k)
            u_node3 = get_node_vars(u, equations, j1, j2, ii, k)

            volume_flux_node1 = volume_flux(u_node, u_node1, 1, equations)
            volume_flux_node2 = volume_flux(u_node, u_node2, 2, equations)
            volume_flux_node3 = volume_flux(u_node, u_node3, 3, equations)

            @inbounds du_node += volume_flux_node1 * derivative_split[j1, ii] *
                                 (1 - isequal(j1, ii)) + # set diagonal elements to zeros
                                 volume_flux_node2 * derivative_split[j2, ii] *
                                 (1 - isequal(j2, ii)) + # set diagonal elements to zeros
                                 volume_flux_node3 * derivative_split[j3, ii] *
                                 (1 - isequal(j3, ii)) # set diagonal elements to zeros
        end

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, j3, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for nonconservative flux-differencing volume integrals
function volume_flux_integral_fused_kernel!(du, u, derivative_split,
                                            equations::AbstractEquations{3},
                                            symmetric_flux::Any, nonconservative_flux::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^3 * size(du, 5)
        j = rem(idx - 1, size(du, 2)^3)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = rem(div(j, size(du, 2)), size(du, 2)) + 1 # node in y direction
        j3 = div(j, size(du, 2)^2) + 1 # node in z direction
        k = div(idx - 1, size(du, 2)^3) + 1 # element

        u_node = get_node_vars(u, equations, j1, j2, j3, k)
        du_node = zero(u_node) # initialize with zeros

        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, j3, k)
            u_node2 = get_node_vars(u, equations, j1, ii, j3, k)
            u_node3 = get_node_vars(u, equations, j1, j2, ii, k)

            symmetric_flux_node1 = symmetric_flux(u_node, u_node1, 1, equations) *
                                   derivative_split[j1, ii] * (1 - isequal(j1, ii)) # set diagonal elements to zeros
            symmetric_flux_node2 = symmetric_flux(u_node, u_node2, 2, equations) *
                                   derivative_split[j2, ii] * (1 - isequal(j2, ii)) # set diagonal elements to zeros
            symmetric_flux_node3 = symmetric_flux(u_node, u_node3, 3, equations) *
                                   derivative_split[j3, ii] * (1 - isequal(j3, ii)) # set diagonal elements to zeros

            noncons_flux_node1 = nonconservative_flux(u_node, u_node1, 1, equations)
            noncons_flux_node2 = nonconservative_flux(u_node, u_node2, 2, equations)
            noncons_flux_node3 = nonconservative_flux(u_node, u_node3, 3, equations)

            @inbounds du_node += symmetric_flux_node1 + symmetric_flux_node2 + symmetric_flux_node3 +
                                 0.5f0 * derivative_split[j1, ii] * noncons_flux_node1 +
                                 0.5f0 * derivative_split[j2, ii] * noncons_flux_node2 +
                                 0.5f0 * derivative_split[j3, ii] * noncons_flux_node3
        end

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, j3, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for flux-differencing volume integrals using shared memory.
# Shape: one thread per node, multiple elements per block (one element per block for large N).
function volume_integral_flux_differencing_kernel!(du, u, derivative_split,
                                                   equations::AbstractEquations{3}, volume_flux::Any,
                                                   ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffers have compile-time sizes.
    RealT = eltype(du)

    # Thread slot (node, element slot) first and variable index last: neighbouring threads access
    # neighbouring values. The receive slots are reused by each direction in turn.
    shmem_u = CuStaticSharedArray(RealT, (N, N, N, E, nvariables(equations)))           # [i, j, k, element slot, var]
    shmem_recv = CuStaticSharedArray(RealT, (N, N, N, E, N ÷ 2, nvariables(equations))) # [i, j, k, element slot, receive slot, var]

    # Node (i, j, k) and element slot e in the block; thread index z carries both k and e.
    i, j = threadIdx().x, threadIdx().y
    k = (threadIdx().z - 1) % N + 1
    e = (threadIdx().z - 1) ÷ N + 1
    element = (blockIdx().x - 1) * E + e # global element
    active = element <= size(du, 5) # the last block may be partially filled

    # Slots past the last element repeat the last element: all threads take part in every phase,
    # and only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, j, k, min(element, size(du, 5)))
    for v in Base.OneTo(nvariables(equations))
        @inbounds shmem_u[i, j, k, e, v] = u_node[v]
    end
    sync_threads()

    # The three lines through node (i, j, k): x- (position i), y- (position j) and z-direction
    # (position k).
    @inline u_x(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[l, j, k, e, v])),
                                    Val(nvariables(equations))))
    @inline u_y(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[i, l, k, e, v])),
                                    Val(nvariables(equations))))
    @inline u_z(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[i, j, l, e, v])),
                                    Val(nvariables(equations))))
    @inline function send_x!(l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[l, j, k, e, s, v] = flux[v]
        end
    end
    @inline function send_y!(l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[i, l, k, e, s, v] = flux[v]
        end
    end
    @inline function send_z!(l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[i, j, l, e, s, v] = flux[v]
        end
    end
    @inline received(s) = SVector(ntuple(@inline(v -> @inbounds(shmem_recv[i, j, k, e, s, v])),
                                         Val(nvariables(equations))))

    # x-direction: own pairs (summed here, sent to the partner nodes), then the received ones.
    du_node = volume_flux_pairs_line!(send_x!, u_x, derivative_split, u_node, i, 1, equations,
                                      volume_flux, Val(N), zero(u_node))
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, i, Val(N))
    sync_threads() # all slots read before the y-direction overwrites them

    # y-direction
    du_node = volume_flux_pairs_line!(send_y!, u_y, derivative_split, u_node, j, 2, equations,
                                      volume_flux, Val(N), du_node)
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, j, Val(N))
    sync_threads() # all slots read before the z-direction overwrites them

    # z-direction
    du_node = volume_flux_pairs_line!(send_z!, u_z, derivative_split, u_node, k, 3, equations,
                                      volume_flux, Val(N), du_node)
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, k, Val(N))

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, j, k, element] = du_node[v]
        end
    end

    return nothing
end

# Kernel for nonconservative flux-differencing volume integrals using shared memory.
# Shape: one thread per node, multiple elements per block (one element per block for large N).
function volume_integral_flux_differencing_kernel!(du, u, derivative_split,
                                                   equations::AbstractEquations{3},
                                                   symmetric_flux::Any, nonconservative_flux::Any,
                                                   ::Val{N}, ::Val{E}) where {N, E}
    # E: elements per block, N: nodes per element per direction.
    # The shared buffers have compile-time sizes.
    RealT = eltype(du)

    # Thread slot (node, element slot) first and variable index last: neighbouring threads access
    # neighbouring values. The receive slots are reused by each direction in turn.
    shmem_u = CuStaticSharedArray(RealT, (N, N, N, E, nvariables(equations)))           # [i, j, k, element slot, var]
    shmem_recv = CuStaticSharedArray(RealT, (N, N, N, E, N ÷ 2, nvariables(equations))) # [i, j, k, element slot, receive slot, var]

    # Node (i, j, k) and element slot e in the block; thread index z carries both k and e.
    i, j = threadIdx().x, threadIdx().y
    k = (threadIdx().z - 1) % N + 1
    e = (threadIdx().z - 1) ÷ N + 1
    element = (blockIdx().x - 1) * E + e # global element
    active = element <= size(du, 5) # the last block may be partially filled

    # Rows i, j and k of `derivative_split` for the nonconservative sums (all source nodes in order).
    dsplit_i = SVector(ntuple(@inline(l -> @inbounds(derivative_split[i, l])), Val(N)))
    dsplit_j = SVector(ntuple(@inline(l -> @inbounds(derivative_split[j, l])), Val(N)))
    dsplit_k = SVector(ntuple(@inline(l -> @inbounds(derivative_split[k, l])), Val(N)))

    # Slots past the last element repeat the last element: all threads take part in every phase,
    # and only the final store is skipped.
    u_node = get_node_vars_inbounds(u, equations, i, j, k, min(element, size(du, 5)))
    for v in Base.OneTo(nvariables(equations))
        @inbounds shmem_u[i, j, k, e, v] = u_node[v]
    end
    sync_threads()

    # The three lines through node (i, j, k): x- (position i), y- (position j) and z-direction
    # (position k).
    @inline u_x(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[l, j, k, e, v])),
                                    Val(nvariables(equations))))
    @inline u_y(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[i, l, k, e, v])),
                                    Val(nvariables(equations))))
    @inline u_z(l) = SVector(ntuple(@inline(v -> @inbounds(shmem_u[i, j, l, e, v])),
                                    Val(nvariables(equations))))
    @inline function send_x!(l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[l, j, k, e, s, v] = flux[v]
        end
    end
    @inline function send_y!(l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[i, l, k, e, s, v] = flux[v]
        end
    end
    @inline function send_z!(l, s, flux)
        for v in Base.OneTo(nvariables(equations))
            @inbounds shmem_recv[i, j, l, e, s, v] = flux[v]
        end
    end
    @inline received(s) = SVector(ntuple(@inline(v -> @inbounds(shmem_recv[i, j, k, e, s, v])),
                                         Val(nvariables(equations))))

    # Symmetric part, x-direction: own pairs (summed here, sent to the partner nodes), then the
    # received ones.
    du_node = volume_flux_pairs_line!(send_x!, u_x, derivative_split, u_node, i, 1, equations,
                                      symmetric_flux, Val(N), zero(u_node))
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, i, Val(N))
    sync_threads() # all slots read before the y-direction overwrites them

    # Symmetric part, y-direction
    du_node = volume_flux_pairs_line!(send_y!, u_y, derivative_split, u_node, j, 2, equations,
                                      symmetric_flux, Val(N), du_node)
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, j, Val(N))
    sync_threads() # all slots read before the z-direction overwrites them

    # Symmetric part, z-direction
    du_node = volume_flux_pairs_line!(send_z!, u_z, derivative_split, u_node, k, 3, equations,
                                      symmetric_flux, Val(N), du_node)
    sync_threads()
    du_node = add_received_fluxes_line(du_node, received, derivative_split, k, Val(N))

    # Nonconservative part: all source nodes of the three lines, including the node itself, added
    # to the same fused multiply-add chain with half the coefficients. Reads only `shmem_u`, which
    # no thread writes after the first barrier.
    @inline noncons_x(l) = nonconservative_flux(u_node, u_x(l), 1, equations)
    @inline noncons_y(l) = nonconservative_flux(u_node, u_y(l), 2, equations)
    @inline noncons_z(l) = nonconservative_flux(u_node, u_z(l), 3, equations)
    du_node = unrolled_muladd(0.5f0 .* dsplit_i, noncons_x, Val(N), du_node) # x-direction
    du_node = unrolled_muladd(0.5f0 .* dsplit_j, noncons_y, Val(N), du_node) # y-direction
    du_node = unrolled_muladd(0.5f0 .* dsplit_k, noncons_z, Val(N), du_node) # z-direction

    if active
        for v in Base.OneTo(nvariables(equations))
            @inbounds du[v, i, j, k, element] = du_node[v]
        end
    end

    return nothing
end

# Kernel for DG-FV volume integrals
function volume_flux_integral_dgfv_fused_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                                 equations::AbstractEquations{3},
                                                 volume_flux_dg::Any, volume_flux_fv::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^3 * size(du, 5)
        j = rem(idx - 1, size(du, 2)^3)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = rem(div(j, size(du, 2)), size(du, 2)) + 1 # node in y direction
        j3 = div(j, size(du, 2)^2) + 1 # node in z direction
        k = div(idx - 1, size(du, 2)^3) + 1 # element

        @inbounds alpha_element = alpha[k]
        dg_only = isapprox(alpha_element, 0, atol = atol)

        u_node = get_node_vars(u, equations, j1, j2, j3, k)
        du_node = zero(u_node) # initialize with zeros

        # DG part
        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, j3, k)
            u_node2 = get_node_vars(u, equations, j1, ii, j3, k)
            u_node3 = get_node_vars(u, equations, j1, j2, ii, k)

            volume_flux_node1 = volume_flux_dg(u_node, u_node1, 1, equations)
            volume_flux_node2 = volume_flux_dg(u_node, u_node2, 2, equations)
            volume_flux_node3 = volume_flux_dg(u_node, u_node3, 3, equations)

            @inbounds du_node += (derivative_split[j1, ii] *
                                  (1 - isequal(j1, ii)) * # set diagonal elements to zeros
                                  volume_flux_node1 +
                                  derivative_split[j2, ii] *
                                  (1 - isequal(j2, ii)) * # set diagonal elements to zeros
                                  volume_flux_node2 +
                                  derivative_split[j3, ii] *
                                  (1 - isequal(j3, ii)) * # set diagonal elements to zeros
                                  volume_flux_node3) * dg_only +
                                 ((1 - alpha_element) * derivative_split[j1, ii] *
                                  (1 - isequal(j1, ii)) * # set diagonal elements to zeros
                                  volume_flux_node1 +
                                  (1 - alpha_element) * derivative_split[j2, ii] *
                                  (1 - isequal(j2, ii)) * # set diagonal elements to zeros
                                  volume_flux_node2 +
                                  (1 - alpha_element) * derivative_split[j3, ii] *
                                  (1 - isequal(j3, ii)) * # set diagonal elements to zeros
                                  volume_flux_node3) * (1 - dg_only)
        end

        # FV part: fluxes at the subcell interfaces on both sides, zero at element edges
        fstar1_L_node = zero(u_node)
        fstar1_R_node = zero(u_node)
        fstar2_L_node = zero(u_node)
        fstar2_R_node = zero(u_node)
        fstar3_L_node = zero(u_node)
        fstar3_R_node = zero(u_node)
        if j1 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1 + 1, j2, j3, k)
            fstar1_L_node = volume_flux_fv(u_node, u_rr, 1, equations) * (1 - dg_only)
        end
        if j1 > 1
            u_ll = get_node_vars(u, equations, j1 - 1, j2, j3, k)
            fstar1_R_node = volume_flux_fv(u_ll, u_node, 1, equations) * (1 - dg_only)
        end
        if j2 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1, j2 + 1, j3, k)
            fstar2_L_node = volume_flux_fv(u_node, u_rr, 2, equations) * (1 - dg_only)
        end
        if j2 > 1
            u_ll = get_node_vars(u, equations, j1, j2 - 1, j3, k)
            fstar2_R_node = volume_flux_fv(u_ll, u_node, 2, equations) * (1 - dg_only)
        end
        if j3 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1, j2, j3 + 1, k)
            fstar3_L_node = volume_flux_fv(u_node, u_rr, 3, equations) * (1 - dg_only)
        end
        if j3 > 1
            u_ll = get_node_vars(u, equations, j1, j2, j3 - 1, k)
            fstar3_R_node = volume_flux_fv(u_ll, u_node, 3, equations) * (1 - dg_only)
        end

        @inbounds du_node += alpha_element *
                             (inverse_weights[j1] * (fstar1_L_node - fstar1_R_node) +
                              inverse_weights[j2] * (fstar2_L_node - fstar2_R_node) +
                              inverse_weights[j3] * (fstar3_L_node - fstar3_R_node)) * (1 - dg_only)

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, j3, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for DG-FV volume integrals using shared memory
function volume_flux_integral_dgfv_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                           equations::AbstractEquations{3},
                                           volume_flux_dg::Any, volume_flux_fv::Any)
    # Set tile width
    tile_width = size(du, 2)
    offset = 0 # offset bytes for shared memory

    # Allocate dynamic shared memory
    # TODO: Combine `fstar` into single allocation
    shmem_split = CuDynamicSharedArray(eltype(du), (tile_width, tile_width))
    offset += sizeof(eltype(du)) * tile_width^2
    shmem_fstar1 = CuDynamicSharedArray(eltype(du),
                                        (size(du, 1), tile_width + 1, tile_width, tile_width), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * (tile_width + 1) * tile_width * tile_width
    shmem_fstar2 = CuDynamicSharedArray(eltype(du),
                                        (size(du, 1), tile_width, tile_width + 1, tile_width), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * tile_width * (tile_width + 1) * tile_width
    shmem_fstar3 = CuDynamicSharedArray(eltype(du),
                                        (size(du, 1), tile_width, tile_width, tile_width + 1), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * tile_width * tile_width * (tile_width + 1)
    shmem_value = CuDynamicSharedArray(eltype(du),
                                       (size(du, 1), tile_width, tile_width, tile_width), offset)

    # Get thread and block indices only we need save registers
    ty = threadIdx().y
    k = blockIdx().x
    ty1 = div(ty - 1, tile_width^2) + 1
    ty2 = div(rem(ty - 1, tile_width^2), tile_width) + 1
    ty3 = rem(rem(ty - 1, tile_width^2), tile_width) + 1

    # Load global `derivative_split` into shared memory
    # Transposed load
    @inbounds shmem_split[ty1, ty2] = derivative_split[ty2, ty1]

    # Get variables for computation
    @inbounds alpha_element = alpha[k]
    dg_only = isapprox(alpha_element, 0, atol = atol)

    # Compute FV volume fluxes
    u_node = get_node_vars(u, equations, ty1, ty2, ty3, k)
    if ty1 + 1 <= tile_width
        flux_fv_node1 = volume_flux_fv(u_node,
                                       get_node_vars(u, equations, ty1 + 1, ty2, ty3, k),
                                       1, equations)
    end
    if ty2 + 1 <= tile_width
        flux_fv_node2 = volume_flux_fv(u_node,
                                       get_node_vars(u, equations, ty1, ty2 + 1, ty3, k),
                                       2, equations)
    end
    if ty3 + 1 <= tile_width
        flux_fv_node3 = volume_flux_fv(u_node,
                                       get_node_vars(u, equations, ty1, ty2, ty3 + 1, k),
                                       3, equations)
    end

    # Initialize the values
    for tx in axes(du, 1)
        @inbounds begin
            # Initialize `du` with zeros
            shmem_value[tx, ty1, ty2, ty3] = zero(eltype(du))
            # Initialize `fstar` side columns with zeros 
            shmem_fstar1[tx, 1, ty2, ty3] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, ty2, ty3] = zero(eltype(du))
            shmem_fstar2[tx, ty1, 1, ty3] = zero(eltype(du))
            shmem_fstar2[tx, ty1, tile_width + 1, ty3] = zero(eltype(du))
            shmem_fstar3[tx, ty1, ty2, 1] = zero(eltype(du))
            shmem_fstar3[tx, ty1, ty2, tile_width + 1] = zero(eltype(du))
        end

        if ty1 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds shmem_fstar1[tx, ty1 + 1, ty2, ty3] = flux_fv_node1[tx] * (1 - dg_only)
        end
        if ty2 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds shmem_fstar2[tx, ty1, ty2 + 1, ty3] = flux_fv_node2[tx] * (1 - dg_only)
        end
        if ty3 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds shmem_fstar3[tx, ty1, ty2, ty3 + 1] = flux_fv_node3[tx] * (1 - dg_only)
        end
    end

    sync_threads()

    # Contribute FV to the volume integrals
    for tx in axes(du, 1)
        @inbounds shmem_value[tx, ty1, ty2, ty3] += alpha_element *
                                                    (inverse_weights[ty1] *
                                                     (shmem_fstar1[tx, ty1 + 1, ty2, ty3] - shmem_fstar1[tx, ty1, ty2, ty3]) +
                                                     inverse_weights[ty2] *
                                                     (shmem_fstar2[tx, ty1, ty2 + 1, ty3] - shmem_fstar2[tx, ty1, ty2, ty3]) +
                                                     inverse_weights[ty3] *
                                                     (shmem_fstar3[tx, ty1, ty2, ty3 + 1] - shmem_fstar3[tx, ty1, ty2, ty3])) *
                                                    (1 - dg_only)
    end

    # Compute DG volume fluxes
    for thread in 1:tile_width
        volume_flux_node1 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, thread, ty2, ty3, k),
                                           1, equations)
        volume_flux_node2 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, ty1, thread, ty3, k),
                                           2, equations)
        volume_flux_node3 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, ty1, ty2, thread, k),
                                           3, equations)

        # Contribute DG to the volume integrals
        for tx in axes(du, 1)
            @inbounds shmem_value[tx, ty1, ty2, ty3] += (shmem_split[thread, ty1] *
                                                         (1 - isequal(ty1, thread)) * # set diagonal elements to zeros
                                                         volume_flux_node1[tx] +
                                                         shmem_split[thread, ty2] *
                                                         (1 - isequal(ty2, thread)) * # set diagonal elements to zeros
                                                         volume_flux_node2[tx] +
                                                         shmem_split[thread, ty3] *
                                                         (1 - isequal(ty3, thread)) * # set diagonal elements to zeros
                                                         volume_flux_node3[tx]) * dg_only +
                                                        ((1 - alpha_element) * shmem_split[thread, ty1] *
                                                         (1 - isequal(ty1, thread)) * # set diagonal elements to zeros
                                                         volume_flux_node1[tx] +
                                                         (1 - alpha_element) * shmem_split[thread, ty2] *
                                                         (1 - isequal(ty2, thread)) * # set diagonal elements to zeros
                                                         volume_flux_node2[tx] +
                                                         (1 - alpha_element) * shmem_split[thread, ty3] *
                                                         (1 - isequal(ty3, thread)) * # set diagonal elements to zeros                   
                                                         volume_flux_node3[tx]) * (1 - dg_only)
        end
    end

    # Finalize the values
    for tx in axes(du, 1)
        @inbounds du[tx, ty1, ty2, ty3, k] = shmem_value[tx, ty1, ty2, ty3]
    end

    return nothing
end

# Kernel for nonconservative DG-FV volume integrals
function volume_flux_integral_dgfv_fused_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                                 equations::AbstractEquations{3},
                                                 volume_flux_dg::Any, noncons_flux_dg::Any,
                                                 volume_flux_fv::Any, noncons_flux_fv::Any)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if idx <= size(du, 2)^3 * size(du, 5)
        j = rem(idx - 1, size(du, 2)^3)
        j1 = rem(j, size(du, 2)) + 1 # node in x direction, changes fastest
        j2 = rem(div(j, size(du, 2)), size(du, 2)) + 1 # node in y direction
        j3 = div(j, size(du, 2)^2) + 1 # node in z direction
        k = div(idx - 1, size(du, 2)^3) + 1 # element

        @inbounds alpha_element = alpha[k]
        dg_only = isapprox(alpha_element, 0, atol = atol)

        u_node = get_node_vars(u, equations, j1, j2, j3, k)
        du_node = zero(u_node) # initialize with zeros

        # DG part
        for ii in axes(du, 2)
            u_node1 = get_node_vars(u, equations, ii, j2, j3, k)
            u_node2 = get_node_vars(u, equations, j1, ii, j3, k)
            u_node3 = get_node_vars(u, equations, j1, j2, ii, k)

            volume_flux_node1 = volume_flux_dg(u_node, u_node1, 1, equations) *
                                derivative_split[j1, ii] * (1 - isequal(j1, ii)) # set diagonal elements to zeros
            volume_flux_node2 = volume_flux_dg(u_node, u_node2, 2, equations) *
                                derivative_split[j2, ii] * (1 - isequal(j2, ii)) # set diagonal elements to zeros
            volume_flux_node3 = volume_flux_dg(u_node, u_node3, 3, equations) *
                                derivative_split[j3, ii] * (1 - isequal(j3, ii)) # set diagonal elements to zeros

            noncons_flux_node1 = noncons_flux_dg(u_node, u_node1, 1, equations)
            noncons_flux_node2 = noncons_flux_dg(u_node, u_node2, 2, equations)
            noncons_flux_node3 = noncons_flux_dg(u_node, u_node3, 3, equations)

            @inbounds du_node += (volume_flux_node1 + volume_flux_node2 + volume_flux_node3 +
                                  0.5f0 *
                                  (derivative_split[j1, ii] * noncons_flux_node1 +
                                   derivative_split[j2, ii] * noncons_flux_node2 +
                                   derivative_split[j3, ii] * noncons_flux_node3)) * dg_only +
                                 ((1 - alpha_element) * volume_flux_node1 +
                                  (1 - alpha_element) * volume_flux_node2 +
                                  (1 - alpha_element) * volume_flux_node3 +
                                  0.5f0 * (1 - alpha_element) *
                                  (derivative_split[j1, ii] * noncons_flux_node1 +
                                   derivative_split[j2, ii] * noncons_flux_node2 +
                                   derivative_split[j3, ii] * noncons_flux_node3)) * (1 - dg_only)
        end

        # FV part: fluxes at the subcell interfaces on both sides, zero at element edges
        fstar1_L_node = zero(u_node)
        fstar1_R_node = zero(u_node)
        fstar2_L_node = zero(u_node)
        fstar2_R_node = zero(u_node)
        fstar3_L_node = zero(u_node)
        fstar3_R_node = zero(u_node)
        if j1 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1 + 1, j2, j3, k)
            f1_node = volume_flux_fv(u_node, u_rr, 1, equations)
            f1_L_node = noncons_flux_fv(u_node, u_rr, 1, equations)
            fstar1_L_node = f1_node + 0.5f0 * f1_L_node * (1 - dg_only)
        end
        if j1 > 1
            u_ll = get_node_vars(u, equations, j1 - 1, j2, j3, k)
            f1_node = volume_flux_fv(u_ll, u_node, 1, equations)
            f1_R_node = noncons_flux_fv(u_node, u_ll, 1, equations)
            fstar1_R_node = f1_node + 0.5f0 * f1_R_node * (1 - dg_only)
        end
        if j2 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1, j2 + 1, j3, k)
            f2_node = volume_flux_fv(u_node, u_rr, 2, equations)
            f2_L_node = noncons_flux_fv(u_node, u_rr, 2, equations)
            fstar2_L_node = f2_node + 0.5f0 * f2_L_node * (1 - dg_only)
        end
        if j2 > 1
            u_ll = get_node_vars(u, equations, j1, j2 - 1, j3, k)
            f2_node = volume_flux_fv(u_ll, u_node, 2, equations)
            f2_R_node = noncons_flux_fv(u_node, u_ll, 2, equations)
            fstar2_R_node = f2_node + 0.5f0 * f2_R_node * (1 - dg_only)
        end
        if j3 < size(du, 2)
            u_rr = get_node_vars(u, equations, j1, j2, j3 + 1, k)
            f3_node = volume_flux_fv(u_node, u_rr, 3, equations)
            f3_L_node = noncons_flux_fv(u_node, u_rr, 3, equations)
            fstar3_L_node = f3_node + 0.5f0 * f3_L_node * (1 - dg_only)
        end
        if j3 > 1
            u_ll = get_node_vars(u, equations, j1, j2, j3 - 1, k)
            f3_node = volume_flux_fv(u_ll, u_node, 3, equations)
            f3_R_node = noncons_flux_fv(u_node, u_ll, 3, equations)
            fstar3_R_node = f3_node + 0.5f0 * f3_R_node * (1 - dg_only)
        end

        @inbounds du_node += alpha_element *
                             (inverse_weights[j1] * (fstar1_L_node - fstar1_R_node) +
                              inverse_weights[j2] * (fstar2_L_node - fstar2_R_node) +
                              inverse_weights[j3] * (fstar3_L_node - fstar3_R_node)) * (1 - dg_only)

        for ii in Base.OneTo(nvariables(equations))
            @inbounds du[ii, j1, j2, j3, k] = du_node[ii]
        end
    end

    return nothing
end

# Kernel for nonconservative DG-FV volume integrals using shared memory
function volume_flux_integral_dgfv_kernel!(du, u, alpha, atol, derivative_split, inverse_weights,
                                           equations::AbstractEquations{3},
                                           volume_flux_dg::Any, noncons_flux_dg::Any,
                                           volume_flux_fv::Any, noncons_flux_fv::Any)
    # Set tile width
    tile_width = size(du, 2)
    offset = 0 # offset bytes for shared memory

    # Allocate dynamic shared memory
    shmem_split = CuDynamicSharedArray(eltype(du), (tile_width, tile_width))
    offset += sizeof(eltype(du)) * tile_width^2
    shmem_fstar1 = CuDynamicSharedArray(eltype(du),
                                        (size(du, 1), tile_width + 1, tile_width, tile_width, 2), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * (tile_width + 1) * tile_width * tile_width * 2
    shmem_fstar2 = CuDynamicSharedArray(eltype(du),
                                        (size(du, 1), tile_width, tile_width + 1, tile_width, 2), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * tile_width * (tile_width + 1) * tile_width * 2
    shmem_fstar3 = CuDynamicSharedArray(eltype(du),
                                        (size(du, 1), tile_width, tile_width, tile_width + 1, 2), offset)
    offset += sizeof(eltype(du)) * size(du, 1) * tile_width * tile_width * (tile_width + 1) * 2
    shmem_value = CuDynamicSharedArray(eltype(du),
                                       (size(du, 1), tile_width, tile_width, tile_width), offset)

    # Get thread and block indices only we need save registers
    ty = threadIdx().y
    k = blockIdx().x
    ty1 = div(ty - 1, tile_width^2) + 1
    ty2 = div(rem(ty - 1, tile_width^2), tile_width) + 1
    ty3 = rem(rem(ty - 1, tile_width^2), tile_width) + 1

    # Load global `derivative_split` into shared memory
    # Transposed load
    @inbounds shmem_split[ty1, ty2] = derivative_split[ty2, ty1]

    # Get variables for computation
    @inbounds alpha_element = alpha[k]
    dg_only = isapprox(alpha_element, 0, atol = atol)

    # Compute FV volume fluxes
    u_node = get_node_vars(u, equations, ty1, ty2, ty3, k)
    if ty1 + 1 <= tile_width
        f1_node = volume_flux_fv(u_node,
                                 get_node_vars(u, equations, ty1 + 1, ty2, ty3, k),
                                 1, equations)
        f1_L_node = noncons_flux_fv(u_node,
                                    get_node_vars(u, equations, ty1 + 1, ty2, ty3, k),
                                    1, equations)
        f1_R_node = noncons_flux_fv(get_node_vars(u, equations, ty1 + 1, ty2, ty3, k),
                                    u_node,
                                    1, equations)
    end
    if ty2 + 1 <= tile_width
        f2_node = volume_flux_fv(u_node,
                                 get_node_vars(u, equations, ty1, ty2 + 1, ty3, k),
                                 2, equations)
        f2_L_node = noncons_flux_fv(u_node,
                                    get_node_vars(u, equations, ty1, ty2 + 1, ty3, k),
                                    2, equations)
        f2_R_node = noncons_flux_fv(get_node_vars(u, equations, ty1, ty2 + 1, ty3, k),
                                    u_node,
                                    2, equations)
    end
    if ty3 + 1 <= tile_width
        f3_node = volume_flux_fv(u_node,
                                 get_node_vars(u, equations, ty1, ty2, ty3 + 1, k),
                                 3, equations)
        f3_L_node = noncons_flux_fv(u_node,
                                    get_node_vars(u, equations, ty1, ty2, ty3 + 1, k),
                                    3, equations)
        f3_R_node = noncons_flux_fv(get_node_vars(u, equations, ty1, ty2, ty3 + 1, k),
                                    u_node,
                                    3, equations)
    end

    # Initialize the values
    for tx in axes(du, 1)
        @inbounds begin
            # Initialize `du` with zeros
            shmem_value[tx, ty1, ty2, ty3] = zero(eltype(du))

            # TODO: Remove shared memory for `fstar` and use local memory

            # Initialize `fstar` side columns with zeros (1: left)
            shmem_fstar1[tx, 1, ty2, ty3, 1] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, ty2, ty3, 1] = zero(eltype(du))
            shmem_fstar2[tx, ty1, 1, ty3, 1] = zero(eltype(du))
            shmem_fstar2[tx, ty1, tile_width + 1, ty3, 1] = zero(eltype(du))
            shmem_fstar3[tx, ty1, ty2, 1, 1] = zero(eltype(du))
            shmem_fstar3[tx, ty1, ty2, tile_width + 1, 1] = zero(eltype(du))

            # Initialize `fstar` side columns with zeros (2: right)
            shmem_fstar1[tx, 1, ty2, ty3, 2] = zero(eltype(du))
            shmem_fstar1[tx, tile_width + 1, ty2, ty3, 2] = zero(eltype(du))
            shmem_fstar2[tx, ty1, 1, ty3, 2] = zero(eltype(du))
            shmem_fstar2[tx, ty1, tile_width + 1, ty3, 2] = zero(eltype(du))
            shmem_fstar3[tx, ty1, ty2, 1, 2] = zero(eltype(du))
            shmem_fstar3[tx, ty1, ty2, tile_width + 1, 2] = zero(eltype(du))
        end

        if ty1 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds begin
                shmem_fstar1[tx, ty1 + 1, ty2, ty3, 1] = f1_node[tx] + 0.5f0 * f1_L_node[tx] * (1 - dg_only)
                shmem_fstar1[tx, ty1 + 1, ty2, ty3, 2] = f1_node[tx] + 0.5f0 * f1_R_node[tx] * (1 - dg_only)
            end
        end
        if ty2 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds begin
                shmem_fstar2[tx, ty1, ty2 + 1, ty3, 1] = f2_node[tx] + 0.5f0 * f2_L_node[tx] * (1 - dg_only)
                shmem_fstar2[tx, ty1, ty2 + 1, ty3, 2] = f2_node[tx] + 0.5f0 * f2_R_node[tx] * (1 - dg_only)
            end
        end
        if ty3 + 1 <= tile_width
            # Set with FV volume fluxes
            @inbounds begin
                shmem_fstar3[tx, ty1, ty2, ty3 + 1, 1] = f3_node[tx] + 0.5f0 * f3_L_node[tx] * (1 - dg_only)
                shmem_fstar3[tx, ty1, ty2, ty3 + 1, 2] = f3_node[tx] + 0.5f0 * f3_R_node[tx] * (1 - dg_only)
            end
        end
    end

    sync_threads()

    # Contribute FV to the volume integrals
    for tx in axes(du, 1)
        @inbounds shmem_value[tx, ty1, ty2, ty3] += alpha_element *
                                                    (inverse_weights[ty1] *
                                                     (shmem_fstar1[tx, ty1 + 1, ty2, ty3, 1] - shmem_fstar1[tx, ty1, ty2, ty3, 2]) +
                                                     inverse_weights[ty2] *
                                                     (shmem_fstar2[tx, ty1, ty2 + 1, ty3, 1] - shmem_fstar2[tx, ty1, ty2, ty3, 2]) +
                                                     inverse_weights[ty3] *
                                                     (shmem_fstar3[tx, ty1, ty2, ty3 + 1, 1] - shmem_fstar3[tx, ty1, ty2, ty3, 2])) *
                                                    (1 - dg_only)
    end

    # Compute DG volume fluxes
    for thread in 1:tile_width
        volume_flux_node1 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, thread, ty2, ty3, k),
                                           1, equations)
        volume_flux_node2 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, ty1, thread, ty3, k),
                                           2, equations)
        volume_flux_node3 = volume_flux_dg(u_node,
                                           get_node_vars(u, equations, ty1, ty2, thread, k),
                                           3, equations)

        noncons_flux_node1 = noncons_flux_dg(u_node,
                                             get_node_vars(u, equations, thread, ty2, ty3, k),
                                             1, equations)
        noncons_flux_node2 = noncons_flux_dg(u_node,
                                             get_node_vars(u, equations, ty1, thread, ty3, k),
                                             2, equations)
        noncons_flux_node3 = noncons_flux_dg(u_node,
                                             get_node_vars(u, equations, ty1, ty2, thread, k),
                                             3, equations)

        # Contribute DG to the volume integrals
        for tx in axes(du, 1)
            @inbounds shmem_value[tx, ty1, ty2, ty3] += (volume_flux_node1[tx] * shmem_split[thread, ty1] *
                                                         (1 - isequal(ty1, thread)) + # set diagonal elements to zeros
                                                         volume_flux_node2[tx] * shmem_split[thread, ty2] *
                                                         (1 - isequal(ty2, thread)) + # set diagonal elements to zeros
                                                         volume_flux_node3[tx] * shmem_split[thread, ty3] *
                                                         (1 - isequal(ty3, thread)) + # set diagonal elements to zeros
                                                         0.5f0 *
                                                         (shmem_split[thread, ty1] * noncons_flux_node1[tx] +
                                                          shmem_split[thread, ty2] * noncons_flux_node2[tx] +
                                                          shmem_split[thread, ty3] * noncons_flux_node3[tx])) * dg_only +
                                                        ((1 - alpha_element) *
                                                         volume_flux_node1[tx] * shmem_split[thread, ty1] *
                                                         (1 - isequal(ty1, thread)) + # set diagonal elements to zeros
                                                         (1 - alpha_element) *
                                                         volume_flux_node2[tx] * shmem_split[thread, ty2] *
                                                         (1 - isequal(ty2, thread)) + # set diagonal elements to zeros
                                                         (1 - alpha_element) *
                                                         volume_flux_node3[tx] * shmem_split[thread, ty3] *
                                                         (1 - isequal(ty3, thread)) + # set diagonal elements to zeros
                                                         0.5f0 * (1 - alpha_element) *
                                                         (shmem_split[thread, ty1] * noncons_flux_node1[tx] +
                                                          shmem_split[thread, ty2] * noncons_flux_node2[tx] +
                                                          shmem_split[thread, ty3] * noncons_flux_node3[tx])) * (1 - dg_only)
        end
    end

    # Finalize the values
    for tx in axes(du, 1)
        @inbounds du[tx, ty1, ty2, ty3, k] = shmem_value[tx, ty1, ty2, ty3]
    end

    return nothing
end

# Kernel for prolonging two interfaces
function prolong_interfaces_kernel!(interfaces_u, u, neighbor_ids, orientations,
                                    equations::AbstractEquations{3})
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(interfaces_u, 2) * size(interfaces_u, 3)^2 && k <= size(interfaces_u, 5))
        u2 = size(u, 2) # size(interfaces_u, 3) == size(u, 2)

        j1 = div(j - 1, u2^2) + 1
        j2 = div(rem(j - 1, u2^2), u2) + 1
        j3 = rem(rem(j - 1, u2^2), u2) + 1

        @inbounds begin
            orientation = ldg_nc(orientations, k)
            left_element = ldg_nc(neighbor_ids, 1, k)
            right_element = ldg_nc(neighbor_ids, 2, k)

            interfaces_u[1, j1, j2, j3, k] = u[j1,
                                               isequal(orientation, 1) * u2 + isequal(orientation, 2) * j2 + isequal(orientation, 3) * j2,
                                               isequal(orientation, 1) * j2 + isequal(orientation, 2) * u2 + isequal(orientation, 3) * j3,
                                               isequal(orientation, 1) * j3 + isequal(orientation, 2) * j3 + isequal(orientation, 3) * u2,
                                               left_element]
            interfaces_u[2, j1, j2, j3, k] = u[j1,
                                               isequal(orientation, 1) + isequal(orientation, 2) * j2 + isequal(orientation, 3) * j2,
                                               isequal(orientation, 1) * j2 + isequal(orientation, 2) + isequal(orientation, 3) * j3,
                                               isequal(orientation, 1) * j3 + isequal(orientation, 2) * j3 + isequal(orientation, 3),
                                               right_element]
        end
    end

    return nothing
end

# Kernel for calculating surface fluxes 
function surface_flux_kernel!(surface_flux_arr, interfaces_u, orientations,
                              equations::AbstractEquations{3}, surface_flux::Any)
    j1 = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j2 = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (j1 <= size(surface_flux_arr, 2) && j2 <= size(surface_flux_arr, 3) &&
        k <= size(surface_flux_arr, 4))
        u_ll, u_rr = get_surface_node_vars(interfaces_u, equations, j1, j2, k)
        @inbounds orientation = ldg_nc(orientations, k)

        surface_flux_node = surface_flux(u_ll, u_rr, orientation, equations)

        for ii in axes(surface_flux_arr, 1)
            @inbounds surface_flux_arr[ii, j1, j2, k] = surface_flux_node[ii]
        end
    end

    return nothing
end

# Kernel for calculating surface and both nonconservative fluxes 
function surface_noncons_flux_kernel!(surface_flux_arr, noncons_left_arr, noncons_right_arr,
                                      interfaces_u, orientations, equations::AbstractEquations{3},
                                      surface_flux::Any, nonconservative_flux::Any)
    j1 = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j2 = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (j1 <= size(surface_flux_arr, 2) && j2 <= size(surface_flux_arr, 3) &&
        k <= size(surface_flux_arr, 4))
        u_ll, u_rr = get_surface_node_vars(interfaces_u, equations, j1, j2, k)
        @inbounds orientation = ldg_nc(orientations, k)

        surface_flux_node = surface_flux(u_ll, u_rr, orientation, equations)
        noncons_left_node = nonconservative_flux(u_ll, u_rr, orientation, equations)
        noncons_right_node = nonconservative_flux(u_rr, u_ll, orientation, equations)

        for ii in axes(surface_flux_arr, 1)
            @inbounds begin
                surface_flux_arr[ii, j1, j2, k] = surface_flux_node[ii]
                noncons_left_arr[ii, j1, j2, k] = noncons_left_node[ii]
                noncons_right_arr[ii, j1, j2, k] = noncons_right_node[ii]
            end
        end
    end

    return nothing
end

# Kernel for setting interface fluxes
function interface_flux_kernel!(surface_flux_values, surface_flux_arr, neighbor_ids, orientations,
                                equations::AbstractEquations{3})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_arr, 2)^2 &&
        k <= size(surface_flux_arr, 4))
        j1 = div(j - 1, size(surface_flux_arr, 2)) + 1
        j2 = rem(j - 1, size(surface_flux_arr, 2)) + 1

        @inbounds begin
            left_id = ldg_nc(neighbor_ids, 1, k)
            right_id = ldg_nc(neighbor_ids, 2, k)

            left_direction = 2 * ldg_nc(orientations, k)
            right_direction = 2 * ldg_nc(orientations, k) - 1

            surface_flux_values[i, j1, j2, left_direction, left_id] = surface_flux_arr[i, j1, j2, k]
            surface_flux_values[i, j1, j2, right_direction, right_id] = surface_flux_arr[i, j1, j2, k]
        end
    end

    return nothing
end

# Kernel for setting interface fluxes
function interface_flux_kernel!(surface_flux_values, surface_flux_arr, noncons_left_arr,
                                noncons_right_arr, neighbor_ids, orientations,
                                equations::AbstractEquations{3})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_arr, 2)^2 &&
        k <= size(surface_flux_arr, 4))
        j1 = div(j - 1, size(surface_flux_arr, 2)) + 1
        j2 = rem(j - 1, size(surface_flux_arr, 2)) + 1

        @inbounds begin
            left_id = ldg_nc(neighbor_ids, 1, k)
            right_id = ldg_nc(neighbor_ids, 2, k)

            left_direction = 2 * ldg_nc(orientations, k)
            right_direction = 2 * ldg_nc(orientations, k) - 1

            surface_flux_values[i, j1, j2, left_direction, left_id] = surface_flux_arr[i, j1, j2, k] +
                                                                      0.5f0 *
                                                                      noncons_left_arr[i, j1, j2, k]
            surface_flux_values[i, j1, j2, right_direction, right_id] = surface_flux_arr[i, j1, j2, k] +
                                                                        0.5f0 *
                                                                        noncons_right_arr[i, j1, j2, k]
        end
    end

    return nothing
end

# Kernel for prolonging two boundaries
function prolong_boundaries_kernel!(boundaries_u, u, neighbor_ids, neighbor_sides, orientations,
                                    equations::AbstractEquations{3})
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(boundaries_u, 2) * size(boundaries_u, 3)^2 && k <= size(boundaries_u, 5))
        u2 = size(u, 2) # size(boundaries_u, 3) == size(u, 2)

        j1 = div(j - 1, u2^2) + 1
        j2 = div(rem(j - 1, u2^2), u2) + 1
        j3 = rem(rem(j - 1, u2^2), u2) + 1

        @inbounds begin
            element = ldg_nc(neighbor_ids, k)
            side = ldg_nc(neighbor_sides, k)
            orientation = ldg_nc(orientations, k)

            boundaries_u[1, j1, j2, j3, k] = u[j1,
                                               isequal(orientation, 1) * u2 + isequal(orientation, 2) * j2 + isequal(orientation, 3) * j2,
                                               isequal(orientation, 1) * j2 + isequal(orientation, 2) * u2 + isequal(orientation, 3) * j3,
                                               isequal(orientation, 1) * j3 + isequal(orientation, 2) * j3 + isequal(orientation, 3) * u2,
                                               element] * (2 - side) # Set to 0 instead of NaN
            boundaries_u[2, j1, j2, j3, k] = u[j1,
                                               isequal(orientation, 1) + isequal(orientation, 2) * j2 + isequal(orientation, 3) * j2,
                                               isequal(orientation, 1) * j2 + isequal(orientation, 2) + isequal(orientation, 3) * j3,
                                               isequal(orientation, 1) * j3 + isequal(orientation, 2) * j3 + isequal(orientation, 3),
                                               element] * (side - 1) # Set to 0 instead of NaN
        end
    end

    return nothing
end

# Kernel for calculating boundary fluxes
function boundary_flux_kernel!(surface_flux_values, boundaries_u, node_coordinates, t, boundary_arr,
                               indices_arr, neighbor_ids, neighbor_sides, orientations,
                               boundary_conditions::NamedTuple, equations::AbstractEquations{3},
                               surface_flux::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(surface_flux_values, 2)^2 && k <= length(boundary_arr))
        j1 = div(j - 1, size(surface_flux_values, 2)) + 1
        j2 = rem(j - 1, size(surface_flux_values, 2)) + 1

        @inbounds begin
            boundary = boundary_arr[k]
            direction = (indices_arr[1] <= boundary) + (indices_arr[2] <= boundary) +
                        (indices_arr[3] <= boundary) + (indices_arr[4] <= boundary) +
                        (indices_arr[5] <= boundary) + (indices_arr[6] <= boundary)

            neighbor = ldg_nc(neighbor_ids, boundary)
            side = ldg_nc(neighbor_sides, boundary)
            orientation = ldg_nc(orientations, boundary)
        end

        u_ll, u_rr = get_surface_node_vars(boundaries_u, equations, j1, j2, boundary)
        u_inner = (2 - side) * u_ll + (side - 1) * u_rr
        x = get_node_coords(node_coordinates, equations, j1, j2, boundary)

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
        elseif direction == 4
            boundary_flux_node = boundary_conditions[4](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        elseif direction == 5
            boundary_flux_node = boundary_conditions[5](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        else
            boundary_flux_node = boundary_conditions[6](u_inner, orientation,
                                                        direction, x, t, surface_flux, equations)
        end

        for ii in axes(surface_flux_values, 1)
            # `boundary_flux_node` can be nothing if periodic boundary condition is applied
            @inbounds surface_flux_values[ii, j1, j2, direction, neighbor] = isnothing(boundary_flux_node) ? # bad
                                                                             surface_flux_values[ii, j1,
                                                                                                 j2,
                                                                                                 direction,
                                                                                                 neighbor] :
                                                                             boundary_flux_node[ii]
        end
    end

    return nothing
end

# Kernel for copying data small to small on mortars
function prolong_mortars_small2small_kernel!(u_upper_left, u_upper_right, u_lower_left,
                                             u_lower_right, u, neighbor_ids, large_sides,
                                             orientations)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(u_upper_left, 2) && j <= size(u_upper_left, 3)^2 && k <= size(u_upper_left, 5))
        u2 = size(u, 2) # same as size(u, 2)

        j1 = div(j - 1, u2) + 1
        j2 = rem(j - 1, u2) + 1

        @inbounds begin
            large_side = ldg_nc(large_sides, k)
            orientation = ldg_nc(orientations, k)

            lower_left_element = ldg_nc(neighbor_ids, 1, k)
            lower_right_element = ldg_nc(neighbor_ids, 2, k)
            upper_left_element = ldg_nc(neighbor_ids, 3, k)
            upper_right_element = ldg_nc(neighbor_ids, 4, k)

            # Short index representation on large_side = 1
            idx1 = isequal(orientation, 1) + isequal(orientation, 2) * j1 + isequal(orientation, 3) * j1
            idx2 = isequal(orientation, 1) * j1 + isequal(orientation, 2) + isequal(orientation, 3) * j2
            idx3 = isequal(orientation, 1) * j2 + isequal(orientation, 2) * j2 + isequal(orientation, 3)

            # Short index representation on large_side = 2
            idx4 = isequal(orientation, 1) * u2 + isequal(orientation, 2) * j1 + isequal(orientation, 3) * j1
            idx5 = isequal(orientation, 1) * j1 + isequal(orientation, 2) * u2 + isequal(orientation, 3) * j2
            idx6 = isequal(orientation, 1) * j2 + isequal(orientation, 2) * j2 + isequal(orientation, 3) * u2

            u_upper_left[2, i, j1, j2, k] = u[i, idx1, idx2, idx3, upper_left_element] * (2 - large_side)
            u_upper_right[2, i, j1, j2, k] = u[i, idx1, idx2, idx3, upper_right_element] * (2 - large_side)
            u_lower_left[2, i, j1, j2, k] = u[i, idx1, idx2, idx3, lower_left_element] * (2 - large_side)
            u_lower_right[2, i, j1, j2, k] = u[i, idx1, idx2, idx3, lower_right_element] * (2 - large_side)

            u_upper_left[1, i, j1, j2, k] = u[i, idx4, idx5, idx6, upper_left_element] * (large_side - 1)
            u_upper_right[1, i, j1, j2, k] = u[i, idx4, idx5, idx6, upper_right_element] * (large_side - 1)
            u_lower_left[1, i, j1, j2, k] = u[i, idx4, idx5, idx6, lower_left_element] * (large_side - 1)
            u_lower_right[1, i, j1, j2, k] = u[i, idx4, idx5, idx6, lower_right_element] * (large_side - 1)
        end
    end

    return nothing
end

# Kernel for interpolating data large to small on mortars - step 1
function prolong_mortars_large2small_kernel!(tmp_upper_left, tmp_upper_right, tmp_lower_left,
                                             tmp_lower_right, u, forward_upper, forward_lower,
                                             neighbor_ids, large_sides, orientations)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(tmp_upper_left, 2) && j <= size(tmp_upper_left, 3)^2 && k <= size(tmp_upper_left, 5))
        u2 = size(tmp_upper_left, 3) # same as size(u, 2)

        j1 = div(j - 1, u2) + 1
        j2 = rem(j - 1, u2) + 1

        @inbounds begin
            large_side = ldg_nc(large_sides, k)
            orientation = ldg_nc(orientations, k)
            large_element = ldg_nc(neighbor_ids, 5, k)
        end

        leftright = large_side

        for j1j1 in axes(forward_lower, 2)
            # Short index representation on large_side = 1
            idx1 = isequal(orientation, 1) * u2 + isequal(orientation, 2) * j1j1 + isequal(orientation, 3) * j1j1
            idx2 = isequal(orientation, 1) * j1j1 + isequal(orientation, 2) * u2 + isequal(orientation, 3) * j2
            idx3 = isequal(orientation, 1) * j2 + isequal(orientation, 2) * j2 + isequal(orientation, 3) * u2

            # Short index representation on large_side = 2
            idx4 = isequal(orientation, 1) + isequal(orientation, 2) * j1j1 + isequal(orientation, 3) * j1j1
            idx5 = isequal(orientation, 1) * j1j1 + isequal(orientation, 2) + isequal(orientation, 3) * j2
            idx6 = isequal(orientation, 1) * j2 + isequal(orientation, 2) * j2 + isequal(orientation, 3)

            @inbounds begin
                tmp_upper_left[leftright, i, j1, j2, k] += forward_lower[j1, j1j1] *
                                                           (u[i, idx1, idx2, idx3, large_element] * (2 - large_side) +
                                                            u[i, idx4, idx5, idx6, large_element] * (large_side - 1))

                tmp_upper_right[leftright, i, j1, j2, k] += forward_upper[j1, j1j1] *
                                                            (u[i, idx1, idx2, idx3, large_element] * (2 - large_side) +
                                                             u[i, idx4, idx5, idx6, large_element] * (large_side - 1))

                tmp_lower_left[leftright, i, j1, j2, k] += forward_lower[j1, j1j1] *
                                                           (u[i, idx1, idx2, idx3, large_element] * (2 - large_side) +
                                                            u[i, idx4, idx5, idx6, large_element] * (large_side - 1))

                tmp_lower_right[leftright, i, j1, j2, k] += forward_upper[j1, j1j1] *
                                                            (u[i, idx1, idx2, idx3, large_element] * (2 - large_side) +
                                                             u[i, idx4, idx5, idx6, large_element] * (large_side - 1))
            end
        end
    end

    return nothing
end

# Kernel for interpolating data large to small on mortars - step 2
function prolong_mortars_large2small_kernel!(u_upper_left, u_upper_right, u_lower_left,
                                             u_lower_right, tmp_upper_left, tmp_upper_right,
                                             tmp_lower_left, tmp_lower_right, forward_upper,
                                             forward_lower, large_sides)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(u_upper_left, 2) && j <= size(u_upper_left, 3)^2 &&
        k <= size(u_upper_left, 5))
        u2 = size(u_upper_left, 3) # size(u_upper_left, 3) == size(u, 2)

        j1 = div(j - 1, u2) + 1
        j2 = rem(j - 1, u2) + 1

        @inbounds leftright = ldg_nc(large_sides, k)

        for j2j2 in axes(forward_upper, 2)
            @inbounds begin
                u_upper_left[leftright, i, j1, j2, k] += forward_upper[j2, j2j2] *
                                                         tmp_upper_left[leftright, i, j1, j2j2, k]

                u_upper_right[leftright, i, j1, j2, k] += forward_upper[j2, j2j2] *
                                                          tmp_upper_right[leftright, i, j1, j2j2, k]

                u_lower_left[leftright, i, j1, j2, k] += forward_lower[j2, j2j2] *
                                                         tmp_lower_left[leftright, i, j1, j2j2, k]

                u_lower_right[leftright, i, j1, j2, k] += forward_lower[j2, j2j2] *
                                                          tmp_lower_right[leftright, i, j1, j2j2, k]
            end
        end
    end

    return nothing
end

# Kernel for calculating mortar fluxes
function mortar_flux_kernel!(fstar_primary_upper_left, fstar_primary_upper_right,
                             fstar_primary_lower_left, fstar_primary_lower_right,
                             fstar_secondary_upper_left, fstar_secondary_upper_right,
                             fstar_secondary_lower_left, fstar_seondary_lower_right,
                             u_upper_left, u_upper_right, u_lower_left, u_lower_right, orientations,
                             equations::AbstractEquations{3}, surface_flux::Any)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(u_upper_left, 3) && j <= size(u_upper_left, 4) && k <= length(orientations))
        u_upper_left_ll, u_upper_left_rr = get_surface_node_vars(u_upper_left, equations, i, j, k)
        u_upper_right_ll, u_upper_right_rr = get_surface_node_vars(u_upper_right, equations, i, j, k)
        u_lower_left_ll, u_lower_left_rr = get_surface_node_vars(u_lower_left, equations, i, j, k)
        u_lower_right_ll, u_lower_right_rr = get_surface_node_vars(u_lower_right, equations, i, j, k)

        @inbounds orientation = ldg_nc(orientations, k)

        flux_upper_left_node = surface_flux(u_upper_left_ll, u_upper_left_rr, orientation,
                                            equations)
        flux_upper_right_node = surface_flux(u_upper_right_ll, u_upper_right_rr, orientation,
                                             equations)
        flux_lower_left_node = surface_flux(u_lower_left_ll, u_lower_left_rr, orientation,
                                            equations)
        flux_lower_right_node = surface_flux(u_lower_right_ll, u_lower_right_rr, orientation,
                                             equations)

        for ii in axes(fstar_primary_upper_left, 1)
            @inbounds begin
                fstar_primary_upper_left[ii, i, j, k] = flux_upper_left_node[ii]
                fstar_primary_upper_right[ii, i, j, k] = flux_upper_right_node[ii]

                fstar_primary_lower_left[ii, i, j, k] = flux_lower_left_node[ii]
                fstar_primary_lower_right[ii, i, j, k] = flux_lower_right_node[ii]

                fstar_secondary_upper_left[ii, i, j, k] = flux_upper_left_node[ii]
                fstar_secondary_upper_right[ii, i, j, k] = flux_upper_right_node[ii]

                fstar_secondary_lower_left[ii, i, j, k] = flux_lower_left_node[ii]
                fstar_seondary_lower_right[ii, i, j, k] = flux_lower_right_node[ii]
            end
        end
    end

    return nothing
end

# Kernel for calculating mortar fluxes and adding nonconservative fluxes
function mortar_flux_kernel!(fstar_primary_upper_left, fstar_primary_upper_right,
                             fstar_primary_lower_left, fstar_primary_lower_right,
                             fstar_secondary_upper_left, fstar_secondary_upper_right,
                             fstar_secondary_lower_left, fstar_seondary_lower_right,
                             u_upper_left, u_upper_right, u_lower_left, u_lower_right, orientations,
                             large_sides, equations::AbstractEquations{3}, surface_flux::Any,
                             nonconservative_flux::Any)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(u_upper_left, 3) && j <= size(u_upper_left, 4) && k <= length(orientations))
        u_upper_left_ll, u_upper_left_rr = get_surface_node_vars(u_upper_left, equations, i, j, k)
        u_upper_right_ll, u_upper_right_rr = get_surface_node_vars(u_upper_right, equations, i, j, k)
        u_lower_left_ll, u_lower_left_rr = get_surface_node_vars(u_lower_left, equations, i, j, k)
        u_lower_right_ll, u_lower_right_rr = get_surface_node_vars(u_lower_right, equations, i, j, k)

        @inbounds begin
            orientation = ldg_nc(orientations, k)
            large_side = ldg_nc(large_sides, k)
        end

        flux_upper_left_node = surface_flux(u_upper_left_ll, u_upper_left_rr, orientation,
                                            equations)
        flux_upper_right_node = surface_flux(u_upper_right_ll, u_upper_right_rr, orientation,
                                             equations)
        flux_lower_left_node = surface_flux(u_lower_left_ll, u_lower_left_rr, orientation,
                                            equations)
        flux_lower_right_node = surface_flux(u_lower_right_ll, u_lower_right_rr, orientation,
                                             equations)

        for ii in axes(fstar_primary_upper_left, 1)
            @inbounds begin
                fstar_primary_upper_left[ii, i, j, k] = flux_upper_left_node[ii]
                fstar_primary_upper_right[ii, i, j, k] = flux_upper_right_node[ii]

                fstar_primary_lower_left[ii, i, j, k] = flux_lower_left_node[ii]
                fstar_primary_lower_right[ii, i, j, k] = flux_lower_right_node[ii]

                fstar_secondary_upper_left[ii, i, j, k] = flux_upper_left_node[ii]
                fstar_secondary_upper_right[ii, i, j, k] = flux_upper_right_node[ii]

                fstar_secondary_lower_left[ii, i, j, k] = flux_lower_left_node[ii]
                fstar_seondary_lower_right[ii, i, j, k] = flux_lower_right_node[ii]
            end
        end

        u_upper_left1 = (2 - large_side) * u_upper_left_ll + (large_side - 1) * u_upper_left_rr
        u_upper_left2 = (large_side - 1) * u_upper_left_ll + (2 - large_side) * u_upper_left_rr

        u_upper_right1 = (2 - large_side) * u_upper_right_ll + (large_side - 1) * u_upper_right_rr
        u_upper_right2 = (large_side - 1) * u_upper_right_ll + (2 - large_side) * u_upper_right_rr

        u_lower_left1 = (2 - large_side) * u_lower_left_ll + (large_side - 1) * u_lower_left_rr
        u_lower_left2 = (large_side - 1) * u_lower_left_ll + (2 - large_side) * u_lower_left_rr

        u_lower_right1 = (2 - large_side) * u_lower_right_ll + (large_side - 1) * u_lower_right_rr
        u_lower_right2 = (large_side - 1) * u_lower_right_ll + (2 - large_side) * u_lower_right_rr

        # Nonconservative fluxes take the receiving element's state first.
        # Primary fluxes go to the small elements; secondary fluxes to the large element.
        noncons_flux_primary_upper_left = nonconservative_flux(u_upper_left2, u_upper_left1,
                                                               orientation, equations)
        noncons_flux_primary_upper_right = nonconservative_flux(u_upper_right2, u_upper_right1,
                                                                orientation, equations)
        noncons_flux_primary_lower_left = nonconservative_flux(u_lower_left2, u_lower_left1,
                                                               orientation, equations)
        noncons_flux_primary_lower_right = nonconservative_flux(u_lower_right2, u_lower_right1,
                                                                orientation, equations)
        noncons_flux_secondary_upper_left = nonconservative_flux(u_upper_left1, u_upper_left2,
                                                                 orientation, equations)
        noncons_flux_secondary_upper_right = nonconservative_flux(u_upper_right1, u_upper_right2,
                                                                  orientation, equations)
        noncons_flux_secondary_lower_left = nonconservative_flux(u_lower_left1, u_lower_left2,
                                                                 orientation, equations)
        noncons_flux_secondary_lower_right = nonconservative_flux(u_lower_right1, u_lower_right2,
                                                                  orientation, equations)

        for ii in axes(fstar_primary_upper_left, 1)
            @inbounds begin
                fstar_primary_upper_left[ii, i, j, k] += 0.5f0 * noncons_flux_primary_upper_left[ii]
                fstar_primary_upper_right[ii, i, j, k] += 0.5f0 * noncons_flux_primary_upper_right[ii]

                fstar_primary_lower_left[ii, i, j, k] += 0.5f0 * noncons_flux_primary_lower_left[ii]
                fstar_primary_lower_right[ii, i, j, k] += 0.5f0 * noncons_flux_primary_lower_right[ii]

                fstar_secondary_upper_left[ii, i, j, k] += 0.5f0 * noncons_flux_secondary_upper_left[ii]
                fstar_secondary_upper_right[ii, i, j, k] += 0.5f0 * noncons_flux_secondary_upper_right[ii]

                fstar_secondary_lower_left[ii, i, j, k] += 0.5f0 * noncons_flux_secondary_lower_left[ii]
                fstar_seondary_lower_right[ii, i, j, k] += 0.5f0 * noncons_flux_secondary_lower_right[ii]
            end
        end
    end

    return nothing
end

# Kernel for copying mortar fluxes small to small and small to large - step 1
function mortar_flux_copy_to_kernel!(surface_flux_values, tmp_upper_left, tmp_upper_right,
                                     tmp_lower_left, tmp_lower_right,
                                     fstar_primary_upper_left, fstar_primary_upper_right,
                                     fstar_primary_lower_left, fstar_primary_lower_right,
                                     fstar_secondary_upper_left, fstar_secondary_upper_right,
                                     fstar_secondary_lower_left, fstar_secondary_lower_right,
                                     reverse_upper, reverse_lower, neighbor_ids, large_sides,
                                     orientations)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_values, 2)^2 &&
        k <= length(orientations))
        j1 = div(j - 1, size(surface_flux_values, 2)) + 1
        j2 = rem(j - 1, size(surface_flux_values, 2)) + 1

        @inbounds begin
            lower_left_element = ldg_nc(neighbor_ids, 1, k)
            lower_right_element = ldg_nc(neighbor_ids, 2, k)
            upper_left_element = ldg_nc(neighbor_ids, 3, k)
            upper_right_element = ldg_nc(neighbor_ids, 4, k)
            large_element = ldg_nc(neighbor_ids, 5, k)

            large_side = ldg_nc(large_sides, k)
            orientation = ldg_nc(orientations, k)
        end

        # Use simple math expression to enhance the performance (against control flow), 
        # it is equivalent to, `isequal(large_side, 1) * isequal(orientation, 1) * 1 +
        #                       isequal(large_side, 1) * isequal(orientation, 2) * 3 +
        #                       isequal(large_side, 1) * isequal(orientation, 3) * 5 +
        #                       isequal(large_side, 2) * isequal(orientation, 1) * 2 +
        #                       isequal(large_side, 2) * isequal(orientation, 2) * 4 +
        #                       isequal(large_side, 2) * isequal(orientation, 3) * 6`.
        # Please also check the original code in Trixi.jl when you modify this code.
        direction = 2 * orientation + large_side - 2

        @inbounds begin
            surface_flux_values[i, j1, j2, direction, upper_left_element] = fstar_primary_upper_left[i, j1, j2, k]
            surface_flux_values[i, j1, j2, direction, upper_right_element] = fstar_primary_upper_right[i, j1, j2, k]
            surface_flux_values[i, j1, j2, direction, lower_left_element] = fstar_primary_lower_left[i, j1, j2, k]
            surface_flux_values[i, j1, j2, direction, lower_right_element] = fstar_primary_lower_right[i, j1, j2, k]
        end

        # Use simple math expression to enhance the performance (against control flow), 
        # it is equivalent to, `isequal(large_side, 1) * isequal(orientation, 1) * 2 +
        #                       isequal(large_side, 1) * isequal(orientation, 2) * 4 +
        #                       isequal(large_side, 1) * isequal(orientation, 3) * 6 +
        #                       isequal(large_side, 2) * isequal(orientation, 1) * 1 +
        #                       isequal(large_side, 2) * isequal(orientation, 2) * 3 +
        #                       isequal(large_side, 2) * isequal(orientation, 3) * 5`.
        # Please also check the original code in Trixi.jl when you modify this code.
        direction = 2 * orientation - large_side + 1

        for j1j1 in axes(reverse_upper, 2)
            @inbounds begin
                tmp_upper_left[i, j1, j2, direction, large_element] += reverse_lower[j1, j1j1] *
                                                                       fstar_secondary_upper_left[i, j1j1, j2, k]
                tmp_upper_right[i, j1, j2, direction, large_element] += reverse_upper[j1, j1j1] *
                                                                        fstar_secondary_upper_right[i, j1j1, j2, k]
                tmp_lower_left[i, j1, j2, direction, large_element] += reverse_lower[j1, j1j1] *
                                                                       fstar_secondary_lower_left[i, j1j1, j2, k]
                tmp_lower_right[i, j1, j2, direction, large_element] += reverse_upper[j1, j1j1] *
                                                                        fstar_secondary_lower_right[i, j1j1, j2, k]
            end
        end
    end

    return nothing
end

# Kernel for copying mortar fluxes small to small and small to large - step 2
function mortar_flux_copy_to_kernel!(surface_flux_values, tmp_surface_flux_values, tmp_upper_left,
                                     tmp_upper_right, tmp_lower_left, tmp_lower_right,
                                     reverse_upper, reverse_lower, neighbor_ids, large_sides,
                                     orientations, equations::AbstractEquations{3})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(surface_flux_values, 1) && j <= size(surface_flux_values, 2)^2 &&
        k <= length(orientations))
        j1 = div(j - 1, size(surface_flux_values, 2)) + 1
        j2 = rem(j - 1, size(surface_flux_values, 2)) + 1

        @inbounds begin
            large_element = ldg_nc(neighbor_ids, 5, k)
            large_side = ldg_nc(large_sides, k)
            orientation = ldg_nc(orientations, k)
        end

        # See step 1 for the explanation of the following expression
        direction = 2 * orientation - large_side + 1

        for j2j2 in axes(reverse_lower, 2)
            @inbounds begin
                tmp_surface_flux_values[i, j1, j2, direction, large_element] += reverse_upper[j2, j2j2] *
                                                                                tmp_upper_left[i, j1, j2j2,
                                                                                               direction,
                                                                                               large_element]
                tmp_surface_flux_values[i, j1, j2, direction, large_element] += reverse_upper[j2, j2j2] *
                                                                                tmp_upper_right[i, j1, j2j2,
                                                                                                direction,
                                                                                                large_element]
                tmp_surface_flux_values[i, j1, j2, direction, large_element] += reverse_lower[j2, j2j2] *
                                                                                tmp_lower_left[i, j1, j2j2,
                                                                                               direction,
                                                                                               large_element]
                tmp_surface_flux_values[i, j1, j2, direction, large_element] += reverse_lower[j2, j2j2] *
                                                                                tmp_lower_right[i, j1, j2j2,
                                                                                                direction,
                                                                                                large_element]
            end
        end

        @inbounds surface_flux_values[i, j1, j2, direction, large_element] = tmp_surface_flux_values[i, j1, j2,
                                                                                                     direction,
                                                                                                     large_element]
    end

    return nothing
end

# Kernel for calculating surface integrals
function surface_integral_kernel!(du, inverse_weights, surface_flux_values,
                                  equations::AbstractEquations{3})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2)^3 && k <= size(du, 5))
        u2 = size(du, 2) # size(du, 2) == size(u, 2)

        j1 = div(j - 1, u2^2) + 1
        j2 = div(rem(j - 1, u2^2), u2) + 1
        j3 = rem(rem(j - 1, u2^2), u2) + 1

        @inbounds begin
            du[i, j1, j2, j3, k] -= (surface_flux_values[i, j2, j3, 1, k] * isequal(j1, 1) +
                                     surface_flux_values[i, j1, j3, 3, k] * isequal(j2, 1) +
                                     surface_flux_values[i, j1, j2, 5, k] * isequal(j3, 1)) *
                                    inverse_weights[1]
            du[i, j1, j2, j3, k] += (surface_flux_values[i, j2, j3, 2, k] * isequal(j1, u2) +
                                     surface_flux_values[i, j1, j3, 4, k] * isequal(j2, u2) +
                                     surface_flux_values[i, j1, j2, 6, k] * isequal(j3, u2)) *
                                    inverse_weights[end]
        end
    end

    return nothing
end

# Kernel for applying inverse Jacobian 
function jacobian_kernel!(du, inverse_jacobian, equations::AbstractEquations{3})
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z

    if (i <= size(du, 1) && j <= size(du, 2)^3 && k <= size(du, 5))
        u2 = size(du, 2) # size(du, 2) == size(u, 2)

        j1 = div(j - 1, u2^2) + 1
        j2 = div(rem(j - 1, u2^2), u2) + 1
        j3 = rem(rem(j - 1, u2^2), u2) + 1

        @inbounds du[i, j1, j2, j3, k] *= -ldg_nc(inverse_jacobian, k)
    end

    return nothing
end

# Kernel for calculating source terms
function source_terms_kernel!(du, u, node_coordinates, t, equations::AbstractEquations{3},
                              source_terms::Any)
    j = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    k = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if (j <= size(du, 2)^3 && k <= size(du, 5))
        u2 = size(u, 2) # size(du, 2) == size(u, 2)

        j1 = div(j - 1, u2^2) + 1
        j2 = div(rem(j - 1, u2^2), u2) + 1
        j3 = rem(rem(j - 1, u2^2), u2) + 1

        u_local = get_node_vars(u, equations, j1, j2, j3, k)
        x_local = get_node_coords(node_coordinates, equations, j1, j2, j3, k)

        source_terms_node = source_terms(u_local, x_local, t, equations)

        for ii in axes(du, 1)
            @inbounds du[ii, j1, j2, j3, k] += source_terms_node[ii]
        end
    end

    return nothing
end
