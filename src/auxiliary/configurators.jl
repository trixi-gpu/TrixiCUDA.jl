# Block sizes for kernel launches: elements per block for the shared-memory kernels, and threads per
# block and number of blocks for all other kernels.

# Number of whole elements per block for the shared-memory kernels: the fewest that fill the warps.
# Returns `nothing` if not even one element fits. Must stay `:foldable`, because the result is used
# as `Val(E)` and has to be known at compile time.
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

# Number of rows (of `width` threads each) per block that fills the warps best. Same rule as
# `shmem_elements`, without shared memory.
function rows_per_block(width::Int, rows::Int)
    max_rows = clamp(fld(STATIC_MAX_PACKED_THREADS_PER_BLOCK, width), 1, rows)

    best_n, best_use = max_rows, 0.0
    for n in 1:max_rows
        warps_per_block = cld(width * n, STATIC_WARP_SIZE)
        STATIC_WARP_SIZE * warps_per_block >= STATIC_MIN_THREADS_PER_BLOCK || continue # too small

        # Share of lanes that work, over all blocks (the last one may be smaller)
        full_blocks, rest = divrem(rows, n)
        warps = full_blocks * warps_per_block + cld(width * rest, STATIC_WARP_SIZE)
        use = width * rows / (STATIC_WARP_SIZE * warps)

        use >= MIN_LANE_USE && return n # good enough
        use > best_use && ((best_n, best_use) = (n, use))
    end
    return best_n
end

# 1D kernel configurator: use the smallest block that can fill an SM.
function kernel_configurator_1d(kernel::HostKernel, x::Int)
    threads = min(x, STATIC_MIN_THREADS_PER_BLOCK) # fewer if there are fewer items

    return (threads = threads, blocks = cld(x, threads))
end

# 2D kernel configurator: x nodes for each of y elements (or interfaces, boundaries, mortars).
function kernel_configurator_2d(kernel::HostKernel, x::Int, y::Int)
    if x <= STATIC_MAX_PACKED_THREADS_PER_BLOCK
        # Pack whole elements into a block.
        threads_x, threads_y = x, rows_per_block(x, y)
    else
        # Split one element across several blocks.
        threads_x, threads_y = rows_per_block(1, x), 1
    end

    # Too many blocks in y: take more elements per block, and split their nodes across blocks in x.
    if cld(y, threads_y) > STATIC_MAX_BLOCKS_YZ
        threads_y *= cld(y, threads_y * STATIC_MAX_BLOCKS_YZ)
        threads_x = rows_per_block(threads_y, x)
    end

    threads = (threads_x, threads_y)
    return (threads = threads, blocks = cld.((x, y), threads))
end

# 3D kernel configurator: x * y items (e.g. variables and nodes) for each of z elements (or
# interfaces, boundaries, mortars). x is never split.
function kernel_configurator_3d(kernel::HostKernel, x::Int, y::Int, z::Int)
    if x * y <= STATIC_MAX_PACKED_THREADS_PER_BLOCK
        # Pack whole elements into a block.
        threads_y, threads_z = y, rows_per_block(x * y, z)
    else
        # Split one element across several blocks.
        threads_y, threads_z = rows_per_block(x, y), 1
    end

    # Too many blocks in z: take more elements per block, and split their nodes across blocks in y.
    if cld(z, threads_z) > STATIC_MAX_BLOCKS_YZ
        threads_z *= cld(z, threads_z * STATIC_MAX_BLOCKS_YZ)
        threads_y = rows_per_block(x * threads_z, y)
    end

    threads = (x, threads_y, threads_z)
    return (threads = threads, blocks = cld.((x, y, z), threads))
end
