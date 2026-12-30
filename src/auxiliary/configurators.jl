# Kernel configurators choose the threads per block and the number of blocks of a launch.
#
# Every 32 consecutive threads of a block form a warp, numbered with x fastest, and idle lanes of a
# warp are wasted. So blocks take exactly the threads they need in x and fill their warps with rows
# (y) and layers (z): a (4, 16, 1) block is two full warps. The shape does not depend on the kernel,
# because every kernel has enough registers for blocks of up to 256 threads.

# Rows per block for a launch over `rows` rows of `width` threads: the fewest rows that give at least
# two warps with at least `MIN_LANE_USE` of the lanes at work, in at most 256 threads. If there is no
# such number, the one with the best lane use. Same rule as `shmem_elements`, without shared memory.
function rows_per_block(width::Int, rows::Int)
    max_rows = clamp(fld(STATIC_MAX_PACKED_THREADS_PER_BLOCK, width), 1, max(rows, 1))

    best_n, best_use = max_rows, 0.0
    for n in 1:max_rows
        warps_per_block = cld(width * n, STATIC_WARP_SIZE)
        STATIC_WARP_SIZE * warps_per_block >= STATIC_MIN_THREADS_PER_BLOCK || continue

        full_blocks, rest = divrem(rows, n) # the last block may be partially filled
        warps = full_blocks * warps_per_block + cld(width * rest, STATIC_WARP_SIZE)
        use = width * rows / (STATIC_WARP_SIZE * warps)
        use >= MIN_LANE_USE && return n
        use > best_use && ((best_n, best_use) = (n, use))
    end
    return best_n
end

# 1D kernel configurator: two warps per block
function kernel_configurator_1d(kernel::HostKernel, x::Int)
    threads = clamp(x, 1, STATIC_MIN_THREADS_PER_BLOCK)

    return (threads = threads, blocks = cld(x, threads))
end

# 2D kernel configurator: the 3D one for rows of a single thread, so x can be split across blocks
function kernel_configurator_2d(kernel::HostKernel, x::Int, y::Int)
    config = kernel_configurator_3d(kernel, 1, x, y)

    return (threads = config.threads[2:3], blocks = config.blocks[2:3])
end

# 3D kernel configurator: x is never split; whole layers are packed in z if one fits into 256
# threads, otherwise each layer is split in y
function kernel_configurator_3d(kernel::HostKernel, x::Int, y::Int, z::Int)
    if x * y <= STATIC_MAX_PACKED_THREADS_PER_BLOCK
        threads_y, threads_z = max(y, 1), rows_per_block(x * y, z)
    else
        threads_y, threads_z = rows_per_block(x, y), 1
    end

    # Too many blocks in z for one launch: put more layers into each block, and split them in y
    # so that the block stays small.
    if cld(z, threads_z) > STATIC_MAX_BLOCKS_Z
        threads_z *= cld(z, threads_z * STATIC_MAX_BLOCKS_Z)
        threads_y = rows_per_block(x * threads_z, y)
    end

    threads = (x, threads_y, threads_z)
    return (threads = threads, blocks = cld.((x, y, z), threads))
end
