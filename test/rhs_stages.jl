using Test

# Only the start time matters: `semidiscretize` computes the initial state at `first(TSPAN)`.
const TSPAN = (0.0, 1.0)

# One side of a comparison (CPU reference or GPU): the parts of the semidiscretization that the
# RHS stages use, the time at which they are evaluated, and wrapped `u` and `du` arrays.
function rhs_state(semi, u_ode, du_ode, wrap_array, t)
    (; mesh, equations, solver, cache, boundary_conditions, source_terms) = semi
    u = wrap_array(u_ode, mesh, equations, solver, cache)
    du = wrap_array(du_ode, mesh, equations, solver, cache)
    return (; u, du, t, mesh, equations, solver, cache, boundary_conditions, source_terms)
end

nonconservative(s) = Trixi.have_nonconservative_terms(s.equations)
surface_flux_values(s) = s.cache.elements.surface_flux_values

# Mortar states: upper and lower halves in 2D, four quarters in 3D.
function mortar_states(s)
    (; mortars) = s.cache
    ndims(s.mesh) == 2 && return (mortars.u_upper, mortars.u_lower)
    return (mortars.u_upper_left, mortars.u_upper_right, mortars.u_lower_left, mortars.u_lower_right)
end

# Trixi's 1D TreeMesh methods of these two functions take no backend argument.
function cpu_prolong2interfaces!(s)
    ndims(s.mesh) == 1 && return Trixi.prolong2interfaces!(s.cache, s.u, s.mesh, s.equations, s.solver)
    return Trixi.prolong2interfaces!(nothing, s.cache, s.u, s.mesh, s.equations, s.solver)
end
function cpu_calc_interface_flux!(s)
    args = (surface_flux_values(s), s.mesh, nonconservative(s), s.equations, s.solver.surface_integral, s.solver, s.cache)
    ndims(s.mesh) == 1 && return Trixi.calc_interface_flux!(args...)
    return Trixi.calc_interface_flux!(nothing, args...)
end

# Output of the volume integral: `du`, and for shock capturing also the blending factors `alpha`. A wrong
# `alpha` does not change `du` where the DG and FV operators agree, e.g. in elements with a constant state.
volume_integral_outputs(s) = volume_integral_outputs(s, s.solver.volume_integral)
volume_integral_outputs(s, volume_integral) = (s.du,)
function volume_integral_outputs(s, volume_integral::Trixi.VolumeIntegralShockCapturingHGType)
    # The GPU keeps `alpha` in its own cache, Trixi in the cache of the indicator.
    alpha = hasproperty(s.cache, :alpha) ? s.cache.alpha : volume_integral.indicator.cache.alpha
    return (s.du, alpha)
end

# The stages of `rhs!` in call order. Each stage runs on the GPU and on the CPU, then its
# outputs are compared. Mortar stages only exist in 2D and 3D.
const RHS_STAGES = [
    (name = "volume integral", dims = 1:3,
     gpu = s -> TrixiCUDA.calc_volume_integral!(s.du, s.u, s.mesh, s.equations, s.solver.volume_integral, s.solver, s.cache),
     cpu = s -> Trixi.calc_volume_integral!(nothing, s.du, s.u, s.mesh, nonconservative(s), s.equations,
                                            s.solver.volume_integral, s.solver, s.cache),
     outputs = volume_integral_outputs),
    (name = "prolong to interfaces", dims = 1:3,
     gpu = s -> TrixiCUDA.prolong2interfaces!(s.cache, s.u, s.mesh, s.equations, s.solver),
     cpu = cpu_prolong2interfaces!,
     outputs = s -> (s.cache.interfaces.u,)),
    (name = "interface flux", dims = 1:3,
     gpu = s -> TrixiCUDA.calc_interface_flux!(surface_flux_values(s), s.mesh, s.equations, s.solver.surface_integral, s.solver, s.cache),
     cpu = cpu_calc_interface_flux!,
     outputs = s -> (surface_flux_values(s),)),
    (name = "prolong to boundaries", dims = 1:3,
     gpu = s -> TrixiCUDA.prolong2boundaries!(s.cache, s.u, s.mesh, s.equations, s.solver),
     cpu = s -> Trixi.prolong2boundaries!(nothing, s.cache, s.u, s.mesh, s.equations, s.solver),
     outputs = s -> (s.cache.boundaries.u,)),
    (name = "boundary flux", dims = 1:3,
     gpu = s -> TrixiCUDA.calc_boundary_flux!(s.cache, s.t, s.boundary_conditions, s.mesh, s.equations, s.solver.surface_integral, s.solver),
     cpu = s -> Trixi.calc_boundary_flux!(nothing, s.cache, s.t, s.boundary_conditions, s.mesh, s.equations,
                                          s.solver.surface_integral, s.solver),
     outputs = s -> (surface_flux_values(s),)),
    (name = "prolong to mortars", dims = 2:3,
     gpu = s -> TrixiCUDA.prolong2mortars!(s.cache, s.u, s.mesh, s.equations, s.solver.mortar, s.solver),
     cpu = s -> Trixi.prolong2mortars!(s.cache, s.u, s.mesh, s.equations, s.solver.mortar, s.solver),
     outputs = mortar_states),
    (name = "mortar flux", dims = 2:3,
     gpu = s -> TrixiCUDA.calc_mortar_flux!(surface_flux_values(s), s.mesh, s.equations, s.solver.mortar, s.solver.surface_integral,
                                            s.solver, s.cache),
     cpu = s -> Trixi.calc_mortar_flux!(surface_flux_values(s), s.mesh, nonconservative(s), s.equations, s.solver.mortar,
                                        s.solver.surface_integral, s.solver, s.cache),
     outputs = s -> (surface_flux_values(s),)),
    (name = "surface integral", dims = 1:3,
     gpu = s -> TrixiCUDA.calc_surface_integral!(s.du, s.u, s.mesh, s.equations, s.solver.surface_integral, s.solver, s.cache),
     cpu = s -> Trixi.calc_surface_integral!(nothing, s.du, s.u, s.mesh, s.equations, s.solver.surface_integral, s.solver, s.cache),
     outputs = s -> (s.du,)),
    (name = "apply Jacobian", dims = 1:3,
     gpu = s -> TrixiCUDA.apply_jacobian!(s.du, s.mesh, s.equations, s.solver, s.cache),
     cpu = s -> Trixi.apply_jacobian!(nothing, s.du, s.mesh, s.equations, s.solver, s.cache),
     outputs = s -> (s.du,)),
    (name = "source terms", dims = 1:3,
     gpu = s -> TrixiCUDA.calc_sources!(s.du, s.u, s.t, s.source_terms, s.equations, s.solver, s.cache),
     cpu = s -> Trixi.calc_sources!(nothing, s.du, s.u, s.t, s.source_terms, s.equations, s.solver, s.cache),
     outputs = s -> (s.du,))
]

# GPU and CPU arrays match if they are approximately equal once NaNs are replaced by zero. If both
# arrays contain NaNs, they must be at the same positions; if only one does, each of its NaNs must
# sit where the other array is zero.
function gpu_matches_cpu(gpu, cpu)
    a, b = Array(gpu), Array(cpu)
    nan_a, nan_b = isnan.(a), isnan.(b)
    nans_match = if any(nan_a) && any(nan_b)
        nan_a == nan_b
    else
        !any(nan_a .& (b .!= 0)) && !any(nan_b .& (a .!= 0))
    end
    return nans_match && replace(a, NaN => 0.0) ≈ replace(b, NaN => 0.0)
end

# Compare the GPU semidiscretization against the CPU reference after every RHS stage, at the
# initial time `first(TSPAN)`.
function test_rhs(case)
    semi, semi_gpu = semidiscretizations(; case.build()...)
    t = first(TSPAN)
    u_ode = copy(semidiscretize(semi, TSPAN).u0)
    du_ode = similar(u_ode)
    u_ode_gpu = copy(semidiscretizeGPU(semi_gpu, TSPAN).u0)
    du_ode_gpu = similar(u_ode_gpu)

    # Keep the CPU vectors alive: without this, a garbage collection during the stages frees
    # them while the wrapped `u` and `du` still point into their memory (`TrixiCUDA.wrap_array`
    # returns the `CuArray` itself, so the GPU vectors need no preserving).
    GC.@preserve u_ode du_ode begin
        cpu = rhs_state(semi, u_ode, du_ode, Trixi.wrap_array, t)
        gpu = rhs_state(semi_gpu, u_ode_gpu, du_ode_gpu, TrixiCUDA.wrap_array, t)

        @testset "initial state" begin
            @test gpu_matches_cpu(gpu.u, cpu.u)
        end

        # `du` starts undefined and Trixi's volume integral adds to it, so zero the CPU copy first.
        Trixi.set_zero!(cpu.du, cpu.solver, cpu.cache)
        for stage in RHS_STAGES
            ndims(cpu.mesh) in stage.dims || continue
            stage.gpu(gpu)
            stage.cpu(cpu)
            @testset "$(stage.name)" begin
                for (gpu_output, cpu_output) in zip(stage.outputs(gpu), stage.outputs(cpu))
                    @test gpu_matches_cpu(gpu_output, cpu_output)
                end
            end
        end
    end
    return nothing
end
