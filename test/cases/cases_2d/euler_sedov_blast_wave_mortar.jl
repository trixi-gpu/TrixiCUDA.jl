# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.5/examples/tree_2d_dgsem/elixir_euler_sedov_blast_wave.jl
function (; polydeg = 3, initial_refinement_level = 5)
    # Sedov blast wave based on example 35.1.4 of the FLASH user guide
    function initial_condition_sedov_blast_wave(x, t, equations::CompressibleEulerEquations2D)
        r0 = 0.21875 # 3.5 * smallest dx for domain length 4 and refinement level 6
        p0_inner = 3 * (equations.gamma - 1) / (3 * pi * r0^2)
        p0_outer = 1.0e-5
        p = sqrt(x[1]^2 + x[2]^2) > r0 ? p0_outer : p0_inner
        return prim2cons(SVector(1.0, 0.0, 0.0, p), equations)
    end

    equations = CompressibleEulerEquations2D(1.4)

    surface_flux = FluxLaxFriedrichs(max_abs_speed_naive)
    volume_flux = flux_chandrashekar

    basis = LobattoLegendreBasis(polydeg)

    indicator_sc = IndicatorHennemannGassner(equations, basis,
                                             alpha_max = 0.5,
                                             alpha_min = 0.001,
                                             alpha_smooth = true,
                                             variable = density_pressure)
    volume_integral = VolumeIntegralShockCapturingHG(indicator_sc;
                                                     volume_flux_dg = volume_flux,
                                                     volume_flux_fv = surface_flux)
    # Refine a part of the blast wave.
    refinement_patches = ((type = "box", coordinates_min = (0.0, -0.125), coordinates_max = (0.25, 0.125)),)
    return (;
            equations,
            initial_condition = initial_condition_sedov_blast_wave,

            coordinates_min = (-2.0, -2.0),
            coordinates_max = (2.0, 2.0),
            initial_refinement_level,
            refinement_patches,
            periodicity = true,

            polydeg,
            surface_flux,
            volume_integral,

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
