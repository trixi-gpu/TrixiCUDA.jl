# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.5/examples/tree_3d_dgsem/elixir_mhd_ec_shockcapturing.jl
function (; polydeg = 3, initial_refinement_level = 2)
    equations = IdealGlmMhdEquations3D(1.4; initial_c_h = 1.0) # set GLM speed explicitly without `GlmSpeedCallback` to avoid NaN

    surface_flux = (flux_hindenlang_gassner, flux_nonconservative_powell)
    volume_flux = (flux_hindenlang_gassner, flux_nonconservative_powell)

    basis = LobattoLegendreBasis(polydeg)

    indicator_sc = IndicatorHennemannGassner(equations, basis,
                                             alpha_max = 0.5,
                                             alpha_min = 0.001,
                                             alpha_smooth = true,
                                             variable = density_pressure)
    volume_integral = VolumeIntegralShockCapturingHG(indicator_sc;
                                                     volume_flux_dg = volume_flux,
                                                     volume_flux_fv = surface_flux)
    # Refine one octant of the blast wave twice.
    patch = (type = "box", coordinates_min = (0.0, 0.0, 0.0), coordinates_max = (0.6, 0.6, 0.6))
    return (;
            equations,
            initial_condition = initial_condition_weak_blast_wave,

            coordinates_min = (-1.2, -1.2, -1.2),
            coordinates_max = (1.2, 1.2, 1.2),
            initial_refinement_level,
            refinement_patches = (patch, patch),
            periodicity = true,

            polydeg,
            surface_flux,
            volume_integral,

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
