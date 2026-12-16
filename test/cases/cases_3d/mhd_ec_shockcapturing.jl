# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.0/examples/tree_3d_dgsem/elixir_mhd_ec_shockcapturing.jl
# NOTE: Changed from the Trixi.jl v0.18.0 example above, this case uses polydeg = 3 to run the fast path.
function (; polydeg = 3, initial_refinement_level = 3)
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
    return (;
            equations,
            initial_condition = initial_condition_weak_blast_wave,

            coordinates_min = (-2.0, -2.0, -2.0),
            coordinates_max = (2.0, 2.0, 2.0),
            initial_refinement_level,
            periodicity = true,

            polydeg,
            surface_flux,
            volume_integral,

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
