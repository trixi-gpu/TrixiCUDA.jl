# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.0/examples/tree_2d_dgsem/elixir_mhd_alfven_wave_mortar.jl
function (; polydeg = 3, initial_refinement_level = 4)
    gamma = 5 / 3
    equations = IdealGlmMhdEquations2D(gamma; initial_c_h = 1.0) # set GLM speed explicitly without `GlmSpeedCallback` to avoid NaN

    coordinates_max = (sqrt(2.0), sqrt(2.0))
    refinement_patches = ((type = "box", coordinates_min = 0.25 .* coordinates_max,
                           coordinates_max = 0.75 .* coordinates_max),)
    return (;
            equations,
            initial_condition = initial_condition_convergence_test,

            coordinates_min = (0.0, 0.0),
            coordinates_max,
            initial_refinement_level,
            refinement_patches,
            periodicity = true,

            polydeg,
            surface_flux = (flux_hlle, flux_nonconservative_powell),
            volume_integral = VolumeIntegralFluxDifferencing((flux_hindenlang_gassner, flux_nonconservative_powell)),

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
