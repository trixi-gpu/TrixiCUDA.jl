# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.5/examples/tree_3d_dgsem/elixir_mhd_alfven_wave_mortar.jl
function (; polydeg = 3, initial_refinement_level = 2)
    equations = IdealGlmMhdEquations3D(5 / 3; initial_c_h = 1.0) # set GLM speed explicitly without `GlmSpeedCallback` to avoid NaN

    refinement_patches = ((type = "box", coordinates_min = (-0.5, -0.5, -0.5),
                           coordinates_max = (0.5, 0.5, 0.5)),)
    return (;
            equations,
            initial_condition = initial_condition_convergence_test,

            coordinates_min = (-1.0, -1.0, -1.0),
            coordinates_max = (1.0, 1.0, 1.0),
            initial_refinement_level,
            refinement_patches,
            periodicity = true,

            polydeg,
            surface_flux = (flux_hlle, flux_nonconservative_powell),
            volume_integral = VolumeIntegralFluxDifferencing((flux_hindenlang_gassner, flux_nonconservative_powell)),

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
