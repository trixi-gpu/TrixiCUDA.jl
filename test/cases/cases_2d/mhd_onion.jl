# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.0/examples/tree_2d_dgsem/elixir_mhd_onion.jl
function (; polydeg = 3, initial_refinement_level = 5)
    # Vertical magnetic streamlines with a bend in the center, like a section of an onion.
    function initial_condition_onion(x, t, equations::IdealGlmMhdEquations2D)
        rho = 1.0
        v1 = 0.0
        v2 = 0.0
        v3 = 0.0
        p = rho^equations.gamma
        B1 = -2 * x[1] * x[2] * exp(-x[1]^2 - x[2]^2)
        B2 = (2 * x[1]^2 - 1) * exp(-x[1]^2 - x[2]^2) + 1
        B3 = 0.0
        psi = 0.0
        return prim2cons(SVector(rho, v1, v2, v3, p, B1, B2, B3, psi), equations)
    end

    return (;
            equations = IdealGlmMhdEquations2D(5 / 3; initial_c_h = 1.0), # set GLM speed explicitly without `GlmSpeedCallback` to avoid NaN
            initial_condition = initial_condition_onion,

            coordinates_min = (-3.0, -3.0),
            coordinates_max = (3.0, 3.0),
            initial_refinement_level,
            periodicity = false,

            polydeg,
            surface_flux = (FluxLaxFriedrichs(max_abs_speed_naive), flux_nonconservative_powell),
            volume_integral = VolumeIntegralFluxDifferencing((flux_hindenlang_gassner, flux_nonconservative_powell)),

            boundary_conditions = (; x_neg = BoundaryConditionDirichlet(initial_condition_onion),
                                   x_pos = BoundaryConditionDirichlet(initial_condition_onion),
                                   y_neg = BoundaryConditionDirichlet(initial_condition_onion),
                                   y_pos = BoundaryConditionDirichlet(initial_condition_onion)),
            source_terms = nothing,)
end
