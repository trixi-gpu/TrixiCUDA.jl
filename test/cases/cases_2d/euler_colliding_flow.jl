# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.5/examples/tree_2d_dgsem/elixir_euler_colliding_flow.jl
function (; polydeg = 3, initial_refinement_level = 3)
    # Hand-made colliding flow setup without reference: Mach 70 inflow from both sides with low
    # temperature, computed with gamma close to 1 to simulate an isothermal gas.
    function initial_condition_colliding_flow_astro(x, t, equations::CompressibleEulerEquations2D)
        RealT = eltype(x)
        (; gamma) = equations
        rho = convert(RealT, 0.0247)
        c = convert(RealT, 0.2)
        p = c^2 / gamma * rho
        vel = convert(RealT, 13.907432274789372)
        slope = 1
        v1 = -vel * tanh(slope * x[1])
        # Small initial disturbance, only close to the interface
        if abs(x[1]) < 10
            v1 = v1 * (1 + RealT(0.01) * sinpi(x[2]))
        end
        v2 = 0
        return prim2cons(SVector(rho, v1, v2, p), equations)
    end

    equations = CompressibleEulerEquations2D(1.001)
    basis = LobattoLegendreBasis(polydeg)
    indicator_sc = IndicatorHennemannGassner(equations, basis,
                                             alpha_max = 0.5,
                                             alpha_min = 0.0001,
                                             alpha_smooth = true,
                                             variable = density_pressure)
    # Refine only in a patch; x = -17/+17 is needed to trigger refinement on the coarse base mesh.
    patch = (type = "box", coordinates_min = (-17, -64), coordinates_max = (17, 64))
    return (;
            equations,
            initial_condition = initial_condition_colliding_flow_astro,

            coordinates_min = (-64.0, -64.0),
            coordinates_max = (64.0, 64.0),
            initial_refinement_level,
            refinement_patches = (patch, patch, patch, patch),
            periodicity = (false, true),

            polydeg,
            surface_flux = FluxLaxFriedrichs(max_abs_speed_naive),
            volume_integral = VolumeIntegralShockCapturingHG(indicator_sc;
                                                             volume_flux_dg = flux_ranocha,
                                                             volume_flux_fv = FluxLaxFriedrichs(max_abs_speed_naive)),

            boundary_conditions = (; x_neg = BoundaryConditionDirichlet(initial_condition_colliding_flow_astro),
                                   x_pos = BoundaryConditionDirichlet(initial_condition_colliding_flow_astro),
                                   y_neg = boundary_condition_periodic,
                                   y_pos = boundary_condition_periodic),
            source_terms = nothing,)
end
