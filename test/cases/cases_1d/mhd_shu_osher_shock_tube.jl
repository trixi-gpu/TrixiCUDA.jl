# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.5/examples/tree_1d_dgsem/elixir_mhd_shu_osher_shock_tube.jl
function (; polydeg = 4, initial_refinement_level = 4)
    # Extended Shu-Osher shock tube for ideal MHD of Derigs et al. (2016), Sec. 4.1
    function initial_condition_shu_osher_shock_tube(x, t, equations::IdealGlmMhdEquations1D)
        x_0 = -4.0
        rho = x[1] <= x_0 ? 3.5 : 1.0 + 0.2 * sin(5 * x[1])
        v1 = x[1] <= x_0 ? 5.8846 : 0.0
        v2 = x[1] <= x_0 ? 1.1198 : 0.0
        v3 = 0.0
        p = x[1] <= x_0 ? 42.0267 : 1.0
        B1 = 1.0
        B2 = x[1] <= x_0 ? 3.6359 : 1.0
        B3 = 0.0
        return prim2cons(SVector(rho, v1, v2, v3, p, B1, B2, B3), equations)
    end

    equations = IdealGlmMhdEquations1D(5 / 3)
    basis = LobattoLegendreBasis(Float64, polydeg)
    indicator = IndicatorHennemannGassner(equations, basis;
                                          alpha_max = 0.5, alpha_min = 0.001,
                                          alpha_smooth = true, variable = density_pressure)
    boundary_condition = BoundaryConditionDirichlet(initial_condition_shu_osher_shock_tube)
    return (;
            equations,
            initial_condition = initial_condition_shu_osher_shock_tube,

            coordinates_min = (-5.0,),
            coordinates_max = (5.0,),
            initial_refinement_level,
            periodicity = (false,),

            polydeg,
            surface_flux = flux_hlle,
            volume_integral = VolumeIntegralShockCapturingHG(indicator;
                                                             volume_flux_dg = flux_hindenlang_gassner,
                                                             volume_flux_fv = flux_hlle),

            boundary_conditions = (; x_neg = boundary_condition, x_pos = boundary_condition),
            source_terms = nothing,)
end
