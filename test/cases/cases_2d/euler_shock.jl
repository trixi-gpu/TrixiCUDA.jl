# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.0/examples/tree_2d_dgsem/elixir_euler_shockcapturing.jl
function (; polydeg = 3, initial_refinement_level = 5)
    equations = CompressibleEulerEquations2D(1.4)

    surface_flux = FluxLaxFriedrichs(max_abs_speed_naive)
    volume_flux = flux_shima_etal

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

            coordinates_min = (-2.0, -2.0),
            coordinates_max = (2.0, 2.0),
            initial_refinement_level,
            periodicity = true,

            polydeg,
            surface_flux,
            volume_integral,

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
