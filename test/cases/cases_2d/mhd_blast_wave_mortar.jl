# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.5/examples/tree_2d_dgsem/elixir_mhd_blast_wave.jl
function (; polydeg = 3, initial_refinement_level = 4)
    # MHD blast wave, setup of Derigs et al. (2018); domain [-0.5, 0.5]^2 with gamma = 1.4
    function initial_condition_blast_wave(x, t, equations::IdealGlmMhdEquations2D)
        r = sqrt(x[1]^2 + x[2]^2)
        f = (0.1 - r) / 0.01
        if r <= 0.09
            p = 1000.0
        elseif r >= 0.1
            p = 0.1
        else
            p = 0.1 + 999.9 * f
        end
        B1 = 100 / sqrt(4 * pi)
        return prim2cons(SVector(1.0, 0.0, 0.0, 0.0, p, B1, 0.0, 0.0, 0.0), equations)
    end

    equations = IdealGlmMhdEquations2D(1.4; initial_c_h = 1.0) # set GLM speed explicitly without `GlmSpeedCallback` to avoid NaN
    basis = LobattoLegendreBasis(Float64, polydeg)
    indicator = IndicatorHennemannGassner(equations, basis;
                                          alpha_max = 0.5, alpha_min = 0.001,
                                          alpha_smooth = true, variable = density_pressure)
    surface_flux = (FluxLaxFriedrichs(max_abs_speed_naive), flux_nonconservative_powell)
    # Refine a part of the blast wave.
    refinement_patches = ((type = "box", coordinates_min = (0.0, -0.0625), coordinates_max = (0.125, 0.0625)),)
    return (;
            equations,
            initial_condition = initial_condition_blast_wave,

            coordinates_min = (-0.5, -0.5),
            coordinates_max = (0.5, 0.5),
            initial_refinement_level,
            refinement_patches,
            periodicity = true,

            polydeg,
            surface_flux,
            volume_integral = VolumeIntegralShockCapturingHG(indicator;
                                                             volume_flux_dg = (flux_central,
                                                                               flux_nonconservative_powell),
                                                             volume_flux_fv = surface_flux),

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
