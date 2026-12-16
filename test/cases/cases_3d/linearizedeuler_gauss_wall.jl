# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.0/examples/tree_3d_dgsem/elixir_linearizedeuler_gauss_wall.jl
function (; polydeg = 5, initial_refinement_level = 4)
    # Density and pressure perturbation with a Gaussian bump that splits into radial waves,
    # advected with v - c and v + c.
    function initial_condition_gauss_wall(x, t, equations::LinearizedEulerEquations3D)
        v1_prime = 0.0
        v2_prime = 0.0
        v3_prime = 0.0
        rho_prime = p_prime = 2 * exp(-((x[1] - 45)^2 + (x[2] - 45)^2) / 25)
        return SVector(rho_prime, v1_prime, v2_prime, v3_prime, p_prime)
    end

    return (;
            equations = LinearizedEulerEquations3D(v_mean_global = (0.5, 0.5, 0.5), c_mean_global = 1.0,
                                                   rho_mean_global = 1.0),
            initial_condition = initial_condition_gauss_wall,

            coordinates_min = (0.0, 0.0, 0.0),
            coordinates_max = (90.0, 90.0, 90.0),
            initial_refinement_level,
            periodicity = false,

            polydeg,
            surface_flux = flux_lax_friedrichs,
            volume_integral = VolumeIntegralWeakForm(),

            boundary_conditions = boundary_condition_wall,
            source_terms = nothing,)
end
