# https://github.com/trixi-framework/Trixi.jl/blob/v0.18.5/examples/tree_1d_dgsem/elixir_euler_quasi_1d_ec.jl
function (; polydeg = 4, initial_refinement_level = 6)
    equations = CompressibleEulerEquationsQuasi1D(1.4)

    function initial_condition_ec(x, t, equations::CompressibleEulerEquationsQuasi1D)
        v1 = 0.1
        rho = 2.0 + 0.1 * x[1]
        p = 3.0
        a = 2.0 + x[1]

        return prim2cons(SVector(rho, v1, p, a), equations)
    end

    surface_flux = (flux_chan_etal, flux_nonconservative_chan_etal)
    volume_flux = surface_flux
    return (;
            equations,
            initial_condition = initial_condition_ec,

            coordinates_min = (-1.0,),
            coordinates_max = (1.0,),
            initial_refinement_level,
            periodicity = true,

            polydeg,
            surface_flux,
            volume_integral = VolumeIntegralFluxDifferencing(volume_flux),

            boundary_conditions = boundary_condition_periodic,
            source_terms = nothing,)
end
