using Trixi, TrixiShallowWater, TrixiCUDA

# Include only configuration factories at load time; build each problem when it is tested.
# Same case format as `benchmark/cases.jl`, so a case file can move between the two directories.
const TEST_CASES = [(; name = string(splitext(basename(file))[1], "_", d, "d"), build = include(file))
                    for d in 1:3
                    for file in filter(endswith(".jl"), readdir(joinpath(@__DIR__, "cases", "cases_$(d)d"); join = true))]

# Build the CPU reference and the GPU semidiscretization from one case configuration. Both share
# the mesh and every component of the configuration, so the only difference is the backend.
function semidiscretizations(; equations, initial_condition, coordinates_min, coordinates_max,
                             initial_refinement_level, periodicity, polydeg, surface_flux,
                             volume_integral, boundary_conditions, source_terms,
                             refinement_patches = ())
    mesh = TreeMesh(coordinates_min, coordinates_max; initial_refinement_level, refinement_patches, periodicity)
    solver = DGSEM(; polydeg, surface_flux, volume_integral)
    solver_gpu = DGSEMGPU(; polydeg, surface_flux, volume_integral)
    semi = SemidiscretizationHyperbolic(mesh, equations, initial_condition, solver; boundary_conditions, source_terms)
    semi_gpu = SemidiscretizationHyperbolicGPU(mesh, equations, initial_condition, solver_gpu; boundary_conditions, source_terms)
    return semi, semi_gpu
end
