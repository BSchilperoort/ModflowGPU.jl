# The package, the backend (`TEST_BACKEND_NAME`, runtests.jl) and the helpers of the test files,
# included by runtests.jl.
using ModflowGPU
using KernelAbstractions: KernelAbstractions, CPU

# Load the GPU package of the requested backend, which registers it with ModflowGPU.
const TEST_GPU_PACKAGE = ModflowGPU.known_backend_package(TEST_BACKEND_NAME)
if TEST_BACKEND_NAME != "cpu"
    isnothing(TEST_GPU_PACKAGE) && error(
        "Unknown MFGPU_TEST_BACKEND '$TEST_BACKEND_NAME'. Valid options are: " *
            join(ModflowGPU.backend_options()[2:end], ", "),
    )
    @eval using $(Symbol(TEST_GPU_PACKAGE))
end

const TEST_BACKEND = ModflowGPU.select_backend(TEST_BACKEND_NAME)

# No scalar indexing of device arrays in GPU tests (PLAN.md section 2).
if !isnothing(TEST_GPU_PACKAGE)
    @eval $(Symbol(TEST_GPU_PACKAGE)).allowscalar(false)
end

@info "Running tests on backend $(ModflowGPU.backend_name(TEST_BACKEND))"

include("testutils.jl")
include("compare.jl")
include("input_files.jl")
include("libmf6_oracle.jl")
include("grids.jl")
include("residual.jl")
include("run_parity.jl")
include("transport_models.jl")
include("dispersion_models.jl")
include("transport_exchange_models.jl")
include("transport_runs.jl")
include("buy_models.jl")
