# Test groups, in run order: group name => test files. A parity file shares the group
# name of its unit counterpart. The helpers above are loaded regardless of selection.
# A worker of the parallel driver includes the files of its units in any order, some of them
# more than once, all in `Main`: two test files must not give one global name two meanings
# (helpers have a prefix per file, e.g. `_xv_`).
const TEST_GROUPS = [
    "backend" => ["unit/backend_test.jl"],
    "precision" => ["unit/precision_test.jl"],
    "api" => ["unit/api_test.jl", "unit/docs_test.jl"],
    "kernel" => ["unit/kernel_test.jl"],
    "input_tokenizer" => ["unit/input_tokenizer_test.jl"],
    "input_blocks" => ["unit/input_blocks_test.jl"],
    "input_examples" => ["unit/input_examples_test.jl"],
    "input_arrays" => ["unit/input_arrays_test.jl"],
    "input_lists" => ["unit/input_lists_test.jl"],
    "timeseries" => ["unit/timeseries_test.jl"],
    "output" => ["unit/output_test.jl"],
    "compare" => ["unit/compare_test.jl"],  # T9.0
    "simulation_loader" => ["unit/simulation_loader_test.jl"],
    "transport_input" => ["unit/transport_input_test.jl"],  # T9.1
    "flow_field" => ["unit/flow_field_test.jl"],  # T9.2
    "transport" => ["unit/transport_test.jl", "parity/transport_test.jl"],  # T9.3
    "connectivity" => ["unit/connectivity_test.jl", "parity/connectivity_test.jl"],
    "disv_disu" => ["unit/disv_disu_test.jl"],
    "spherical" => ["unit/spherical_test.jl"],  # T7.2
    "npf" => ["unit/npf_test.jl", "parity/npf_test.jl"],
    "boundaries" => ["unit/boundaries_test.jl", "parity/boundaries_test.jl"],
    "sto" => ["unit/sto_test.jl", "parity/sto_test.jl"],
    "convertible" => ["unit/convertible_test.jl"],
    "newton" => ["unit/newton_test.jl"],
    "xt3d" => ["unit/xt3d_test.jl"],
    "arraygrid" => ["unit/arraygrid_test.jl"],
    "hfb" => ["unit/hfb_test.jl"],
    "tv" => ["unit/tv_test.jl"],  # T6.12
    "gnc" => ["unit/gnc_test.jl"],  # T6.13
    "xt3d_var" => ["unit/xt3d_var_test.jl"],  # T6.14
    "exchange" => ["parity/exchange_test.jl"],
    "multimodel" => ["unit/multimodel_test.jl"],  # T6.15
    "riv_drn_evt" => ["unit/riv_drn_evt_test.jl", "parity/riv_drn_evt_test.jl"],
    "assembly" => ["parity/assembly_test.jl"],
    "krylov" => ["unit/krylov_test.jl", "unit/precond_test.jl"],
    "amg" => ["unit/amg_test.jl"],
    "picard" => ["unit/picard_test.jl", "unit/backtracking_test.jl"],
    "run" => ["parity/run_test.jl"],
    "obs" => ["unit/obs_test.jl"],
    "csv" => ["unit/csv_test.jl"],  # T6.17
    "stepping" => ["unit/stepping_test.jl"],
    "ats" => ["unit/ats_test.jl"],  # T6.16
    "bmi" => ["unit/bmi_test.jl", "unit/mf6model_test.jl"],
    "builder" => ["unit/builder_test.jl"],
    "synthetic" => ["unit/synthetic_test.jl", "parity/synthetic_test.jl"],
    # GPU only (skips with a message on other backends): no `double` in :single kernels.
    "kernel_hygiene" => ["gpu/kernel_hygiene_test.jl"],
]

"The groups of `MFGPU_TEST_GROUPS` (a comma-separated list; default all), in run order."
function selected_groups()
    valid = first.(TEST_GROUPS)
    env = strip(get(ENV, "MFGPU_TEST_GROUPS", ""))
    isempty(env) && return valid
    selected = [lowercase(strip(g)) for g in split(env, ',') if !isempty(strip(g))]
    unknown = setdiff(selected, valid)
    isempty(unknown) || error("Unknown MFGPU_TEST_GROUPS name(s): $(join(unknown, ", ")). Valid groups are: $(join(valid, ", "))")
    return filter(in(selected), valid)
end
