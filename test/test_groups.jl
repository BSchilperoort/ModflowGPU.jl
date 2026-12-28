# Test groups, in run order: group name => test files. A parity file shares the group
# name of its unit counterpart. The helpers above are loaded regardless of selection.
# A worker of the parallel driver includes the files of its units in any order, some of them
# more than once, all in `Main`: two test files must not give one global name two meanings
# (helpers have a prefix per file, e.g. `_xv_`).
const TEST_GROUPS = [
    "driver" => ["unit/driver_test.jl"],  # T9.3b: the test driver itself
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
    "transport" => ["unit/transport_test.jl", "unit/reactions_test.jl", "unit/immobile_test.jl", "unit/high_order_test.jl", "unit/xt3d_dispersion_test.jl", "unit/transport_exchange_test.jl", "parity/transport_test.jl"],  # T9.3
    "buy" => ["unit/buy_test.jl"],  # T9.14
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
    "sweep" => ["unit/sweep_test.jl"],  # T9.24: the tool of validation/sweep, not the sweep itself
    # GPU only (skips with a message on other backends): no `double` in :single kernels.
    "kernel_hygiene" => ["gpu/kernel_hygiene_test.jl"],
]

# T9.3c: groups that never use the device. A GPU backend leaves them out, as the CPU suite has
# them, unless `MFGPU_TEST_GROUPS` names them or the run is a milestone run (selection.jl). Their
# test files must not use `TEST_BACKEND` or a helper that does (checked by unit/driver_test.jl).
const HOST_GROUPS = [
    "driver", "api", "precision", "input_tokenizer", "input_blocks", "input_examples", "input_arrays",
    "output", "compare", "simulation_loader", "transport_input", "connectivity",
]

# T9.3c: groups with a few device runs among host tests. A GPU backend runs only those, under the
# same conditions; the test file asks `host_tests_selected`.
const PARTLY_HOST_GROUPS = ["input_lists"]

# T9.3c: the large models of the `run` group; their `:double` runs only in a milestone run.
const LARGE_RUN_MODELS = ["ex-gwf-nwt-p02a", "ex-gwf-nwt-p02b", "ex-gwf-hwell-a", "ex-gwf-lgrv-gr"]

# The tiers of `MFGPU_TEST_TIER` (T9.3b): name => entries, each a group (all of it) or
# `group => models` (of its tests that run a list of models, those of these models only, a list as
# in `MFGPU_TEST_MODELS`). `group => [models, models]` makes each list a unit of its own in a
# parallel run; only for a group whose tests all run a list of models, else some run twice. The
# selection rules are in selection.jl; the measured times and what is left out are in
# docs/dev/test_suite.md.
const TEST_TIERS = Dict(
    # For every card before its review: 2 to 3 minutes with 8 workers on the CPU backend.
    "fast" => [
        "driver", "backend", "precision", "api", "kernel",
        "input_tokenizer", "input_blocks", "input_examples", "input_arrays", "input_lists", "timeseries",
        "output", "compare", "simulation_loader", "transport_input",
        # Transport: the unit tests, and against mf6 four cases (DIS and DISU, UPSTREAM and CENTRAL, SPC6 and OBS6).
        "transport" => "transport_unit,transport_reactions,transport_immobile,transport_high_order,transport_xt3d,transport_exchange,transport_residual,ex-gwt-mt3dms-p01a,autotest-adv01__adv01b,autotest-disu01__disu01a,autotest-ssm04__ssm04",
        "connectivity", "npf", "boundaries", "sto", "newton",
        # Their unit tests, and against mf6 one or two models.
        "hfb" => "hfb_conv_newton,hfb_disu",
        "ats" => "ats02_retry",
        "exchange", "riv_drn_evt", "buy" => "buy_unit", "krylov", "picard",
        # Against mf6: DIS, DISV and DISU, wetting, Newton, XT3D, AMG (rad_disu_confined), several
        # models and exchanges.
        "run" => [
            "coupling_rde,ts_tas,wetdry,disu_staggered,newton,rad_disu_confined",
            "ex-gwf-twri01,ex-gwf-u1disv,ex-gwf-u1disv-x,ex-gwf-nwt-p03a,ex-gwf-lgrv-lgr,ex-gwf-spbc,ex-gwf-u1gwfgwf-s1",
        ],
        "obs", "stepping", "bmi",  # bmi: what couplings such as ModflowCoupling use
    ],
)
