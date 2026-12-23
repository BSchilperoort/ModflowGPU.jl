# What a run selects (T9.3b), from `TEST_GROUPS` and `TEST_TIERS` (test_groups.jl). Needs only Base.

"""
The tier of `MFGPU_TEST_TIER`: one of `TEST_TIERS`, `milestone` (the full suite with everything
a normal run leaves out, T9.3c) or an empty string (the full suite).
"""
function selected_tier()
    tier = lowercase(strip(get(ENV, "MFGPU_TEST_TIER", "")))
    isempty(tier) || tier == "milestone" || haskey(TEST_TIERS, tier) ||
        error("Unknown MFGPU_TEST_TIER '$tier'. Valid tiers are: $(join(sort!([collect(keys(TEST_TIERS)); "milestone"]), ", "))")
    return tier
end

"""
Whether this is a milestone run (`MFGPU_TEST_TIER=milestone`): the host-only tests also run on a
GPU backend, the input run parity and the large models run in all their presets, and the workers
compile as a user's run does.
"""
milestone_run() = selected_tier() == "milestone"

"The groups named in `MFGPU_TEST_GROUPS`."
named_groups() = [lowercase(strip(g)) for g in split(get(ENV, "MFGPU_TEST_GROUPS", ""), ',') if !isempty(strip(g))]

test_backend_name() = lowercase(get(ENV, "MFGPU_TEST_BACKEND", "cpu"))

"""
Whether the tests of `group` that never use the device run (T9.3c): on the CPU backend, in a
milestone run, or when `MFGPU_TEST_GROUPS` names the group.
"""
host_tests_selected(group) = test_backend_name() == "cpu" || milestone_run() || group in named_groups()

"Whether the list of model names `list` (as `MFGPU_TEST_MODELS`) includes `name`."
function list_selects(list::AbstractString, name::AbstractString)
    list = strip(list)
    isempty(list) && return true
    startswith(list, '!') && return !(name in strip.(split(list[2:end], ',')))
    return name in strip.(split(list, ','))
end

"The variables that restrict this run, as `NAME=value, ...` for its summary; empty for the full suite."
function selection_note()
    names = ("MFGPU_TEST_TIER", "MFGPU_TEST_GROUPS", "MFGPU_TEST_MODELS", "MFGPU_TEST_SYNTHETIC")
    set = [n for n in names if !isempty(strip(get(ENV, n, ""))) && !(n == "MFGPU_TEST_TIER" && milestone_run())]
    # These leave out a large model of the `run` group when they are 0.
    append!(set, n for n in ("MFGPU_TEST_HWELL", "MFGPU_TEST_LGRV_GR") if get(ENV, n, "1") == "0")
    return join(("$n=$(ENV[n])" for n in set), ", ")
end

"The first line of the summary of a milestone run; empty for any other run."
milestone_note() = milestone_run() ? "Milestone run (MFGPU_TEST_TIER=milestone)" : ""

"""
    requested_units() -> Vector{Pair{String, Vector{String}}}

`group => lists` of the groups asked for, in run order; each list restricts the tests of a group as
`MFGPU_TEST_MODELS` does, and `[""]` is all of them. A serial run joins the lists; a parallel one
runs each as a unit.

- Without a tier: the groups of `MFGPU_TEST_GROUPS` (a comma-separated list; default all).
- With `MFGPU_TEST_TIER` (`milestone` selects as no tier does): the tier, plus the groups of
  `MFGPU_TEST_GROUPS`. A group named there runs whole, also when the tier has it with a list of
  models.
- `MFGPU_TEST_MODELS`, when set, replaces every list.
"""
function requested_units()
    valid = first.(TEST_GROUPS)
    named = named_groups()
    unknown = setdiff(named, valid)
    isempty(unknown) || error("Unknown MFGPU_TEST_GROUPS name(s): $(join(unknown, ", ")). Valid groups are: $(join(valid, ", "))")
    tier = milestone_run() ? "" : selected_tier()
    models = Dict{String, Vector{String}}()
    if !isempty(tier)
        for entry in TEST_TIERS[tier]
            group, list = entry isa Pair ? entry : entry => ""
            group in valid || error("TEST_TIERS[\"$tier\"] has the unknown group $group")
            haskey(models, group) && error("TEST_TIERS[\"$tier\"] lists $group twice")
            models[group] = list isa AbstractString ? [list] : collect(list)
        end
        foreach(g -> models[g] = [""], named)
    else
        foreach(g -> models[g] = [""], isempty(named) ? valid : named)
    end
    user = String(strip(get(ENV, "MFGPU_TEST_MODELS", "")))
    return [g => isempty(user) ? models[g] : [user] for g in valid if haskey(models, g)]
end

"""
The groups to run, as `requested_units` without the host-only groups that a GPU backend leaves
out (`HOST_GROUPS`, `host_tests_selected`).
"""
selected_units() = filter(((g, _),) -> !(g in HOST_GROUPS) || host_tests_selected(g), requested_units())

"What this run leaves out of what was asked for without a variable saying so (T9.3c): lines for its summary."
function omission_notes()
    notes = String[]
    requested = Dict(requested_units())
    left(groups) = [g for g in groups if haskey(requested, g) && !host_tests_selected(g)]
    whole, partly = left(HOST_GROUPS), left(PARTLY_HOST_GROUPS)
    if !isempty(whole) || !isempty(partly)
        what = isempty(whole) ? String[] : [join(whole, ", ")]
        isempty(partly) || push!(what, "all but the device runs of $(join(partly, ", "))")
        push!(notes, "Left out on $(test_backend_name()), as they never use the device: $(join(what, "; ")) (MFGPU_TEST_GROUPS=<group> or MFGPU_TEST_TIER=milestone runs them)")
    end
    if haskey(requested, "input_lists") && test_backend_name() == "cpu" && !milestone_run()
        push!(notes, "Left out the :single and :mixed runs of input_lists (MFGPU_TEST_TIER=milestone runs them)")
    end
    if haskey(requested, "run") && !milestone_run()
        large = filter(m -> any(list -> list_selects(list, m), requested["run"]), LARGE_RUN_MODELS)
        isempty(large) || push!(notes, "Left out the :double runs of $(join(large, ", ")) (MFGPU_TEST_TIER=milestone runs them)")
    end
    return notes
end
