# What a run selects (T9.3b), from `TEST_GROUPS` and `TEST_TIERS` (test_groups.jl). Needs only Base.

"The tier of `MFGPU_TEST_TIER`, or an empty string (the full suite)."
function selected_tier()
    tier = lowercase(strip(get(ENV, "MFGPU_TEST_TIER", "")))
    isempty(tier) || haskey(TEST_TIERS, tier) || error("Unknown MFGPU_TEST_TIER '$tier'. Valid tiers are: $(join(sort!(collect(keys(TEST_TIERS))), ", "))")
    return tier
end

"The variables that restrict this run, as `NAME=value, ...` for its summary; empty for the full suite."
function selection_note()
    names = ("MFGPU_TEST_TIER", "MFGPU_TEST_GROUPS", "MFGPU_TEST_MODELS")
    return join(("$n=$(ENV[n])" for n in names if !isempty(strip(get(ENV, n, "")))), ", ")
end

"""
    selected_units() -> Vector{Pair{String, Vector{String}}}

`group => lists` of the groups to run, in run order; each list restricts the tests of a group as
`MFGPU_TEST_MODELS` does, and `[""]` is all of them. A serial run joins the lists; a parallel one
runs each as a unit.

- Without a tier: the groups of `MFGPU_TEST_GROUPS` (a comma-separated list; default all).
- With `MFGPU_TEST_TIER`: the tier, plus the groups of `MFGPU_TEST_GROUPS`. A group named there
  runs whole, also when the tier has it with a list of models.
- `MFGPU_TEST_MODELS`, when set, replaces every list.
"""
function selected_units()
    valid = first.(TEST_GROUPS)
    named = [lowercase(strip(g)) for g in split(get(ENV, "MFGPU_TEST_GROUPS", ""), ',') if !isempty(strip(g))]
    unknown = setdiff(named, valid)
    isempty(unknown) || error("Unknown MFGPU_TEST_GROUPS name(s): $(join(unknown, ", ")). Valid groups are: $(join(valid, ", "))")
    tier = selected_tier()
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
