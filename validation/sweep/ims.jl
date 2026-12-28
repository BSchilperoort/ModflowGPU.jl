# The solver settings (IMS6 files) of the models, and the changes the reference runs make to them.

const IMS_KINDS = ("SIMPLE", "MODERATE", "COMPLEX", "explicit", "explicit", "explicit", "tight")

"""
    draw_ims(d, name; newton = false, kinds = IMS_KINDS, outer = (1.0e-6, 1.0e-2)) -> String

Settings as users have them: COMPLEXITY SIMPLE, MODERATE or COMPLEX with its closures, explicit closures between 1e-6 and 1e-2, or (one in
seven) tight ones; with every INNER_RCLOSE option, BICGSTAB or CG (`newton`: BICGSTAB, as a NEWTON or transport model needs), scaling, and backtracking or DBD sometimes. `kinds`: what to draw from, `outer`: the
range of the explicit OUTER_DVCLOSE.
"""
function draw_ims(d::Draws, name; newton = false, kinds = IMS_KINDS, outer = (1.0e-6, 1.0e-2))
    p(x, values) = pick(d, "$name/$x", values)
    kind = p("kind", kinds)
    explicit = kind in ("explicit", "tight")
    outer = kind == "tight" ? 1.0e-9 : logbetween(d, "$name/outer", outer...)
    option = kind == "tight" ? "" : p("rclose", ("", "", "STRICT", "L2NORM_RCLOSE", "RELATIVE_RCLOSE", "L2NORM_RELATIVE_RCLOSE"))
    rclose = kind == "tight" ? 1.0e-8 : logbetween(d, "$name/inner_rclose", occursin("RELATIVE", option) ? 1.0e-4 : 1.0e-6, 1.0e-1)
    nonlinear = ["  OUTER_MAXIMUM $(p("outer_maximum", (100, 200, 500)))"]
    linear = ["  LINEAR_ACCELERATION $(newton || p("acceleration", (true, false)) ? "BICGSTAB" : "CG")"]
    if explicit
        push!(nonlinear, "  OUTER_DVCLOSE $outer")
        append!(linear, ["  INNER_MAXIMUM $(p("inner_maximum", (100, 300, 500)))", "  INNER_DVCLOSE $(round(outer * p("inner", (1.0, 0.1)); sigdigits = 3))", "  INNER_RCLOSE $rclose $option"])
        push!(linear, "  SCALING_METHOD $(p("scaling", ("NONE", "NONE", "NONE", "DIAGONAL")))")
    end
    newton && p("dbd", (false, false, true)) &&
        append!(nonlinear, ["  UNDER_RELAXATION DBD", "  UNDER_RELAXATION_THETA 0.9", "  UNDER_RELAXATION_KAPPA 0.0001", "  UNDER_RELAXATION_GAMMA 0.0"])
    p("backtracking", (false, false, false, false, false, false, false, true)) &&
        append!(nonlinear, ["  BACKTRACKING_NUMBER 5", "  BACKTRACKING_TOLERANCE 1.1", "  BACKTRACKING_REDUCTION_FACTOR 0.7", "  BACKTRACKING_RESIDUAL_LIMIT 1.0e-6"])
    options = ["  PRINT_OPTION SUMMARY"]
    explicit || push!(options, "  COMPLEXITY $kind")
    return _rt_block("options", options) * _rt_block("nonlinear", nonlinear) * _rt_block("linear", linear)
end

# mf6's closures of each COMPLEXITY (ImsLinearSettings.f90 and NumericalSolution.f90): OUTER_DVCLOSE, INNER_DVCLOSE, INNER_RCLOSE.
const COMPLEXITY_CLOSURES = Dict("SIMPLE" => (1.0e-3, 1.0e-3, 1.0e-1), "MODERATE" => (1.0e-2, 1.0e-2, 1.0e-1), "COMPLEX" => (1.0e-1, 1.0e-1, 1.0e-1))
const CLOSURES = ("OUTER_DVCLOSE", "INNER_DVCLOSE", "INNER_RCLOSE")

"The IMS6 file `text` with the settings `name => value` instead of its own; the value of a closure is the whole rest of the line."
function set_ims(text, settings)
    for (name, value) in settings
        block = startswith(name, "OUTER") ? "nonlinear" : "linear"
        text = _drop_lines(text, Regex("^\\s*$name\\s", "i"))
        text = replace(text, Regex("^\\s*BEGIN +$block *\$", "im") => "BEGIN $block\n  $name $value"; count = 1)
    end
    return text
end

"The IMS6 file `text` with its closures times `factor`."
function scale_closures(text, factor)
    m = match(r"^\s*COMPLEXITY\s+(\w+)"im, text)
    defaults = COMPLEXITY_CLOSURES[isnothing(m) ? "SIMPLE" : uppercase(m[1])]
    return set_ims(
        text, map(CLOSURES, defaults) do name, value
            own = match(Regex("^\\s*$name\\s+(\\S+)(.*)\$", "im"), text)
            isnothing(own) ? name => "$(value * factor)" : name => "$(parse(Float64, own[1]) * factor)$(own[2])"
        end,
    )
end

"The IMS6 file `text` with another RELAXATION_FACTOR of the preconditioner: 0 where it is 0.97 (the default of COMPLEXITY MODERATE), and else 0.97."
other_relaxation(text) = set_ims(text, ("RELAXATION_FACTOR" => occursin(r"^\s*COMPLEXITY\s+MODERATE"im, text) ? 0.0 : 0.97,))
