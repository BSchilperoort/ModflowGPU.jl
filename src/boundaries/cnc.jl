# CNC: constant concentrations of a GWT model (gwt-cnc.f90). As CHD in a flow model: the cell
# has IBOUND -1 (`boundary_ibound`, `cnc_rp`), its concentration is set at the start of a step
# (`apply_chd_heads!`, `cnc_ad`) and its mass rate follows from the flows over its connections
# (`calc_chd_rate!`, `cnc_cq`).

bound_columns(::BoundaryKind{:CNC}) = ("conc",)

@inline formulate_record(::BoundaryKind{:CNC}, i, n, bound, h, area) = (zero(eltype(bound)), zero(eltype(bound)))

# cnc_ck: the concentration with the multiplier is tested, the one without is printed.
function check_records(::BoundaryKind{:CNC}, pkg, bound, n)
    errors = String[]
    for i in 1:n
        bound[1, i] < 0 || continue
        push!(
            errors, "Specified dependent variable boundary $i conc ($(obs_format(_unmultiplied(bound, 1, i), 16))) is less than zero for cell$(_record_cell(pkg, i))",
        )
    end
    isempty(errors) || throw(MF6InputError(pkg.spec.file, 0, join(errors, "\n")))
    return nothing
end
