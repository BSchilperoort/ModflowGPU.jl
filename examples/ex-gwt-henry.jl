# # The Henry problem: salt water intrusion
#
# The problem of Henry (1964), the standard test of variable-density flow: a vertical
# section through a confined aquifer at the coast, 2 m long and 1 m high. Fresh water flows in
# from the left at a constant rate; at the right the aquifer is open to the sea, whose water
# is 2.5 % denser. The sea water moves in along the bottom, mixes with the fresh water by
# diffusion and flows back to the sea at the top. The section has 40 layers and 80 columns, and
# starts full of sea water; 500 time steps of 0.001 days bring it close to steady state.
#
# The flow model has a `BUY6` package, which takes the salt concentrations from a transport
# model (GWT) of the same simulation: every time step the flow is solved with the density of the last
# concentrations, and then the transport with that flow. The sea is a general-head boundary with the
# concentration of the inflowing water as auxiliary variable.
#
# These are the MODFLOW 6 examples
# [ex-gwt-henry-a and ex-gwt-henry-b](https://modflow6-examples.readthedocs.io/en/latest/_notebooks/ex-gwt-henry.html);
# b has half the inflow of fresh water of a.
#
# ## Input and runs
#
# `example_run` takes the input from the released examples, sets the tight closures of
# the [parity tests](@ref "Comparing results"), and runs MODFLOW 6.8.2. ModflowGPU runs the
# same folder on the CPU.

isdefined(Main, :ExampleTools) || Base.include(Main, joinpath(@__DIR__, "..", "docs", "ExampleTools.jl")) #hide
using Main.ExampleTools #hide
using ModflowGPU, CairoMakie
CairoMakie.activate!(; type = "png") #hide

mf6 = Dict(x => example_run("ex-gwt-henry-$x") for x in ("a", "b"))
runs = Dict((x, p) => run_modflowgpu(mf6[x].dir, p) for (x, p) in (("a", :double), ("a", :single), ("b", :double)))
all(r -> r.result.converged, values(runs))

# The transport package and the density in the input of the flow model. The density is
# `DENSEREF + DRHODC · (c − CRHOREF)`; a line of `PACKAGEDATA` has the number of the species, `DRHODC`,
# `CRHOREF`, the transport model and the name of the auxiliary variable of the boundaries.

print(read(joinpath(mf6["a"].dir, "flow.buy"), String))

# ## Salt and flow
#
# The concentrations at the end (g/L; the sea has 35) with the specific discharge, which has a loop of sea water
# in the lower right, and the contours of 10, 50 and 90 % sea water. With half the inflow (right) the salt water comes further in.

g = read_dis_grid(mf6["a"].dir)
conc(dir) = (f = open_head_file(joinpath(dir, "trans.ucn")); read_head(f, length(f)))
function discharge(run)
    flow = only(filter(m -> m.name == "FLOW", run.result.models))
    f = open_head_file(flow.head_file)
    flowja = vec(last(read_budget(open_budget_file(flow.budget_file); text = "FLOW-JA-FACE")))
    return specific_discharge(g, flowja, read_head(f, length(f)))
end

## The vertical component from the difference of the flow through the cells: what flows in horizontally goes out through the top or the bottom.
function section_arrows!(ax, run; every = 5)
    qx, _ = discharge(run)
    u = qx[:, 1, :]
    ψ = reverse(cumsum(reverse(u; dims = 2); dims = 2); dims = 2) .* 0.025
    w = zero(u)
    for i in 2:(g.ncol - 1)
        w[i, :] .= -(ψ[i + 1, :] .- ψ[i - 1, :]) ./ (g.xc[i + 1] - g.xc[i - 1])
    end
    zc = [1.0 - 0.025 * (k - 0.5) for k in 1:g.nlay]
    cells = [(i, k) for i in 3:every:g.ncol for k in 3:every:g.nlay]
    m = maximum(((i, k),) -> hypot(u[i, k], w[i, k]), cells)
    s(v, a) = 0.1 * v / sqrt(m * max(a, 1.0e-12))
    dir = [(a = hypot(u[i, k], w[i, k]); Vec2f(s(u[i, k], a), s(w[i, k], a))) for (i, k) in cells]
    return arrows2d!(ax, [Point2f(g.xc[i], zc[k]) for (i, k) in cells], dir; color = :black, tipwidth = 6, tiplength = 6, shaftwidth = 0.8)
end

fig = Figure(; size = (900, 320))
for (k, x) in enumerate(("a", "b"))
    local ax = Axis(fig[1, k]; title = x == "a" ? "ex-gwt-henry-a" : "ex-gwt-henry-b: half the inflow", xlabel = "x position (m)", ylabel = "elevation (m)", aspect = DataAspect())
    c = conc(runs[x, :double].outdir)
    global pl = section_heatmap!(ax, g, c; row = 1, colormap = :YlGnBu, colorrange = (0, 35))
    section_contour!(ax, g, c; row = 1, levels = 35 .* [0.1, 0.5, 0.9], color = :white, linewidth = 1.5)
    section_arrows!(ax, runs[x, :double])
    limits!(ax, 0, 2, 0, 1)
end
Colorbar(fig[1, 3], pl; label = "salinity (g/L)")
save_figure(fig, "ex-gwt-henry")

# ## Comparison with MODFLOW 6
#
# The largest differences over all cells and all 500 time steps: of the concentrations, relative to those of the sea, and of the heads.

function largest_difference(a, b)
    f, h = open_head_file(a), open_head_file(b)
    return maximum(k -> maximum(abs, read_head(f, k) .- read_head(h, k)), 1:length(f))
end
io = IOBuffer()
println(io, "| Example | Preset | Concentrations (relative) | Heads (m) | CPU time, this build (s) | MODFLOW 6 (s) |\n| :-- | :-- | --: | --: | --: | --: |")
for (x, p) in (("a", :double), ("a", :single), ("b", :double))
    r = runs[x, p]
    dc = largest_difference(joinpath(mf6[x].dir, "trans.ucn"), joinpath(r.outdir, "trans.ucn")) / 35
    dh = largest_difference(joinpath(mf6[x].dir, "flow.hds"), joinpath(r.outdir, "flow.hds"))
    dc < (p === :double ? 1.0e-6 : 1.0e-4) && dh < (p === :double ? 1.0e-6 : 1.0e-3) || error("ex-gwt-henry-$x :$p: differences $dc and $dh")
    println(io, "| ex-gwt-henry-$x | `:$p` | $(round(dc; sigdigits = 2)) | $(round(dh; sigdigits = 2)) | $(round(r.time; digits = 1)) | $(round(mf6[x].mf6_time; digits = 1)) |")
end
import Markdown #hide
Markdown.parse(String(take!(io)))

# The model is far too small for a GPU, so these times say nothing about large models.
# How the flow and the transport take turns, what BUY6 supports, and where variable-density results are sensitive to rounding is described on
# [Supported packages](@ref "Transport models") and [Differences from MODFLOW 6](@ref variable-density).
