# Launches a KA kernel on TEST_BACKEND in each precision (CPU in CI, which is POCL since
# KA 0.10; a GPU with MFGPU_TEST_BACKEND) and compares with a host computation.
using KernelAbstractions: @kernel, @index, @Const

@kernel function axpy_kernel!(y, a, @Const(x))
    i = @index(Global)
    @inbounds y[i] = a * x[i] + y[i]
end

"""
    axpy!(y, a, x)

`y .= a .* x .+ y` with a KernelAbstractions kernel on the backend of `y`.
"""
function axpy!(y, a, x)
    backend = KernelAbstractions.get_backend(y)
    axpy_kernel!(backend)(y, a, x; ndrange = length(y))
    KernelAbstractions.synchronize(backend)
    return y
end

@testset "Kernel launch on $(ModflowGPU.backend_name(TEST_BACKEND))" begin
    for_each_precision() do p
        n = 1000
        x_host = rand(p.T, n)
        y_host = rand(p.T, n)
        x = KernelAbstractions.allocate(TEST_BACKEND, p.T, n)
        y = KernelAbstractions.allocate(TEST_BACKEND, p.T, n)
        copyto!(x, x_host)
        copyto!(y, y_host)
        axpy!(y, p.T(2), x)
        @test eltype(y) == p.T
        @test Array(y) ≈ p.T(2) .* x_host .+ y_host
    end
end

# T9.22: the Float32 residuals add what the rounding of a product left. That holds only if the compiler of the backend does not contract or reorder these operations.
@kernel function exact_product_kernel!(out, @Const(s), @Const(a), @Const(x), @Const(y))
    i = @index(Global)
    @inbounds begin
        t, r = ModflowGPU._add_product(s[i], 0.0f0, a[i], x[i], y[i])
        q = a[i] * ModflowGPU._head_difference(x[i], y[i], s[i])
        out[i, 1], out[i, 2], out[i, 3] = t, r, q
        out[i, 4] = -ModflowGPU._less_rounding(0.0f0, q, a[i], x[i], y[i], s[i])
        p = a[i] * (x[i] - y[i]) + s[i]
        out[i, 5], out[i, 6] = p, ModflowGPU._rate_rounding(a[i], p, x[i], (y[i], s[i]))
        out[i, 7], out[i, 8], _ = ModflowGPU._add_package_flows(0.0f0, 0.0f0, 0.0f0, i, x[i], ((a, s, (Int32(1):Int32(length(s) + 1)), (Int32(1):Int32(length(s)))),))
    end
end

@testset "Exact products in Float32 on $(ModflowGPU.backend_name(TEST_BACKEND))" begin
    n = 5000
    a, x, y = ntuple(k -> Float32.(cbrt(k + 1) .* (50 .+ 40 .* sin.(k .* (1:n)))), 3)
    exact(v...) = BigFloat.(v[1]) .* (BigFloat.(v[2]) .- BigFloat.(v[3]))
    s = Float32.(-exact(a, x, y)) .* 1.001f0  # the terms cancel
    dev(v) = (d = KernelAbstractions.allocate(TEST_BACKEND, Float32, size(v)); copyto!(d, v); d)
    out = KernelAbstractions.allocate(TEST_BACKEND, Float32, n, 8)
    exact_product_kernel!(TEST_BACKEND)(out, dev(s), dev(a), dev(x), dev(y); ndrange = n)
    o = BigFloat.(Array(out))
    limit = 1.0e-5 .* eps.(abs.(a .* x))
    @test all(abs.(o[:, 1] .+ o[:, 2] .- (exact(a, x, y) .+ s)) .<= limit)
    @test all(abs.(o[:, 3] .+ o[:, 4] .- (exact(a, x, y) .+ BigFloat.(a) .* s)) .<= 1.0e-5 .* eps.(abs.(Float32.(o[:, 3]))) .+ limit)
    @test all(abs.(o[:, 5] .+ o[:, 6] .- (exact(a, x, y) .+ s)) .<= limit)
    @test all(abs.(o[:, 7] .+ o[:, 8] .+ (exact(a, x, zero(x)) .- s)) .<= 1.0e-5 .* eps.(max.(abs.(a .* x), abs.(s))))
end
