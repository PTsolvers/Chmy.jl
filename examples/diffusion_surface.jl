using Chmy
using GLMakie

# diffusion on a curved surface embedded in 3D, `∂f/∂t = Δf`, where `Δ` is the Laplace-Beltrami operator of the
# surface given by an explicit mapping of a rectangle of the plane
function diffusion_surface(n; lx = 2π, ly = 2π, duration = 0.5)
    # physics
    @scalars u
    # operators
    grad = Gradient(StaggeredCentralDifference())
    divg = Divergence(StaggeredCentralDifference())
    # normalized coordinates
    x = lx * ξ¹ / Project(↑, 1)(ξ¹)
    y = ly * ξ² / Project(↑, 2)(ξ²)
    z = -3sin(x) * cos(y)
    # the mapping of the rectangle to the surface, and its induced metric
    X = pack([x, y, z])
    J = grad(X)
    g = J ⋅ J'
    # detour: equations
    # divg(grad(u))
    # divg(inv(g)⋅gradₓᵢ(u))
    # j = sqrt(det(inv(g))) # Jacobian determinant
    # 1/j * divgₓᵢ(j * inv(g)⋅gradₓᵢ(u))
    # ∂(ju)/∂t = divgₓᵢ((j * inv(g))⋅gradₓᵢ(u))
    #   -                ----------
    #   a                    K
    # precompute metric
    @scalars a
    @tensors 2 @sym(K)
    # the flux, with no flux through any wall
    q = K ⋅ grad(interpolate(u, 𝓈))
    q̃ = override(q, (Boundary, 𝐧) => 0)
    # the Laplace-Beltrami operator
    Δ = divg(q̃) / a
    # the expressions of the fields, sampled at the cell centres and on the faces, which do not read any data
    N = (n + 1, n + 1)
    c, fx, fy = (1 // 2, 1 // 2), (0, 1 // 2), (1 // 2, 0)
    K̂ = sqrt(det(g)) * inv(g)
    A = tabulate(sqrt(det(g)), c, (n, n), N)
    K11, K12 = tabulate(K̂[1, 1], fx, (n + 1, n), N), tabulate(K̂[1, 2], fx, (n + 1, n), N)
    K21, K22 = tabulate(K̂[2, 1], fy, (n, n + 1), N), tabulate(K̂[2, 2], fy, (n, n + 1), N)
    # the surface at the cell centres, for plotting
    Xc = ntuple(i -> tabulate(X[i], c, (n, n), N), 3)
    # a Gaussian bump that is the same at any resolution
    u1 = tabulate(exp(-((x - 0.3lx)^2 + (y - 0.5ly)^2) / 0.4), c, (n, n), N)
    u2 = similar(u1)
    # bind data, the unknown first
    bnd = Binding(
        u[𝓈, 𝓈] => u1,
        a[𝓈, 𝓈] => A,
        K[1, 1][𝓅, 𝓈] => K11,
        K[1, 2][𝓅, 𝓈] => K12,
        K[1, 2][𝓈, 𝓅] => K21,
        K[2, 2][𝓈, 𝓅] => K22,
    )
    # every cell along an axis belongs to one block: the first cell, the interior, or the last cell, sampled in the
    # frame of the lower wall, of the kernel, or of the upper wall
    blocks = (((↓, 1 // 2), 1:1), ((:, 1 // 2), 2:(n - 1)), ((↑, -1 // 2), n:n))
    kernels = [(compile(Δ[px, py], bnd; inbounds = true), rx, ry) for (px, rx) in blocks, (py, ry) in blocks]
    # the stable time step of the explicit scheme with the coefficients frozen in every cell, set by the inverse
    gi = inv(g)
    dt_cell = 1 / (2 * (abs(gi[1, 1]) + abs(gi[2, 2]) + 2 * abs(gi[1, 2])))
    dt = 0.9 * minimum(tabulate(dt_cell, c, (n, n), N))
    nt = ceil(Int, duration / dt)
    mass0 = sum(A .* u1)
    u1 = run!(u1, u2, Base.tail(values(bnd)), kernels, dt, nt, N)
    println("relative change of the mass after $nt steps: ", abs(sum(A .* u1) - mass0) / mass0)
    return visme(u1, Xc)
end

# an expression that reads no data, sampled at the positions `x` relative to the grid point at every index of an
# array of size `dims`, on a grid of `N` points
tabulate(expr, x, dims, N) = tabulate(compile(expr[x...], Binding(); inbounds = true), dims, N)
tabulate(kernel::Function, dims, N) = [kernel((), Tuple(I), N) for I in CartesianIndices(dims)]

# the kernels are generated at run time, so the time loop is behind a function barrier
function run!(u1, u2, fields, kernels, dt, nt, N)
    for it in 1:nt
        # every block has a kernel of its own type, so the loop over the cells of a block is behind a barrier too
        for (kernel, rx, ry) in kernels
            step!(u2, u1, fields, kernel, rx, ry, dt, N)
        end
        u1, u2 = u2, u1
    end
    return u1
end

function step!(u2, u1, fields, kernel, rx, ry, dt, N)
    for j in ry, i in rx
        u2[i, j] = u1[i, j] + dt * kernel((u1, fields...), (i, j), N)
    end
    return
end

# the surface at the cell centres, coloured by the solution
function visme(u, (x, y, z))
    fig = Figure()
    ax = Axis3(fig[1, 1]; aspect = :data)
    plt = surface!(ax, x, y, z; color = u, colormap = :turbo)
    wireframe!(ax, x, y, z; color = :white, linewidth = 0.25, depth_shift = -1.0e-3)
    Colorbar(fig[1, 2], plt)
    return fig
end

diffusion_surface(64)
diffusion_surface(128)
