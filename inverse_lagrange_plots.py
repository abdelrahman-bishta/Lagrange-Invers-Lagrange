"""
Inverse Lagrange interpolation: solves the 3 inverse problems from the lecture
and plots the curve for each one.

Idea: swap the roles -> nodes are the y_i, values are the x_i,
then x(y) = sum x_i * M_i(y), evaluated at the target y.
"""
import numpy as np
import matplotlib
# matplotlib.use("Agg")          # remove this line if you want a pop-up window
import matplotlib.pyplot as plt


def basis(nodes, i, t):
    """Basis polynomial M_i(t) built on the given nodes."""
    M = 1.0
    for j in range(len(nodes)):
        if j != i:
            M *= (t - nodes[j]) / (nodes[i] - nodes[j])
    return M


def lagrange(nodes, values, t):
    """Sum values_i * basis_i(t). Works for a number or a numpy array t."""
    t = np.asarray(t, dtype=float)
    return sum(values[i] * basis(nodes, i, t) for i in range(len(nodes)))


def inverse_lagrange(xs, ys, target_y):
    """Estimate x such that f(x) = target_y (nodes = ys, values = xs)."""
    return lagrange(ys, xs, target_y)


# name, x-values, y-values, target y, true function f, exact answer
problems = [
    dict(name="Problem 1: x^3 - 2x - 5 = 0",
         xs=[2, 2.1, 2.2], ys=[-1, 0.061, 1.248], target=0,
         f=lambda x: x**3 - 2*x - 5, exact=2.09455148),
    dict(name="Problem 2: x^2 = 20",
         xs=[4, 4.5, 5], ys=[16, 20.25, 25], target=20,
         f=lambda x: x**2, exact=np.sqrt(20)),
    dict(name="Problem 3: cos x - x = 0",
         xs=[0.6, 0.7, 0.8], ys=[0.2253, 0.0648, -0.1033], target=0,
         f=lambda x: np.cos(x) - x, exact=0.73908513),
]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, p in zip(axes, problems):
    xs, ys, T = p["xs"], p["ys"], p["target"]

    # ---- solve ----
    Ms = [basis(ys, i, T) for i in range(len(ys))]
    root = inverse_lagrange(xs, ys, T)
    residual = abs(p["f"](root) - T)

    print(p["name"])
    for i, M in enumerate(Ms):
        print(f"  M{i}({T}) = {M:.6f}")
    print(f"  sum M = {sum(Ms):.6f}   (must be 1)")
    print(f"  x = {root:.5f}   | exact = {p['exact']:.5f}"
          f"   | |f(x) - target| = {residual:.6f}\n")

    # ---- plot ----
    # true function f(x)
    pad = 0.25 * (max(xs) - min(xs))
    xg = np.linspace(min(xs) - pad, max(xs) + pad, 400)
    ax.plot(xg, p["f"](xg), "--", color="#374151", lw=1.2, zorder=4, label="true f(x)")

    # inverse polynomial x = Q(y), drawn in the (x, y) plane as the curve (Q(y), y)
    ypad = 0.25 * (max(ys) - min(ys))
    yg = np.linspace(min(ys) - ypad, max(ys) + ypad, 400)
    ax.plot(lagrange(ys, xs, yg), yg, color="#14B8A6", lw=2.2,
            label="inverse polynomial x(y)")

    ax.axhline(T, color="#EF4444", lw=0.8, ls=":")
    ax.scatter(xs, ys, color="#0B1D3A", zorder=5, s=45, label="table points")
    ax.scatter([root], [T], color="#EF4444", marker="*", s=240, zorder=6,
               label=f"x = {root:.5f}")
    ax.set_xlim(xg[0], xg[-1])
    ax.set_ylim(yg[0], yg[-1])
    ax.set_title(f"{p['name']}\ntarget y = {T}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

fig.suptitle("Inverse Lagrange interpolation: x as a function of y", fontsize=14)
fig.tight_layout()
fig.savefig("inverse_lagrange_plots.png", dpi=150)
print("Saved figure: inverse_lagrange_plots.png")
plt.show()   # uncomment to open the plot window
