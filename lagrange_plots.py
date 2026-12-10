"""
Lagrange interpolation: solves the 4 problems from the lecture
and plots the interpolating polynomial for each one.
"""
import numpy as np
import matplotlib
# matplotlib.use("Agg")          # remove this line if you want a pop-up window
import matplotlib.pyplot as plt


def basis(xs, i, t):
    """Lagrange basis polynomial L_i(t)."""
    L = 1.0
    for j in range(len(xs)):
        if j != i:
            L *= (t - xs[j]) / (xs[i] - xs[j])
    return L


def lagrange(xs, ys, t):
    """P_n(t) = sum y_i * L_i(t). Works for a number or a numpy array t."""
    t = np.asarray(t, dtype=float)
    return sum(ys[i] * basis(xs, i, t) for i in range(len(xs)))


# name, nodes, values, target, true function (or None), plot range
problems = [
    dict(name="Problem 1: P(2)",
         xs=[1, 3, 4, 6], ys=[-7, 5, 8, 14], t=2,
         true=None, lo=0.5, hi=6.5),
    dict(name="Problem 2: sqrt(115)",
         xs=[100, 121, 144], ys=[10, 11, 12], t=115,
         true=np.sqrt, lo=95, hi=150),
    dict(name="Problem 3: sin(pi/8), y = sin(pi x)",
         xs=[0, 1/6, 1/2], ys=[0, 0.5, 1], t=1/8,
         true=lambda x: np.sin(np.pi * x), lo=-0.05, hi=0.55),
    dict(name="Problem 4: f(3)",
         xs=[0, 1, 2, 5], ys=[2, 3, 12, 147], t=3,
         true=None, lo=-0.5, hi=5.5),
]

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, p in zip(axes.ravel(), problems):
    xs, ys, t = p["xs"], p["ys"], p["t"]

    # ---- solve ----
    Ls = [basis(xs, i, t) for i in range(len(xs))]
    value = lagrange(xs, ys, t)

    print(p["name"])
    for i, L in enumerate(Ls):
        print(f"  L{i}({t:.6g}) = {L:.6f}")
    print(f"  sum L = {sum(Ls):.6f}   (must be 1)")
    print(f"  P({t:.6g}) = {value:.4f}", end="")
    if p["true"] is not None:
        print(f"   | true value = {float(p['true'](t)):.4f}", end="")
    print("\n")

    # ---- plot ----
    grid = np.linspace(p["lo"], p["hi"], 400)
    ax.plot(grid, lagrange(xs, ys, grid), color="#14B8A6", lw=2.2,
            label=f"P{len(xs)-1}(x)")
    if p["true"] is not None:
        ax.plot(grid, p["true"](grid), "--", color="gray", lw=1.5,
                label="true function")
    ax.scatter(xs, ys, color="#0B1D3A", zorder=5, s=45, label="data points")
    ax.scatter([t], [value], color="#EF4444", marker="*", s=220, zorder=6,
               label=f"P({t:.4g}) = {value:.4f}")
    ax.axvline(t, color="#EF4444", lw=0.8, ls=":")
    ax.set_title(p["name"])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

fig.suptitle("Lagrange interpolation: polynomial curves", fontsize=14)
fig.tight_layout()
fig.savefig("lagrange_plots.png", dpi=150)
print("Saved figure: lagrange_plots.png")
plt.show()   # uncomment to open the plot window
