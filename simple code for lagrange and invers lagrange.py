def lagrange(xs, ys, t):
    total = 0
    for i in range(len(xs)):
        L = 1
        for j in range(len(xs)):
            if j != i:
                L *= (t - xs[j]) / (xs[i] - xs[j])
        total += ys[i] * L
    return total

# ---- Ordinary Lagrange ----
x1, y1 = [1, 3, 4, 6], [-7, 5, 8, 14]
x2, y2 = [100, 121, 144], [10, 11, 12]
x3, y3 = [0, 1/6, 1/2], [0, 0.5, 1]

print("P(2)      =", round(lagrange(x1, y1, 2), 4))
print("sqrt(115) =", round(lagrange(x2, y2, 115), 4))
print("sin(pi/8) =", round(lagrange(x3, y3, 1/8), 4))



# uses the same lagrange() function
# Same function: the y-values are passed as nodes, the x-values as values, and the target is 0 for a root 
xa, ya = [2, 2.1, 2.2], [-1, 0.061, 1.248]
xb, yb = [4, 4.5, 5], [16, 20.25, 25]
xc, yc = [0.6, 0.7, 0.8], [0.2253, 0.0648, -0.1033]

print("x^3-2x-5 = 0  ->", round(lagrange(ya, xa, 0), 4))
print("x^2 = 20      ->", round(lagrange(yb, xb, 20), 4))
print("cos x - x = 0 ->", round(lagrange(yc, xc, 0), 4))