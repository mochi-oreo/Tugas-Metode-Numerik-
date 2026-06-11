"""
Numerical ODE Solver - Assignment 9
Equation: (3y + 1) dy = 2x^2 dx  =>  dy/dx = 2x^2 / (3y + 1)
Initial condition: y(0) = 1
Find y(2) using h = 0.5

Methods:
1. Analytical
2. Euler's Method (RK1)
3. Heun's Method (RK2, a2 = 1/2)
4. Midpoint Method (RK2, a2 = 1)

By: [Nama] - Metode Numerik
"""

import numpy as np

# ─────────────────────────────────────────────
# ODE Definition
# ─────────────────────────────────────────────
def f(x, y):
    """dy/dx = 2x^2 / (3y + 1)"""
    return 2 * x**2 / (3 * y + 1)

# ─────────────────────────────────────────────
# 1. ANALYTICAL SOLUTION
# ─────────────────────────────────────────────
def analytical(x):
    """
    Separable ODE:
      (3y+1) dy = 2x^2 dx
      3y^2/2 + y = 2x^3/3 + C
    With y(0)=1: C = 3/2 + 1 = 5/2
    Solve quadratic: 3y^2 + 2y - (4x^3/3 + 5) = 0
    y = (-2 + sqrt(4 + 12*(4x^3/3 + 5))) / 6  (take positive root)
    """
    C = 3/2 + 1  # = 2.5
    rhs = (2/3) * x**3 + C
    # 3y^2/2 + y = rhs  =>  3y^2 + 2y - 2*rhs = 0
    a_coef = 3
    b_coef = 2
    c_coef = -2 * rhs
    discriminant = b_coef**2 - 4 * a_coef * c_coef
    y = (-b_coef + np.sqrt(discriminant)) / (2 * a_coef)
    return y

# ─────────────────────────────────────────────
# 2. EULER'S METHOD (RK1)
# ─────────────────────────────────────────────
def euler(x0, y0, h, x_end):
    print("\n" + "="*55)
    print("  EULER'S METHOD (RK1)")
    print("="*55)
    print(f"{'Step':>4} | {'x':>6} | {'y':>12} | {'k1=f(x,y)':>14} | {'y_new':>12}")
    print("-"*55)

    x, y = x0, y0
    steps = int(round((x_end - x0) / h))

    for i in range(steps):
        k1 = f(x, y)
        y_new = y + h * k1
        print(f"{i+1:>4} | {x:>6.2f} | {y:>12.8f} | {k1:>14.8f} | {y_new:>12.8f}")
        x = round(x + h, 10)
        y = y_new

    print(f"\n  ➜ y({x_end}) ≈ {y:.8f}")
    return y

# ─────────────────────────────────────────────
# 3. HEUN'S METHOD (RK2, a2 = 1/2)
# ─────────────────────────────────────────────
def heun(x0, y0, h, x_end):
    print("\n" + "="*70)
    print("  HEUN'S METHOD (RK2, a2 = 1/2)")
    print("="*70)
    print(f"{'Step':>4} | {'x':>6} | {'y':>12} | {'k1':>12} | {'k2':>12} | {'y_new':>12}")
    print("-"*70)

    x, y = x0, y0
    steps = int(round((x_end - x0) / h))

    for i in range(steps):
        k1 = f(x, y)
        k2 = f(x + h, y + h * k1)
        phi = 0.5 * k1 + 0.5 * k2   # a1=1/2, a2=1/2
        y_new = y + h * phi
        print(f"{i+1:>4} | {x:>6.2f} | {y:>12.8f} | {k1:>12.8f} | {k2:>12.8f} | {y_new:>12.8f}")
        x = round(x + h, 10)
        y = y_new

    print(f"\n  ➜ y({x_end}) ≈ {y:.8f}")
    return y

# ─────────────────────────────────────────────
# 4. MIDPOINT METHOD (RK2, a2 = 1)
# ─────────────────────────────────────────────
def midpoint(x0, y0, h, x_end):
    print("\n" + "="*70)
    print("  MIDPOINT METHOD (RK2, a2 = 1)")
    print("="*70)
    print(f"{'Step':>4} | {'x':>6} | {'y':>12} | {'k1':>12} | {'k2':>12} | {'y_new':>12}")
    print("-"*70)

    x, y = x0, y0
    steps = int(round((x_end - x0) / h))

    for i in range(steps):
        k1 = f(x, y)
        # Midpoint: a2=1, p2=1/2, q21=1/2
        x_mid = x + h / 2
        y_mid = y + (h / 2) * k1
        k2 = f(x_mid, y_mid)
        y_new = y + h * k2  # phi = k2 (a1=0, a2=1)
        print(f"{i+1:>4} | {x:>6.2f} | {y:>12.8f} | {k1:>12.8f} | {k2:>12.8f} | {y_new:>12.8f}")
        x = round(x + h, 10)
        y = y_new

    print(f"\n  ➜ y({x_end}) ≈ {y:.8f}")
    return y

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    x0, y0 = 0.0, 1.0
    h = 0.5
    x_end = 2.0

    print("=" * 55)
    print("  NUMERICAL ODE SOLVER - Assignment 9")
    print(f"  Eq: (3y+1)dy = 2x² dx,  y(0)={y0},  h={h}")
    print("=" * 55)

    # Analytical
    y_exact = analytical(x_end)
    print(f"\n  [1] ANALYTICAL:  y({x_end}) = {y_exact:.8f}")

    # Numerical methods
    y_euler   = euler(x0, y0, h, x_end)
    y_heun    = heun(x0, y0, h, x_end)
    y_mid     = midpoint(x0, y0, h, x_end)

    # Summary
    print("\n" + "=" * 55)
    print("  SUMMARY")
    print("=" * 55)
    print(f"  {'Method':<30} {'y(2)':>12} {'Error (%)':>10}")
    print("-" * 55)
    methods = [
        ("Analytical (Exact)",    y_exact,  None),
        ("Euler's (RK1)",         y_euler,  abs(y_euler - y_exact)/y_exact*100),
        ("Heun's (RK2, a2=1/2)",  y_heun,   abs(y_heun  - y_exact)/y_exact*100),
        ("Midpoint (RK2, a2=1)",  y_mid,    abs(y_mid   - y_exact)/y_exact*100),
    ]
    for name, val, err in methods:
        err_str = f"{err:.4f}%" if err is not None else "—"
        print(f"  {name:<30} {val:>12.8f} {err_str:>10}")
    print("=" * 55)
