#!/usr/bin/env python3
"""newton_solve - Newton-Raphson root finding and system solver."""
import sys, math

def newton(f, df, x0, tol=1e-10, max_iter=100):
    x = x0
    for _ in range(max_iter):
        fx = f(x)
        if abs(fx) < tol: return x
        dfx = df(x)
        if abs(dfx) < 1e-15: raise ValueError("Zero derivative")
        x = x - fx / dfx
    return x

def secant(f, x0, x1, tol=1e-10, max_iter=100):
    for _ in range(max_iter):
        f0, f1 = f(x0), f(x1)
        if abs(f1) < tol: return x1
        if abs(f1 - f0) < 1e-15: break
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, x1 = x1, x2
    return x1

def bisect(f, a, b, tol=1e-10, max_iter=100):
    if f(a) * f(b) > 0: raise ValueError("Same sign at endpoints")
    for _ in range(max_iter):
        mid = (a + b) / 2
        if abs(f(mid)) < tol or (b - a) / 2 < tol:
            return mid
        if f(a) * f(mid) < 0: b = mid
        else: a = mid
    return (a + b) / 2

def test():
    # sqrt(2) via x^2 - 2 = 0
    r = newton(lambda x: x**2 - 2, lambda x: 2*x, 1.0)
    assert abs(r - math.sqrt(2)) < 1e-9
    # cube root of 27
    r2 = newton(lambda x: x**3 - 27, lambda x: 3*x**2, 3.5)
    assert abs(r2 - 3.0) < 1e-9
    r3 = secant(lambda x: x**2 - 2, 1.0, 2.0)
    assert abs(r3 - math.sqrt(2)) < 1e-9
    r4 = bisect(lambda x: x**3 - 8, 0, 4)
    assert abs(r4 - 2.0) < 1e-9
    print("newton_solve: all tests passed")

if __name__ == "__main__":
    test() if "--test" in sys.argv else print("Usage: newton_solve.py --test")
