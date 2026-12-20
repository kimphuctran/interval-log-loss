"""Numerical checks for the sharp small-budget two-sided bound.

Run with Python 3 and NumPy. No external data or random draws are needed.
The grid evaluates the pointwise inequality using reflected debts directly.
The separate path check enumerates binary histories using actual p and q.
These finite tests are diagnostics and do not replace the proof.
"""
import numpy as np


ALPHAS = (0.0, 0.25, 0.5, 0.75)
TOL = 1e-11


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def centered_cost(x, alpha):
    """f(exp(x)), with x = log(p/q), f(1) = f'(1) = 0."""
    if alpha == 0:
        return np.exp(x) * x - np.expm1(x)
    return (1 - alpha) * np.expm1(x) - np.expm1((1 - alpha) * x)


def chord(lo, hi, x, alpha):
    """Secant of f on [exp(lo), exp(hi)], evaluated at exp(x)."""
    den = np.expm1(hi - lo)
    upper = np.divide(np.expm1(x - lo), den, where=den != 0,
                      out=np.zeros_like(x - lo + hi))
    return (1 - upper) * centered_cost(lo, alpha) + upper * centered_cost(hi, alpha)


def potential(B, U, loss, gain, alpha):
    return np.exp((1 - alpha) * loss) * chord(gain - U, B - loss, 0.0, alpha)


def grid_check(B, U, alpha):
    # Test the whole debt rectangle, including states not needed for reachability.
    loss = np.linspace(0, B, 41)[:, None, None]
    gain = np.linspace(0, U, 41)[None, :, None]
    lo, hi = gain - U, B - loss
    x = lo + (hi - lo) * np.linspace(0, 1, 65)
    # Also test the exact reset thresholds when admissible, plus the no-op.
    special = [np.clip(-loss, lo, hi), np.clip(gain, lo, hi), np.clip(0.0, lo, hi)]
    x = np.concatenate([x] + special, axis=-1)
    new_loss = np.maximum(0, loss + x)
    new_gain = np.maximum(0, gain - x)
    check(new_loss.max() <= B + TOL and new_gain.max() <= U + TOL,
          "A grid transition is infeasible")
    left = centered_cost(x, alpha) + potential(B, U, new_loss, new_gain, alpha)
    right = np.exp((1 - alpha) * loss) * chord(lo, hi, x, alpha)
    residual = left - right
    check(np.all(np.isfinite(residual)), "Nonfinite residual")
    worst = np.unravel_index(residual.argmax(), residual.shape)
    check(residual[worst] <= TOL,
          f"Failed at B={B}, U={U}, alpha={alpha}, index={worst}, "
          f"log(p/q)={x[worst]}, residual={residual[worst]}")
    return x.size, max(0.0, float(residual[worst]))


def binary_pair(lo, hi):
    """Create positive normalized binary laws with ratios exp(lo), exp(hi)."""
    m, M = np.exp(lo), np.exp(hi)
    q = np.array([(M - 1) / (M - m), (1 - m) / (M - m)])
    p = q * np.array([m, M])
    check(min(p.min(), q.min()) > 0, "Degenerate binary pair")
    check(abs(p.sum() - 1) < TOL and abs(q.sum() - 1) < TOL,
          "Binary pair does not normalize")
    return p, q


def enumerate_paths(B, U, alpha, horizon, large_example=False):
    """Integrate cumulative conditional cost under Q, checking every interval."""
    total_cost = 0.0
    total_weight = 0.0
    base = np.array([0.3, 0.7])
    active = binary_pair(-1.0 if large_example else -U, B)
    for path in range(2 ** horizon):
        weight, cost = 1.0, 0.0
        steps = []
        for t in range(horizon):
            # For the large-budget example, repeat after the low-ratio outcome.
            use_pair = t == 0 or (large_example and t == 1 and path % 2 == 0)
            p, q = active if use_pair else (base, base)
            if alpha == 0:
                cost += np.dot(p, np.log(p / q))
            else:
                cost += 1 - np.sum(p ** (1 - alpha) * q ** alpha)
            y = (path >> t) & 1
            weight *= q[y]
            steps.append(np.log(p[y] / q[y]))
            # Check every suffix of this prefix independently of the debt formula.
            partial = np.cumsum(steps[::-1])
            check(partial.min() >= -U - TOL and partial.max() <= B + TOL,
                  f"Path {path} violates an interval cap")
        total_cost += weight * cost
        total_weight += weight
    check(abs(total_weight - 1) < TOL, "Path weights do not sum to one")
    return total_cost


def main():
    cases = [(0.5, 0.5), (np.log(2), np.log(2)), (0.9, 0.1),
             (0.2, 2.0), (0.1, 3.0)]
    count, violation, sharp_error = 0, 0.0, 0.0
    for B, U in cases:
        check(B <= U / np.expm1(U) + TOL, "Outside the sufficient regime")
        for alpha in ALPHAS:
            size, residual = grid_check(B, U, alpha)
            count += size
            violation = max(violation, residual)
            attained = enumerate_paths(B, U, alpha, 5)
            predicted = potential(B, U, 0.0, 0.0, alpha)
            sharp_error = max(sharp_error, abs(attained - predicted))
            if alpha == 0 and B == U:
                check(abs(attained - B * np.tanh(B / 2)) <= TOL,
                      "Symmetric closed form mismatch")
        print(f"PASS  B={B:.8g}  U={U:.8g}  "
              f"one-step KL={enumerate_paths(B, U, 0.0, 1):.10f}")
    check(sharp_error <= TOL, "Sharpness mismatch")
    print(f"Grid: {count:,} pointwise checks over alpha={ALPHAS}")
    print(f"Largest positive residual: {violation:.3e}")
    print(f"Largest five-step sharpness error: {sharp_error:.3e}")
    first = enumerate_paths(2.0, 2.0, 0.0, 1)
    second = enumerate_paths(2.0, 2.0, 0.0, 2, large_example=True)
    check(second > first + 0.35, "Expected large-budget separation missing")
    print(f"PASS  B=U=2  one-step maximum={first:.10f}  "
          f"two-step feasible KL={second:.10f}")
    print("All checks passed. The one-step formula fails for these larger budgets.")


if __name__ == "__main__":
    main()
