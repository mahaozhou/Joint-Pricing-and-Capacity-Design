"""Exact Erlang-C values, outward derivative bounds and stable rectangles."""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial

from .network import ZERO


@lru_cache(maxsize=32_768)
def time_cost(load, servers, rate, cost):
    u = load / rate
    if not 0 <= u < servers:
        raise ValueError("Erlang-C requires a strictly stable nonnegative load")
    polynomial = sum((servers - i) * u**i / factorial(i) for i in range(servers))
    return (cost / rate) * (1 + u**servers / ((servers - u) * factorial(servers - 1) * polynomial))


def floor_grid(x, denominator=10**12):
    return F((x * denominator).__floor__(), denominator)


def ceil_grid(x, denominator=10**12):
    return F((x * denominator).__ceil__(), denominator)


def slopes(lo, hi, n, rate, cost):
    a, b = lo / rate, hi / rate

    def S(u):
        return sum((n - i) * u**i / factorial(i) for i in range(n))

    def D(u):
        return sum((n - i)**2 * u**i / factorial(i) for i in range(n))

    def bound(x, y, z):
        return (cost / (rate**2 * factorial(n - 1))) * (
            x**(n - 1) * D(x) / ((n - y) * S(z)**2)
            + x**n / ((n - y)**2 * S(z))
        )

    return floor_grid(bound(a, a, b)), ceil_grid(bound(b, b, a))


def g(model, k, j, load):
    return time_cost(load, k[j], model.nu[j], model.c[j])


@lru_cache(maxsize=512)
def stable_box(model, k):
    limits = []
    for j in range(2):
        floor = model.E * model.q[2][j] if model.forced_e else ZERO
        ratios = [model.V / q[j] for q, demand in
                  zip(model.q, (model.lam, model.lam, ZERO if model.forced_e else model.E))
                  if demand > 0 and q[j] > 0]
        demand_load = model.lam * max(model.Q[j][:2]) + model.E * model.Q[j][2]
        if not ratios:
            limits.append((floor, floor))
            continue
        target = max(ratios) - model.plo[j] - model.t[j]
        capacity = k[j] * model.nu[j]
        if target <= g(model, k, j, floor):
            limits.append((floor, floor))
            continue
        if demand_load < capacity and g(model, k, j, demand_load) <= target:
            limits.append((floor, demand_load))
            continue
        lo, hi = floor, capacity
        iterations = 0
        while iterations < 44 or hi == capacity:
            mid = (lo + hi) / 2
            if g(model, k, j, mid) > target:
                hi = mid
            else:
                lo = mid
            iterations += 1
        limits.append((floor, min(demand_load, hi)))
    return tuple(limits)

