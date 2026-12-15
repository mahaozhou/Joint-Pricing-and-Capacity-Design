"""Exact and analytical examples from Supplements A, B, and C."""
from fractions import Fraction as Q
from pathlib import Path
import json
import math
import numpy as np
from scipy.optimize import brentq


def dot(q, c):
    return sum(x * y for x, y in zip(q, c))


def erlang_c_sojourn(ell, k, nu=54.0):
    if ell <= 0.0:
        return 1.0 / nu
    rho = ell / (k * nu)
    if rho >= 1.0:
        return math.inf
    a = ell / nu
    terms = [a ** n / math.factorial(n) for n in range(k)]
    last = (a ** k / math.factorial(k)) / (1.0 - rho)
    pw = last / (sum(terms) + last)
    return pw / (k * nu - ell) + 1.0 / nu


def solve_equilibrium_exact(Qm, kv, pv=60.0, pf=60.0, lam=572.0, lamE=30.0, V=150.0, T=20.0, cv=112.0, cf=168.0, nu=54.0, r=10.0):
    """Find the unique equilibrium for fixed fees and integer allocation kv (H != 0) to 1e-12."""
    kf = 18 - kv
    cap = np.array([kv * nu, kf * nu])

    def eval_x(x):
        ell = Qm @ x
        if ell[0] >= cap[0] or ell[1] >= cap[1] or ell[0] < -1e-12 or ell[1] < -1e-12:
            return None
        ell = np.maximum(ell, 0.0)
        C = np.array([pv + cv * erlang_c_sojourn(ell[0], kv, nu),
                      pf + T + cf * erlang_c_sojourn(ell[1], kf, nu)])
        U = V - Qm.T @ C
        return ell, C, U

    def is_eq(x, tol=1e-8):
        if x is None or np.any(x < -tol) or x[0] + x[1] > lam + tol or x[2] > lamE + tol:
            return False
        x = np.clip(x, 0.0, [lam, lam, lamE])
        ev = eval_x(x)
        if ev is None:
            return False
        _, _, U = ev
        tau = max(0.0, U[0], U[1])
        tauE = max(0.0, U[2])
        if x[0] > tol and abs(U[0] - tau) > tol:
            return False
        if x[1] > tol and abs(U[1] - tau) > tol:
            return False
        if x[0] + x[1] < lam - tol and tau > tol:
            return False
        if x[2] > tol and abs(U[2] - tauE) > tol:
            return False
        if x[2] < lamE - tol and tauE > tol:
            return False
        return True

    def max_t(base, d):
        lim = math.inf
        for j in (0, 1):
            dj = float(Qm[j] @ d)
            if dj > 1e-15:
                lim = min(lim, (cap[j] - 1e-9 - float(Qm[j] @ base)) / dj)
        return lim

    cands = []
    # 0-DOF corners
    for x in (
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, lamE]),
        np.array([lam, 0.0, 0.0]),
        np.array([lam, 0.0, lamE]),
        np.array([0.0, lam, 0.0]),
        np.array([0.0, lam, lamE]),
    ):
        cands.append(x)

    # 1-DOF cases: (i) xE fixed in {0, lamE}, single strategic channel partial
    for xE in (0.0, lamE):
        for ch, idx in ((0, 0), (1, 1)):
            base = np.array([0.0, 0.0, xE])
            d = np.zeros(3)
            d[ch] = 1.0
            hi = min(lam, max_t(base, d))
            if hi > 0:
                f = lambda t: eval_x(base + t * d)[2][idx]
                if f(0.0) >= 0.0 and f(hi) <= 0.0:
                    t = brentq(f, 0.0, hi, xtol=1e-13)
                    cands.append(base + t * d)
        # (ii) xE fixed in {0, lamE}, full strategic mixed (xv = s, xf = lam - s)
        base = np.array([0.0, lam, xE])
        d = np.array([1.0, -1.0, 0.0])
        lo, hi = 0.0, lam
        for j in (0, 1):
            b0, dj = float(Qm[j] @ base), float(Qm[j] @ d)
            if dj > 1e-15:
                hi = min(hi, (cap[j] - 1e-9 - b0) / dj)
            elif dj < -1e-15:
                lo = max(lo, (cap[j] - 1e-9 - b0) / dj)
            elif b0 >= cap[j]:
                hi = -1.0
        if lo < hi:
            f = lambda s: eval_x(base + s * d)[2][0] - eval_x(base + s * d)[2][1]
            if f(lo) * f(hi) <= 0.0:
                s = brentq(f, lo, hi, xtol=1e-13)
                cands.append(base + s * d)

    # (iii) strategic fixed at (0,0), (lam,0), or (0,lam), xE partial
    for s_vec in ((0.0, 0.0), (lam, 0.0), (0.0, lam)):
        base = np.array([s_vec[0], s_vec[1], 0.0])
        d = np.array([0.0, 0.0, 1.0])
        hi = min(lamE, max_t(base, d))
        if hi > 0:
            f = lambda t: eval_x(base + t * d)[2][2]
            if f(0.0) >= 0.0 and f(hi) <= 0.0:
                t = brentq(f, 0.0, hi, xtol=1e-13)
                cands.append(base + t * d)

    def invert_cost(C_target, p_eff, c_w, k):
        C0 = p_eff + c_w / nu
        if C_target < C0 - 1e-12:
            return None
        if C_target <= C0 + 1e-12:
            return 0.0
        cap_j = k * nu
        hi = cap_j * (1.0 - 1e-6)
        while p_eff + c_w * erlang_c_sojourn(hi, k, nu) < C_target:
            hi = 0.5 * (hi + cap_j)
            if cap_j - hi < 1e-12:
                return None
        return brentq(lambda ell: p_eff + c_w * erlang_c_sojourn(ell, k, nu) - C_target, 0.0, hi, xtol=1e-13)

    def invert_C_vec(C_star):
        lv = invert_cost(float(C_star[0]), pv, cv, kv)
        lf = invert_cost(float(C_star[1]), pf + T, cf, kf)
        if lv is None or lf is None:
            return None
        return np.array([lv, lf])

    # 2-DOF cases solved deterministically via 2x2 linear inversion in generalized-cost coordinates
    # (iv) mixed partial strategic with xE in {0, lamE}: Uv = Uf = 0
    Qs = Qm[:, [0, 1]]
    if abs(np.linalg.det(Qs)) > 1e-12:
        ell_star = invert_C_vec(np.linalg.solve(Qs.T, np.array([V, V])))
        if ell_star is not None:
            for xE in (0.0, lamE):
                xs = np.linalg.solve(Qs, ell_star - xE * Qm[:, 2])
                cands.append(np.array([xs[0], xs[1], xE]))

    # (v) single strategic partial + xE partial: U_ch = U_E = 0
    for ch in (0, 1):
        M = Qm[:, [ch, 2]]
        if abs(np.linalg.det(M)) > 1e-12:
            ell_star = invert_C_vec(np.linalg.solve(M.T, np.array([V, V])))
            if ell_star is not None:
                v = np.linalg.solve(M, ell_star)
                cands.append(np.array([v[0] if ch == 0 else 0.0, v[0] if ch == 1 else 0.0, v[1]]))

    # (vi) full strategic mixed + xE partial: Uv = Uf, UE = 0
    M_fm = np.column_stack([Qm[:, 0] - Qm[:, 1], Qm[:, 2]])
    if abs(np.linalg.det(M_fm)) > 1e-12:
        ell_star = invert_C_vec(np.linalg.solve(M_fm.T, np.array([0.0, V])))
        if ell_star is not None:
            v = np.linalg.solve(M_fm, ell_star - lam * Qm[:, 1])
            cands.append(np.array([v[0], lam - v[0], v[1]]))

    for x in cands:
        if is_eq(x):
            x = np.clip(x, 0.0, [lam, lam, lamE])
            ell, C, U = eval_x(x)
            X = float(x.sum())
            J = float(pv * ell[0] + pf * ell[1] - r * (lam + lamE - X))
            return dict(kv=kv, x=x, ell=ell, X=X, J=J, L=V - U)
    raise RuntimeError(f"Equilibrium not found for kv={kv}")


def check_c1():
    av, d1, d2, af, dE, aE = Q(15, 100), Q(40, 100), Q(35, 100), Q(15, 100), Q(5, 100), Q(25, 100)
    a, b = 1 - av, 1 - af
    z = a * b - d1 * d2
    factor = a * b / z
    assert factor == Q(289, 233) and abs(float(factor - 1) - 0.2403433476) < 1e-8

    Q_one = np.array([
        [float(1 / a), float(d2 / (a * b)), float(dE / a + aE * d2 / (a * b))],
        [float(d1 / (a * b)), float(1 / b), float(1 + aE / b)],
    ])
    Q_rec = np.array([
        [float(b / z), float(d2 / z), float((dE * b + aE * d2) / z)],
        [float(d1 / z), float(a / z), float(1 + (aE * a + dE * d1) / z)],
    ])
    assert np.allclose(Q_rec[:, :2], float(factor) * Q_one[:, :2], atol=1e-12)
    assert abs(Q_rec[0, 2] - float(factor) * Q_one[0, 2]) < 1e-12

    Lf_zero_wait = float(Q_rec[0, 1] * (60.0 + 112.0 / 54.0) + Q_rec[1, 1] * (80.0 + 168.0 / 54.0))
    assert abs(Lf_zero_wait - 158.575743) < 1e-4

    one_all = [solve_equilibrium_exact(Q_one, kv) for kv in range(1, 18)]
    rec_all = [solve_equilibrium_exact(Q_rec, kv) for kv in range(1, 18)]
    opt_one = max(one_all, key=lambda r: r["J"])
    opt_rec = max(rec_all, key=lambda r: r["J"])
    assert opt_one["kv"] == 12 and opt_rec["kv"] == 11
    # Verify strict uniqueness of optima
    assert opt_one["J"] - sorted(r["J"] for r in one_all)[-2] > 200.0
    assert opt_rec["J"] - sorted(r["J"] for r in rec_all)[-2] > 1500.0

    o11, o12 = one_all[10], one_all[11]
    r11, r12 = rec_all[10], rec_all[11]
    lv_fixed = float((Q_rec @ o11["x"])[0])
    dJ_one = o12["J"] - o11["J"]
    dJ_rec = r12["J"] - r11["J"]
    dX_rec = r12["X"] - r11["X"]

    dw_v = float(Q_rec[0, 0] * 112.0 * ((erlang_c_sojourn(r11["ell"][0], 12) - 1 / 54) - (erlang_c_sojourn(r11["ell"][0], 11) - 1 / 54)))
    dw_f = float(Q_rec[1, 0] * 168.0 * ((erlang_c_sojourn(r11["ell"][1], 6) - 1 / 54) - (erlang_c_sojourn(r11["ell"][1], 7) - 1 / 54)))
    assert abs(o11["X"] - 556.80) < 0.01 and abs(o11["ell"][0] - 588.99) < 0.01
    assert abs(lv_fixed - 730.55) < 0.01 and lv_fixed > 594.0
    assert abs(r11["X"] - 391.68) < 0.01 and abs(r11["ell"][0] - 534.46) < 0.01
    assert abs(dJ_one - 352.77) < 0.01 and abs(dJ_rec - (-1547.76)) < 0.01
    assert abs(dw_v - (-1.18)) < 0.01 and abs(dw_f - 1.95) < 0.01 and abs(dw_v + dw_f - 0.77) < 0.01
    assert abs(dX_rec - (-11.15)) < 0.01

    return dict(
        ab_over_z=str(factor),
        zero_wait_Lf=round(Lf_zero_wait, 6),
        one_ref_opt_kv=opt_one["kv"],
        recurrent_opt_kv=opt_rec["kv"],
        one_ref_kv11_X=round(o11["X"], 6),
        one_ref_kv11_lv=round(float(o11["ell"][0]), 6),
        recurrent_fixed_flow_lv=round(lv_fixed, 6),
        recurrent_kv11_X=round(r11["X"], 6),
        recurrent_kv11_lv=round(float(r11["ell"][0]), 6),
        dJ_one_ref_11_to_12=round(dJ_one, 6),
        dJ_recurrent_11_to_12=round(dJ_rec, 6),
        wait_cost_delta_v=round(dw_v, 6),
        wait_cost_delta_f=round(dw_f, 6),
        dX_recurrent_11_to_12=round(dX_rec, 6),
    )


def check_c3():
    Q0 = np.array([
        [1.0 / 0.85, 0.0, 0.05 / 0.85],
        [0.10 / (0.85 ** 2), 1.0 / 0.85, 1.0 + 0.25 / 0.85 + 0.05 * 0.10 / (0.85 ** 2)],
    ])

    def eval_s(s):
        lv = (s + 1.5) / 0.85
        lf = (605.0 - s + 0.10 * lv) / 0.85
        Cv = 60.0 + 112.0 * erlang_c_sojourn(lv, 2)
        Cf = 80.0 + 20.0 + 168.0 * erlang_c_sojourn(lf, 16)
        L = Q0.T @ np.array([Cv, Cf])
        J = 60.0 * lv + 80.0 * lf
        return lv, lf, L, J

    _, _, L_lo, _ = eval_s(87.1836)
    _, _, L_hi, _ = eval_s(87.1837)
    assert L_lo[0] - L_lo[1] < 0.0 < L_hi[0] - L_hi[1]
    s_star = brentq(lambda s: eval_s(s)[2][0] - eval_s(s)[2][1], 87.1836, 87.1837, xtol=1e-13)
    lv, lf, L, J = eval_s(s_star)
    assert max(L) < 150.0 and abs(L[0] - 121.43) < 0.01 and abs(L[2] - 139.65) < 0.01
    assert abs(lv - 104.33) < 0.01 and abs(lf - 621.47) < 0.01 and abs(J - 55977.64) < 0.01

    ub_Bf = (Q(60) + Q(112) / (Q(54) - Q(30, 17))) / Q(3, 4)
    ub_Bv = (Q(85, 100) * 60 + Q(10, 100) * 80) / (Q(85, 100) ** 2)
    assert ub_Bv == Q(23600, 289) and ub_Bf < Q(8286, 100) and ub_Bv < Q(8286, 100)
    ub_single = 572 * Q(8286, 100) + 30 * 150
    assert ub_single == Q(5189592, 100) and float(ub_single) < J

    z128 = 0.85 ** 2 - 0.10 * 0.128
    lv_128 = (0.128 * 572.0 + (0.05 * 0.85 + 0.25 * 0.128) * 30.0) / z128
    assert abs((lv_128 - lv) - 1.98) < 0.01

    return dict(
        root_s=round(s_star, 6),
        lv=round(lv, 6),
        lf=round(lf, 6),
        Lv=round(float(L[0]), 6),
        LE=round(float(L[2]), 6),
        J_mixed=round(J, 6),
        ub_Bf=str(ub_Bf),
        ub_Bv=str(ub_Bv),
        ub_single_channel=str(ub_single),
        lv_diff_vs_d2_0128=round(lv_128 - lv, 6),
    )


def run():
    out = {}
    c = (Q(56, 19) + Q(20, 19), Q(20, 10))
    cols = [(1, 0), (0, 2), (Q(1, 4), Q(3, 2))]
    assert all(dot(q, c) == 4 for q in cols)
    for x in [(1, 5, 0), (0, 2, 4)]:
        assert tuple(dot(q, x) for q in zip(*cols)) == (1, 10) and sum(x) == 6
    out["A.2"] = dict(loads=[1, 10], entry_endpoints=[[1, 5, 0], [0, 2, 4]], X=6, V=4, H=0)
    assert 1 + 1 / (1 - Q(1, 2)) == 3 and 2 * (1 + 1) > 3 and 9 + 1 > 3
    out["B.1.1"] = dict(one_visit_virtual_rate="1/2", recurrent_virtual_rate=0, empty_cost=4, V=3)
    z, e = Q(21, 100), Q(52, 100)
    v, f = Q(8, 5) * z + Q(6, 5) * e, z + Q(3, 2) * e
    cv, cf = Q(1, 20) / (1 - v), Q(1, 100) / (1 - f)
    lv = 4 * cv
    assert (lv, Q(8, 5) * cv + cf, Q(6, 5) * cv + Q(3, 2) * cf) == (5, 3, 3)
    h = Q(-3, 10)
    I = Q(1, 4) ** 2 * (1 - v) ** 2 * 20 + Q(2, 5) ** 2 * (1 - f) ** 2 * 100
    slope = (-lv * I - h * e) / (h * h)
    assert slope == Q(23, 15)
    out["B.2.2"] = dict(x=["0", str(z), str(e)], load=[str(v), str(f)], I=str(I), dxE_ddeltaE=str(slope))
    rows = []
    for r, p in [(Q(1, 6), Q(1, 2)), (Q(20, 27), Q(1, 3))]:
        l = 1 - 2 / (3 - p)
        assert Q(1, 11) < l < Q(2, 7) and 3 - 2 / (1 - l) ** 2 + 3 * r / 4 == 0
        rows.append([r, p, Q(1, 2) + 3 * l / 4, Q(1, 2) - l / 4])
    assert rows[1][2] > rows[0][2] and rows[1][3] < rows[0][3]
    out["B.3.3"] = [dict(zip(["r", "pv", "X", "xE"], map(str, row))) for row in rows]
    out["C.1"] = check_c1()
    out["C.3"] = check_c3()
    Path("data/exact_checks.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("Six exact and analytical checks passed (A.2, B.1.1, B.2.2, B.3.3, C.1, C.3).")


if __name__ == "__main__":
    run()
