"""Evaluate the strictly one-way F2 policy in the full recurrent reference network (Section D.1).

Reuses the archived certified fixed-policy evaluation ref-steady-F2-two-2-keep for
k=(2,16), p=(60,80), and evaluates the missing fixed-policy comparison k=(1,17),
p=(60,80) using the generic equilibrium solver and exact rational VI certification.
These fixed-policy evaluations are separate from the 1,429 optimization cases.
"""
from fractions import Fraction as F
from pathlib import Path
import sys
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
DATA_ROOT = CODE_DIR if (CODE_DIR / 'data').exists() else CODE_DIR.parent / 'results'
sys.path.insert(0, str(CODE_DIR / 'engine'))

import run_stage4 as st
from experiments.stage4_design import CLINICAL, setting
from optimization.witness import price_trial, sharpen_single_partial, utilities


def run():
    diag = pd.read_csv(DATA_ROOT / 'data/diagnostics.csv').set_index('case')
    base = pd.read_csv(DATA_ROOT / 'data/base.csv').set_index('case')
    carry = pd.read_csv(DATA_ROOT / 'data/carry.csv').set_index('case')

    oneway = diag.loc['O-F2-F']
    reported = base.loc['M0008']
    reused = carry.loc['ref-steady-F2-two-2-keep']

    # Confirm the reused carry certificate matches exact reference inputs at k=(2,16), p=(60,80).
    cert_k2 = st.read_record(DATA_ROOT / 'certificates/carry/ref-steady-F2-two-2-keep.json.gz')
    m_ref = setting(CLINICAL['new'], (572, 30), 'F2')
    expected_params = dict(m_ref.record(), price=[['60', '60'], ['80', '80']])
    assert cert_k2['parameters'] == expected_params, 'Reused k=(2,16) certificate parameter mismatch.'
    assert cert_k2['fixed_kv'] == 2 and cert_k2['replay'] == 'certified'

    # Direct fixed-flow mapping of one-way entry rates through full recurrent Q.
    x_ow = (F(str(float(oneway['xv']))), F(str(float(oneway['xf']))), F(str(float(oneway['xE']))))
    fixed_load = m_ref.load(x_ow)
    assert float(fixed_load[0]) > 54.0, 'Expected one-way entry flow to exceed 1-clinician virtual capacity.'

    reported_opt = float(reported['objective'])
    p_fixed = (F(60), F(80))
    rows = []

    # Policy 1 (newly evaluated): one-way selected policy k=(1,17), p=(60,80) under full network.
    k1 = (1, 17)
    lo1, hi1, w1 = price_trial(m_ref, k1, p_fixed)
    sh1 = sharpen_single_partial(m_ref, k1, w1)
    if sh1 is not None and (sh1[1] - sh1[0]) < (hi1 - lo1):
        lo1, hi1, w1 = sh1
    x1 = tuple(F(v) for v in w1['trial_x'])
    ld1, u1 = utilities(m_ref, k1, p_fixed, x1)
    cap1 = (k1[0] * m_ref.nu[0], k1[1] * m_ref.nu[1])
    stable1 = all(ld1[j] < cap1[j] for j in range(2))
    assert stable1, 'Expected stable equilibrium for k=(1,17), p=(60,80).'
    assert (hi1 - lo1) <= F('1e-6'), f'Unexpectedly wide VI enclosure for k=(1,17): {float(hi1 - lo1)}'
    assert x1[0] == 0 and x1[2] == 0 and u1[0] < 0 and u1[2] < 0
    assert F(w1['bounds']['x_E'][1]) < F('1e-9'), 'Expected zero mandatory in-person entry at k=(1,17).'
    # Verify U_v < 0 and U_E < 0 even at the lower corner of the VI load enclosure (strict proof of x_v = x_E = 0).
    from model.queueing import g as time_cost
    c_lo = tuple(p_fixed[j] + m_ref.t[j] + time_cost(m_ref, k1, j, F(w1['bounds'][f'load_{ch}'][0]))
                 for j, ch in enumerate(('v', 'f')))
    assert m_ref.V - sum(a * b for a, b in zip(m_ref.q[0], c_lo)) < 0
    assert m_ref.V - sum(a * b for a, b in zip(m_ref.q[2], c_lo)) < 0

    G1 = p_fixed[0] * ld1[0] + p_fixed[1] * ld1[1]
    X1 = sum(x1)
    pen1 = m_ref.r * (m_ref.N - X1)
    J1 = G1 - pen1
    loss1_abs = reported_opt - float(J1)
    loss1_pct = loss1_abs / reported_opt * 100.0

    rows.append(dict(
        policy_id='oneway-F2-k1-17-full',
        source='evaluated_fixed_policy',
        kv=1, kf=17, pv=60.0, pf=80.0,
        xv=float(x1[0]), xf=float(x1[1]), xE=float(x1[2]),
        S=float(x1[0] + x1[1]), X=float(X1),
        load_v=float(ld1[0]), load_f=float(ld1[1]),
        util_v=float(ld1[0] / cap1[0]), util_f=float(ld1[1] / cap1[1]),
        U_v=float(u1[0]), U_f=float(u1[1]), U_E=float(u1[2]),
        revenue=float(G1), penalty=float(pen1), objective=float(J1),
        stable=stable1, vi_gap=float(F(w1['VI'])),
        obj_lower=float(lo1), obj_upper=float(hi1), obj_gap=float(hi1 - lo1),
        load_v_lo=float(F(w1['bounds']['load_v'][0])), load_v_hi=float(F(w1['bounds']['load_v'][1])),
        load_f_lo=float(F(w1['bounds']['load_f'][0])), load_f_hi=float(F(w1['bounds']['load_f'][1])),
        X_lo=float(F(w1['bounds']['total'][0])), X_hi=float(F(w1['bounds']['total'][1])),
        xE_lo=float(F(w1['bounds']['x_E'][0])), xE_hi=float(F(w1['bounds']['x_E'][1])),
        source_oneway_X=float(oneway['X']),
        source_oneway_objective=float(oneway['objective']),
        source_fixed_flow_load_v=float(fixed_load[0]),
        source_fixed_flow_load_f=float(fixed_load[1]),
        reported_full_opt_objective=reported_opt,
        loss_vs_reported_opt_abs=loss1_abs,
        loss_vs_reported_opt_pct=loss1_pct,
    ))

    # Policy 2 (reused from carry): reallocate one clinician to k=(2,16) at same fees p=(60,80).
    w2 = cert_k2['allocations'][0]['witness']
    J2 = float(reused['objective'])
    loss2_abs = reported_opt - J2
    loss2_pct = loss2_abs / reported_opt * 100.0
    rows.append(dict(
        policy_id='oneway-F2-k2-16-full',
        source='reused_carry:ref-steady-F2-two-2-keep',
        kv=int(reused['kv']), kf=int(reused['kf']),
        pv=float(reused['pv']), pf=float(reused['pf']),
        xv=float(reused['xv']), xf=float(reused['xf']), xE=float(reused['xE']),
        S=float(reused['S']), X=float(reused['X']),
        load_v=float(reused['load_v']), load_f=float(reused['load_f']),
        util_v=float(reused['util_v']), util_f=float(reused['util_f']),
        U_v=float(reused['path_v_utility']), U_f=float(reused['path_f_utility']),
        U_E=float(reused['path_E_utility']),
        revenue=float(reused['revenue']), penalty=float(reused['penalty']),
        objective=J2,
        stable=bool(reused['stable']), vi_gap=float(F(w2['VI'])),
        obj_lower=float(reused['lower']), obj_upper=float(reused['upper']),
        obj_gap=float(reused['gap']),
        load_v_lo=float(F(w2['bounds']['load_v'][0])), load_v_hi=float(F(w2['bounds']['load_v'][1])),
        load_f_lo=float(F(w2['bounds']['load_f'][0])), load_f_hi=float(F(w2['bounds']['load_f'][1])),
        X_lo=float(F(w2['bounds']['total'][0])), X_hi=float(F(w2['bounds']['total'][1])),
        xE_lo=float(F(w2['bounds']['x_E'][0])), xE_hi=float(F(w2['bounds']['x_E'][1])),
        source_oneway_X=float(oneway['X']),
        source_oneway_objective=float(oneway['objective']),
        source_fixed_flow_load_v=float(fixed_load[0]),
        source_fixed_flow_load_f=float(fixed_load[1]),
        reported_full_opt_objective=reported_opt,
        loss_vs_reported_opt_abs=loss2_abs,
        loss_vs_reported_opt_pct=loss2_pct,
    ))

    out = pd.DataFrame(rows)
    out.to_csv(DATA_ROOT / 'data/oneway_eval.csv', index=False)
    print(out[['policy_id', 'source', 'kv', 'kf', 'pv', 'pf', 'S', 'xE', 'X', 'objective', 'loss_vs_reported_opt_pct']].round(4).to_string(index=False))


if __name__ == '__main__':
    run()
