"""Exact inputs and reproducible Stage IV experimental designs."""
from fractions import Fraction as F


from model.network import Network


CLINICAL = {
    "low": ("0.10", "0.10", "0.05", "0.10", "0.05", "0.15"),
    "new": ("0.15", "0.15", "0.10", "0.15", "0.05", "0.25"),
    "high": ("0.05", "0.35", "0.40", "0.08", "0.25", "0.06"),
}
SEASONS = {"steady": (572, 30), "surge": (878, 30)}
PRICES = {"F0": ((40, 40), (60, 60)), "F1": ((0, 60), (60, 60)),
          "F2": ((0, 60), (0, 80))}
def setting(route, demand, regime, **changes):
    params = dict(routing=route, demand=demand, nu=(54, 54), c=(112, 168), K=18,
                  V=150, T=20, r=10, price=PRICES[regime])
    params.update(changes)
    return Network(**params)


