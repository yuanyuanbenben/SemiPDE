"""Extract the effective branch viscosities from the adopted VHB checkpoint.

The adopted neural model writes a two-node creep potential per Maxwell branch.
With order-1 interpolation that potential is affine in q, so its slope is
c_b = 1/(6 eta_b) and the intercept has no effect on the evolution.  This
script records the affine fit, the effective eta, and a copy of the
interpolation tree whose creep potentials are the equivalent linear functions
c_b q (zero intercept), ready for a forward-equivalence run.

Run:  python -I scripts/audit_effective_eta.py \
        --fit-dir results/fit_nn3_w8_es --out results/effective_eta
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np

CREEP = "interpolationValues_CREEP_POTENTIAL_I1tau2_MINUS_{b}_3I2tau.txt"
CREEP_DOMAIN = "interpolationDomain_CREEP_POTENTIAL_I1tau2_MINUS_{b}_3I2tau.txt"


def read_domain(path):
    with open(path, encoding="utf-8") as f:
        n = int(f.readline().split(",")[0])   # "n, order, dim"
        return np.array([float(f.readline()) for _ in range(n)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nbranches", type=int, default=3)
    args = ap.parse_args()

    src = os.path.join(args.fit_dir, "interp_neq")
    dst = os.path.join(args.out, "interp_neq_linear")
    os.makedirs(args.out, exist_ok=True)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    branches = []
    for b in range(args.nbranches):
        q = read_domain(os.path.join(src, CREEP_DOMAIN.format(b=b)))
        a = np.loadtxt(os.path.join(src, CREEP.format(b=b)))
        if len(q) != 2 or len(a) != 2:
            raise SystemExit(f"branch {b}: expected two creep nodes, got {len(q)}")
        slope = (a[1] - a[0]) / (q[1] - q[0])
        intercept = a[0] - slope * q[0]
        eta = 1.0 / (6.0 * slope) if slope > 0 else float("nan")
        linear = slope * q
        np.savetxt(os.path.join(dst, CREEP.format(b=b)), linear,
                   fmt="%.10e")
        branches.append({
            "branch": b,
            "q_nodes": q.tolist(),
            "potential_nodes": a.tolist(),
            "slope_c": float(slope),
            "intercept_d": float(intercept),
            "eta_MPa_s": float(eta),
            "linear_nodes": linear.tolist(),
            "slope_error": float(abs((linear[1] - linear[0])
                                     / (q[1] - q[0]) - slope)),
        })

    doc = {
        "source_fit": args.fit_dir,
        "model": "adopted neural network (width 8, early-stopped iteration 8)",
        "creep_order": 1,
        "effective_parameter": "eta_b = 1 / (6 c_b)",
        "branches": branches,
        "note": "The affine intercept is removed in interp_neq_linear; the "
                "derivative, and hence the FEM evolution, is unchanged.",
    }
    with open(os.path.join(args.out, "effective_parameter_audit.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()
