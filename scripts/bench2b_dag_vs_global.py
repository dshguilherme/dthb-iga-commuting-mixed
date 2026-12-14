"""Round 2 Experiment 2b (R2-1 Root-Cause Diagnosis): Strictly Local D_SS^{loc} ('dag') vs Global D_SS^#.

Reproduces Opus Check D verbatim on the 32-gon circle (p=2, gamma_N=35, nx=12, 24, 48) with global D_SS^#
and demonstrates that replacing global D_SS^# by strictly local D_SS^{loc} ('dag') eliminates the Round 1
collar-pressure stagnation completely!
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
sys.path.insert(0, str(_SCRIPTS))

from sim.exact_graph import Domain2D, build_graph_poset_2d
from sim.p2_complex import build_dthb_aniso_2d
from sim.p2_mixed import DiversifiedMixedPair2D
from commuting_core import build_commuting_2d_v2, extract_polygon_boundary_segs
from bench2_circle_lshape import (
    assemble_split_stokes_components,
    precompute_eval_cache,
    solve_stokes_variant,
    u_ex,
)


def main():
    print("=" * 116)
    print("R2-1 ROOT-CAUSE DIAGNOSIS: GLOBAL D_SS^# (ROUND 1) VS STRICTLY LOCAL D_SS^{loc} ('dag', ROUND 2) AT p = 2")
    print("=" * 116)
    for n_gon in [32, 64]:
        ang = np.linspace(0.0, 2.0 * np.pi, n_gon, endpoint=False)
        circ = [(0.5 + 0.43 * float(np.cos(a)), 0.5 + 0.43 * float(np.sin(a))) for a in ang]
        dom = Domain2D((0.0, 1.0, 0.0, 1.0), [circ])
        print(f"\n--- Circle ({n_gon}-gon), p = 2, eta0 = 0.99, g_u = g_p = 0 ---")
        print(
            f"{'gn':>4} | {'nx':>2} | {'Global D_SS^# pL2 (col)':>23} | "
            f"{'Local D_SS^loc pL2 (col)':>24} | {'Naive AgFEM pL2 (col)':>21} | {'ord_glb / ord_loc':>17}"
        )
        # Prebuild meshes
        cache = {}
        for nx in [12, 24, 48]:
            poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=5)
            U0 = [list(range(len(poset.levels[0].vertices)))]
            Vx = build_dthb_aniso_2d(poset, 2, 1, U0, diversified=True)
            Vy = build_dthb_aniso_2d(poset, 1, 2, U0, diversified=True)
            Q = build_dthb_aniso_2d(poset, 1, 1, U0, diversified=True)
            pair = DiversifiedMixedPair2D(2, poset, Vx, Vy, Q, Vx.n_dof, Vy.n_dof, Vx.n_dof + Vy.n_dof, Q.n_dof, True)
            segs = extract_polygon_boundary_segs(poset, circ, u_ex)
            r_dag = build_commuting_2d_v2(Vx, Vy, Q, 2, eta0=0.99, inv_mode="dag")
            r_glb = build_commuting_2d_v2(Vx, Vy, Q, 2, eta0=0.99, inv_mode="global")
            comp = assemble_split_stokes_components(pair, segs, r_dag["root_of"])
            ec, atot = precompute_eval_cache(pair, r_dag["roots"])
            cache[nx] = (pair, comp, ec, atot, r_dag, r_glb)

        for gn in [35.0, 5.0, 2.0]:
            pg_prev = pd_prev = None
            for nx in [12, 24, 48]:
                pair, comp, ec, atot, r_dag, r_glb = cache[nx]
                eg = solve_stokes_variant(pair, comp, gn, ec, atot, Cu=r_glb["Cu"], Cp=r_glb["Cp"])
                ed = solve_stokes_variant(pair, comp, gn, ec, atot, Cu=r_dag["Cu"], Cp=r_dag["Cp"])
                en = solve_stokes_variant(pair, comp, gn, ec, atot, Cu=r_dag["Cu0"], Cp=r_dag["Cp"])
                if pg_prev is None:
                    ord_s = "       --        "
                else:
                    rg = math.log(pg_prev / eg["p_l2"]) / math.log(2.0)
                    rd = math.log(pd_prev / ed["p_l2"]) / math.log(2.0)
                    ord_s = f"{rg:7.2f} / {rd:7.2f}"
                print(
                    f"{gn:4.0f} | {nx:2d} | {eg['p_l2']:.3e} ({eg['p_l2_c']:.3e}) | "
                    f"{ed['p_l2']:.3e} ({ed['p_l2_c']:.3e})  | {en['p_l2']:.3e} ({en['p_l2_c']:.3e}) | {ord_s}"
                )
                pg_prev, pd_prev = eg["p_l2"], ed["p_l2"]


if __name__ == "__main__":
    main()
