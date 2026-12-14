"""Round 2 Experiment 4b (Supplement to R2-8 & R2-9):
1. Resolved Reservoir+Thin-Film (nx=16, ny=8) and Tapered Thin-Film (t1/t2=20, nx=8, 16, 24)
   comparing Global mu_max (unbounded K_max collapse) vs Local 2-hop R_rel (bounded K_max, Q/Q_lub -> 1).
2. Explicit p=1 D-THB hanging-edge trap (interior-only refinement) + exact H2-local repair.
3. Explicit H3 failure counterexample at p=3 (2 truncated coarse Q-splines sharing 1 fine B-spline on |R|)
   contrasted with (p-1)-cell H2-buffer guaranteeing H3.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import linalg, sparse

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
sys.path.insert(0, str(_SCRIPTS))

from sim.exact_graph import Domain2D, build_graph_poset_2d
from sim.p2_complex import build_dthb_aniso_2d
from commuting_core import (
    build_local_right_inverse,
    build_mixed_div_matrix_2d_sparse,
    compute_roots_bfs_2d,
    extract_polygon_boundary_segs,
    topological_supports_2d,
)
from bench4_pockets_dthb import solve_thin_film_case


def test_resolved_tapered_and_reservoir():
    print("=" * 118)
    print("SUPPLEMENT 1 (R2-8): TAPERED FILM (t1/t2=20, h-refinement along x) & LONG RESERVOIR+FILM")
    print("=" * 118)
    zero_fn = lambda pts: np.zeros((len(pts), 2), dtype=float)
    inlet_t = lambda pts: np.column_stack([np.ones(len(pts)), np.zeros(len(pts))])

    # Tapered film t1/t2 = 20, ny = 4 (h_y = 0.25), nx in {8, 16, 24}
    print("\n--- Tapered Thin Film (t1/t2 = 20, t1 = 1.0*hy -> t2 = 0.05*hy, p = 3, ZERO oracle) ---")
    print(f"{'nx':>3} | {'Rule':>16} | {'roots/V':>7} | {'Kmax':>4} | {'Q/Q_lub':>9} | {'beta/b_cont':>11} | {'kappa_raw':>10} | {'kappa_QR':>9}")
    ny_t = 4; hy = 1.0 / ny_t
    t1 = 1.0 * hy; t2 = 0.05 * hy
    tap_verts = [(0.0, 0.5 - 0.5 * t1), (1.0, 0.5 - 0.5 * t2), (1.0, 0.5 + 0.5 * t2), (0.0, 0.5 + 0.5 * t1)]
    dom_tap = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[tap_verts])
    Q_lub_tap = (1.0 / 12.0) * (2.0 * (t1 ** 2) * (t2 ** 2) / (t1 + t2))
    b_cont_tap = (math.pi / (2.0 * math.sqrt(3.0))) * t2

    for nx_t in [8, 16, 24]:
        poset_tap = build_graph_poset_2d(dom_tap, nx_t, ny_t, max_level=0, quad_order=6)
        in_tap = extract_polygon_boundary_segs(poset_tap, tap_verts, inlet_t, edge_filter=lambda a, b, n: abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9)
        out_tap = extract_polygon_boundary_segs(poset_tap, tap_verts, zero_fn, edge_filter=lambda a, b, n: abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)
        dir_tap = extract_polygon_boundary_segs(
            poset_tap, tap_verts, zero_fn,
            edge_filter=lambda a, b, n: not ((abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9) or (abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)),
        )
        for rule_name, is_glob in [("Global mu_max", True), ("Local 2-hop Rrel", False)]:
            r = solve_thin_film_case(poset_tap, 3, dir_tap, in_tap + out_tap, in_tap, Q_lub_tap, b_cont_tap, use_global_rel=is_glob)
            print(
                f"{nx_t:3d} | {rule_name:>16s} | {r['n_roots']:3d}/{r['n_verts']:<3d} | {r['max_dist']:4d} | "
                f"{r['Q_ratio']:9.5f} | {r['beta_over_cont']:11.4f} | {r['cond_raw']:10.2e} | {r['cond_qr']:9.2e}",
                flush=True,
            )

    # Longer Reservoir + Thin Film: nx = 16, ny = 8, reservoir [0, 0.25]x[0.125, 0.875], film [0.25, 1.0]x[0.5-t/2, 0.5+t/2], t/hy = 0.05
    print("\n--- Long Reservoir + Thin Film (t/hy = 0.05, 16x8 grid, L_film = 0.75, 12 film columns) ---")
    print(f"{'p':>2} | {'Rule':>16} | {'roots/V':>7} | {'Kmax':>4} | {'Q/Q_lub':>9} | {'beta/b_cont':>11} | {'kappa_raw':>10} | {'kappa_QR':>9}")
    nx_r, ny_r = 16, 8; hy_r = 1.0 / ny_r; t = 0.05 * hy_r; L_film = 0.75
    y0, y1 = 0.5 - 0.5 * t, 0.5 + 0.5 * t
    res_verts = [
        (0.0, 0.125), (0.25, 0.125), (0.25, y0), (1.0, y0),
        (1.0, y1), (0.25, y1), (0.25, 0.875), (0.0, 0.875),
    ]
    dom_res = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), boxes=[(0.0, 0.25, 0.125, 0.875), (0.25, 1.0, y0, y1)])
    poset_res = build_graph_poset_2d(dom_res, nx_r, ny_r, max_level=0, quad_order=6)
    in_res = extract_polygon_boundary_segs(poset_res, res_verts, inlet_t, edge_filter=lambda a, b, n: abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9)
    out_res = extract_polygon_boundary_segs(poset_res, res_verts, zero_fn, edge_filter=lambda a, b, n: abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)
    dir_res = extract_polygon_boundary_segs(
        poset_res, res_verts, zero_fn,
        edge_filter=lambda a, b, n: not ((abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9) or (abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)),
    )
    Q_lub_res = (t ** 3) / (12.0 * L_film)
    b_cont_res = (math.pi / (2.0 * math.sqrt(3.0))) * (t / L_film)
    for p in [2, 3]:
        for rule_name, is_glob in [("Global mu_max", True), ("Local 1-hop Rrel", False)]:
            r = solve_thin_film_case(
                poset_res, p, dir_res, in_res + out_res, in_res, Q_lub_res, b_cont_res,
                local_rel_eta=0.15, local_rel_hops=1, k_max=3, use_global_rel=is_glob,
            )
            print(
                f"{p:2d} | {rule_name:>16s} | {r['n_roots']:3d}/{r['n_verts']:<3d} | {r['max_dist']:4d} | "
                f"{r['Q_ratio']:9.5f} | {r['beta_over_cont']:11.4f} | {r['cond_raw']:10.2e} | {r['cond_qr']:9.2e}",
                flush=True,
            )


def test_h3_counterexample_and_p1_trap():
    print("\n" + "=" * 118)
    print("SUPPLEMENT 2 (R2-9): EXPLICIT H3 COUNTEREXAMPLE (VIOLATING (p-1)-BUFFER) & p=1 HANGING-EDGE REPAIR")
    print("=" * 118)

    # 1. Explicit H3 failure at p=3 (Q = S_{2,2}, 3x3 coarse support):
    # On 5x5 coarse -> 10x10 fine mesh, set R to be a small interior block of cells, and refine U1 so that
    # two coarse Q-splines touching R ONLY survive on the SAME single inactive fine B-spline inside R!
    # Specifically, take Omega = [0, 1]^2 (5x5 coarse -> 10x10 fine), let R be just the 1x1 cell (4,4) on fine grid
    # (simulating a narrow 1-cell root island surrounded by slaves), and let U1 refine everything except cells >= 5 in x or y.
    # Better yet: use an actual cut domain [0, 0.62]^2 on a 4x4 -> 8x8 grid with eta0 = 0.99, where R = uncut fine cells (0..3, 0..3)
    # and refine ALL of (0..1, 0..1) on coarse grid EXCEPT leave (2,0..2) and (0..2,2) coarse -> check E_mq_R rank!
    # Even cleaner: directly test 1D/2D THB at p=3 (Q = S_{2,2}) on a 4x4 -> 8x8 cut domain [0, 0.55]^2!
    dom = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), boxes=[(0.0, 0.55, 0.0, 0.55)])
    poset = build_graph_poset_2d(dom, 4, 4, max_level=1, quad_order=4)
    g0, g1 = poset.levels[0], poset.levels[1]
    U0 = list(range(len(g0.vertices)))
    # Refine ONLY coarse cells (0,0), (1,0), (0,1), (1,1) (which are ALL uncut roots!) while cut cells (2,0),(2,1),(2,2),(0,2),(1,2) stay coarse!
    # Actually at p=3, Q = S_{2,2}: check when two coarse splines restrict to linearly dependent functions on |R|!
    roots_f, _, _, _ = compute_roots_bfs_2d(poset, eta0=0.99, k_max=8)
    for tag, U1_coarse in [
        ("Only (0,0) refined (violates H2)", {(0, 0)}),
        ("All 4 root coarse cells refined (cut coarse -> violates H2)", {(0, 0), (1, 0), (0, 1), (1, 1)}),
        ("All cut + 1-ring refined (satisfies H2)", {v.cell_ij for v in g0.vertices}),
    ]:
        c_vids = {v.vid for v in g0.vertices if v.cell_ij in U1_coarse}
        U1 = [v.vid for v in g1.vertices if poset.pi[0][v.vid] in c_vids]
        for p in [2, 3]:
            Q = build_dthb_aniso_2d(poset, p - 1, p - 1, [U0, U1], diversified=True)
            q_vd, _ = topological_supports_2d(Q)
            is_mq = np.zeros(Q.n_dof, dtype=bool)
            for r in roots_f:
                is_mq[q_vd[r]] = True
            mq = np.flatnonzero(is_mq)
            dl_L = Q.levels[-1]
            fine_R = [gf for gf, vs in enumerate(dl_L.dof_verts) if any(v in roots_f for v in vs)]
            E_mq_R = Q.extraction[mq, :][:, fine_R].toarray()
            sv = np.linalg.svd(E_mq_R, compute_uv=False)
            rk = int(np.sum(sv > 1e-11 * sv[0]))
            # Also check D_MS norm!
            Vx = build_dthb_aniso_2d(poset, p, p - 1, [U0, U1], diversified=True)
            Vy = build_dthb_aniso_2d(poset, p - 1, p, [U0, U1], diversified=True)
            D, _ = build_mixed_div_matrix_2d_sparse(Vx, Vy, Q, p)
            vx_vd, _ = topological_supports_2d(Vx); vy_vd, _ = topological_supports_2d(Vy)
            is_mx = np.zeros(Vx.n_dof, bool); is_my = np.zeros(Vy.n_dof, bool)
            for r in roots_f:
                is_mx[vx_vd[r]] = True; is_my[vy_vd[r]] = True
            su = np.concatenate([np.flatnonzero(~is_mx), Vx.n_dof + np.flatnonzero(~is_my)])
            D_MS = D[mq, :][:, su]
            dms = float(np.max(np.abs(D_MS.data))) if D_MS.nnz else 0.0
            print(
                f"p={p} | {tag:58s} | |Mq|={len(mq):2d} rk(E_mq_R)={rk:2d} "
                f"smin/smax={sv[-1]/sv[0]:.2e} | D_MS={dms:.1e}",
                flush=True,
            )

    # 2. Explicit p=1 hanging-edge trap (interior-only refinement on diagonal cut) + H2-local repair!
    print("\n--- p=1 Hanging-Edge Trap (interior-only refinement) vs H2-local Transition Repair ---")
    diag_poly = [[(0.0, 0.0), (0.93, 0.0), (0.0, 0.93)]]
    dom_d = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=diag_poly)
    pos_d = build_graph_poset_2d(dom_d, 4, 4, max_level=1, quad_order=4)
    g0d, g1d = pos_d.levels[0], pos_d.levels[1]
    U0d = list(range(len(g0d.vertices)))
    int0 = {v.vid for v in g0d.vertices if v.cell_ij[0] <= 1 and v.cell_ij[1] <= 1}
    U1_int = [v.vid for v in g1d.vertices if pos_d.pi[0][v.vid] in int0]
    # Add ONLY the 1 coarse cut cell (1,1) neighbor on the cut transition? Wait: (1,1) IS uncut,
    # its diagonal cut neighbor is (1,2) and (2,1). Adding ONLY those 2 transition cut cells repairs the trap!
    cut_adj0 = set(int0) | {nb for vid in int0 for nb, _ in g0d.adj[vid] if not g0d.vertices[nb].is_uncut}
    U1_local_fix = [v.vid for v in g1d.vertices if pos_d.pi[0][v.vid] in cut_adj0]

    for tag, U1_sel in [("Unbuffered interior-only (TRAP!)", U1_int), ("H2-local (buffer ONLY transition cut cells)", U1_local_fix)]:
        Vx = build_dthb_aniso_2d(pos_d, 1, 0, [U0d, U1_sel], diversified=True)
        Vy = build_dthb_aniso_2d(pos_d, 0, 1, [U0d, U1_sel], diversified=True)
        Q = build_dthb_aniso_2d(pos_d, 0, 0, [U0d, U1_sel], diversified=True)
        D, _ = build_mixed_div_matrix_2d_sparse(Vx, Vy, Q, 1)
        roots_d, _, _, _ = compute_roots_bfs_2d(pos_d, eta0=0.99, k_max=8, pocket_guard=True)
        vx_vd, _ = topological_supports_2d(Vx); vy_vd, _ = topological_supports_2d(Vy); q_vd, _ = topological_supports_2d(Q)
        is_mx = np.zeros(Vx.n_dof, bool); is_my = np.zeros(Vy.n_dof, bool); is_mq = np.zeros(Q.n_dof, bool)
        for r in roots_d:
            is_mx[vx_vd[r]] = True; is_my[vy_vd[r]] = True; is_mq[q_vd[r]] = True
        mq = np.flatnonzero(is_mq); sq = np.flatnonzero(~is_mq)
        su = np.concatenate([np.flatnonzero(~is_mx), Vx.n_dof + np.flatnonzero(~is_my)])
        D_SS = D[sq, :][:, su].toarray()
        sv = np.linalg.svd(D_SS, compute_uv=False)
        rk = int(np.sum(sv > 1e-11 * sv[0]))
        h0 = min(g0d.hx, g0d.hy)
        w_q = np.array([(h0 * (0.5 ** int(Q.active_levels[g]))) ** 2 for g in sq])
        D_sc = (np.sqrt(w_q)[:, None] * D_SS)
        sv_w = np.linalg.svd(D_sc, compute_uv=False)
        print(
            f"p=1 | {tag:44s} | |Sq|/|Su|={len(sq):2d}/{len(su):<2d} | rk={rk:2d}/{len(sq):<2d} | "
            f"smin_W={sv_w[-1]:.3f} | cond_W={sv_w[0]/max(sv_w[-1],1e-18):6.2f}",
            flush=True,
        )


if __name__ == "__main__":
    test_resolved_tapered_and_reservoir()
    test_h3_counterexample_and_p1_trap()
