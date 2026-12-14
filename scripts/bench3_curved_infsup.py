"""Round 2 Experiment 3 (R2-3 & R2-11): Curved-Cut Inf-Sup Sweeps (b_h and b_0),
Exact Local Coercivity Threshold Verification, and Full Corner-Sliver Sweep eps in [1e-6, 0.98].

Verifies:
1. Circle (64-gon) & L-shape, p = 2, 3, nx in {6, 12, 24}, gamma_N in {2, 5, 10}:
   - Exact discrete inf-sup beta_{b_h} (symmetric Nitsche) and beta_{b_0} (volume divergence)
     with strictly local D_SS^{loc} ('dag') and g_u = g_p = 0, for both eta0 = 0.99 and eta0 = 0.25.
   - Exact local Nitsche trace constant Lambda_tr = max (sum h ||d_n v||_{Gamma_D}^2) / ((p+1)^2 ||grad v||_Omega^2),
     proving quantitatively why gamma_N in [2, 10] is uniformly coercive (resolving Opus Mod-6).
2. Full corner-sliver sweep eps in [1e-6, 0.98] (p = 2, 3; nx = 4, 6), comparing cell-h vs
   oracle-free aggregate-h_{perp, A(r)} Nitsche (resolving Opus R2-11 & Carbon FATAL-AB1).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg, sparse

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
sys.path.insert(0, str(_SCRIPTS))

from sim.exact_graph import Domain2D, _gauss_1d, build_graph_poset_2d
from sim.p2_complex import assemble_mass_matrix_2d, build_dthb_aniso_2d
from sim.p2_mixed import DiversifiedMixedPair2D
from commuting_core import (
    assemble_stokes_2d_v2,
    build_commuting_2d_v2,
    compute_aggregate_h_perp_2d,
    extract_polygon_boundary_segs,
)


def compute_exact_local_trace_constant(
    pair: DiversifiedMixedPair2D,
    dirichlet_segs,
    Cu: sparse.csc_matrix,
    h_perp_map: Optional[Dict[int, float]] = None,
) -> float:
    """Compute exact normalized global trace eigenvalue:
        Lambda_tr_glob^2 / (p+1)^2 = max_{v in V_h~} (sum_seg h_perp(v) ||d_n v||_{Gamma_D}^2) / ((p+1)^2 ||grad v||_Omega^2).
    Coercivity of symmetric Nitsche a_h with pen = gamma_N * (p+1)^2 / h_perp holds iff gamma_N > Lambda_tr_glob^2/(p+1)^2.
    """
    gl = pair.poset.levels[-1]
    nvx, nu = pair.nvx, pair.nu
    h_cell = min(gl.hx, gl.hy)
    p1_sq = float((pair.p + 1) ** 2)

    g_r, g_c, g_v = [], [], []
    t_r, t_c, t_v = [], [], []

    for v in gl.vertices:
        ix, [_, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [_, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        w = v.quad_wts
        if len(ix):
            K = (Nxx.T * w) @ Nxx + (Nxy.T * w) @ Nxy
            I, J = np.meshgrid(ix, ix, indexing="ij")
            g_r.append(I.ravel()); g_c.append(J.ravel()); g_v.append(K.ravel())
        if len(iy):
            K = (Nyx.T * w) @ Nyx + (Nyy.T * w) @ Nyy
            gy = nvx + iy
            I, J = np.meshgrid(gy, gy, indexing="ij")
            g_r.append(I.ravel()); g_c.append(J.ravel()); g_v.append(K.ravel())

    gp1, gw1 = _gauss_1d(pair.p + 3)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0; x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
        wts = gw1 * L
        h_seg = h_perp_map[seg.vid_L] if h_perp_map is not None else h_cell
        ix, [_, Nxx, Nxy] = pair.Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iy, [_, Nyx, Nyy] = pair.Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        if len(ix):
            dNx = nx * Nxx + ny * Nxy
            T = (h_seg / p1_sq) * ((dNx.T * wts) @ dNx)
            I, J = np.meshgrid(ix, ix, indexing="ij")
            t_r.append(I.ravel()); t_c.append(J.ravel()); t_v.append(T.ravel())
        if len(iy):
            dNy = nx * Nyx + ny * Nyy
            T = (h_seg / p1_sq) * ((dNy.T * wts) @ dNy)
            gy = nvx + iy
            I, J = np.meshgrid(gy, gy, indexing="ij")
            t_r.append(I.ravel()); t_c.append(J.ravel()); t_v.append(T.ravel())

    G_bulk = sparse.csc_matrix((np.concatenate(g_v), (np.concatenate(g_r), np.concatenate(g_c))), shape=(nu, nu))
    T_bnd = sparse.csc_matrix((np.concatenate(t_v), (np.concatenate(t_r), np.concatenate(t_c))), shape=(nu, nu))

    Gr = (Cu.T @ G_bulk @ Cu).toarray(); Gr = 0.5 * (Gr + Gr.T)
    Tr = (Cu.T @ T_bnd @ Cu).toarray(); Tr = 0.5 * (Tr + Tr.T)

    # Project out constant translations (kernel of Gr)
    ev, V = linalg.eigh(Gr)
    keep = ev > 1e-11 * max(1.0, float(ev[-1]))
    W = V[:, keep] / np.sqrt(ev[keep])[None, :]
    M = W.T @ Tr @ W
    M = 0.5 * (M + M.T)
    return float(linalg.eigvalsh(M)[-1])


def compute_neighborhood_local_trace_constant(
    pair: DiversifiedMixedPair2D,
    dirichlet_segs,
    ext_res: Dict[str, object],
    h_perp_map: Dict[int, float],
) -> float:
    """Compute exact neighborhood-local trace constant Lambda_tr from Eq. (4.1):
        Lambda_tr^2 = max_{r in R} max_{v_h} h_{perp, A(r)} ||grad v_h n||_{Gamma_D cap A(r)}^2 / ||grad v_h||_{tilde{A}(r)}^2.
    Returns sqrt(Lambda_tr^2) = Lambda_tr.
    """
    gl = pair.poset.levels[-1]
    nvx, nu = pair.nvx, pair.nu
    Cu = ext_res["Cu"]
    root_of = ext_res["root_of"]
    roots = ext_res["roots"]
    u_dof_verts = ext_res["dof_verts_u"]
    mu_ids = ext_res["mu_ids"]

    # Map each vertex -> global velocity DOFs supported on it; and each master col -> vertices of extended support
    agg_verts: Dict[int, List[int]] = {}
    for v in gl.vertices:
        agg_verts.setdefault(root_of[v.vid], []).append(v.vid)
    segs_by_root: Dict[int, List] = {}
    for seg in dirichlet_segs:
        segs_by_root.setdefault(root_of[seg.vid_L], []).append(seg)

    # Pre-build per-vertex gradient matrices and per-segment boundary trace matrices
    v_grad: Dict[int, np.ndarray] = {}
    v_dofs: Dict[int, np.ndarray] = {}
    for v in gl.vertices:
        ix, [_, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [_, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        w = v.quad_wts
        d_all = np.concatenate([ix, nvx + iy])
        G = np.zeros((len(d_all), len(d_all)), dtype=float)
        if len(ix):
            G[:len(ix), :len(ix)] = (Nxx.T * w) @ Nxx + (Nxy.T * w) @ Nxy
        if len(iy):
            G[len(ix):, len(ix):] = (Nyx.T * w) @ Nyx + (Nyy.T * w) @ Nyy
        v_grad[v.vid] = G
        v_dofs[v.vid] = d_all

    # Which master columns touch each vertex via Cu
    Cu_csc = Cu.tocsc()
    vert_to_ucols: Dict[int, set] = {v.vid: set() for v in gl.vertices}
    for m_col in range(Cu_csc.shape[1]):
        nz_u = Cu_csc.indices[Cu_csc.indptr[m_col]:Cu_csc.indptr[m_col + 1]]
        for ug in nz_u:
            for vid in u_dof_verts[int(ug)]:
                vert_to_ucols[vid].add(m_col)

    gp1, gw1 = _gauss_1d(pair.p + 3)
    max_lam_sq = 0.0
    for r in sorted(segs_by_root.keys()):
        if r not in roots:
            continue
        A_r = agg_verts[r]
        # Extended dependency patch tilde{A}(r): A(r) union root cells of all master DOFs touching A(r)
        touch_cols = set()
        for vid in A_r:
            touch_cols |= vert_to_ucols[vid]
        tilde_A = set(A_r)
        for mc in touch_cols:
            ug = int(mu_ids[mc])
            for vid in u_dof_verts[ug]:
                if vid in roots:
                    tilde_A.add(vid)

        # Assemble local G_tildeA and T_Ar in global velocity DOFs, then restrict to Cu[:, active_cols]
        Gr_rows, Gr_cols, Gr_vals = [], [], []
        for vid in tilde_A:
            d_all = v_dofs[vid]
            if len(d_all):
                I, J = np.meshgrid(d_all, d_all, indexing="ij")
                Gr_rows.append(I.ravel()); Gr_cols.append(J.ravel()); Gr_vals.append(v_grad[vid].ravel())
        G_patch = sparse.csc_matrix(
            (np.concatenate(Gr_vals), (np.concatenate(Gr_rows), np.concatenate(Gr_cols))), shape=(nu, nu)
        )

        Tr_rows, Tr_cols, Tr_vals = [], [], []
        for seg in segs_by_root[r]:
            x0, y0 = seg.p0; x1, y1 = seg.p1
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1e-14:
                continue
            nx_s, ny_s = seg.normal
            pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
            wts = gw1 * L
            h_seg = h_perp_map[seg.vid_L]
            ix, [_, Nxx, Nxy] = pair.Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
            iy, [_, Nyx, Nyy] = pair.Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
            if len(ix):
                dNx = nx_s * Nxx + ny_s * Nxy
                T = h_seg * ((dNx.T * wts) @ dNx)
                I, J = np.meshgrid(ix, ix, indexing="ij")
                Tr_rows.append(I.ravel()); Tr_cols.append(J.ravel()); Tr_vals.append(T.ravel())
            if len(iy):
                dNy = nx_s * Nyx + ny_s * Nyy
                T = h_seg * ((dNy.T * wts) @ dNy)
                gy = nvx + iy
                I, J = np.meshgrid(gy, gy, indexing="ij")
                Tr_rows.append(I.ravel()); Tr_cols.append(J.ravel()); Tr_vals.append(T.ravel())
        if not Tr_vals:
            continue
        T_patch = sparse.csc_matrix(
            (np.concatenate(Tr_vals), (np.concatenate(Tr_rows), np.concatenate(Tr_cols))), shape=(nu, nu)
        )
        # Restrict to master columns touching tilde_A or A_r
        patch_cols = set(touch_cols)
        for vid in tilde_A:
            patch_cols |= vert_to_ucols[vid]
        cols_arr = np.array(sorted(patch_cols), dtype=int)
        Cu_sub = Cu[:, cols_arr]
        Gp = (Cu_sub.T @ G_patch @ Cu_sub).toarray(); Gp = 0.5 * (Gp + Gp.T)
        Tp = (Cu_sub.T @ T_patch @ Cu_sub).toarray(); Tp = 0.5 * (Tp + Tp.T)
        ev, V = linalg.eigh(Gp)
        keep = ev > 1e-11 * max(1.0, float(ev[-1]))
        if not np.any(keep):
            continue
        W = V[:, keep] / np.sqrt(ev[keep])[None, :]
        M = W.T @ Tp @ W
        M = 0.5 * (M + M.T)
        max_lam_sq = max(max_lam_sq, float(linalg.eigvalsh(M)[-1]))

    return math.sqrt(max(0.0, max_lam_sq))


def compute_infsup_both(
    A_sp: sparse.csc_matrix,
    Bh_sp: sparse.csc_matrix,
    B0_sp: sparse.csc_matrix,
    Mp: np.ndarray,
    C_mean: np.ndarray,
    Cu: sparse.csc_matrix,
    Cp: sparse.csc_matrix,
) -> Tuple[float, float, float, float]:
    """Compute exact (beta_bh, beta_b0, lam_min_A, cond_A) on extended subspace."""
    Ar = (Cu.T @ A_sp @ Cu).toarray(); Ar = 0.5 * (Ar + Ar.T)
    Bhr = (Cp.T @ Bh_sp @ Cu).toarray()
    B0r = (Cp.T @ B0_sp @ Cu).toarray()
    Mpr = (Cp.T @ sparse.csc_matrix(Mp) @ Cp).toarray(); Mpr = 0.5 * (Mpr + Mpr.T)
    Cr = C_mean @ Cp.toarray()

    ae = linalg.eigvalsh(Ar)
    lmin_A = float(ae[0])
    cond_A = float(ae[-1] / max(abs(ae[0]), 1e-18))
    if lmin_A <= 1e-14:
        return 0.0, 0.0, lmin_A, cond_A

    c_fac, lower = linalg.cho_factor(Ar)
    Sh = Bhr @ linalg.cho_solve((c_fac, lower), Bhr.T); Sh = 0.5 * (Sh + Sh.T)
    S0 = B0r @ linalg.cho_solve((c_fac, lower), B0r.T); S0 = 0.5 * (S0 + S0.T)

    if Cr.shape[0] > 0:
        Z = linalg.null_space(Cr)
        Sh0 = 0.5 * (Z.T @ Sh @ Z + (Z.T @ Sh @ Z).T)
        S00 = 0.5 * (Z.T @ S0 @ Z + (Z.T @ S0 @ Z).T)
        M0 = 0.5 * (Z.T @ Mpr @ Z + (Z.T @ Mpr @ Z).T)
    else:
        Sh0, S00, M0 = Sh, S0, Mpr

    lh = float(linalg.eigvalsh(Sh0, M0)[0])
    l0 = float(linalg.eigvalsh(S00, M0)[0])
    return math.sqrt(max(0.0, lh)), math.sqrt(max(0.0, l0)), lmin_A, cond_A


def test_curved_cuts():
    print("=" * 118)
    print("TEST 1 (R2-3): CURVED-CUT INF-SUP SWEEP (CIRCLE & L-SHAPE, p=2,3, nx=6,12,24, gamma_N in {2,5,10})")
    print("               + EXACT LOCAL TRACE CONSTANT Lambda_tr (COERCIVITY CONSISTENCY)")
    print("=" * 118)

    ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    circ_verts = [(0.5 + 0.43 * float(np.cos(a)), 0.5 + 0.43 * float(np.sin(a))) for a in ang]
    lshape_verts = [(0.05, 0.05), (0.95, 0.05), (0.95, 0.52), (0.52, 0.52), (0.52, 0.95), (0.05, 0.95)]
    lshape_solids = [
        [(0.05, 0.05), (0.52, 0.05), (0.52, 0.52), (0.05, 0.52)],
        [(0.52, 0.05), (0.95, 0.05), (0.95, 0.52), (0.52, 0.52)],
        [(0.05, 0.52), (0.52, 0.52), (0.52, 0.95), (0.05, 0.95)],
    ]
    zero_fn = lambda pts: np.zeros((len(pts), 2), dtype=float)

    for gname, solids, verts in [("Circle (64-gon)", [circ_verts], circ_verts), ("L-shape", lshape_solids, lshape_verts)]:
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=solids)
        print(f"\n### {gname} (strictly local D_SS^loc 'dag', g_u = g_p = 0)")
        print(
            f"{'p':>2} | {'nx':>2} | {'eta0':>4} | {'Lam_tr':>6} | "
            f"{'gn=2: bh/b0/lminA':>22} | {'gn=5: bh/b0/lminA':>22} | {'gn=10: bh/b0/lminA':>22}"
        )
        for p in [2, 3]:
            for nx in [6, 12, 24]:
                poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=max(4, p + 2))
                U0 = [list(range(len(poset.levels[0].vertices)))]
                Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
                Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
                Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
                pair = DiversifiedMixedPair2D(
                    p=p, poset=poset, Vx=Vx, Vy=Vy, Q=Q,
                    nvx=Vx.n_dof, nvy=Vy.n_dof, nu=Vx.n_dof + Vy.n_dof, nq=Q.n_dof, diversified=True,
                )
                segs = extract_polygon_boundary_segs(poset, verts, zero_fn)
                Mp = assemble_mass_matrix_2d(Q)

                for eta0 in [0.99, 0.25]:
                    res = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=eta0, k_max=8, inv_mode="dag")
                    hp_agg = compute_aggregate_h_perp_2d(poset, res["root_of"], segs)
                    lam_tr = compute_exact_local_trace_constant(pair, segs, res["Cu"], h_perp_map=hp_agg)
                    cols = []
                    for gn in [2.0, 5.0, 10.0]:
                        sys_v2 = assemble_stokes_2d_v2(pair, zero_fn, segs, mu=1.0, gamma_n=gn, h_perp_map=hp_agg)
                        bh, b0, lminA, _ = compute_infsup_both(
                            sys_v2["A"], sys_v2["Bh"], sys_v2["B0"], Mp, sys_v2["C_mean"], res["Cu"], res["Cp"]
                        )
                        cols.append(f"{bh:.4f}/{b0:.4f}/{lminA:6.1e}")
                    print(
                        f"{p:2d} | {nx:2d} | {eta0:4.2f} | {lam_tr:6.3f} | "
                        f"{cols[0]:>22s} | {cols[1]:>22s} | {cols[2]:>22s}",
                        flush=True,
                    )


def test_full_corner_and_strip_sliver_sweeps():
    print("\n" + "=" * 118)
    print("TEST 2 (R2-3, R2-7, R2-11): FULL CORNER-SLIVER & STRIP-SLIVER SWEEP eps in [1e-6, 0.98]")
    print("                            COMPARING CELL-h vs AGGREGATE h_{perp, A(r)} vs PER-CELL h_perp")
    print("=" * 118)
    zero_fn = lambda pts: np.zeros((len(pts), 2), dtype=float)
    eps_list = [0.98, 0.75, 0.50, 0.25, 0.10, 1e-2, 1e-4, 1e-6]

    for geom_kind in ["corner_sliver", "strip_sliver"]:
        for p in [2, 3]:
            nx = 4
            h = 1.0 / nx
            print(f"\n--- {geom_kind}, p = {p}, {nx}x{nx} grid, gamma_N = 10, eta0 = 0.99 (g_u = g_p = 0) ---")
            print(
                f"{'eps':>8} | {'cell-h: bh / b0 / condA':>27} | "
                f"{'agg-h_perp: bh / b0 / condA':>27} | {'per-cell h_perp: bh / condA':>27}"
            )
            for eps in eps_list:
                Lx = (nx - 1 + eps) * h
                Ly = Lx if geom_kind == "corner_sliver" else 1.0
                verts = [(0.0, 0.0), (Lx, 0.0), (Lx, Ly), (0.0, Ly)]
                dom = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), boxes=[(0.0, Lx, 0.0, Ly)])
                poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=max(4, p + 2))
                U0 = [list(range(len(poset.levels[0].vertices)))]
                Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
                Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
                Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
                pair = DiversifiedMixedPair2D(
                    p=p, poset=poset, Vx=Vx, Vy=Vy, Q=Q,
                    nvx=Vx.n_dof, nvy=Vy.n_dof, nu=Vx.n_dof + Vy.n_dof, nq=Q.n_dof, diversified=True,
                )
                segs = extract_polygon_boundary_segs(poset, verts, zero_fn)
                Mp = assemble_mass_matrix_2d(Q)
                res = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=0.99, k_max=8, inv_mode="dag")

                # 1. Cell-h
                s_cell = assemble_stokes_2d_v2(pair, zero_fn, segs, mu=1.0, gamma_n=10.0)
                bh_c, b0_c, _, ca_c = compute_infsup_both(
                    s_cell["A"], s_cell["Bh"], s_cell["B0"], Mp, s_cell["C_mean"], res["Cu"], res["Cp"]
                )
                # 2. Oracle-free aggregate-wise h_{perp, A(r)}
                hp_agg = compute_aggregate_h_perp_2d(poset, res["root_of"], segs)
                s_agg = assemble_stokes_2d_v2(pair, zero_fn, segs, mu=1.0, gamma_n=10.0, h_perp_map=hp_agg)
                bh_a, b0_a, _, ca_a = compute_infsup_both(
                    s_agg["A"], s_agg["Bh"], s_agg["B0"], Mp, s_agg["C_mean"], res["Cu"], res["Cp"]
                )
                # 3. Naive per-cell h_perp = min(h, |v|/|Gamma_{D,v}|) (demonstrates FATAL-AB1 blowup!)
                gl = poset.levels[0]
                dlen = {v.vid: 0.0 for v in gl.vertices}
                for sg in segs:
                    dlen[sg.vid_L] += math.hypot(sg.p1[0] - sg.p0[0], sg.p1[1] - sg.p0[1])
                hp_per = {
                    v.vid: (min(h, v.area / dlen[v.vid]) if dlen[v.vid] > 1e-14 else h)
                    for v in gl.vertices
                }
                s_per = assemble_stokes_2d_v2(pair, zero_fn, segs, mu=1.0, gamma_n=10.0, h_perp_map=hp_per)
                bh_p, _, _, ca_p = compute_infsup_both(
                    s_per["A"], s_per["Bh"], s_per["B0"], Mp, s_per["C_mean"], res["Cu"], res["Cp"]
                )
                print(
                    f"{eps:8.1e} | {bh_c:.4f} / {b0_c:.4f} / {ca_c:8.2e} | "
                    f"{bh_a:.4f} / {b0_a:.4f} / {ca_a:8.2e} | {bh_p:10.5f} / {ca_p:11.2e}",
                    flush=True,
                )


def test_neighborhood_local_lambda_tr():
    print("\n" + "=" * 118)
    print("TEST 3 (Eq. 4.1 Verification): NEIGHBORHOOD-LOCAL TRACE CONSTANT Lambda_tr ON STRIP CUTS (4x4, eps in [1e-6, 0.98])")
    print("=" * 118)
    zero_fn = lambda pts: np.zeros((len(pts), 2), dtype=float)
    eps_list = [0.98, 0.50, 0.10, 1e-2, 1e-4, 1e-6]
    nx = 4
    h = 1.0 / nx
    for p in [2, 3]:
        max_lam = 0.0
        vals = []
        for eps in eps_list:
            Lx = (nx - 1 + eps) * h
            verts = [(0.0, 0.0), (Lx, 0.0), (Lx, 1.0), (0.0, 1.0)]
            dom = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), boxes=[(0.0, Lx, 0.0, 1.0)])
            poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=max(4, p + 2))
            U0 = [list(range(len(poset.levels[0].vertices)))]
            Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
            Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
            Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
            pair = DiversifiedMixedPair2D(
                p=p, poset=poset, Vx=Vx, Vy=Vy, Q=Q,
                nvx=Vx.n_dof, nvy=Vy.n_dof, nu=Vx.n_dof + Vy.n_dof, nq=Q.n_dof, diversified=True,
            )
            segs = extract_polygon_boundary_segs(poset, verts, zero_fn)
            res = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=0.99, k_max=8, inv_mode="dag")
            hp_agg = compute_aggregate_h_perp_2d(poset, res["root_of"], segs)
            lam_loc = compute_neighborhood_local_trace_constant(pair, segs, res, hp_agg)
            max_lam = max(max_lam, lam_loc)
            vals.append((eps, lam_loc))
        summary = ", ".join(f"{e:.0e}:{v:.4f}" for e, v in vals)
        print(f"Strip cut p={p} (4x4, eta0=0.99): max Lambda_tr = {max_lam:.4f} (Lambda_tr^2 = {max_lam**2:.4f}) | [{summary}]", flush=True)


if __name__ == "__main__":
    test_curved_cuts()
    test_full_corner_and_strip_sliver_sweeps()
    test_neighborhood_local_lambda_tr()
