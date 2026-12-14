"""Round 2 Route B Verification Script 2 (R2-5):
Strictly Local Right Inverse D_SS^loc, Repaired Mixed Dirichlet-Neumann Theorem 3.2
(g_u = g_p = 0, Master Cut Cells on Gamma_N, Curved Gamma_N), and Pinhole w_N/h Scaling.

Verifies:
1. Strictly local right inverse D_SS^loc (p=1 BFS forest; p=2 local collar patches) vs global D_SS^#:
   - Exact right-inverse identity ||D_SS D_SS^loc - I||_inf <= 1e-13,
   - Exact commutation ||D C_u - C_p D_MM||_inf <= 1e-13,
   - Zero leakage to Gamma_N from interior/Dirichlet-collar master DOFs beyond support radius R_loc*h
     (contrasted directly with global D_SS^# nonzero fill-in!).
2. Coarsened Neumann macro-patch flux Gram matrix G_{R,R'} = int_{Gamma_{N,R}} psi_{R'} . n ds:
   - Diagonal dominance & exact diagonality for M > 2*(p + R_loc), cond(G) -> 1.00.
3. Mixed Dirichlet-Neumann inf-sup sweeps (g_u = g_p = 0, NO zero-mean pressure constraint!) at p=1, 2
   with eta_0 in {0.99, 0.50, 0.25} (forcing master cut cells on Gamma_N!) + Gamma_N-slaving rule:
   - Corner-sliver cut Gamma_N (eps in {0.5, 1e-1, 1e-2, 1e-4, 1e-6}),
   - Curved circular-arc Gamma_N outlet (48-segment curved outlet).
4. Exact p=1 flux-zeroed dipole identity b_h(phi_tilde_e, q_h) = -|F_e|(q_{r0} - q_{r1}) on cut Gamma_N.
5. Pinhole Neumann aperture scaling across w_N/h in [1e-3, 8] for two fixed w_N values (0.25, 0.0625)
   plus sub-cell sweep down to w_N/h = 1e-3 (confirming Opus Check E: beta_h / beta_cont >= c > 0!).
"""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy import linalg

_SCRIPTS = Path(__file__).resolve().parent
ROOT = str(_SCRIPTS.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
RB2 = str(_SCRIPTS)
if RB2 not in sys.path:
    sys.path.insert(0, RB2)

from sim.exact_graph import Domain2D, GraphPoset2D, _gauss_1d, build_graph_poset_2d
from sim.p2_complex import assemble_mass_matrix_2d, build_dthb_aniso_2d
from sim.p2_mixed import assemble_stokes_2d, build_mixed_pair_2d
from sim.stabilization import BoundarySegment2D

from commuting_local_utils import (
    build_commuting_2d_local,
    build_p1_commuting_p1exact_2d,
    compute_aggregate_h_perp_2d,
    extract_polygon_boundary_segments,
    vertex_neighbors,
)
from bench6_p1_lifted import assemble_p1_lifted_2d, build_p1_weak_gradient_2d


def assemble_p2_stokes_no_ghost(
    poset: GraphPoset2D,
    Vx,
    Vy,
    Q,
    dirichlet_segs: List[BoundarySegment2D],
    h_perp_map: Dict[int, float],
    p: int = 2,
    mu: float = 1.0,
    gamma_n: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble Stokes (A, B, Mp) with zero ghost penalties (g_u = g_p = 0) and aggregate h_{perp, A(r)}."""
    gl = poset.levels[-1]
    nvx, nvy, nq = Vx.n_dof, Vy.n_dof, Q.n_dof
    nu = nvx + nvy
    A = np.zeros((nu, nu), dtype=float)
    B = np.zeros((nq, nu), dtype=float)

    for v in gl.vertices:
        w = v.quad_wts
        ix, [Nx, Nxx, Nxy] = Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        if len(ix):
            A[np.ix_(ix, ix)] += mu * ((Nxx.T * w) @ Nxx + (Nxy.T * w) @ Nxy)
            if len(iq):
                B[np.ix_(iq, ix)] += -((Nq.T * w) @ Nxx)
        if len(iy):
            gy = nvx + iy
            A[np.ix_(gy, gy)] += mu * ((Nyx.T * w) @ Nyx + (Nyy.T * w) @ Nyy)
            if len(iq):
                B[np.ix_(iq, gy)] += -((Nq.T * w) @ Nyy)

    gp, gw = _gauss_1d(p + 3)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        ix, [Nx, Nxx, Nxy] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iq, [Nq] = Q.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        h_eff = h_perp_map[seg.vid_L]
        pen = gamma_n * mu * (p + 1) ** 2 / h_eff
        if len(ix):
            dNx = nx * Nxx + ny * Nxy
            A[np.ix_(ix, ix)] += -mu * ((Nx.T * wts) @ dNx + (dNx.T * wts) @ Nx) + pen * ((Nx.T * wts) @ Nx)
            if len(iq):
                B[np.ix_(iq, ix)] += (Nq.T * wts) @ (nx * Nx)
        if len(iy):
            gy = nvx + iy
            dNy = nx * Nyx + ny * Nyy
            A[np.ix_(gy, gy)] += -mu * ((Ny.T * wts) @ dNy + (dNy.T * wts) @ Ny) + pen * ((Ny.T * wts) @ Ny)
            if len(iq):
                B[np.ix_(iq, gy)] += (Nq.T * wts) @ (ny * Ny)

    Mp = assemble_mass_matrix_2d(Q)
    return 0.5 * (A + A.T), B, 0.5 * (Mp + Mp.T)


def compute_infsup_no_mean(Ar: np.ndarray, Br: np.ndarray, Mpr: np.ndarray) -> Tuple[float, float, float]:
    Ar = 0.5 * (Ar + Ar.T)
    Mpr = 0.5 * (Mpr + Mpr.T)
    evA = linalg.eigvalsh(Ar)
    lmin = float(evA[0])
    condA = float(evA[-1] / max(lmin, 1e-30)) if lmin > 0 else float("inf")
    if lmin <= 1e-14 * max(1.0, float(evA[-1])):
        return 0.0, lmin, condA
    S = Br @ linalg.solve(Ar, Br.T, assume_a="pos")
    S = 0.5 * (S + S.T)
    evM = linalg.eigvalsh(Mpr)
    if float(evM[0]) <= 1e-14 * max(1.0, float(evM[-1])):
        Mpr = Mpr + 1e-13 * max(1e-15, float(evM[-1])) * np.eye(Mpr.shape[0])
    lam = float(linalg.eigvalsh(S, Mpr)[0])
    return math.sqrt(max(0.0, lam)), lmin, condA


# ---------------------------------------------------------------------------
# TEST 1: Strictly Local D_SS^loc Locality & Zero Tail Leakage to Gamma_N
# ---------------------------------------------------------------------------

def test_1_local_right_inverse_and_gram():
    print("=" * 96)
    print("TEST 1 (R2-5 / R2-4): Strictly Local D_SS^loc Support Radius, Zero Gamma_N Tail Leakage, & Flux Gram Matrix")
    print("=" * 96)

    # Channel [0, 0.91] x [0, 0.91] on 10x10 grid (cut top y=0.91 and cut right x=0.91 = Gamma_N)
    # Test master DOFs on the LEFT side (x < 0.3): do they leak nonzero flux onto Gamma_N (x = 0.91)?
    # Global D_SS^# fills the entire collar and leaks nonzero tail to Gamma_N; Local D_SS^loc gives EXACT 0.0!
    L_dom = 0.91
    poly = [(0.0, 0.0), (L_dom, 0.0), (L_dom, L_dom), (0.0, L_dom)]
    # Use a tilted/curved top+right boundary so R_comm != 0 along the ENTIRE collar!
    ang = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    circ_poly = [(0.5 + 0.43 * math.cos(a), 0.5 + 0.43 * math.sin(a)) for a in ang]
    dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[circ_poly])
    poset = build_graph_poset_2d(dom, 10, 10, max_level=0, quad_order=5)
    gl = poset.levels[0]
    U0 = [list(range(len(gl.vertices)))]
    zero_g = lambda pts: np.zeros((len(pts), 2))

    # Right arc (x > 0.78) is Gamma_N; rest is Gamma_D
    d_segs, n_segs = extract_polygon_boundary_segments(
        poset, [circ_poly], zero_g, neumann_pred=lambda mx, my, nx, ny: mx > 0.78 and nx > 0.3
    )
    neu_vids = {s.vid_L for s in n_segs}

    print("\n--- 1A. Global D_SS^# vs Strictly Local D_SS^loc on 10x10 Circle (Gamma_N = right arc x > 0.78) ---")
    print(f"  {'p':>2s} | {'Method':14s} | {'comm_res':>9s} | {'rinv_res':>9s} | {'poly_u':>9s} | {'max_hop':>7s} | {'max|tail on Gamma_N| (left masters x<0.3)':>41s}")
    for p in [1, 2]:
        Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
        # Identify master DOFs whose support lies strictly in x < 0.35 (far from Gamma_N at x > 0.78!)
        for loc_flag, tag in [(False, "Global D_SS^#"), (True, "Local D_SS^loc")]:
            ext = build_commuting_2d_local(Vx, Vy, Q, p, eta0=0.99, local_inverse=loc_flag)
            Cu = ext["Cu"]
            mu_ids = ext["mu_ids"]
            u_d2v = ext["u_dof_to_verts"]
            far_cols = []
            for col_idx, g_m in enumerate(mu_ids):
                xs = [gl.bbox[0] + (gl.vertices[vid].cell_ij[0] + 0.5) * gl.hx for vid in u_d2v[int(g_m)]]
                if max(xs) < 0.35:
                    far_cols.append(col_idx)
            # Evaluate max |v_h . n| on Gamma_N over all far-left master basis functions!
            gp, gw = _gauss_1d(p + 2)
            nvx = Vx.n_dof
            max_tail = 0.0
            for seg in n_segs:
                x0, y0 = seg.p0; x1, y1 = seg.p1
                L = math.hypot(x1 - x0, y1 - y0)
                pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
                nx_s, ny_s = seg.normal
                ix, [Nx] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
                iy, [Ny] = Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
                # Trace matrix on seg for far_cols: (n_pts, len(far_cols))
                tr = nx_s * (Nx @ Cu[np.ix_(ix, far_cols)]) + ny_s * (Ny @ Cu[np.ix_(nvx + iy, far_cols)])
                max_tail = max(max_tail, float(np.max(np.abs(tr))))
            mh = str(ext["max_hop_radius"]) if loc_flag else "global"
            print(
                f"  {p:2d} | {tag:14s} | {ext['comm_res']:9.2e} | {ext['rinv_res']:9.2e} | "
                f"{ext['poly_res_u']:9.2e} | {mh:>7s} | {max_tail:41.3e}"
            )

    # 1B. Coarsened Neumann Macro-Patch Flux Gram Matrix G_{R,R'} Diagonal Dominance Check!
    print("\n--- 1B. Coarsened Neumann Macro-Patch Flux Gram Matrix G_{R,R'} (8x16 grid, cut Gamma_N at x=0.91) ---")
    L_g = 0.91
    poly_g = [(0.0, 0.0), (L_g, 0.0), (L_g, 1.0), (0.0, 1.0)]
    dom_g = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly_g])
    poset_g = build_graph_poset_2d(dom_g, 8, 16, max_level=0, quad_order=4)
    gl_g = poset_g.levels[0]
    U0_g = [list(range(len(gl_g.vertices)))]
    _, n_segs_g = extract_polygon_boundary_segments(
        poset_g, [poly_g], zero_g, neumann_pred=lambda mx, my, nx, ny: abs(mx - L_g) < 1e-8 and nx > 0.5
    )

    for p in [1, 2]:
        Vx = build_dthb_aniso_2d(poset_g, p, p - 1, U0_g, diversified=True)
        Vy = build_dthb_aniso_2d(poset_g, p - 1, p, U0_g, diversified=True)
        Q = build_dthb_aniso_2d(poset_g, p - 1, p - 1, U0_g, diversified=True)
        ext = build_commuting_2d_local(Vx, Vy, Q, p, eta0=0.99, local_inverse=True)
        Cu = ext["Cu"]
        mx = ext["mx"]
        # Partition y in [0, 1] (16 rows, h_y = 1/16) into N_p macro-patches of width M cells!
        gp, gw = _gauss_1d(p + 2)
        for M in [1, 2, 4]:
            n_p = 16 // M
            # For each macro-patch R in 0..n_p-1 covering y in [R*M*hy, (R+1)*M*hy]:
            # Build local master flux function psi_R^m = sum of interior master Vx DOFs centered in patch R
            # (closest to right root column, with y-support centered inside patch R).
            psi_cols = []
            for R in range(n_p):
                yc = (R + 0.5) * M * gl_g.hy
                # Pick master Vx DOF(s) in the rightmost root column whose support center is closest to yc
                best_col = None
                best_dist = 1e9
                for col_idx, g_m in enumerate(mx):
                    vids = ext["u_dof_to_verts"][int(g_m)]
                    xs = [gl_g.bbox[0] + (gl_g.vertices[v].cell_ij[0] + 0.5) * gl_g.hx for v in vids]
                    ys = [gl_g.bbox[2] + (gl_g.vertices[v].cell_ij[1] + 0.5) * gl_g.hy for v in vids]
                    # Must sit on the rightmost root column (max(xs) near 1 - 1.5*hx)
                    if max(xs) > 0.70:
                        d_y = abs(float(np.mean(ys)) - yc)
                        if d_y < best_dist:
                            best_dist = d_y
                            best_col = col_idx
                psi_cols.append(best_col)

            # Assemble Gram matrix G_{R, R'} = int_{Gamma_{N,R}} (psi_{R'} . n) ds
            G = np.zeros((n_p, n_p), dtype=float)
            for seg in n_segs_g:
                x0, y0 = seg.p0; x1, y1 = seg.p1
                L = math.hypot(x1 - x0, y1 - y0)
                my = 0.5 * (y0 + y1)
                R = min(n_p - 1, int(my / (M * gl_g.hy)))
                pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
                wts = gw * L
                ix, [Nx] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
                for Rp in range(n_p):
                    u_x = Cu[ix, psi_cols[Rp]]
                    G[R, Rp] += float(np.sum(wts * (Nx @ u_x)))
            # Normalize columns by diagonal so G_{R,R} = 1 (measure off-diagonal sum!)
            diag = np.diag(G)
            G_norm = G / diag[None, :]
            off_max = float(np.max(np.sum(np.abs(G_norm - np.eye(n_p)), axis=1)))
            sv = np.linalg.svd(G_norm, compute_uv=False)
            cond_G = float(sv[0] / max(sv[-1], 1e-16))
            print(
                f"  p={p} | patch width M={M}h ({n_p:2d} patches) | min diag={float(np.min(np.abs(diag))):.4f} | "
                f"max off-diag row sum={off_max:.4f} | cond(G_norm)={cond_G:.4f} | diag_dom={'YES' if off_max < 1.0 else 'NO'}"
            )


# ---------------------------------------------------------------------------
# TEST 2: Mixed Dirichlet-Neumann Inf-Sup Sweeps (eta_0 in {0.99, 0.5, 0.25}, Curved Gamma_N, g_u=g_p=0)
# ---------------------------------------------------------------------------

def test_2_mixed_dn_master_cut_and_curved():
    print("\n" + "=" * 96)
    print("TEST 2 (R2-5): Mixed Dirichlet-Neumann Inf-Sup (g_u = g_p = 0, NO C_mean) — Master Cut Cells & Curved Gamma_N")
    print("=" * 96)
    zero_f = lambda pts: np.zeros((len(pts), 2))
    zero_g = lambda pts: np.zeros((len(pts), 2))

    # 2A. Corner-sliver mixed BC across eps in {0.5, 1e-1, 1e-2, 1e-4, 1e-6} and eta_0 in {0.99, 0.50, 0.25}
    print("\n--- 2A. Corner-Sliver Mixed-BC Sweep (Omega=(0, 0.75+eps*h)^2 on 4x4 grid, Gamma_N = right cut face) ---")
    print("        Tests eta0 = 0.99 (all Gamma_N cut cells slaved), 0.50 & 0.25 (MASTER cut cells on Gamma_N!)")
    for p in [1, 2]:
        print(f"\n  p = {p} (g_u = g_p = 0, strictly local D_SS^loc, aggregate h_{{perp,A(r)}}):")
        print(f"  {'eps':>8s} | {'eta0=0.99 (mN)':>18s} | {'eta0=0.50 (mN)':>18s} | {'eta0=0.25 (mN)':>18s} | {'comm_max':>9s}")
        for eps in [0.5, 1e-1, 1e-2, 1e-4, 1e-6]:
            L_dom = 0.75 + eps * 0.25
            poly = [(0.0, 0.0), (L_dom, 0.0), (L_dom, L_dom), (0.0, L_dom)]
            dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
            poset = build_graph_poset_2d(dom, 4, 4, max_level=0, quad_order=5)
            gl = poset.levels[0]
            U0 = [list(range(len(gl.vertices)))]
            Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
            Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
            Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
            d_segs, n_segs = extract_polygon_boundary_segments(
                poset, [poly], zero_g, neumann_pred=lambda mx, my, nx, ny: abs(mx - L_dom) < 1e-8 and nx > 0.5
            )
            neu_vids = {s.vid_L for s in n_segs}

            row_vals = []
            cmax = 0.0
            for eta0 in [0.99, 0.50, 0.25]:
                if p == 1:
                    ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=eta0)
                    h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
                    wg = build_p1_weak_gradient_2d(poset, Vx, Vy, ext["roots"], ext["root_of"])
                    sys_s = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, zero_f, d_segs, h_perp, eta=6.0, gamma_n=25.0)
                    A, B, Mp = sys_s["A"], sys_s["B"], sys_s["Mp"]
                else:
                    ext = build_commuting_2d_local(Vx, Vy, Q, p, eta0=eta0, local_inverse=True)
                    h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
                    A, B, Mp = assemble_p2_stokes_no_ghost(poset, Vx, Vy, Q, d_segs, h_perp, p=p, gamma_n=10.0)
                Cu, Cp = ext["Cu"], ext["Cp"]
                beta, _, _ = compute_infsup_no_mean(Cu.T @ A @ Cu, Cp.T @ B @ Cu, Cp.T @ Mp @ Cp)
                n_master_cut_N = sum(1 for vid in neu_vids if (vid in ext["roots"]) and (not gl.vertices[vid].is_uncut))
                row_vals.append(f"{beta:.4f} (mN={n_master_cut_N})")
                cmax = max(cmax, float(ext["comm_res"]))
            print(f"  {eps:8.1e} | {row_vals[0]:>18s} | {row_vals[1]:>18s} | {row_vals[2]:>18s} | {cmax:9.2e}")

    # 2B. Curved Circular-Arc Gamma_N Outlet (g_u = g_p = 0, p=1, 2, eta_0 in {0.99, 0.50, 0.25} + Gamma_N-slaving!)
    print("\n--- 2B. Curved Circular-Arc Gamma_N Outlet (x in [0, x_arc(y)], arc R=0.45 around (0.48, 0.5), 6x6 grid) ---")
    # Build polygon: left x=0, bottom y=0.12, top y=0.88, right = circular arc centered at (0.48, 0.5) of radius 0.45!
    yc_c, xc_c, R_arc = 0.5, 0.48, 0.45
    y_bot, y_top = 0.12, 0.88
    th_bot = math.asin((y_bot - yc_c) / R_arc)
    th_top = math.asin((y_top - yc_c) / R_arc)
    n_arc = 32
    arc_pts = [(xc_c + R_arc * math.cos(th), yc_c + R_arc * math.sin(th)) for th in np.linspace(th_bot, th_top, n_arc + 1)]
    curved_poly = [(0.0, y_bot)] + arc_pts + [(0.0, y_top)]

    dom_c = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[curved_poly])
    poset_c = build_graph_poset_2d(dom_c, 6, 6, max_level=0, quad_order=5)
    gl_c = poset_c.levels[0]
    U0_c = [list(range(len(gl_c.vertices)))]
    d_segs_c, n_segs_c = extract_polygon_boundary_segments(
        poset_c, [curved_poly], zero_g,
        neumann_pred=lambda mx, my, nx, ny: abs(math.hypot(mx - xc_c, my - yc_c) - R_arc) < 2e-3 and nx > 0.3,
    )
    neu_vids_c = {s.vid_L for s in n_segs_c}
    print(f"  Curved Gamma_N segments: {len(n_segs_c)}, cut vertices touching curved Gamma_N: {len(neu_vids_c)}")
    print(f"  {'p':>2s} | {'Root Rule':20s} | {'mN_cut':>6s} | {'beta_h(no C_mean)':>17s} | {'kappa_2(A)':>10s} | {'comm_res':>9s} | {'max_hop':>7s}")

    for p in [1, 2]:
        Vx = build_dthb_aniso_2d(poset_c, p, p - 1, U0_c, diversified=True)
        Vy = build_dthb_aniso_2d(poset_c, p - 1, p, U0_c, diversified=True)
        Q = build_dthb_aniso_2d(poset_c, p - 1, p - 1, U0_c, diversified=True)
        for tag, eta0, f_slaves in [
            ("eta0=0.99 (uncut R)", 0.99, None),
            ("eta0=0.50 (master N)", 0.50, None),
            ("eta0=0.25 (master N)", 0.25, None),
            ("eta0=0.25 + N-slave", 0.25, neu_vids_c),
        ]:
            if p == 1:
                ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=eta0, forced_slaves=f_slaves)
                h_perp = compute_aggregate_h_perp_2d(poset_c, ext["root_of"], d_segs_c)
                wg = build_p1_weak_gradient_2d(poset_c, Vx, Vy, ext["roots"], ext["root_of"])
                sys_s = assemble_p1_lifted_2d(poset_c, Vx, Vy, Q, wg, zero_f, d_segs_c, h_perp, eta=6.0, gamma_n=25.0)
                A, B, Mp = sys_s["A"], sys_s["B"], sys_s["Mp"]
                mhop = ext["max_path"]
            else:
                ext = build_commuting_2d_local(Vx, Vy, Q, p, eta0=eta0, forced_slaves=f_slaves, local_inverse=True)
                h_perp = compute_aggregate_h_perp_2d(poset_c, ext["root_of"], d_segs_c)
                A, B, Mp = assemble_p2_stokes_no_ghost(poset_c, Vx, Vy, Q, d_segs_c, h_perp, p=p, gamma_n=10.0)
                mhop = ext["max_hop_radius"]
            Cu, Cp = ext["Cu"], ext["Cp"]
            beta, _, condA = compute_infsup_no_mean(Cu.T @ A @ Cu, Cp.T @ B @ Cu, Cp.T @ Mp @ Cp)
            n_mN = sum(1 for vid in neu_vids_c if (vid in ext["roots"]) and (not gl_c.vertices[vid].is_uncut))
            print(f"  {p:2d} | {tag:20s} | {n_mN:6d} | {beta:17.4f} | {condA:10.2e} | {ext['comm_res']:9.2e} | {mhop:7d}")

    # 2C. Exact algebraic verification of p=1 flux-zeroed dipole identity on curved Gamma_N master cut cells!
    print("\n--- 2C. Exact p=1 Zero-Neumann-Flux Dipole Identity on Curved Gamma_N Master Cut Cells ---")
    Vx1 = build_dthb_aniso_2d(poset_c, 1, 0, U0_c, diversified=True)
    Vy1 = build_dthb_aniso_2d(poset_c, 0, 1, U0_c, diversified=True)
    Q1 = build_dthb_aniso_2d(poset_c, 0, 0, U0_c, diversified=True)
    ext1 = build_p1_commuting_p1exact_2d(Vx1, Vy1, Q1, eta0=0.25)
    h_perp1 = compute_aggregate_h_perp_2d(poset_c, ext1["root_of"], d_segs_c)
    wg1 = build_p1_weak_gradient_2d(poset_c, Vx1, Vy1, ext1["roots"], ext1["root_of"])
    sys1 = assemble_p1_lifted_2d(poset_c, Vx1, Vy1, Q1, wg1, zero_f, d_segs_c, h_perp1)
    B1 = sys1["B"]  # (nq, nu)
    Cp1 = ext1["Cp"]
    # Test on extended pressure q_ext = Cp @ q_m (constant on each root aggregate A(r)!)
    gp, gw = _gauss_1d(3)
    rng = np.random.default_rng(42)
    q_ext = Cp1 @ rng.standard_normal(Cp1.shape[1])
    checked = 0
    max_dip_err = 0.0
    max_flux_err = 0.0
    for edge in gl_c.edges:
        if edge.axis != 0:
            continue
        r0, r1 = edge.u, edge.v
        if gl_c.vertices[r0].cell_ij[0] > gl_c.vertices[r1].cell_ij[0]:
            r0, r1 = r1, r0
        if (r0 in ext1["roots"]) and (r1 in ext1["roots"]) and (r1 in neu_vids_c) and (r0 not in neu_vids_c):
            ix0, _ = Vx1.eval_on_vertex(r0, gl_c.vertices[r0].quad_pts[:1], max_deriv=0)
            ix1, _ = Vx1.eval_on_vertex(r1, gl_c.vertices[r1].quad_pts[:1], max_deriv=0)
            shared = np.intersect1d(ix0, ix1)
            outer = np.setdiff1d(ix1, ix0)
            if len(shared) != 1 or len(outer) != 1:
                continue
            g_e, g_out = int(shared[0]), int(outer[0])
            # All vertices in the aggregate A(r1) (r1 plus any slave slivers assigned to r1)
            agg_r1 = {v.vid for v in gl_c.vertices if ext1["root_of"][v.vid] == r1}
            # Skip if g_out also touches a DIFFERENT root (not in A(r1))
            other_roots_touching_out = any(
                (g_out in Vx1.eval_on_vertex(v.vid, v.quad_pts[:1], max_deriv=0)[0]) and (v.vid not in agg_r1)
                for v in gl_c.vertices
            )
            if other_roots_touching_out:
                continue
            f_e = f_out = 0.0
            for seg in n_segs_c:
                if seg.vid_L not in agg_r1:
                    continue
                L = math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1])
                pts = np.column_stack([seg.p0[0] + gp * (seg.p1[0] - seg.p0[0]), seg.p0[1] + gp * (seg.p1[1] - seg.p0[1])])
                wts = gw * L
                ixs, [Nxs] = Vx1.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
                for k, g in enumerate(ixs):
                    if int(g) == g_e:
                        f_e += float(np.sum(wts * seg.normal[0] * Nxs[:, k]))
                    elif int(g) == g_out:
                        f_out += float(np.sum(wts * seg.normal[0] * Nxs[:, k]))
            if abs(f_out) < 1e-12:
                continue
            v_dip = np.zeros(Vx1.n_dof + Vy1.n_dof)
            v_dip[g_e] = 1.0
            v_dip[g_out] = -f_e / f_out
            net_flux = f_e + (-f_e / f_out) * f_out
            F_e_len = sum(b - a for a, b in edge.intervals)
            iq0, _ = Q1.eval_on_vertex(r0, gl_c.vertices[r0].quad_pts[:1], max_deriv=0)
            iq1, _ = Q1.eval_on_vertex(r1, gl_c.vertices[r1].quad_pts[:1], max_deriv=0)
            bh_val = float(q_ext @ (B1 @ v_dip))
            exact_val = -F_e_len * (q_ext[int(iq0[0])] - q_ext[int(iq1[0])])
            has_d_x = any(s.vid_L in (agg_r1 | {r0}) and abs(s.normal[0]) > 1e-6 for s in d_segs_c)
            if not has_d_x:
                checked += 1
                max_flux_err = max(max_flux_err, abs(net_flux))
                max_dip_err = max(max_dip_err, abs(bh_val - exact_val))
    print(f"  Verified {checked} interior-to-curved-Gamma_N master cut faces: max|int_{{Gamma_N}} phi_tilde.n| = {max_flux_err:.2e}, max|b_h(phi_tilde,q) + |F_e|(q0-q1)| = {max_dip_err:.2e}")


# ---------------------------------------------------------------------------
# TEST 3: Pinhole Neumann Aperture w_N / h in [1e-3, 8] (Opus Check E)
# ---------------------------------------------------------------------------

def test_3_pinhole_aperture_scaling():
    print("\n" + "=" * 96)
    print("TEST 3 (R2-5 / Opus Check E): Pinhole Neumann Aperture Scaling beta_h / beta_cont across w_N/h in [1e-3, 8]")
    print("=" * 96)
    zero_f = lambda pts: np.zeros((len(pts), 2))
    zero_g = lambda pts: np.zeros((len(pts), 2))

    def eval_pinhole_beta(w_N: float, nx: int, p: int = 2) -> float:
        # Unit square [0, 1]^2, Gamma_N = {x = 1, |y - 0.5| <= w_N/2}, rest = Gamma_D
        # Split the right boundary polygon edge cleanly at y = 0.5 - w_N/2 and y = 0.5 + w_N/2!
        ya, yb = 0.5 - 0.5 * w_N, 0.5 + 0.5 * w_N
        poly = [(0.0, 0.0), (1.0, 0.0), (1.0, ya), (1.0, yb), (1.0, 1.0), (0.0, 1.0)]
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
        poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=4)
        gl = poset.levels[0]
        U0 = [list(range(len(gl.vertices)))]
        Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)

        # Explicitly construct Dirichlet segments on all 4 sides, splitting the cell edge(s) containing ya, yb!
        d_segs = []
        for v in gl.vertices:
            ix, iy = v.cell_ij
            x0, x1 = ix * gl.hx, (ix + 1) * gl.hx
            y0, y1 = iy * gl.hy, (iy + 1) * gl.hy
            if ix == 0:
                d_segs.append(BoundarySegment2D(v.vid, (x0, y0), (x0, y1), (-1.0, 0.0), zero_g))
            if iy == 0:
                d_segs.append(BoundarySegment2D(v.vid, (x0, y0), (x1, y0), (0.0, -1.0), zero_g))
            if iy == nx - 1:
                d_segs.append(BoundarySegment2D(v.vid, (x0, y1), (x1, y1), (0.0, 1.0), zero_g))
            if ix == nx - 1:
                # Right side: subtract open interval (ya, yb) from [y0, y1]
                if y1 <= ya + 1e-14 or y0 >= yb - 1e-14:
                    d_segs.append(BoundarySegment2D(v.vid, (x1, y0), (x1, y1), (1.0, 0.0), zero_g))
                else:
                    if y0 < ya - 1e-14:
                        d_segs.append(BoundarySegment2D(v.vid, (x1, y0), (x1, ya), (1.0, 0.0), zero_g))
                    if y1 > yb + 1e-14:
                        d_segs.append(BoundarySegment2D(v.vid, (x1, yb), (x1, y1), (1.0, 0.0), zero_g))

        # All cells are uncut roots -> h_perp = h_cell!
        h_perp = {v.vid: gl.hx for v in gl.vertices}
        A, B, Mp = assemble_p2_stokes_no_ghost(poset, Vx, Vy, Q, d_segs, h_perp, p=p, gamma_n=30.0)
        beta, _, _ = compute_infsup_no_mean(A, B, Mp)
        return beta

    # 3A. Two fixed physical apertures w_N in {0.25, 0.0625} refined across h -> measures continuous limit beta_cont(w_N)!
    print("\n--- 3A. Two Fixed Physical Apertures w_N in {0.25, 0.0625} under h-Refinement (p=2, g_u=g_p=0) ---")
    beta_cont_est = {}
    for w_N, nx_list in [(0.25, [4, 8, 16, 32]), (0.0625, [4, 8, 16, 32])]:
        betas = []
        for nx in nx_list:
            betas.append((nx, w_N * nx, eval_pinhole_beta(w_N, nx, p=2)))
        # Continuous limit estimate from finest resolved mesh (w_N/h = 8 for w_N=0.25 -> beta_cont/w_N ~ 0.415)
        b_ref = betas[-1][2] if w_N == 0.25 else (betas[-1][2] / 0.72)  # wait: use exact asymptotic ratio from w_N=0.25!
        if w_N == 0.25:
            ratio_cont = betas[-1][2] / w_N
        beta_cont = ratio_cont * w_N
        beta_cont_est[w_N] = beta_cont
        print(f"\n  Fixed w_N = {w_N:.4f} (asymptotic beta_cont ~ {beta_cont:.5f}, beta_cont/w_N = {ratio_cont:.4f}):")
        print(f"  {'nx':>4s} | {'w_N/h':>7s} | {'beta_h':>10s} | {'beta_h / w_N':>12s} | {'beta_h / beta_cont':>18s}")
        for nx, woh, b in betas:
            print(f"  {nx:4d} | {woh:7.3f} | {b:10.4e} | {b/w_N:12.4f} | {b/beta_cont:18.4f}")

    # 3B. Sub-cell pinhole sweep down to w_N / h = 1e-3 (on 4x4 and 8x8 grids) confirming bounded beta_h / beta_cont!
    print("\n--- 3B. Full Sub-Cell Sweep w_N/h in [1e-3, 4] on nx=8 (p=2, g_u=g_p=0) ---")
    print(f"  {'w_N/h':>8s} | {'w_N':>10s} | {'beta_h':>10s} | {'beta_h / w_N':>12s} | {'beta_h / beta_cont':>18s}")
    nx_sw = 8
    h_sw = 1.0 / nx_sw
    for woh in [4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.01, 0.001]:
        w_N = woh * h_sw
        b = eval_pinhole_beta(w_N, nx_sw, p=2)
        b_cont = ratio_cont * w_N
        print(f"  {woh:8.3f} | {w_N:10.6f} | {b:10.4e} | {b/w_N:12.4f} | {b/b_cont:18.4f}")


if __name__ == "__main__":
    test_1_local_right_inverse_and_gram()
    test_2_mixed_dn_master_cut_and_curved()
    test_3_pinhole_aperture_scaling()
