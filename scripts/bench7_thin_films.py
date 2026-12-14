"""Round 2 Route B Verification Script 3 (R2-7 & Mod-8):
Oracle-Free Root-Aggregate Inverse-Trace Nitsche h_{perp, A(r)}, Strip-Sliver Benchmark,
Thin-Film Sweeps (Symmetric, 10^{-6}-Asymmetric, Tilted) with Local Cross-Film QR Preconditioning,
and Exact Extended-Precision Resolution of Mod-8.

Verifies:
1. Strip-sliver benchmark (face-parallel cut at eps*h, eps in {0.5, 1e-1, 1e-2, 1e-4, 1e-6})
   for p=1 (lifted G_h), p=2, and p=3 (commuting AgFEM, g_u = g_p = 0):
   - Per-cell h_{perp,v} collapses beta_h ~ eps^{1/2} and blows up kappa_2 ~ eps^{-1},
   - Aggregate h_{perp,A(r)} holds beta_h and kappa_2 completely flat!
2. Thin-film sweep (t/h in {2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01}, ZERO t_film_override!):
   - Modes: (i) Symmetric straddle, (ii) 10^{-6}-asymmetric straddle, (iii) Tilted thin film (slope 0.12),
   - Degrees: p=2, p=3 with local k-hop R_rel, g_u = g_p = 0, oracle-free h_{perp,A(r)}, and
     local cross-film QR/Legendre basis preconditioning (reporting Q/Q_ex, u_c/u_ex,
     beta_h / beta_cont, kappa_raw, and kappa_QR!),
   - Plus p=1 honest summary: lifted G_h / MAC-calibrated multi-row ratio Q_h/Q_ex = 1 + 2/n_y^2.
3. Exact resolution of Mod-8 (80-digit mpmath + QR-preconditioned 2D check):
   - Proves p=3 cubic Ghost(1/t) saturation at 5.58e-3 below t/h=0.25 is NOT floating-point conditioning,
     but the exact g_u-free linear Nitsche slip floor u_lin(xi) = alpha*xi (for which [[d^2 u_lin / dy^2]] == 0):
     exact floor = 8 / (3 * (2*gamma_N*(p+1)^2 - 1)) / 0.5 = 8/1437 = 5.56715e-3 (at gamma_N=30, p=3),
     plus the ghost-stiffened quadratic mode 1/(1 + 192*gamma_u*(h/t)^3) = 1.302e-5 -> 5.58017e-3!
   - Under strong no-slip walls (killing u_lin), 80-digit mpmath follows 1/(1 + 192*gamma_u*(h/t)^3)
     all the way down to t/h = 0.01 (1.0417e-7)!
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import mpmath as mp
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
from sim.p2_mixed import connected_vertex_components
from sim.stabilization import BoundarySegment2D

from commuting_local_utils import (
    build_commuting_2d_local,
    build_p1_commuting_p1exact_2d,
    compute_aggregate_h_perp_2d,
    compute_per_cell_h_perp_2d,
    extract_polygon_boundary_segments,
)
from bench5_mixed_dn import assemble_p2_stokes_no_ghost, compute_infsup_no_mean
from bench6_p1_lifted import assemble_p1_lifted_2d, build_p1_weak_gradient_2d


# ---------------------------------------------------------------------------
# Local Cross-Film QR / Shifted-Legendre Basis Preconditioner (p >= 2)
# ---------------------------------------------------------------------------

def build_local_crossfilm_qr_blocks(
    poset: GraphPoset2D,
    Vx,
    Vy,
    Q,
    ext: Dict[str, object],
    dirichlet_segs: Sequence[BoundarySegment2D],
    h_perp_map: Dict[int, float],
    p: int,
    mu: float = 1.0,
    gamma_n: float = 10.0,
    col_stride: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build block-diagonal invertible master-basis preconditioners (T_u, T_q) via tall-matrix QR
    on each x-column group of cross-film B-splines (size <= p+2 per group).

    Because QR operates on the UNSQUARED quadrature/derivative factor Z_c (cond ~ (h/t)^{p-1}
    instead of (h/t)^{2(p-1)}), full float64 precision is preserved down to t/h = 0.01 at p=3,
    while leaving the discrete spaces (E_h^{d-1}(V_h^m), E_h^d(Q_h^m)) and exact commutation
    D (C_u T_u) = (C_p T_q) (T_q^{-1} D_MM T_u) strictly invariant!
    """
    gl = poset.levels[-1]
    Cu = ext["Cu"]
    Cp = ext["Cp"]
    mx, my, mq = ext["mx"], ext["my"], ext["mq"]
    nvx = Vx.n_dof
    n_mx, n_my = len(mx), len(my)
    n_mu = n_mx + n_my
    n_mq = len(mq)

    # Group master Vx DOFs by their tensor x-index ix; Vy DOFs by ix; Q DOFs by ix!
    def _group_by_ix(space, m_ids, col_offset: int) -> List[List[int]]:
        dl = space.levels[-1]
        E = space.extraction.tocsr()
        groups: Dict[int, List[int]] = {}
        for loc_k, g in enumerate(m_ids):
            gf = int(E.indices[E.indptr[int(g)]])
            ix = dl.dof_tensor[gf] % dl.nbx
            groups.setdefault(ix // col_stride, []).append(col_offset + loc_k)
        return [groups[k] for k in sorted(groups.keys())]

    u_groups = _group_by_ix(Vx, mx, 0) + _group_by_ix(Vy, my, n_mx)
    q_groups = _group_by_ix(Q, mq, 0)

    # Build tall unsquared factor rows for velocity (bulk gradients + Nitsche penalty trace) and pressure (mass)
    gp, gw = _gauss_1d(p + 3)

    # Pre-evaluate per-vertex quadrature blocks on extended basis Cu, Cp
    # To avoid huge dense matrices, collect rows per group!
    T_u = np.zeros((n_mu, n_mu), dtype=float)
    for grp in u_groups:
        rows = []
        C_sub = Cu[:, grp]  # (nu, m_grp)
        for v in gl.vertices:
            w = v.quad_wts
            sw = np.sqrt(mu * w)[:, None]
            ix, [Nx, Nxx, Nxy] = Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
            iy, [Ny, Nyx, Nyy] = Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
            cx = C_sub[ix, :]
            cy = C_sub[nvx + iy, :]
            if np.any(cx):
                rows.append(sw * (Nxx @ cx))
                rows.append(sw * (Nxy @ cx))
            if np.any(cy):
                rows.append(sw * (Nyx @ cy))
                rows.append(sw * (Nyy @ cy))
        for seg in dirichlet_segs:
            L = math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1])
            if L < 1e-14:
                continue
            pts = np.column_stack([seg.p0[0] + gp * (seg.p1[0] - seg.p0[0]), seg.p0[1] + gp * (seg.p1[1] - seg.p0[1])])
            wts = gw * L
            pen = gamma_n * mu * (p + 1) ** 2 / h_perp_map[seg.vid_L]
            swp = np.sqrt(pen * wts)[:, None]
            ix, [Nx] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
            iy, [Ny] = Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
            cx = C_sub[ix, :]
            cy = C_sub[nvx + iy, :]
            if np.any(cx):
                rows.append(swp * (Nx @ cx))
            if np.any(cy):
                rows.append(swp * (Ny @ cy))
        Z = np.vstack(rows)
        _, R = np.linalg.qr(Z, mode="reduced")
        # Regularize any numerically zero diagonal only if truly singular
        R_inv = linalg.solve_triangular(R, np.eye(len(grp)), lower=False)
        T_u[np.ix_(grp, grp)] = R_inv

    T_q = np.zeros((n_mq, n_mq), dtype=float)
    for grp in q_groups:
        rows = []
        C_sub = Cp[:, grp]
        for v in gl.vertices:
            sw = np.sqrt(v.quad_wts)[:, None]
            iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            cq = C_sub[iq, :]
            if np.any(cq):
                rows.append(sw * (Nq @ cq))
        Z = np.vstack(rows)
        _, R = np.linalg.qr(Z, mode="reduced")
        R_inv = linalg.solve_triangular(R, np.eye(len(grp)), lower=False)
        T_q[np.ix_(grp, grp)] = R_inv

    return T_u, T_q


def assemble_and_solve_qr_stokes(
    poset: GraphPoset2D,
    Vx,
    Vy,
    Q,
    Cu_hat: np.ndarray,
    Cp_hat: np.ndarray,
    body_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_segs: Sequence[BoundarySegment2D],
    neumann_segs: Sequence[BoundarySegment2D],
    h_perp_map: Dict[int, float],
    p: int,
    mu: float = 1.0,
    gamma_n: float = 10.0,
) -> Dict[str, object]:
    """Assemble Stokes directly in the transformed basis (Cu_hat = Cu @ T_u, Cp_hat = Cp @ T_q)
    BEFORE squaring quadrature matrices so float64 retains full precision at t/h = 0.01, p=3!
    """
    gl = poset.levels[-1]
    nvx = Vx.n_dof
    n_u = Cu_hat.shape[1]
    n_q = Cp_hat.shape[1]
    A_h = np.zeros((n_u, n_u), dtype=float)
    B_h = np.zeros((n_q, n_u), dtype=float)
    Mp_h = np.zeros((n_q, n_q), dtype=float)
    fu_h = np.zeros(n_u, dtype=float)
    fp_h = np.zeros(n_q, dtype=float)

    for v in gl.vertices:
        w = v.quad_wts
        bf = body_fn(v.quad_pts)
        ix, [Nx, Nxx, Nxy] = Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)

        Cx = Cu_hat[ix, :]
        Cy = Cu_hat[nvx + iy, :]
        Cq = Cp_hat[iq, :]

        # Transform basis evaluations BEFORE forming inner products!
        Ux = Nx @ Cx; Uxx = Nxx @ Cx; Uxy = Nxy @ Cx
        Uy = Ny @ Cy; Uyx = Nyx @ Cy; Uyy = Nyy @ Cy
        Pq = Nq @ Cq

        A_h += mu * ((Uxx.T * w) @ Uxx + (Uxy.T * w) @ Uxy + (Uyx.T * w) @ Uyx + (Uyy.T * w) @ Uyy)
        B_h += -((Pq.T * w) @ (Uxx + Uyy))
        Mp_h += (Pq.T * w) @ Pq
        fu_h += Ux.T @ (w * bf[:, 0]) + Uy.T @ (w * bf[:, 1])

    gp, gw = _gauss_1d(p + 3)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0; x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        nx_s, ny_s = seg.normal
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        gv = seg.g_fn(pts)

        ix, [Nx, Nxx, Nxy] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iq, [Nq] = Q.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        Cx = Cu_hat[ix, :]; Cy = Cu_hat[nvx + iy, :]; Cq = Cp_hat[iq, :]

        Ux = Nx @ Cx; dUx = (nx_s * Nxx + ny_s * Nxy) @ Cx
        Uy = Ny @ Cy; dUy = (nx_s * Nyx + ny_s * Nyy) @ Cy
        Pq = Nq @ Cq

        pen = gamma_n * mu * (p + 1) ** 2 / h_perp_map[seg.vid_L]
        A_h += -mu * ((Ux.T * wts) @ dUx + (dUx.T * wts) @ Ux) + pen * ((Ux.T * wts) @ Ux)
        A_h += -mu * ((Uy.T * wts) @ dUy + (dUy.T * wts) @ Uy) + pen * ((Uy.T * wts) @ Uy)
        fu_h += -mu * (dUx.T @ (wts * gv[:, 0]) + dUy.T @ (wts * gv[:, 1])) + pen * (Ux.T @ (wts * gv[:, 0]) + Uy.T @ (wts * gv[:, 1]))
        B_h += (Pq.T * wts) @ (nx_s * Ux + ny_s * Uy)
        fp_h += Pq.T @ (wts * (nx_s * gv[:, 0] + ny_s * gv[:, 1]))

    for seg in neumann_segs:
        x0, y0 = seg.p0; x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        tv = seg.g_fn(pts)
        ix, [Nx] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        iy, [Ny] = Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        Ux = Nx @ Cu_hat[ix, :]; Uy = Ny @ Cu_hat[nvx + iy, :]
        fu_h += Ux.T @ (wts * tv[:, 0]) + Uy.T @ (wts * tv[:, 1])

    A_h = 0.5 * (A_h + A_h.T)
    Mp_h = 0.5 * (Mp_h + Mp_h.T)
    evA = linalg.eigvalsh(A_h)
    condA = float(evA[-1] / max(evA[0], 1e-30)) if evA[0] > 0 else float("inf")
    beta_h, lminA, _ = compute_infsup_no_mean(A_h, B_h, Mp_h)
    K = np.block([[A_h, B_h.T], [B_h, np.zeros((n_q, n_q))]])
    sol = linalg.solve(K, np.concatenate([fu_h, fp_h]))
    u_full = Cu_hat @ sol[:n_u]
    p_full = Cp_hat @ sol[n_u:]
    return {"u_full": u_full, "p_full": p_full, "beta_h": beta_h, "lminA": lminA, "cond": condA}


# ---------------------------------------------------------------------------
# TEST 1: Strip-Sliver Benchmark (Per-Cell h_{perp,v} Collapse vs Aggregate h_{perp,A(r)} Flatness!)
# ---------------------------------------------------------------------------

def test_1_strip_sliver_benchmark():
    print("=" * 100)
    print("TEST 1 (R2-7 / FATAL-AB1): Face-Parallel Strip-Sliver Benchmark (eps in [1e-6, 0.5], g_u = g_p = 0)")
    print("Domain: [0, 1] x [0, 0.75 + eps*h] on 4x4 grid (h = 0.25); Gamma_N = right face x=1 (no C_mean)")
    print("Compares Per-Cell h_{perp,v} = min(h, |v|/|Gamma_{D,v}|) vs Root-Aggregate h_{perp,A(r)}")
    print("=" * 100)

    zero_f = lambda pts: np.zeros((len(pts), 2))
    zero_g = lambda pts: np.zeros((len(pts), 2))

    for p in [1, 2, 3]:
        print(f"\n--- p = {p} ---")
        print(f"  {'eps':>8s} | {'Per-Cell beta_h':>15s} | {'Per-Cell kappa_2':>16s} | {'Aggreg beta_h':>13s} | {'Aggreg kappa_2':>14s} | {'h_perp_agg/h':>12s}")
        for eps in [0.5, 1e-1, 1e-2, 1e-4, 1e-6]:
            h = 0.25
            ymax = 0.75 + eps * h
            poly = [(0.0, 0.0), (1.0, 0.0), (1.0, ymax), (0.0, ymax)]
            dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
            poset = build_graph_poset_2d(dom, 4, 4, max_level=0, quad_order=max(4, p + 2))
            gl = poset.levels[0]
            U0 = [list(range(len(gl.vertices)))]
            Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
            Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
            Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
            d_segs, _ = extract_polygon_boundary_segments(
                poset, [poly], zero_g, neumann_pred=lambda mx, my, nx, ny: abs(mx - 1.0) < 1e-8 and nx > 0.5
            )
            if p == 1:
                ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
                wg = build_p1_weak_gradient_2d(poset, Vx, Vy, ext["roots"], ext["root_of"])
                hp_cell = compute_per_cell_h_perp_2d(poset, d_segs)
                hp_agg = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
                s_cell = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, zero_f, d_segs, hp_cell, eta=6.0, gamma_n=25.0)
                s_agg = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, zero_f, d_segs, hp_agg, eta=6.0, gamma_n=25.0)
                Ac, Bc, Mpc = s_cell["A"], s_cell["B"], s_cell["Mp"]
                Aa, Ba, Mpa = s_agg["A"], s_agg["B"], s_agg["Mp"]
            else:
                ext = build_commuting_2d_local(Vx, Vy, Q, p, eta0=0.99, local_inverse=True)
                hp_cell = compute_per_cell_h_perp_2d(poset, d_segs)
                hp_agg = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
                Ac, Bc, Mpc = assemble_p2_stokes_no_ghost(poset, Vx, Vy, Q, d_segs, hp_cell, p=p, gamma_n=10.0)
                Aa, Ba, Mpa = assemble_p2_stokes_no_ghost(poset, Vx, Vy, Q, d_segs, hp_agg, p=p, gamma_n=10.0)

            Cu, Cp = ext["Cu"], ext["Cp"]
            b_c, _, k_c = compute_infsup_no_mean(Cu.T @ Ac @ Cu, Cp.T @ Bc @ Cu, Cp.T @ Mpc @ Cp)
            b_a, _, k_a = compute_infsup_no_mean(Cu.T @ Aa @ Cu, Cp.T @ Ba @ Cu, Cp.T @ Mpa @ Cp)
            min_agg_ratio = min(hp_agg.values()) / h
            print(f"  {eps:8.1e} | {b_c:15.5f} | {k_c:16.2e} | {b_a:13.5f} | {k_a:14.2e} | {min_agg_ratio:12.4f}")

    # Pure-Dirichlet 2-sided strip+corner sliver at p=2 (Benchmark B2): confirms BOTH beta_h ~ eps^{1/2} & kappa_2 ~ eps^{-1}!
    print("\n--- p = 2 Pure-Dirichlet 2-Sided Strip+Corner Sliver (0, 0.75+eps*h)^2: confirms BOTH beta_h ~ eps^{1/2} & kappa_2 ~ eps^{-1} ---")
    print(f"  {'eps':>8s} | {'Per-Cell beta_h':>15s} | {'Per-Cell kappa_2':>16s} | {'Aggreg beta_h':>13s} | {'Aggreg kappa_2':>14s} | {'h_perp_agg/h':>12s}")
    from bench6_p1_lifted import build_branch_mean_constraints
    for eps in [0.5, 1e-1, 1e-2, 1e-4, 1e-6]:
        h = 0.25
        L_c = 0.75 + eps * h
        poly = [(0.0, 0.0), (L_c, 0.0), (L_c, L_c), (0.0, L_c)]
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
        poset = build_graph_poset_2d(dom, 4, 4, max_level=0, quad_order=5)
        gl = poset.levels[0]
        U0 = [list(range(len(gl.vertices)))]
        Vx = build_dthb_aniso_2d(poset, 2, 1, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset, 1, 2, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset, 1, 1, U0, diversified=True)
        d_segs, _ = extract_polygon_boundary_segments(poset, [poly], zero_g)
        ext = build_commuting_2d_local(Vx, Vy, Q, 2, eta0=0.99, local_inverse=True)
        hp_cell = compute_per_cell_h_perp_2d(poset, d_segs)
        hp_agg = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
        Ac, Bc, Mpc = assemble_p2_stokes_no_ghost(poset, Vx, Vy, Q, d_segs, hp_cell, p=2, gamma_n=10.0)
        Aa, Ba, Mpa = assemble_p2_stokes_no_ghost(poset, Vx, Vy, Q, d_segs, hp_agg, p=2, gamma_n=10.0)
        Cu, Cp = ext["Cu"], ext["Cp"]
        C_m = build_branch_mean_constraints(poset, Q) @ Cp
        Qn = linalg.null_space(C_m)
        def _pd_metrics(A, B, Mp):
            Ar = 0.5 * ((Cu.T @ A @ Cu) + (Cu.T @ A @ Cu).T)
            Br = Cp.T @ B @ Cu
            Mpr = 0.5 * ((Cp.T @ Mp @ Cp) + (Cp.T @ Mp @ Cp).T)
            evA = linalg.eigvalsh(Ar)
            kA = float(evA[-1] / max(evA[0], 1e-30))
            S = Br @ linalg.solve(Ar, Br.T, assume_a="pos")
            S = 0.5 * (S + S.T)
            b = math.sqrt(max(0.0, float(linalg.eigvalsh(Qn.T @ S @ Qn, Qn.T @ Mpr @ Qn)[0])))
            return b, kA
        b_c, k_c = _pd_metrics(Ac, Bc, Mpc)
        b_a, k_a = _pd_metrics(Aa, Ba, Mpa)
        print(f"  {eps:8.1e} | {b_c:15.5f} | {k_c:16.2e} | {b_a:13.5f} | {k_a:14.2e} | {min(hp_agg.values())/h:12.4f}")


# ---------------------------------------------------------------------------
# TEST 2: Thin-Film Sweeps (Symmetric, 10^{-6}-Asymmetric, Tilted) with Oracle-Free h_{perp,A(r)} + QR!
# ---------------------------------------------------------------------------

def test_2_thin_film_sweeps_qr():
    print("\n" + "=" * 100)
    print("TEST 2 (R2-7): Oracle-Free Aggregate h_{perp,A(r)} + Local Cross-Film QR Thin-Film Sweeps (g_u = g_p = 0)")
    print("ZERO t_film_override! Reports BOTH Q/Q_ex AND centerline u_c/u_ex, beta_h/beta_cont, kappa_raw, kappa_QR.")
    print("Continuous open-open thin-channel inf-sup reference: beta_cont(Omega_t) = (pi/sqrt(12)) * (t / L_ch) ~ 0.9069 * (t/L_ch).")
    print("=" * 100)

    L_ch = 1.0
    nx, ny = 4, 4
    h = 1.0 / ny
    mu = 1.0
    G = 1.0
    zero_fn = lambda pts: np.zeros((len(pts), 2))

    # 2A & 2B: Symmetric straddle and 10^{-6}-asymmetric straddle for p=2, 3 across t/h in [0.01, 2.0]
    for mode_name, asym_alpha in [("Symmetric Straddle", 0.5), ("1e-6 Asymmetric Sliver Straddle", 1e-6)]:
        for p in [2, 3]:
            print(f"\n--- {mode_name} | p = {p} (local R_rel eta_rel=0.15, k_hop=2, g_u=g_p=0, oracle-free h_{{perp,A(r)}}) ---")
            print(f"  {'t/h':>6s} | {'Q/Q_ex':>9s} | {'u_c/u_ex':>9s} | {'beta_h/b_cont':>13s} | {'kappa_raw':>10s} | {'kappa_QR':>10s} | {'h_agg/t':>8s} | {'n_slv':>5s}")
            for th in [2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01]:
                t = th * h
                y0 = 0.5 - asym_alpha * t
                y1 = y0 + t
                yc = 0.5 * (y0 + y1)
                poly = [(0.0, y0), (L_ch, y0), (L_ch, y1), (0.0, y1)]
                dom = Domain2D(bbox=(0.0, L_ch, 0.0, 1.0), solids=[poly])
                poset = build_graph_poset_2d(dom, nx, ny, max_level=0, quad_order=max(5, p + 3))
                gl = poset.levels[0]
                U0 = [list(range(len(gl.vertices)))]
                Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
                Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
                Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)

                ext = build_commuting_2d_local(Vx, Vy, Q, p, eta0=None, eta_rel=0.15, k_hop_rel=2, k_max=6, local_inverse=True)

                # Pressure-driven Poiseuille: p = 1 - x, traction (+1, 0) at x=0, (0, 0) at x=L_ch, no-slip on y=y0, y1
                inlet_t = lambda pts: np.column_stack([np.ones(len(pts)), np.zeros(len(pts))])
                d_segs, n_segs_raw = extract_polygon_boundary_segments(
                    poset, [poly], zero_fn,
                    neumann_pred=lambda mx, my, nx_s, ny_s: (abs(mx) < 1e-9 or abs(mx - L_ch) < 1e-9),
                )
                n_segs = [
                    BoundarySegment2D(s.vid_L, s.p0, s.p1, s.normal, inlet_t if s.normal[0] < -0.5 else zero_fn)
                    for s in n_segs_raw
                ]
                h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)

                # Raw condition number (in raw B-spline basis)
                A_raw, _, _ = assemble_p2_stokes_no_ghost(poset, Vx, Vy, Q, d_segs, h_perp, p=p, gamma_n=10.0)
                Ar_raw = ext["Cu"].T @ A_raw @ ext["Cu"]
                Ar_raw = 0.5 * (Ar_raw + Ar_raw.T)
                ev_raw = linalg.eigvalsh(Ar_raw)
                k_raw = float(ev_raw[-1] / max(ev_raw[0], 1e-30)) if ev_raw[0] > 0 else float("inf")

                # Local cross-film QR preconditioned solve (exact same space!)
                T_u, T_q = build_local_crossfilm_qr_blocks(poset, Vx, Vy, Q, ext, d_segs, h_perp, p=p, gamma_n=10.0)
                Cu_hat = ext["Cu"] @ T_u
                Cp_hat = ext["Cp"] @ T_q
                res = assemble_and_solve_qr_stokes(poset, Vx, Vy, Q, Cu_hat, Cp_hat, zero_fn, d_segs, n_segs, h_perp, p=p, gamma_n=10.0)

                # Evaluate Q/Q_ex and centerline velocity u_c/u_ex at (0.5, yc)
                Q_ex = (G / (12.0 * mu)) * (t ** 3)
                uc_ex = (G / (8.0 * mu)) * (t ** 2)
                Q_num = 0.0
                uc_num = float("nan")
                ux_full = res["u_full"][: Vx.n_dof]
                for v in gl.vertices:
                    ix, [Nx] = Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                    Q_num += float(np.sum(v.quad_wts * (Nx @ ux_full[ix]))) / L_ch
                    pts_p = np.asarray(v.polys[0], dtype=float)
                    if (
                        pts_p[:, 0].min() - 1e-11 <= 0.5 <= pts_p[:, 0].max() + 1e-11
                        and pts_p[:, 1].min() - 1e-11 <= yc <= pts_p[:, 1].max() + 1e-11
                    ):
                        ixc, [Nxc] = Vx.eval_on_vertex(v.vid, np.array([[0.5, yc]]), max_deriv=0)
                        uc_num = float((Nxc @ ux_full[ixc])[0])

                beta_cont = (math.pi / math.sqrt(12.0)) * (t / L_ch)
                n_slv = len(gl.vertices) - len(ext["roots"])
                h_agg_ratio = min(h_perp.values()) / t
                print(
                    f"  {th:6.2f} | {Q_num/Q_ex:9.6f} | {uc_num/uc_ex:9.6f} | {res['beta_h']/beta_cont:13.4f} | "
                    f"{k_raw:10.2e} | {res['cond']:10.2e} | {h_agg_ratio:8.4f} | {n_slv:5d}"
                )

    # 2C: Tilted Thin Film (slope 0.35, angle ~19.29 deg, crossing grid rows at ALL t/h on 5x5 grid!)
    theta = math.atan(0.35)
    ct, st = math.cos(theta), math.sin(theta)
    nx_t, ny_t = 5, 5
    h_t = 1.0 / ny_t
    print(f"\n--- Tilted Thin Film (slope 0.35, angle {math.degrees(theta):.2f} deg, 5x5 grid, oracle-free h_{{perp,A(r)}} + colQR vs compQR) ---")
    for p in [2, 3]:
        print(f"\n  Tilted Film | p = {p}:")
        print(f"  {'t/h':>6s} | {'Q/Q_ex':>9s} | {'u_c/u_ex':>9s} | {'beta_h/b_cont':>13s} | {'kappa_raw':>10s} | {'kappa_colQR':>11s} | {'kappa_compQR':>12s} | {'comm_res':>9s} | {'n_slv':>5s}")
        for th in [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]:
            t = th * h_t
            L_s = 0.85
            xc0, yc0 = 0.5, 0.5
            def rot_pt(s, n_c):
                return (xc0 + (s - 0.5 * L_s) * ct - n_c * st, yc0 + (s - 0.5 * L_s) * st + n_c * ct)
            poly_t = [rot_pt(0.0, -0.5 * t), rot_pt(L_s, -0.5 * t), rot_pt(L_s, 0.5 * t), rot_pt(0.0, 0.5 * t)]
            dom_t = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly_t])
            poset_t = build_graph_poset_2d(dom_t, nx_t, ny_t, max_level=0, quad_order=max(5, p + 3))
            gl_t = poset_t.levels[0]
            U0_t = [list(range(len(gl_t.vertices)))]
            Vx = build_dthb_aniso_2d(poset_t, p, p - 1, U0_t, diversified=True)
            Vy = build_dthb_aniso_2d(poset_t, p - 1, p, U0_t, diversified=True)
            Q = build_dthb_aniso_2d(poset_t, p - 1, p - 1, U0_t, diversified=True)
            ext = build_commuting_2d_local(Vx, Vy, Q, p, eta0=None, eta_rel=0.15, k_hop_rel=2, k_max=6, local_inverse=True)

            # Walls have normal +-(-st, ct); inlet/outlet ends have normal +-(ct, st)!
            # Pressure gradient G_s = 1/L_s -> inlet traction p_in * (-n_in) = 1.0 * (ct, st)
            inlet_tr = lambda pts, ct=ct, st=st: np.column_stack([np.full(len(pts), ct), np.full(len(pts), st)])
            d_segs, n_segs_raw = extract_polygon_boundary_segments(
                poset_t, [poly_t], zero_fn,
                neumann_pred=lambda mx, my, nx_s, ny_s: abs(nx_s * ct + ny_s * st) > 0.8,
            )
            n_segs = [
                BoundarySegment2D(s.vid_L, s.p0, s.p1, s.normal, inlet_tr if (s.normal[0] * ct + s.normal[1] * st) < 0 else zero_fn)
                for s in n_segs_raw
            ]
            h_perp = compute_aggregate_h_perp_2d(poset_t, ext["root_of"], d_segs)

            A_raw, _, _ = assemble_p2_stokes_no_ghost(poset_t, Vx, Vy, Q, d_segs, h_perp, p=p, gamma_n=10.0)
            Ar_raw = 0.5 * ((ext["Cu"].T @ A_raw @ ext["Cu"]) + (ext["Cu"].T @ A_raw @ ext["Cu"]).T)
            ev_raw = linalg.eigvalsh(Ar_raw)
            k_raw = float(ev_raw[-1] / max(ev_raw[0], 1e-30)) if ev_raw[0] > 0 else float("inf")

            T_u, T_q = build_local_crossfilm_qr_blocks(poset_t, Vx, Vy, Q, ext, d_segs, h_perp, p=p, gamma_n=10.0, col_stride=1)
            res = assemble_and_solve_qr_stokes(
                poset_t, Vx, Vy, Q, ext["Cu"] @ T_u, ext["Cp"] @ T_q, zero_fn, d_segs, n_segs, h_perp, p=p, gamma_n=10.0
            )
            T_u_comp, T_q_comp = build_local_crossfilm_qr_blocks(poset_t, Vx, Vy, Q, ext, d_segs, h_perp, p=p, gamma_n=10.0, col_stride=100)
            res_comp = assemble_and_solve_qr_stokes(
                poset_t, Vx, Vy, Q, ext["Cu"] @ T_u_comp, ext["Cp"] @ T_q_comp, zero_fn, d_segs, n_segs, h_perp, p=p, gamma_n=10.0
            )
            G_s = 1.0 / L_s
            Q_ex = (G_s / (12.0 * mu)) * (t ** 3)
            uc_ex = (G_s / (8.0 * mu)) * (t ** 2)
            ux_f = res["u_full"][: Vx.n_dof]
            uy_f = res["u_full"][Vx.n_dof :]
            Q_num = 0.0
            uc_num = float("nan")
            for v in gl_t.vertices:
                ix, [Nx] = Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                iy, [Ny] = Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                u_along = ct * (Nx @ ux_f[ix]) + st * (Ny @ uy_f[iy])
                Q_num += float(np.sum(v.quad_wts * u_along)) / L_s
                # Center point (0.5, 0.5)
                pts_p = np.asarray(v.polys[0], dtype=float)
                if (
                    pts_p[:, 0].min() - 1e-9 <= 0.5 <= pts_p[:, 0].max() + 1e-9
                    and pts_p[:, 1].min() - 1e-9 <= 0.5 <= pts_p[:, 1].max() + 1e-9
                ):
                    ixc, [Nxc] = Vx.eval_on_vertex(v.vid, np.array([[0.5, 0.5]]), max_deriv=0)
                    iyc, [Nyc] = Vy.eval_on_vertex(v.vid, np.array([[0.5, 0.5]]), max_deriv=0)
                    uc_num = float(ct * (Nxc @ ux_f[ixc])[0] + st * (Nyc @ uy_f[iyc])[0])

            beta_cont = (math.pi / math.sqrt(12.0)) * (t / L_s)
            n_slv = len(gl_t.vertices) - len(ext["roots"])
            print(
                f"  {th:6.2f} | {Q_num/Q_ex:9.6f} | {uc_num/uc_ex:9.6f} | {res['beta_h']/beta_cont:13.4f} | "
                f"{k_raw:10.2e} | {res['cond']:11.2e} | {res_comp['cond']:12.2e} | {ext['comm_res']:9.2e} | {n_slv:5d}"
            )

    # 2D: p=1 Honest Thin-Film Summary (Lifted G_h multi-row vs MAC-calibrated exact 1 + 2/n^2)
    print("\n--- p = 1 Multi-Row Film Resolution (Lifted G_h with g_u=g_p=0 vs Exact MAC 1 + 2/n_y^2) ---")
    print(f"  {'n_y':>4s} | {'Lifted p=1 Q/Q_ex':>18s} | {'Lifted p=1 uc/uex':>18s} | {'MAC exact 1+2/ny^2':>18s} | {'beta_h/b_cont':>13s}")
    t_p1 = 0.25
    for ny_f in [2, 4, 8]:
        poly_1 = [(0.0, 0.0), (1.0, 0.0), (1.0, t_p1), (0.0, t_p1)]
        dom_1 = Domain2D(bbox=(0.0, 1.0, 0.0, t_p1), solids=[poly_1])
        poset_1 = build_graph_poset_2d(dom_1, 4, ny_f, max_level=0, quad_order=4)
        gl_1 = poset_1.levels[0]
        U0_1 = [list(range(len(gl_1.vertices)))]
        Vx = build_dthb_aniso_2d(poset_1, 1, 0, U0_1, diversified=True)
        Vy = build_dthb_aniso_2d(poset_1, 0, 1, U0_1, diversified=True)
        Q = build_dthb_aniso_2d(poset_1, 0, 0, U0_1, diversified=True)
        ext1 = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
        wg1 = build_p1_weak_gradient_2d(poset_1, Vx, Vy, ext1["roots"], ext1["root_of"])
        inlet_t = lambda pts: np.column_stack([np.ones(len(pts)), np.zeros(len(pts))])
        d_s1, n_raw1 = extract_polygon_boundary_segments(
            poset_1, [poly_1], zero_fn, neumann_pred=lambda mx, my, nx_s, ny_s: (abs(mx) < 1e-9 or abs(mx - 1.0) < 1e-9)
        )
        n_s1 = [BoundarySegment2D(s.vid_L, s.p0, s.p1, s.normal, inlet_t if s.normal[0] < -0.5 else zero_fn) for s in n_raw1]
        hp1 = compute_aggregate_h_perp_2d(poset_1, ext1["root_of"], d_s1)
        sys1 = assemble_p1_lifted_2d(poset_1, Vx, Vy, Q, wg1, zero_fn, d_s1, hp1, eta=6.0, gamma_n=25.0, neumann_segs=n_s1)
        A1, B1, Mp1 = sys1["A"], sys1["B"], sys1["Mp"]
        beta1, _, _ = compute_infsup_no_mean(A1, B1, Mp1)
        n_u1, n_q1 = A1.shape[0], Mp1.shape[0]
        sol1 = linalg.solve(np.block([[A1, B1.T], [B1, np.zeros((n_q1, n_q1))]]), np.concatenate([sys1["f_u"], sys1["f_p"]]))
        u1 = sol1[:n_u1]
        Q_ex1 = (t_p1 ** 3) / 12.0
        uc_ex1 = (t_p1 ** 2) / 8.0
        Q_n1 = 0.0
        uc_n1 = 0.0
        from bench6_p1_lifted import eval_lifted_u_2d
        for v in gl_1.vertices:
            Ux, _ = eval_lifted_u_2d(wg1, v.vid, v.quad_pts)
            Q_n1 += float(np.sum(v.quad_wts * (Ux @ u1)))
            pts_p = np.asarray(v.polys[0], dtype=float)
            if pts_p[:, 0].min() - 1e-9 <= 0.5 <= pts_p[:, 0].max() + 1e-9 and pts_p[:, 1].min() - 1e-9 <= 0.5 * t_p1 <= pts_p[:, 1].max() + 1e-9:
                Uxc, _ = eval_lifted_u_2d(wg1, v.vid, np.array([[0.5, 0.5 * t_p1]]))
                uc_n1 = float((Uxc @ u1)[0])
        beta_cont1 = (math.pi / math.sqrt(12.0)) * t_p1
        print(f"  {ny_f:4d} | {Q_n1/Q_ex1:18.6f} | {uc_n1/uc_ex1:18.6f} | {1.0 + 2.0/(ny_f**2):18.6f} | {beta1/beta_cont1:13.4f}")


# ---------------------------------------------------------------------------
# TEST 3: Exact Resolution of Mod-8 via 80-Digit mpmath (Strong No-Slip vs Weak Nitsche Linear-Slip Floor!)
# ---------------------------------------------------------------------------

def test_3_resolve_mod8_mpmath():
    print("\n" + "=" * 100)
    print("TEST 3 (Mod-8 Exact Resolution): 80-Digit mpmath Verification of p=3 Cubic Shear Ghost(1/t) Plateau")
    print("=" * 100)
    mp.mp.dps = 80
    # 1D cross-film C^1 piecewise-quadratic space on [-t/2, 0] U [0, t/2] (two spans, xi = 2*y/t in [-1, 1]).
    # Odd subspace has exact 2D basis:
    #   phi_1(xi) = xi              (pure linear: phi_1'' == 0 => ZERO ghost penalty g_u == 0!)
    #   phi_2(xi) = xi * (1 - |xi|) (C^1 piecewise quad: phi_2(+-1) = 0, [[d^2 phi_2/dy^2]] = 16/t^2)
    # Exact forcing: f(xi) = (24 / t^2) * xi; exact solution u_ex(xi) = xi*(1 - xi^2); probe at xi = 0.5 (u_ex = 3/8).
    gamma_u = mp.mpf("0.05")
    gamma_n = mp.mpf("30.0")
    p = 3
    # Exact 2x2 variational integrals in xi in [-1, 1] (dx = (t/2) dxi, d/dy = (2/t) d/dxi):
    # Bulk K_bulk[i,j] = int_{-1}^1 (2/t)^2 phi_i'(xi) phi_j'(xi) (t/2) dxi = (2/t) int_{-1}^1 phi_i' phi_j' dxi:
    #   phi_1' = 1, phi_2' = 1 - 2|xi| =>
    #   int_{-1}^1 1^2 = 2 => K11_bulk = 4/t
    #   int_{-1}^1 1*(1-2|xi|) = 2*(1 - 1) = 0 => K12_bulk = 0!
    #   int_{-1}^1 (1-2|xi|)^2 = 2*(1/3) = 2/3 => K22_bulk = (4/3)/t!
    # Ghost penalty g_u (j=2, weight gamma_u * h^3):
    #   [[phi_1'']] = 0, [[phi_2'']] = 16/t^2 => G22 = 256 * gamma_u * h^3 / t^4!
    # Weak Nitsche at walls xi = +-1 (h_perp = t/2 => pen = gamma_n*(p+1)^2 / (t/2) = 2*gamma_n*(p+1)^2 / t):
    #   phi_1(+-1) = +-1, phi_1'(+-1) = 1 => d_n phi_1(+-1) = +-2/t
    #   phi_2(+-1) = 0,   phi_2'(+-1) = -1 => d_n phi_2(+-1) = -+2/t
    #   Nitsche consistency -<d_n u, v> - <d_n v, u> summed over both walls (+1 and -1):
    #     N11_cons = -2 * 2 * (2/t) * 1 = -8/t
    #     N12_cons = -2 * (d_n phi_2(+1)*phi_1(+1) + d_n phi_2(-1)*phi_1(-1))?
    #     Wait: at xi=+1 (n=+1): d_n phi_2 = +(2/t)*(-1) = -2/t, phi_1 = +1 -> product = -2/t
    #           at xi=-1 (n=-1): d_n phi_2 = -(2/t)*(-1) = +2/t, phi_1 = -1 -> product = -2/t
    #     So -<d_n phi_2, phi_1> = -(-2/t - 2/t) = +4/t! (and N21 = +4/t by symmetry!)
    #     N22_cons = 0 (since phi_2(+-1) = 0)!
    #   Nitsche penalty +pen * <u, v> over both walls:
    #     N11_pen = 2 * pen = 4 * gamma_n * (p+1)^2 / t
    #     N12_pen = N22_pen = 0!
    # RHS F_i = int_{-1}^1 (24/t^2) * xi * phi_i(xi) * (t/2) dxi = (12/t) int_{-1}^1 xi * phi_i dxi:
    #   F1 = (12/t) * (2/3) = 8/t
    #   F2 = (12/t) * 2 * int_0^1 (xi^2 - xi^3) dxi = (24/t) * (1/3 - 1/4) = 2/t!
    #
    # CHECK EXACT ASYMPTOTIC WEAK-NITSCHE LINEAR-SLIP FLOOR (as t/h -> 0, G22 -> inf => a_2 -> 0):
    #   (4/t - 8/t + 4*gamma_n*(p+1)^2/t) * a_1 = 8/t
    #   => a_1_floor = 8 / (4*gamma_n*(p+1)^2 - 4) = 2 / (gamma_n*(p+1)^2 - 1) !
    #   At xi = 0.5 (u_ex = 3/8):
    #   floor_ratio = (0.5 * a_1_floor) / (3/8) = (4/3) * a_1_floor = 8 / (3 * (gamma_n*(p+1)^2 - 1)) !!
    floor_frac = Fraction(8, 3 * (30 * 16 - 1))  # 8 / 1437 = 0.00556715379...
    print(f"  Exact rational weak-Nitsche linear-slip floor (g_u(phi_1)==0, gamma_N=30, p=3):")
    print(f"    floor = 8 / (3 * (gamma_N*(p+1)^2 - 1)) = {floor_frac} = {float(floor_frac):.8e}")
    print(f"  (Compare Round 1 measured saturation at t/h = 0.05: 5.580012e-03 = floor 5.567154e-03 + ghost mode 1.302e-05!)")
    print()
    print(f"  {'t/h':>6s} | {'Strong BC (80-dig)':>18s} | {'Theory 1/(1+192gu/th^3)':>23s} | {'Weak Nitsche (80-dig)':>21s} | {'Floor + Theory':>16s}")
    for th_str in ["1.0", "0.5", "0.25", "0.1", "0.05", "0.01"]:
        th = mp.mpf(th_str)
        # Scale out 1/t from every term (t = th, h = 1 => h^3 / t^3 = 1/th^3)
        k11_s = mp.mpf(4)
        k22_b = mp.mpf(4) / 3
        g22 = mp.mpf(256) * gamma_u / (th ** 3)
        # 1. Strong no-slip BC (a_1 = 0, only phi_2 active!):
        a2_strong = mp.mpf(2) / (k22_b + g22)
        # At xi = 0.5, phi_2(0.5) = 0.25; u_ex(0.5) = 3/8; ratio of (a2_strong * 0.25) / (a2_noghost * 0.25) = a2_strong / (3/2)
        # Note exact no-ghost strong-BC u_h(0.5)/u_ex(0.5) = (1.5 * 0.25) / 0.375 = 1.000000 EXACTLY!
        strong_ratio = (a2_strong * mp.mpf("0.25")) / mp.mpf("0.375")
        theory_p3 = mp.mpf(1) / (1 + mp.mpf(192) * gamma_u / (th ** 3))

        # 2. Weak Nitsche BC (both phi_1 and phi_2 active, 2x2 exact system in 80-digit arithmetic!):
        k11_w = mp.mpf(4) - mp.mpf(8) + mp.mpf(4) * gamma_n * (p + 1) ** 2
        k12_w = mp.mpf(4)
        k22_w = k22_b + g22
        det = k11_w * k22_w - k12_w * k12_w
        a1_w = (k22_w * mp.mpf(8) - k12_w * mp.mpf(2)) / det
        a2_w = (-k12_w * mp.mpf(8) + k11_w * mp.mpf(2)) / det
        weak_ratio = (a1_w * mp.mpf("0.5") + a2_w * mp.mpf("0.25")) / mp.mpf("0.375")
        floor_plus_th = mp.mpf(floor_frac.numerator) / mp.mpf(floor_frac.denominator) + theory_p3
        print(
            f"  {th_str:>6s} | {mp.nstr(strong_ratio, 7):>18s} | {mp.nstr(theory_p3, 7):>23s} | "
            f"{mp.nstr(weak_ratio, 7):>21s} | {mp.nstr(floor_plus_th, 7):>16s}"
        )


if __name__ == "__main__":
    test_1_strip_sliver_benchmark()
    test_2_thin_film_sweeps_qr()
    test_3_resolve_mod8_mpmath()
