"""Round 2 Experiment 2 (R2-1 & R2-2): Pressure Convergence Diagnosis & Exact Incompressibility.

Fixes the exp3 Dirichlet-segment detector bug (exact point-on-polygon detection).
Runs h-refinement on BOTH 2D Circle (64-gon) and 2D L-shape for p = 2, 3 and nx in {12, 24, 48, 96}
using sparse solvers and gamma_N in {2, 5, 10, 35}, comparing:
  (a) Paper 2 ghost (g_u + g_p),
  (b) Naive Marsden AgFEM (g_u = g_p = 0, eta0 = 0.99),
  (c) Symmetric Nitsche commuting AgFEM (strictly local D_SS^{loc} 'dag', g_u = g_p = 0):
      - (c1) cell-h Nitsche, eta0 = 0.99 (all Gamma_D-cut cells slaved),
      - (c2) aggregate-h Nitsche, eta0 = 0.99,
      - (c3) cell-h Nitsche, eta0 = 0.50 and eta0 = 0.25 (fat Gamma_D-cut cells as roots),
      - (c4) hybrid: commuting velocity Cu (eta0 = 0.99) + full collar pressure DOFs + collar g_p,
      - (c5) diagnostic: full velocity + collar g_u with extended pressure Cp (isolates velocity slaving!),
  (d) Non-symmetric Nitsche commuting AgFEM (b_h in momentum, b_0 in continuity, g_u = g_p = 0)
      at eta0 = 0.99 and eta0 = 0.25, verifying ||div u_h||_{L^2} <= 1e-12!

Reports u_L2, u_H1, p_L2 (each split into total, roots, collar), convergence rates, and ||div u_h||_L2.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, spsolve

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
sys.path.insert(0, str(_SCRIPTS))

from sim.exact_graph import Domain2D, _gauss_1d, build_graph_poset_2d
from sim.p2_complex import build_dthb_aniso_2d
from sim.p2_mixed import (
    DiversifiedMixedPair2D,
    _vertex_h,
    assemble_mixed_ghost_matrices,
    connected_vertex_components,
)
from commuting_core import (
    build_commuting_2d_v2,
    compute_aggregate_h_perp_2d,
    evaluate_errors_split_2d,
    extract_polygon_boundary_segs,
)


# Smooth manufactured divergence-free Stokes solution:
# u = (sin(pi x) cos(pi y), -cos(pi x) sin(pi y)), p = cos(pi x) cos(pi y)
PI = np.pi


def u_ex(pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return np.column_stack([np.sin(PI * x) * np.cos(PI * y), -np.cos(PI * x) * np.sin(PI * y)])


def grad_u_ex(pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return np.column_stack([
        PI * np.cos(PI * x) * np.cos(PI * y),
        -PI * np.sin(PI * x) * np.sin(PI * y),
        PI * np.sin(PI * x) * np.sin(PI * y),
        -PI * np.cos(PI * x) * np.cos(PI * y),
    ])


def p_ex(pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return np.cos(PI * x) * np.cos(PI * y)


def body_fn(pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return np.column_stack([
        (2.0 * PI ** 2 - PI) * np.sin(PI * x) * np.cos(PI * y),
        (-2.0 * PI ** 2 - PI) * np.cos(PI * x) * np.sin(PI * y),
    ])


def assemble_split_stokes_components(
    pair: DiversifiedMixedPair2D,
    dirichlet_segs,
    root_of_99: Dict[int, int],
    mu: float = 1.0,
) -> Dict[str, object]:
    """Assemble bulk, Nitsche consistency, unit-gamma_N cell-h penalty, unit-gamma_N agg-h penalty,
    B0, and Bn once per mesh so sweeping gamma_N is instant.
    """
    gl = pair.poset.levels[-1]
    nvx, nu, nq = pair.nvx, pair.nu, pair.nq
    h_cell = min(gl.hx, gl.hy)

    # Exact Eq. (agg_hperp) aggregate thickness h_{perp, A(r)} for eta0=0.99
    hp_agg_map = compute_aggregate_h_perp_2d(pair.poset, root_of_99, dirichlet_segs)

    ab_r, ab_c, ab_v = [], [], []
    ap_cell_r, ap_cell_c, ap_cell_v = [], [], []
    ap_agg_r, ap_agg_c, ap_agg_v = [], [], []
    b0_r, b0_c, b0_v = [], [], []
    bn_r, bn_c, bn_v = [], [], []

    f_u_base = np.zeros(nu, dtype=float)
    f_u_pcell = np.zeros(nu, dtype=float)
    f_u_pagg = np.zeros(nu, dtype=float)
    f_p_h = np.zeros(nq, dtype=float)

    for v in gl.vertices:
        ix, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iq, [Nq] = pair.Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        w = v.quad_wts
        bf = body_fn(v.quad_pts)
        if len(ix):
            Kxx = mu * ((Nxx.T * w) @ Nxx + (Nxy.T * w) @ Nxy)
            I, J = np.meshgrid(ix, ix, indexing="ij")
            ab_r.append(I.ravel()); ab_c.append(J.ravel()); ab_v.append(Kxx.ravel())
            f_u_base[ix] += Nx.T @ (w * bf[:, 0])
            if len(iq):
                Bqx = -((Nq.T * w) @ Nxx)
                I, J = np.meshgrid(iq, ix, indexing="ij")
                b0_r.append(I.ravel()); b0_c.append(J.ravel()); b0_v.append(Bqx.ravel())
        if len(iy):
            Kyy = mu * ((Nyx.T * w) @ Nyx + (Nyy.T * w) @ Nyy)
            gy = nvx + iy
            I, J = np.meshgrid(gy, gy, indexing="ij")
            ab_r.append(I.ravel()); ab_c.append(J.ravel()); ab_v.append(Kyy.ravel())
            f_u_base[gy] += Ny.T @ (w * bf[:, 1])
            if len(iq):
                Bqy = -((Nq.T * w) @ Nyy)
                I, J = np.meshgrid(iq, gy, indexing="ij")
                b0_r.append(I.ravel()); b0_c.append(J.ravel()); b0_v.append(Bqy.ravel())

    gp1, gw1 = _gauss_1d(pair.p + 3)
    p1_sq = float((pair.p + 1) ** 2)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0; x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
        wts = gw1 * L
        ix, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iq, [Nq] = pair.Q.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        gval = seg.g_fn(pts)
        h_agg = hp_agg_map[seg.vid_L]

        if len(ix):
            dNx = nx * Nxx + ny * Nxy
            Asym = -mu * ((Nx.T * wts) @ dNx + (dNx.T * wts) @ Nx)
            Mnn = (Nx.T * wts) @ Nx
            I, J = np.meshgrid(ix, ix, indexing="ij")
            ir, jr = I.ravel(), J.ravel()
            ab_r.append(ir); ab_c.append(jr); ab_v.append(Asym.ravel())
            ap_cell_r.append(ir); ap_cell_c.append(jr); ap_cell_v.append(((mu * p1_sq / h_cell) * Mnn).ravel())
            ap_agg_r.append(ir); ap_agg_c.append(jr); ap_agg_v.append(((mu * p1_sq / h_agg) * Mnn).ravel())
            f_u_base[ix] += -mu * (dNx.T @ (wts * gval[:, 0]))
            f_u_pcell[ix] += (mu * p1_sq / h_cell) * (Nx.T @ (wts * gval[:, 0]))
            f_u_pagg[ix] += (mu * p1_sq / h_agg) * (Nx.T @ (wts * gval[:, 0]))
            if len(iq):
                Bxn = (Nq.T * wts) @ (nx * Nx)
                Iq, Jq = np.meshgrid(iq, ix, indexing="ij")
                bn_r.append(Iq.ravel()); bn_c.append(Jq.ravel()); bn_v.append(Bxn.ravel())
                f_p_h[iq] += Nq.T @ (wts * nx * gval[:, 0])
        if len(iy):
            dNy = nx * Nyx + ny * Nyy
            Asym = -mu * ((Ny.T * wts) @ dNy + (dNy.T * wts) @ Ny)
            Mnn = (Ny.T * wts) @ Ny
            gy = nvx + iy
            I, J = np.meshgrid(gy, gy, indexing="ij")
            ir, jr = I.ravel(), J.ravel()
            ab_r.append(ir); ab_c.append(jr); ab_v.append(Asym.ravel())
            ap_cell_r.append(ir); ap_cell_c.append(jr); ap_cell_v.append(((mu * p1_sq / h_cell) * Mnn).ravel())
            ap_agg_r.append(ir); ap_agg_c.append(jr); ap_agg_v.append(((mu * p1_sq / h_agg) * Mnn).ravel())
            f_u_base[gy] += -mu * (dNy.T @ (wts * gval[:, 1]))
            f_u_pcell[gy] += (mu * p1_sq / h_cell) * (Ny.T @ (wts * gval[:, 1]))
            f_u_pagg[gy] += (mu * p1_sq / h_agg) * (Ny.T @ (wts * gval[:, 1]))
            if len(iq):
                Byn = (Nq.T * wts) @ (ny * Ny)
                Iq, Jq = np.meshgrid(iq, gy, indexing="ij")
                bn_r.append(Iq.ravel()); bn_c.append(Jq.ravel()); bn_v.append(Byn.ravel())
                f_p_h[iq] += Nq.T @ (wts * ny * gval[:, 1])

    A_base = sparse.csc_matrix((np.concatenate(ab_v), (np.concatenate(ab_r), np.concatenate(ab_c))), shape=(nu, nu))
    A_pcell = sparse.csc_matrix((np.concatenate(ap_cell_v), (np.concatenate(ap_cell_r), np.concatenate(ap_cell_c))), shape=(nu, nu))
    A_pagg = sparse.csc_matrix((np.concatenate(ap_agg_v), (np.concatenate(ap_agg_r), np.concatenate(ap_agg_c))), shape=(nu, nu))
    B0 = sparse.csc_matrix((np.concatenate(b0_v), (np.concatenate(b0_r), np.concatenate(b0_c))), shape=(nq, nu))
    Bn = sparse.csc_matrix((np.concatenate(bn_v), (np.concatenate(bn_r), np.concatenate(bn_c))), shape=(nq, nu))
    Bh = (B0 + Bn).tocsc()

    comps = connected_vertex_components(pair.poset)
    c_rows = []
    for comp in comps:
        cv = np.zeros(nq, dtype=float)
        for vid in comp:
            v = gl.vertices[vid]
            iq, [Nq] = pair.Q.eval_on_vertex(vid, v.quad_pts, max_deriv=0)
            if len(iq):
                cv[iq] += v.quad_wts @ Nq
        c_rows.append(cv)
    C_mean = sparse.csc_matrix(np.vstack(c_rows))

    return {
        "A_base": A_base, "A_pcell": A_pcell, "A_pagg": A_pagg,
        "B0": B0, "Bh": Bh, "f_u_base": f_u_base, "f_u_pcell": f_u_pcell,
        "f_u_pagg": f_u_pagg, "f_p_h": f_p_h, "C_mean": C_mean,
    }


def precompute_eval_cache(pair: DiversifiedMixedPair2D, roots_eval: set):
    """Cache vertex basis evaluations and exact solutions ONCE per mesh (10x speedup on nx=48, 96)."""
    gl = pair.poset.levels[-1]
    cache = []
    area_tot = 0.0
    for v in gl.vertices:
        pts = v.quad_pts
        w = v.quad_wts
        ix, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, pts, max_deriv=1)
        iq, [Nq] = pair.Q.eval_on_vertex(v.vid, pts, max_deriv=0)
        ue = u_ex(pts)
        ge = grad_u_ex(pts)
        pe = p_ex(pts)
        u2e = float(np.sum(w * (ue[:, 0] ** 2 + ue[:, 1] ** 2)))
        g2e = float(np.sum(w * (ge[:, 0] ** 2 + ge[:, 1] ** 2 + ge[:, 2] ** 2 + ge[:, 3] ** 2)))
        p2e = float(np.sum(w * (pe ** 2)))
        area_tot += float(v.area)
        cache.append((v.vid in roots_eval, w, ix, Nx, Nxx, Nxy, iy, Ny, Nyx, Nyy, iq, Nq, ue, ge, pe, u2e, g2e, p2e))
    return cache, area_tot


def evaluate_errors_cached(
    pair: DiversifiedMixedPair2D,
    u_full: np.ndarray,
    p_full: np.ndarray,
    eval_cache,
    area_tot: float,
) -> Dict[str, float]:
    ux = u_full[: pair.nvx]
    uy = u_full[pair.nvx :]
    p_diff_int = 0.0
    for is_r, w, ix, Nx, Nxx, Nxy, iy, Ny, Nyx, Nyy, iq, Nq, ue, ge, pe, u2e, g2e, p2e in eval_cache:
        ph = Nq @ p_full[iq] if len(iq) else np.zeros_like(pe)
        p_diff_int += float(np.sum(w * (ph - pe)))
    p_shift = p_diff_int / max(area_tot, 1e-30)

    acc = {k: 0.0 for k in ["u2_r", "u2_c", "u2_ex_r", "u2_ex_c", "g2_r", "g2_c", "g2_ex_r", "g2_ex_c", "p2_r", "p2_c", "p2_ex_r", "p2_ex_c", "div2"]}
    for is_r, w, ix, Nx, Nxx, Nxy, iy, Ny, Nyx, Nyy, iq, Nq, ue, ge, pe, u2e, g2e, p2e in eval_cache:
        uhx = Nx @ ux[ix] if len(ix) else np.zeros_like(pe)
        uhy = Ny @ uy[iy] if len(iy) else np.zeros_like(pe)
        uxx = Nxx @ ux[ix] if len(ix) else np.zeros_like(pe)
        uxy = Nxy @ ux[ix] if len(ix) else np.zeros_like(pe)
        uyx = Nyx @ uy[iy] if len(iy) else np.zeros_like(pe)
        uyy = Nyy @ uy[iy] if len(iy) else np.zeros_like(pe)
        ph = (Nq @ p_full[iq] if len(iq) else np.zeros_like(pe)) - p_shift
        tag = "r" if is_r else "c"
        acc[f"u2_{tag}"] += float(np.sum(w * ((uhx - ue[:, 0]) ** 2 + (uhy - ue[:, 1]) ** 2)))
        acc[f"u2_ex_{tag}"] += u2e
        acc[f"g2_{tag}"] += float(np.sum(w * ((uxx - ge[:, 0]) ** 2 + (uxy - ge[:, 1]) ** 2 + (uyx - ge[:, 2]) ** 2 + (uyy - ge[:, 3]) ** 2)))
        acc[f"g2_ex_{tag}"] += g2e
        acc[f"p2_{tag}"] += float(np.sum(w * ((ph - pe) ** 2)))
        acc[f"p2_ex_{tag}"] += p2e
        acc["div2"] += float(np.sum(w * ((uxx + uyy) ** 2)))

    def ratio(num, den):
        return math.sqrt(num / max(den, 1e-30)) if den > 1e-30 else 0.0

    return {
        "u_l2": ratio(acc["u2_r"] + acc["u2_c"], acc["u2_ex_r"] + acc["u2_ex_c"]),
        "u_l2_r": ratio(acc["u2_r"], acc["u2_ex_r"]),
        "u_l2_c": ratio(acc["u2_c"], acc["u2_ex_c"]),
        "u_h1": ratio(acc["g2_r"] + acc["g2_c"], acc["g2_ex_r"] + acc["g2_ex_c"]),
        "u_h1_r": ratio(acc["g2_r"], acc["g2_ex_r"]),
        "u_h1_c": ratio(acc["g2_c"], acc["g2_ex_c"]),
        "p_l2": ratio(acc["p2_r"] + acc["p2_c"], acc["p2_ex_r"] + acc["p2_ex_c"]),
        "p_l2_r": ratio(acc["p2_r"], acc["p2_ex_r"]),
        "p_l2_c": ratio(acc["p2_c"], acc["p2_ex_c"]),
        "div_l2": math.sqrt(acc["div2"]),
    }


def solve_stokes_variant(
    pair: DiversifiedMixedPair2D,
    comp: Dict[str, object],
    gamma_n: float,
    eval_cache,
    area_tot: float,
    Cu: Optional[sparse.csc_matrix] = None,
    Cp: Optional[sparse.csc_matrix] = None,
    Gu: Optional[sparse.csc_matrix] = None,
    Gp: Optional[sparse.csc_matrix] = None,
    use_agg_h: bool = False,
    nonsymmetric: bool = False,
) -> Dict[str, float]:
    """Solve projected or full Stokes system (symmetric or non-symmetric) using sparse LU."""
    A = comp["A_base"] + gamma_n * (comp["A_pagg"] if use_agg_h else comp["A_pcell"])
    f_u = comp["f_u_base"] + gamma_n * (comp["f_u_pagg"] if use_agg_h else comp["f_u_pcell"])
    if Gu is not None:
        A = A + Gu
    B_mom = comp["Bh"]
    B_con = comp["B0"] if nonsymmetric else comp["Bh"]
    f_p = np.zeros(pair.nq, dtype=float) if nonsymmetric else comp["f_p_h"]
    C_m = comp["C_mean"]

    if Cu is not None:
        Ar = (Cu.T @ A @ Cu).tocsc()
        B_mom_r = (B_mom @ Cu)
        B_con_r = (B_con @ Cu)
        f_ur = Cu.T @ f_u
    else:
        Ar = A.tocsc()
        B_mom_r = B_mom
        B_con_r = B_con
        f_ur = f_u

    if Cp is not None:
        B_mom_r = (Cp.T @ B_mom_r).tocsc()
        B_con_r = (Cp.T @ B_con_r).tocsc()
        f_pr = Cp.T @ f_p
        Cr = (C_m @ Cp).tocsc()
        Gpr = (Cp.T @ Gp @ Cp).tocsc() if Gp is not None else None
    else:
        B_mom_r = B_mom_r.tocsc()
        B_con_r = B_con_r.tocsc()
        f_pr = f_p
        Cr = C_m.tocsc()
        Gpr = Gp.tocsc() if Gp is not None else None

    nu_r = Ar.shape[0]
    nq_r = B_con_r.shape[0]
    # Sparse 1-entry pressure pin at an interior DOF (eliminates dense C_mean SuperLU fill-in;
    # mathematically identical up to the constant pressure shift removed in evaluate_errors_cached!)
    h_pin = min(pair.poset.levels[-1].hx, pair.poset.levels[-1].hy)
    pin_scale = h_pin * h_pin
    pin_idx = nq_r // 2
    pin_row = sparse.csc_matrix(([pin_scale], ([0], [pin_idx])), shape=(1, nq_r), dtype=float)

    if nonsymmetric:
        # Consistent boundary-flux Lagrange multiplier: B0r.T @ c1 = -Bn_r.T @ c1 (sparse, supported on Gamma_D!)
        # Leaves ALL nq_r rows of B0r @ u_r = 0 exact => pointwise div(u_h) = 0 to machine precision!
        c1 = np.ones(nq_r, dtype=float)
        flux_col = sparse.csc_matrix((B_con_r.T @ c1).reshape(-1, 1), dtype=float)
        K = sparse.bmat(
            [
                [Ar, B_mom_r.T, flux_col],
                [B_con_r, (-Gpr if Gpr is not None else None), None],
                [None, pin_row, None],
            ],
            format="csc",
        )
    else:
        K = sparse.bmat(
            [
                [Ar, B_mom_r.T, None],
                [B_con_r, (-Gpr if Gpr is not None else None), pin_row.T],
                [None, pin_row, None],
            ],
            format="csc",
        )
    rhs = np.concatenate([f_ur, f_pr, np.zeros(1, dtype=float)])
    if nonsymmetric:
        lu = splu(K)
        sol = lu.solve(rhs)
        for _ in range(2):
            sol = sol + lu.solve(rhs - K @ sol)
    else:
        sol = spsolve(K, rhs)
    u_r = sol[:nu_r]
    p_r = sol[nu_r : nu_r + nq_r]
    u_full = (Cu @ u_r) if Cu is not None else u_r
    p_full = (Cp @ p_r) if Cp is not None else p_r
    return evaluate_errors_cached(pair, u_full, p_full, eval_cache, area_tot)


def rate(e_coarse: float, e_fine: float) -> float:
    if e_coarse <= 1e-15 or e_fine <= 1e-15:
        return float("nan")
    return math.log(e_coarse / e_fine) / math.log(2.0)


def run_study_for_geometry(
    gname: str,
    solids: List[List[Tuple[float, float]]],
    boundary_poly: List[Tuple[float, float]],
):
    dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=solids)
    print("\n" + "=" * 130)
    print(f"GEOMETRY: {gname}")
    print("=" * 130)

    for p in [2, 3]:
        nx_list = [12, 24, 48, 96]
        print(f"\n==================== {gname}, Degree p = {p} ====================")
        records: Dict[Tuple[str, float, int], Dict[str, float]] = {}

        for nx in nx_list:
            t0 = time.time()
            poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=max(4, p + 2))
            U0 = [list(range(len(poset.levels[0].vertices)))]
            Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
            Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
            Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
            pair = DiversifiedMixedPair2D(
                p=p, poset=poset, Vx=Vx, Vy=Vy, Q=Q,
                nvx=Vx.n_dof, nvy=Vy.n_dof, nu=Vx.n_dof + Vy.n_dof, nq=Q.n_dof, diversified=True,
            )
            segs = extract_polygon_boundary_segs(poset, boundary_poly, u_ex)

            res99 = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=0.99, k_max=8, inv_mode="dag")
            res50 = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=0.50, k_max=8, inv_mode="dag")
            res25 = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=0.25, k_max=8, inv_mode="dag")

            comp = assemble_split_stokes_components(pair, segs, res99["root_of"], mu=1.0)
            Gu, Gp = assemble_mixed_ghost_matrices(pair, mu=1.0, gamma_u=0.05, gamma_p=0.02, strip_hops=1)
            Gu = Gu.tocsc(); Gp = Gp.tocsc()

            roots_eval = res99["roots"]
            eval_cache, area_tot = precompute_eval_cache(pair, roots_eval)

            for gn in [2.0, 5.0, 10.0, 35.0]:
                records[("Ghost (gu+gp)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Gu=Gu, Gp=Gp
                )
                records[("Naive AgFEM (0.99)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res99["Cu0"], Cp=res99["Cp"]
                )
                records[("SymComm cell-h (0.99)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res99["Cu"], Cp=res99["Cp"]
                )
                records[("SymComm agg-h (0.99)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res99["Cu"], Cp=res99["Cp"], use_agg_h=True
                )
                records[("SymComm cell-h (0.50)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res50["Cu"], Cp=res50["Cp"]
                )
                records[("SymComm cell-h (0.25)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res25["Cu"], Cp=res25["Cp"]
                )
                records[("Hybrid Cu(0.99)+Q+gp", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res99["Cu"], Cp=None, Gp=Gp
                )
                records[("Diag V+gu+Cp(0.99)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=None, Cp=res99["Cp"], Gu=Gu
                )
                records[("NonSym (bh,b0) (0.99)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res99["Cu"], Cp=res99["Cp"], nonsymmetric=True
                )
                records[("NonSym agg-h (0.99)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res99["Cu"], Cp=res99["Cp"], use_agg_h=True, nonsymmetric=True
                )
                records[("NonSym (bh,b0) (0.25)", gn, nx)] = solve_stokes_variant(
                    pair, comp, gn, eval_cache, area_tot, Cu=res25["Cu"], Cp=res25["Cp"], nonsymmetric=True
                )

            dt = time.time() - t0
            print(
                f"  [built & solved nx={nx:2d} in {dt:.1f}s | |V|={len(poset.levels[0].vertices)}, "
                f"comm_res99={res99['comm_res']:.1e}, comm_res25={res25['comm_res']:.1e}]",
                flush=True,
            )

        methods = [
            "Ghost (gu+gp)",
            "Naive AgFEM (0.99)",
            "SymComm cell-h (0.99)",
            "SymComm agg-h (0.99)",
            "SymComm cell-h (0.50)",
            "SymComm cell-h (0.25)",
            "Hybrid Cu(0.99)+Q+gp",
            "Diag V+gu+Cp(0.99)",
            "NonSym (bh,b0) (0.99)",
            "NonSym agg-h (0.99)",
            "NonSym (bh,b0) (0.25)",
        ]
        all_json: Dict[str, Dict] = getattr(run_study_for_geometry, "_json", {})
        p_rec = all_json.setdefault(gname, {}).setdefault(f"p{p}", {})
        for (m, gn, nx), vals in records.items():
            p_rec.setdefault(m, {}).setdefault(str(gn), {})[str(nx)] = vals
        run_study_for_geometry._json = all_json
        for gn in [2.0, 5.0, 10.0, 35.0]:
            print(f"\n--- {gname}, p = {p}, gamma_N = {gn:g} ---")
            print(
                f"{'Method':22s} | {'nx':>3} | {'u_L2 (r/c)':>21} | {'u_H1 (r/c)':>21} | "
                f"{'p_L2 (r/c)':>21} | {'ord_u/g/p':>13} | {'||div u||':>9}"
            )
            for m in methods:
                prev = None
                for nx in nx_list:
                    e = records[(m, gn, nx)]
                    if prev is None:
                        ord_s = "    --       "
                    else:
                        ru = rate(prev["u_l2"], e["u_l2"])
                        rg = rate(prev["u_h1"], e["u_h1"])
                        rp = rate(prev["p_l2"], e["p_l2"])
                        ord_s = f"{ru:4.2f}/{rg:4.2f}/{rp:4.2f}"
                    print(
                        f"{m:22s} | {nx:3d} | "
                        f"{e['u_l2']:.1e}({e['u_l2_r']:.1e}/{e['u_l2_c']:.1e}) | "
                        f"{e['u_h1']:.1e}({e['u_h1_r']:.1e}/{e['u_h1_c']:.1e}) | "
                        f"{e['p_l2']:.1e}({e['p_l2_r']:.1e}/{e['p_l2_c']:.1e}) | "
                        f"{ord_s} | {e['div_l2']:9.2e}"
                    )
                    prev = e


def main():
    geom_arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    circ_verts = [(0.5 + 0.43 * float(np.cos(a)), 0.5 + 0.43 * float(np.sin(a))) for a in ang]
    lshape_boundary = [(0.05, 0.05), (0.95, 0.05), (0.95, 0.52), (0.52, 0.52), (0.52, 0.95), (0.05, 0.95)]
    lshape_solids = [
        [(0.05, 0.05), (0.52, 0.05), (0.52, 0.52), (0.05, 0.52)],
        [(0.52, 0.05), (0.95, 0.05), (0.95, 0.52), (0.52, 0.52)],
        [(0.05, 0.52), (0.52, 0.52), (0.52, 0.95), (0.05, 0.95)],
    ]

    if geom_arg in ("all", "circle"):
        run_study_for_geometry("Circle (64-gon)", [circ_verts], circ_verts)
    if geom_arg in ("all", "lshape"):
        run_study_for_geometry("L-shape", lshape_solids, lshape_boundary)
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = geom_arg if geom_arg in ("circle", "lshape") else "all"
    (out_dir / f"bench2_{tag}.json").write_text(json.dumps(getattr(run_study_for_geometry, "_json", {}), indent=2))


if __name__ == "__main__":
    main()
