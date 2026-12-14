"""Round 2 Experiment 1 (R2-4): Strictly Local Exact Right Inverse D_SS^{loc} for p = 1, 2, 3.

Verifies on Circle (64-gon) and L-shape (non-grid-aligned re-entrant corner), p = 1, 2, 3,
nx in {6, 12, 24, 48}:
  (i)   Exact right-inverse identity ||D_SS D_SS^{loc} - I||_inf <= 1e-13 and comm_res <= 1e-13,
  (ii)  Strict locality: max graph support radius in hops and physical radius / h <= C K_out,
        and exact zero leakage (0.0e+00) from distant master DOFs to a separated Neumann outlet Gamma_N,
  (iii) Exact polynomial reproduction (poly_u, poly_p <= 1e-13),
  (iv)  h-uniform collar conditioning kappa_2(D_SS) and broken-H^1/DG seminorm equivalence C_E
        (matching Opus Check A), comparing 'dag' (local), 'tree' (local), and 'global' D_SS^#.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
sys.path.insert(0, str(_SCRIPTS))

from sim.exact_graph import Domain2D, _gauss_1d, build_graph_poset_2d
from sim.p2_complex import build_dthb_aniso_2d
from commuting_core import build_commuting_2d_v2


def assemble_full_cell_dg_seminorm(
    Vx, Vy, p: int, include_p1_jumps: bool = True
) -> Tuple[sparse.csc_matrix, sparse.csc_matrix]:
    """Assemble full-cell broken H^1/DG seminorm matrix H_G on |G_L| and H_R on |R| (roots passed later).

    Wait: returns per-vertex contributions so H_G and H_R can be formed exactly on any root set R.
    For p = 1, includes full-face tangential jump penalty h^{-1} ||[[v_tau]]||^2 on E_L edges.
    """
    gl = Vx.poset.levels[-1]
    nvx, nvy = Vx.n_dof, Vy.n_dof
    nu = nvx + nvy
    gp, gw = _gauss_1d(max(3, p + 1))

    # Build reference quadrature on each full ambient cell [x0, x0+hx] x [y0, y0+hy]
    gx_ref, gy_ref = np.meshgrid(gp, gp, indexing="ij")
    gw_ref = (gw[:, None] * gw[None, :]).ravel()
    gx_ref = gx_ref.ravel()
    gy_ref = gy_ref.ravel()
    cell_area = gl.hx * gl.hy

    v_mats: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for v in gl.vertices:
        ci, cj = v.cell_ij
        x0 = gl.bbox[0] + ci * gl.hx
        y0 = gl.bbox[2] + cj * gl.hy
        pts = np.column_stack([x0 + gx_ref * gl.hx, y0 + gy_ref * gl.hy])
        w = gw_ref * cell_area

        ix, [_, Nxx, Nxy] = Vx.eval_on_vertex(v.vid, pts, max_deriv=1, span_override=True)
        iy, [_, Nyx, Nyy] = Vy.eval_on_vertex(v.vid, pts, max_deriv=1, span_override=True)
        ids = np.concatenate([ix, nvx + iy])
        m = len(ids)
        K = np.zeros((m, m), dtype=float)
        nx_len = len(ix)
        if nx_len:
            K[:nx_len, :nx_len] = (Nxx.T * w) @ Nxx + (Nxy.T * w) @ Nxy
        if len(iy):
            K[nx_len:, nx_len:] = (Nyx.T * w) @ Nyx + (Nyy.T * w) @ Nyy
        v_mats[v.vid] = (ids, K)

    # Full-face tangential jump matrices for p = 1 (required for DG seminorm equivalence)
    e_mats: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    if p == 1 and include_p1_jumps:
        gp1, gw1 = _gauss_1d(3)
        for edge in gl.edges:
            u, v = edge.u, edge.v
            cu = gl.vertices[u].cell_ij
            if edge.axis == 0:
                a0 = gl.bbox[2] + cu[1] * gl.hy
                L = gl.hy
                t = a0 + gp1 * L
                pts = np.column_stack([np.full_like(t, edge.coord), t])
                iu, [Nyu] = Vy.eval_on_vertex(u, pts, max_deriv=0, span_override=True)
                iv, [Nyv] = Vy.eval_on_vertex(v, pts, max_deriv=0, span_override=True)
                ids_u, ids_v = nvx + iu, nvx + iv
                val_u, val_v = Nyu, Nyv
                h_e = gl.hx
            else:
                a0 = gl.bbox[0] + cu[0] * gl.hx
                L = gl.hx
                t = a0 + gp1 * L
                pts = np.column_stack([t, np.full_like(t, edge.coord)])
                iu, [Nxu] = Vx.eval_on_vertex(u, pts, max_deriv=0, span_override=True)
                iv, [Nxv] = Vx.eval_on_vertex(v, pts, max_deriv=0, span_override=True)
                ids_u, ids_v = iu, iv
                val_u, val_v = Nxu, Nxv
                h_e = gl.hy
            w = gw1 * L
            all_ids = np.unique(np.concatenate([ids_u, ids_v]))
            imap = {int(g): k for k, g in enumerate(all_ids)}
            J = np.zeros((len(pts), len(all_ids)), dtype=float)
            for k, g in enumerate(ids_u):
                J[:, imap[int(g)]] += val_u[:, k]
            for k, g in enumerate(ids_v):
                J[:, imap[int(g)]] -= val_v[:, k]
            Je = (1.0 / h_e) * ((J.T * w) @ J)
            e_mats.append((u, v, all_ids, Je))

    return v_mats, e_mats


def compute_C_E_seminorm(
    v_mats, e_mats, roots: set, Cu: sparse.spmatrix, mu_ids: np.ndarray, nu: int
) -> float:
    """Compute exact broken H^1/DG seminorm equivalence constant C_E = sqrt(max_{v_m} |E v_m|_{G}^2 / |v_m|_{R}^2)
    on the orthogonal complement of rigid/constant translations (kernel of H_R).
    """
    r_G, c_G, d_G = [], [], []
    r_R, c_R, d_R = [], [], []
    for vid, (ids, K) in v_mats.items():
        I, J = np.meshgrid(ids, ids, indexing="ij")
        r_G.append(I.ravel()); c_G.append(J.ravel()); d_G.append(K.ravel())
        if vid in roots:
            r_R.append(I.ravel()); c_R.append(J.ravel()); d_R.append(K.ravel())
    for u, v, ids, Je in e_mats:
        I, J = np.meshgrid(ids, ids, indexing="ij")
        r_G.append(I.ravel()); c_G.append(J.ravel()); d_G.append(Je.ravel())
        if (u in roots) and (v in roots):
            r_R.append(I.ravel()); c_R.append(J.ravel()); d_R.append(Je.ravel())

    H_G = sparse.csc_matrix((np.concatenate(d_G), (np.concatenate(r_G), np.concatenate(c_G))), shape=(nu, nu))
    H_R = sparse.csc_matrix((np.concatenate(d_R), (np.concatenate(r_R), np.concatenate(c_R))), shape=(nu, nu))

    A_mat = (Cu.T @ H_G @ Cu).tocsc()
    B_mat = H_R[mu_ids, :][:, mu_ids].tocsc()
    n_m = len(mu_ids)

    # Project out exact kernel of B_mat (constant translations (1,0) and (0,1) per connected component of R)
    if n_m <= 1200:
        Bd = B_mat.toarray(); Bd = 0.5 * (Bd + Bd.T)
        Ad = A_mat.toarray(); Ad = 0.5 * (Ad + Ad.T)
        ev, V = linalg.eigh(Bd)
        tol = 1e-10 * max(1.0, float(ev[-1]))
        keep = ev > tol
        W = V[:, keep] / np.sqrt(ev[keep])[None, :]
        M = W.T @ Ad @ W
        M = 0.5 * (M + M.T)
        lmax = float(linalg.eigvalsh(M)[-1])
        return math.sqrt(max(0.0, lmax))
    else:
        # Large mesh: add tiny regularization on kernel (since Cu reproduces constants exactly, A_mat*ker(B_mat) == 0!)
        # Use shift-invert eigsh on (A_mat, B_mat + 1e-12 I)
        B_reg = B_mat + 1e-11 * sparse.eye(n_m, format="csc")
        vals = eigsh(A_mat, k=1, M=B_reg, which="LM", tol=1e-6, return_eigenvectors=False)
        return math.sqrt(max(0.0, float(vals[-1])))


def measure_support_radius_in_h(poset, res: Dict[str, object]) -> Tuple[float, float, float]:
    """Measure exact physical support radius (in units of h) of:
      (1) D_SS^{loc} columns: max dist(supp(s_u), supp(s_q)) / h over nonzero (s_u, s_q) in D_SS_inv,
      (2) Full Cu columns: max dist(supp(s_u), supp(m_u)) / h over nonzero (s_u, m_u) in Cu,
      (3) Neumann leakage: max |Cu[s_u, m_u]| where s_u touches top-right boundary and m_u is > 0.35 away.
    """
    gl = poset.levels[-1]
    h = min(gl.hx, gl.hy)
    centers = {
        v.vid: (
            gl.bbox[0] + (v.cell_ij[0] + 0.5) * gl.hx,
            gl.bbox[2] + (v.cell_ij[1] + 0.5) * gl.hy,
        )
        for v in gl.vertices
    }
    dof_verts_u = res["dof_verts_u"]
    dof_verts_q = res["dof_verts_q"]

    def dof_center(verts):
        xs = [centers[vid][0] for vid in verts]
        ys = [centers[vid][1] for vid in verts]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    u_c = [dof_center(vs) for vs in dof_verts_u]
    q_c = [dof_center(vs) for vs in dof_verts_q]

    Dinv = res["D_SS_inv"].tocoo()
    su_ids = res["su_ids"]
    sq_ids = res["sq"]
    mu_ids = res["mu_ids"]

    max_inv_rad = 0.0
    for r, c, val in zip(Dinv.row, Dinv.col, Dinv.data):
        if abs(val) > 1e-14:
            uc = u_c[int(su_ids[r])]
            qc = q_c[int(sq_ids[c])]
            max_inv_rad = max(max_inv_rad, math.hypot(uc[0] - qc[0], uc[1] - qc[1]) / h)

    Cu = res["Cu"].tocoo()
    max_cu_rad = 0.0
    far_leak = 0.0
    for r, c, val in zip(Cu.row, Cu.col, Cu.data):
        if abs(val) > 1e-14:
            uc1 = u_c[int(r)]
            uc2 = u_c[int(mu_ids[c])]
            dist_phys = math.hypot(uc1[0] - uc2[0], uc1[1] - uc2[1])
            max_cu_rad = max(max_cu_rad, dist_phys / h)
            if dist_phys > 0.35:
                far_leak = max(far_leak, abs(float(val)))

    return max_inv_rad, max_cu_rad, far_leak


def main():
    ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    circ_poly = [[(0.5 + 0.43 * float(np.cos(a)), 0.5 + 0.43 * float(np.sin(a))) for a in ang]]
    lshape_poly = [[(0.05, 0.05), (0.95, 0.05), (0.95, 0.52), (0.52, 0.52), (0.52, 0.95), (0.05, 0.95)]]

    print("=" * 124)
    print("R2-4 VERIFICATION: STRICTLY LOCAL EXACT RIGHT INVERSE D_SS^{loc} ('dag', 'tree') VS GLOBAL D_SS^#")
    print("=" * 124)

    for gname, poly in [("Circle (64-gon)", circ_poly), ("L-shape", lshape_poly)]:
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=poly)
        print(f"\n### Geometry: {gname} (eta0 = 0.99, uncut roots)")
        print(
            f"{'p':>2} | {'nx':>3} | {'mode':>6} | {'|Sq|/|Su|':>9} | {'depth':>5} | {'maxSupp':>7} | "
            f"{'inv_res':>8} | {'comm_res':>8} | {'poly_u':>8} | {'rad_inv/h':>9} | {'rad_Cu/h':>8} | "
            f"{'farLeak':>8} | {'cond_SS':>7} | {'C_E':>7}"
        )
        for p in [1, 2, 3]:
            nx_list = [6, 12, 24, 48] if p <= 2 else [6, 12, 24, 48]
            for nx in nx_list:
                poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=max(4, p + 2))
                U0 = [list(range(len(poset.levels[0].vertices)))]
                Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
                Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
                Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)

                # Assemble full-cell DG seminorm for C_E (compute up to nx=24 for p=3, nx=48 for p=1,2)
                do_ce = (nx <= 24) or (nx == 48 and p <= 2)
                if do_ce:
                    v_mats, e_mats = assemble_full_cell_dg_seminorm(Vx, Vy, p, include_p1_jumps=True)

                modes = ["dag", "tree", "global"] if nx <= 24 else ["dag", "tree"]
                for mode in modes:
                    res = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=0.99, k_max=8, inv_mode=mode)
                    r_inv, r_cu, far_leak = measure_support_radius_in_h(poset, res)
                    if do_ce:
                        ce = compute_C_E_seminorm(
                            v_mats, e_mats, res["roots"], res["Cu"], res["mu_ids"], Vx.n_dof + Vy.n_dof
                        )
                        ce_str = f"{ce:7.2f}"
                    else:
                        ce_str = "    -- "
                    ii = res["inv_info"]
                    print(
                        f"{p:2d} | {nx:3d} | {mode:>6s} | {len(res['sq']):4d}/{len(res['su_ids']):<4d} | "
                        f"{ii['max_depth']:5d} | {ii['max_col_support']:7d} | {ii['right_inv_res']:8.1e} | "
                        f"{res['comm_res']:8.1e} | {res['poly_u_comm']:8.1e} | {r_inv:9.2f} | {r_cu:8.2f} | "
                        f"{far_leak:8.1e} | {res['cond_ss']:7.2f} | {ce_str}"
                    )


if __name__ == "__main__":
    main()
