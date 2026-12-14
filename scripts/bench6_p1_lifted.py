"""Round 2 Route B Verification Script 1 (R2-6 & FATAL-B1):
Cut-Cell-Consistent p=1 Lifted Weak-Gradient H(div)-DG & Pi_{RT0}[P_1]^d-Compatible Extension (2D & 3D).

Verifies:
1. Pi_{RT0}[P_1]^d-compatible p=1 commuting extension (2D & 3D):
   - Exact commutation ||D C_u - C_p D_MM||_inf <= 1e-14,
   - Exact R_comm P_{u,M}^{[P_1]} == 0,
   - Exact reproduction of all [P_1]^d fields (6 modes in 2D, 12 modes in 3D) on cut cells,
   - Strictly local BFS spanning-forest right inverse D_{SS,T}^{-1}.
2. Cut-cell rigid rotation u=(y,-x) (2D), u=(y,-x,0) (3D) and linear shear u=(y,0) consistency
   across straight, diagonal, and circular cuts at eps in {0.5, 1e-2, 1e-6}:
   - Exact ||eps_G||_F == 0, ||G_h - grad u||_inf == 0, s_G == 0, ||u_tilde - g||_{Gamma_D} == 0!
   - Direct contrast against Round 1 Bassi-Rebay R_h failure (R_xy = (1+3*eps)/4 and O(1/eps) blowup).
3. Actual p=1 Lifted Weak-Gradient Stokes PDE solves (g_u = g_p = 0, aggregate h_{perp, A(r)}):
   - Corner-sliver sweep eps in {0.5, 1e-1, 1e-2, 1e-4, 1e-6}: beta_h, kappa_2, u_L2, u_H1, p_L2.
   - Diagonal cut & circular cut h-refinement convergence (nx = 6, 12, 24): u_L2, u_H1, p_L2 orders.
   - Zero-thickness baffle (delta_gap = 0) in 2D and 3D: exact 0.0 cross-slit leakage.
4. Incompressible Herrmann Elasticity (Benchmark B5 preview, nu -> 0.49999, lambda/mu -> 5e4)
   on a branched/cut domain at p=1 (lifted G_h) and p=2:
   - Broken Korn coercivity (cut-uniform lambda_min > 0 across eps in [1e-6, 0.5]),
   - Locking immunity as lambda/mu: 1 -> 5e4,
   - Zero cross-slit displacement/pressure leakage.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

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
from sim.p2_mixed import assemble_stokes_2d, build_mixed_pair_2d, connected_vertex_components
from sim.p3_complex_3d import (
    assemble_mass_matrix_3d,
    build_baffled_box_poset_3d,
    build_dthb_aniso_3d,
)
from sim.stabilization import BoundarySegment2D

from commuting_local_utils import (
    build_commuting_2d_local,
    build_p1_commuting_p1exact_2d,
    build_p1_commuting_p1exact_3d,
    compute_aggregate_h_perp_2d,
    extract_polygon_boundary_segments,
    vertex_neighbors,
)


# ---------------------------------------------------------------------------
# Cut-Cell-Consistent Master-Patch Weak-Gradient Operator G_h (2D & 3D)
# ---------------------------------------------------------------------------

def _cell_center_2d(gl, v) -> np.ndarray:
    ix, iy = v.cell_ij
    return np.array([gl.bbox[0] + (ix + 0.5) * gl.hx, gl.bbox[2] + (iy + 0.5) * gl.hy], dtype=float)


def _cell_center_3d(gl, v) -> np.ndarray:
    ix, iy, iz = v.cell_ijk
    return np.array(
        [
            gl.bbox[0] + (ix + 0.5) * gl.hx,
            gl.bbox[2] + (iy + 0.5) * gl.hy,
            gl.bbox[4] + (iz + 0.5) * gl.hz,
        ],
        dtype=float,
    )


def build_p1_weak_gradient_2d(
    poset: GraphPoset2D,
    Vx,
    Vy,
    roots: Set[int],
    root_of: Dict[int, int],
) -> Dict[str, object]:
    """Construct exact linear operators on full RT_0 DOF space (nu = nvx + nvy):
      - Center evaluation U_c[vid] (2, nu): u_h(x_{K(v)})
      - Diagonal gradient G_diag[vid] (2, nu): [d_x u_x|_v, d_y u_y|_v]
      - Full lifted gradient G_mat[vid] (4, nu): [G_xx, G_xy, G_yx, G_yy]
        where on every root r in R, G_{xy,r} and G_{yx,r} are fitted by weighted linear
        least-squares over local root patch P_grad(r) subseteq R, and on every slave cell
        v in V_L \\ R, G_{xy,v} = G_{xy,r(v)}, G_{yx,v} = G_{yx,r(v)}, while diagonal
        entries retain exact partial derivatives G_{xx,v} = d_x u_x|_v, G_{yy,v} = d_y u_y|_v.
    """
    gl = poset.levels[-1]
    nvx, nvy = Vx.n_dof, Vy.n_dof
    nu = nvx + nvy
    n_v = len(gl.vertices)

    centers = np.array([_cell_center_2d(gl, v) for v in gl.vertices], dtype=float)
    # Per-vertex sparse-stored rows (as small dicts or dense 2xnu for moderate grids)
    Uc = np.zeros((n_v, 2, nu), dtype=float)
    G_diag = np.zeros((n_v, 2, nu), dtype=float)

    for v in gl.vertices:
        pt = centers[v.vid : v.vid + 1]
        ix, [Nx, Nxx, _] = Vx.eval_on_vertex(v.vid, pt, max_deriv=1, span_override=True)
        iy, [Ny, _, Nyy] = Vy.eval_on_vertex(v.vid, pt, max_deriv=1, span_override=True)
        Uc[v.vid, 0, ix] = Nx[0]
        Uc[v.vid, 1, nvx + iy] = Ny[0]
        G_diag[v.vid, 0, ix] = Nxx[0]
        G_diag[v.vid, 1, nvx + iy] = Nyy[0]

    # Fit off-diagonal shear derivatives G_xy (comp 0 wrt y) and G_yx (comp 1 wrt x) on every root r
    G_off_root: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for r in sorted(roots):
        # For comp a in {0, 1}, off-axis b = 1 - a:
        # Prefer immediate 1-hop root neighbors with |dx_b| > 0.5*h and |dx_a| < 1e-9 (exact central/one-sided diff!)
        # Fallback: expand BFS rings in G_L[R] until sum (dx_b)^2 > 0.
        g_ab = []
        for a, b in [(0, 1), (1, 0)]:
            h_b = gl.hy if b == 1 else gl.hx
            # Step 1: 1-hop pure orthogonal root neighbors
            orth_nbrs = [
                w for w in vertex_neighbors(gl, r)
                if w in roots and abs(centers[w, b] - centers[r, b]) > 0.5 * h_b and abs(centers[w, a] - centers[r, a]) < 1e-10
            ]
            if orth_nbrs:
                nbrs = orth_nbrs
            else:
                # Expand BFS in roots up to 4 hops to find any root neighbor with non-zero dx_b
                vis = {r}
                dq = deque([(r, 0)])
                nbrs = []
                while dq:
                    cur, d = dq.popleft()
                    if d >= 4:
                        continue
                    for nb in vertex_neighbors(gl, cur):
                        if nb in roots and nb not in vis:
                            vis.add(nb)
                            if abs(centers[nb, b] - centers[r, b]) > 0.5 * h_b:
                                nbrs.append(nb)
                            dq.append((nb, d + 1))
                    if nbrs and d >= 1:
                        break
            if not nbrs:
                # Degenerate 1-cell-thick strip in direction b: zero off-diag gradient
                g_ab.append(np.zeros(nu, dtype=float))
                continue
            # Weighted least squares: Delta_a(w, r) = u_a(c_w) - u_a(c_r) - d_a u_a|_r * (c_{w,a} - c_{r,a}) = G_ab * (c_{w,b} - c_{r,b})
            # With equal weights on symmetric 1-hop neighbors, this is the EXACT central difference!
            denom = 0.0
            row = np.zeros(nu, dtype=float)
            for w in nbrs:
                dx_a = float(centers[w, a] - centers[r, a])
                dx_b = float(centers[w, b] - centers[r, b])
                wt = 1.0 / (dx_a * dx_a + dx_b * dx_b)
                delta_row = Uc[w, a] - Uc[r, a] - dx_a * G_diag[r, a]
                row += wt * dx_b * delta_row
                denom += wt * dx_b * dx_b
            g_ab.append(row / denom)
        G_off_root[r] = (g_ab[0], g_ab[1])

    # Assemble full 4-component gradient [G_xx, G_xy, G_yx, G_yy] for every vertex v
    G_mat = np.zeros((n_v, 4, nu), dtype=float)
    for v in gl.vertices:
        r = root_of[v.vid]
        g_xy, g_yx = G_off_root[r]
        G_mat[v.vid, 0] = G_diag[v.vid, 0]  # G_xx
        G_mat[v.vid, 1] = g_xy              # G_xy
        G_mat[v.vid, 2] = g_yx              # G_yx
        G_mat[v.vid, 3] = G_diag[v.vid, 1]  # G_yy

    return {"centers": centers, "Uc": Uc, "G_mat": G_mat}


def build_p1_weak_gradient_3d(
    poset,
    Vx,
    Vy,
    Vz,
    roots: Set[int],
    root_of: Dict[int, int],
) -> Dict[str, object]:
    """3D Cut-Cell-Consistent Master-Patch Weak-Gradient Operator G_h (n_v, 9, nu)."""
    gl = poset.levels[-1]
    nvx, nvy, nvz = Vx.n_dof, Vy.n_dof, Vz.n_dof
    nu = nvx + nvy + nvz
    n_v = len(gl.vertices)
    offs = [0, nvx, nvx + nvy]
    spaces = [Vx, Vy, Vz]
    h_axes = [gl.hx, gl.hy, gl.hz]

    centers = np.array([_cell_center_3d(gl, v) for v in gl.vertices], dtype=float)
    Uc = np.zeros((n_v, 3, nu), dtype=float)
    G_diag = np.zeros((n_v, 3, nu), dtype=float)

    for v in gl.vertices:
        pt = centers[v.vid : v.vid + 1]
        for a in range(3):
            ids, res = spaces[a].eval_on_vertex(v.vid, pt, max_deriv=1, span_override=True)
            Uc[v.vid, a, offs[a] + ids] = res[0][0]
            G_diag[v.vid, a, offs[a] + ids] = res[1 + a][0]

    # Fit 6 off-diagonal derivatives G_{ab,r} (a != b) on every root r
    G_off_root: Dict[int, Dict[Tuple[int, int], np.ndarray]] = {}
    for r in sorted(roots):
        g_map: Dict[Tuple[int, int], np.ndarray] = {}
        for a in range(3):
            other_axes = [b for b in range(3) if b != a]
            # Collect 1-hop orthogonal root neighbors in each off-axis, fallback to multi-hop LSQ
            vis = {r}
            dq = deque([(r, 0)])
            nbrs = []
            for w in gl.adj[r]:
                if w in roots:
                    vis.add(w)
                    nbrs.append(w)
                    dq.append((w, 1))
            # Check rank of 2-column matrix [dx_{b1}, dx_{b2}]
            def _lsq_mat(cand):
                if not cand:
                    return np.zeros((0, 2))
                return np.array([[centers[w, other_axes[0]] - centers[r, other_axes[0]],
                                  centers[w, other_axes[1]] - centers[r, other_axes[1]]] for w in cand], dtype=float)
            M = _lsq_mat(nbrs)
            sv = np.linalg.svd(M, compute_uv=False) if M.shape[0] >= 2 else np.array([0.0])
            while (len(sv) < 2 or sv[-1] < 1e-6 * max(sv[0], 1e-12)) and dq:
                cur, d = dq.popleft()
                if d >= 4:
                    continue
                for nb in gl.adj[cur]:
                    if nb in roots and nb not in vis:
                        vis.add(nb)
                        nbrs.append(nb)
                        dq.append((nb, d + 1))
                M = _lsq_mat(nbrs)
                sv = np.linalg.svd(M, compute_uv=False) if M.shape[0] >= 2 else np.array([0.0])

            # Weighted least squares solving M @ [G_{a,b1}, G_{a,b2}]^T = Delta_a(w, r)
            # Filter to pure-orthogonal 1-hop neighbors if they already span R^2 (gives exact central diffs!)
            orth = [
                w for w in gl.adj[r]
                if w in roots and abs(centers[w, a] - centers[r, a]) < 1e-10
                and (abs(centers[w, other_axes[0]] - centers[r, other_axes[0]]) > 0.5 * h_axes[other_axes[0]]
                     or abs(centers[w, other_axes[1]] - centers[r, other_axes[1]]) > 0.5 * h_axes[other_axes[1]])
            ]
            M_orth = _lsq_mat(orth)
            sv_o = np.linalg.svd(M_orth, compute_uv=False) if M_orth.shape[0] >= 2 else np.array([0.0])
            use_nbrs = orth if (len(sv_o) == 2 and sv_o[-1] > 1e-6 * sv_o[0]) else nbrs

            A_ls = _lsq_mat(use_nbrs)
            wts = np.array([1.0 / max(np.sum((centers[w] - centers[r]) ** 2), 1e-20) for w in use_nbrs], dtype=float)
            W_half = np.sqrt(wts)[:, None]
            # Solve (W^{1/2} A_ls) X = W^{1/2} RHS
            Aw = W_half * A_ls
            pinv = np.linalg.pinv(Aw, rcond=1e-12) * W_half.T  # shape (2, len(use_nbrs))
            RHS = np.zeros((len(use_nbrs), nu), dtype=float)
            for idx, w in enumerate(use_nbrs):
                dx_a = float(centers[w, a] - centers[r, a])
                RHS[idx] = Uc[w, a] - Uc[r, a] - dx_a * G_diag[r, a]
            G_pair = pinv @ RHS  # (2, nu)
            g_map[(a, other_axes[0])] = G_pair[0]
            g_map[(a, other_axes[1])] = G_pair[1]
        G_off_root[r] = g_map

    G_mat = np.zeros((n_v, 9, nu), dtype=float)
    for v in gl.vertices:
        r = root_of[v.vid]
        for a in range(3):
            for b in range(3):
                idx = 3 * a + b
                if a == b:
                    G_mat[v.vid, idx] = G_diag[v.vid, a]
                else:
                    G_mat[v.vid, idx] = G_off_root[r][(a, b)]
    return {"centers": centers, "Uc": Uc, "G_mat": G_mat}


def eval_lifted_u_2d(wg: Dict[str, object], vid: int, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate reconstructed linear field u_tilde|_v(pts) = Uc[v] + G_mat[v] (pts - c_v).
    Returns (Ux_mat, Uy_mat) each of shape (n_pts, nu).
    """
    c = wg["centers"][vid]
    Uc = wg["Uc"][vid]      # (2, nu)
    G = wg["G_mat"][vid]    # (4, nu) -> [Gxx, Gxy, Gyx, Gyy]
    dx = pts[:, 0:1] - c[0]
    dy = pts[:, 1:2] - c[1]
    Ux = Uc[0:1, :] + dx * G[0:1, :] + dy * G[1:2, :]
    Uy = Uc[1:2, :] + dx * G[2:3, :] + dy * G[3:4, :]
    return Ux, Uy


# ---------------------------------------------------------------------------
# Assemble p=1 Lifted Weak-Gradient Stokes & Herrmann Elasticity Systems (2D)
# ---------------------------------------------------------------------------

def assemble_p1_lifted_2d(
    poset: GraphPoset2D,
    Vx,
    Vy,
    Q,
    wg: Dict[str, object],
    body_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_segs: Sequence[BoundarySegment2D],
    h_perp_map: Dict[int, float],
    mu: float = 1.0,
    eta: float = 6.0,
    gamma_n: float = 25.0,
    herrmann: bool = False,
    lam: Optional[float] = None,
    neumann_segs: Sequence[BoundarySegment2D] = (),
) -> Dict[str, np.ndarray]:
    """Assemble cut-cell-consistent p=1 Lifted Weak-Gradient Stokes (herrmann=False)
    or Herrmann elasticity (herrmann=True) with zero ghost penalties (g_u = g_p = 0).

    Uses:
      - Bulk: mu (G_h u, G_h v)_Omega (Stokes) or 2*mu (eps_G u, eps_G v)_Omega (Herrmann),
      - Linear-exact jump stabilization: s_G = eta * mu * sum_{e in E_L} h_e^{-1} <[[u_tilde]], [[v_tilde]]>_{F_e cap Omega},
      - Symmetric Nitsche on Gamma_D with reconstructed linear trace u_tilde and aggregate scale h_{perp, A(r)},
      - Divergence coupling b_h(v, q) = -(div v, q)_Omega + <v . n, q>_{Gamma_D} (plus b_0 = -(div v, q)_Omega).
    """
    gl = poset.levels[-1]
    nvx, nvy = Vx.n_dof, Vy.n_dof
    nu = nvx + nvy
    nq = Q.n_dof

    A = np.zeros((nu, nu), dtype=float)
    A_bulk = np.zeros((nu, nu), dtype=float)
    S_g = np.zeros((nu, nu), dtype=float)
    S_bnd = np.zeros((nu, nu), dtype=float)
    B = np.zeros((nq, nu), dtype=float)
    B0 = np.zeros((nq, nu), dtype=float)
    f_u = np.zeros(nu, dtype=float)
    f_p = np.zeros(nq, dtype=float)

    G_mat = wg["G_mat"]

    # 1. Volume bulk & divergence & body load
    for v in gl.vertices:
        area = float(v.area)
        G = G_mat[v.vid]  # (4, nu) -> [Gxx, Gxy, Gyx, Gyy]
        if not herrmann:
            # mu * int_v (Gxx^2 + Gxy^2 + Gyx^2 + Gyy^2)
            loc = mu * area * (G.T @ G)
        else:
            # 2*mu * int_v (Gxx^2 + Gyy^2 + 2 * (0.5*(Gxy + Gyx))^2)
            eps_xy = 0.5 * (G[1] + G[2])
            loc = 2.0 * mu * area * (
                np.outer(G[0], G[0]) + np.outer(G[3], G[3]) + 2.0 * np.outer(eps_xy, eps_xy)
            )
        A_bulk += loc
        A += loc

        # Body load with reconstructed linear test field u_tilde
        w = v.quad_wts
        bf = body_fn(v.quad_pts)
        Ux, Uy = eval_lifted_u_2d(wg, v.vid, v.quad_pts)
        f_u += Ux.T @ (w * bf[:, 0]) + Uy.T @ (w * bf[:, 1])

        # Exact H(div) divergence -(div v_h, q_h)_v
        iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        ix, [_, Nxx, _] = Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [_, _, Nyy] = Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        if len(iq):
            if len(ix):
                b_loc = -((Nq.T * w) @ Nxx)
                B[np.ix_(iq, ix)] += b_loc
                B0[np.ix_(iq, ix)] += b_loc
            if len(iy):
                b_loc = -((Nq.T * w) @ Nyy)
                B[np.ix_(iq, nvx + iy)] += b_loc
                B0[np.ix_(iq, nvx + iy)] += b_loc

    # 2. Interior-face SIP-DG consistency, symmetry, and jump penalty s_G on F_e cap Omega
    gp, gw = _gauss_1d(3)
    for edge in gl.edges:
        u_vid, v_vid = edge.u, edge.v
        h_e = gl.hx if edge.axis == 0 else gl.hy
        sign_e = 1.0 if gl.vertices[v_vid].cell_ij[edge.axis] > gl.vertices[u_vid].cell_ij[edge.axis] else -1.0
        enx = sign_e if edge.axis == 0 else 0.0
        eny = sign_e if edge.axis == 1 else 0.0
        Gu = G_mat[u_vid]
        Gv = G_mat[v_vid]
        if not herrmann:
            Tu_x = mu * (enx * Gu[0:1, :] + eny * Gu[1:2, :])
            Tu_y = mu * (enx * Gu[2:3, :] + eny * Gu[3:4, :])
            Tv_x = mu * (enx * Gv[0:1, :] + eny * Gv[1:2, :])
            Tv_y = mu * (enx * Gv[2:3, :] + eny * Gv[3:4, :])
        else:
            eps_u_xy = 0.5 * (Gu[1:2, :] + Gu[2:3, :])
            eps_v_xy = 0.5 * (Gv[1:2, :] + Gv[2:3, :])
            Tu_x = 2.0 * mu * (enx * Gu[0:1, :] + eny * eps_u_xy)
            Tu_y = 2.0 * mu * (enx * eps_u_xy + eny * Gu[3:4, :])
            Tv_x = 2.0 * mu * (enx * Gv[0:1, :] + eny * eps_v_xy)
            Tv_y = 2.0 * mu * (enx * eps_v_xy + eny * Gv[3:4, :])
        avg_Tx = 0.5 * (Tu_x + Tv_x)
        avg_Ty = 0.5 * (Tu_y + Tv_y)
        for a, b in edge.intervals:
            L = b - a
            if L < 1e-13:
                continue
            t = a + gp * L
            w = gw * L
            if edge.axis == 0:
                pts = np.column_stack([np.full_like(t, edge.coord), t])
            else:
                pts = np.column_stack([t, np.full_like(t, edge.coord)])
            Uxu, Uyu = eval_lifted_u_2d(wg, u_vid, pts)
            Uxv, Uyv = eval_lifted_u_2d(wg, v_vid, pts)
            Jx = Uxu - Uxv
            Jy = Uyu - Uyv
            loc_s = (eta * mu / h_e) * ((Jx.T * w) @ Jx + (Jy.T * w) @ Jy)
            S_g += loc_s
            avg_Tx_q = np.repeat(avg_Tx, len(pts), axis=0)
            avg_Ty_q = np.repeat(avg_Ty, len(pts), axis=0)
            sip_int = -((Jx.T * w) @ avg_Tx_q + (avg_Tx_q.T * w) @ Jx) - ((Jy.T * w) @ avg_Ty_q + (avg_Ty_q.T * w) @ Jy)
            A += loc_s + sip_int

    # 3. Symmetric Nitsche on Gamma_D with reconstructed linear trace u_tilde & aggregate h_{perp, A(r)}
    for seg in dirichlet_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        gval = seg.g_fn(pts)

        Ux, Uy = eval_lifted_u_2d(wg, seg.vid_L, pts)
        G = G_mat[seg.vid_L]  # [Gxx, Gxy, Gyx, Gyy]
        if not herrmann:
            # Traction T_n = mu * (G_h u) n
            Tx = mu * (nx * G[0:1, :] + ny * G[1:2, :])  # (1, nu)
            Ty = mu * (nx * G[2:3, :] + ny * G[3:4, :])  # (1, nu)
        else:
            # Traction T_n = 2 * mu * (eps_G u) n
            eps_xy = 0.5 * (G[1:2, :] + G[2:3, :])
            Tx = 2.0 * mu * (nx * G[0:1, :] + ny * eps_xy)
            Ty = 2.0 * mu * (nx * eps_xy + ny * G[3:4, :])

        h_eff = h_perp_map[seg.vid_L]
        pen = gamma_n * mu / h_eff

        # Broadcast Tx, Ty across quadrature points
        Tx_q = np.repeat(Tx, len(pts), axis=0)
        Ty_q = np.repeat(Ty, len(pts), axis=0)

        A += -((Ux.T * wts) @ Tx_q + (Tx_q.T * wts) @ Ux) + pen * ((Ux.T * wts) @ Ux)
        A += -((Uy.T * wts) @ Ty_q + (Ty_q.T * wts) @ Uy) + pen * ((Uy.T * wts) @ Uy)
        S_bnd += (1.0 / h_eff) * (((Ux.T * wts) @ Ux) + ((Uy.T * wts) @ Uy))
        f_u += -(Tx_q.T @ (wts * gval[:, 0])) + pen * (Ux.T @ (wts * gval[:, 0]))
        f_u += -(Ty_q.T @ (wts * gval[:, 1])) + pen * (Uy.T @ (wts * gval[:, 1]))

        # Pressure Nitsche flux in b_h using actual H(div) velocity v_h (commuting with Q_h!)
        iq, [Nq] = Q.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        ix, [Nx] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        iy, [Ny] = Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        if len(iq):
            if len(ix):
                B[np.ix_(iq, ix)] += (Nq.T * wts) @ (nx * Nx)
            if len(iy):
                B[np.ix_(iq, nvx + iy)] += (Nq.T * wts) @ (ny * Ny)
            f_p[iq] += Nq.T @ (wts * (nx * gval[:, 0] + ny * gval[:, 1]))

    # 4. Optional Neumann traction terms
    for seg in neumann_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        pts = np.column_stack([x0 + gp * (x1 - x0), y0 + gp * (y1 - y0)])
        wts = gw * L
        tval = seg.g_fn(pts)
        Ux, Uy = eval_lifted_u_2d(wg, seg.vid_L, pts)
        f_u += Ux.T @ (wts * tval[:, 0]) + Uy.T @ (wts * tval[:, 1])

    Mp = assemble_mass_matrix_2d(Q)
    C_comp = (1.0 / lam) * Mp if (herrmann and lam is not None and lam < 1e15) else np.zeros((nq, nq))
    M_korn = (A_bulk / max(mu, 1e-30)) + (S_g / max(eta * mu, 1e-30)) + S_bnd
    return {
        "A": 0.5 * (A + A.T),
        "A_bulk": 0.5 * (A_bulk + A_bulk.T),
        "S_g": 0.5 * (S_g + S_g.T),
        "S_bnd": 0.5 * (S_bnd + S_bnd.T),
        "M_korn": 0.5 * (M_korn + M_korn.T),
        "B": B,
        "B0": B0,
        "Mp": Mp,
        "C_comp": C_comp,
        "f_u": f_u,
        "f_p": f_p,
    }


def build_branch_mean_constraints(poset: GraphPoset2D, Q) -> np.ndarray:
    """One zero-mean pressure constraint per connected component of G_L."""
    gl = poset.levels[-1]
    comps = connected_vertex_components(poset)
    C = np.zeros((len(comps), Q.n_dof), dtype=float)
    for m, comp in enumerate(comps):
        for vid in comp:
            v = gl.vertices[vid]
            iq, [Nq] = Q.eval_on_vertex(vid, v.quad_pts, max_deriv=0)
            if len(iq):
                C[m, iq] += Nq.T @ v.quad_wts
    return C


def solve_and_eval_p1(
    poset: GraphPoset2D,
    Vx,
    Vy,
    Q,
    wg: Dict[str, object],
    sys_dict: Dict[str, np.ndarray],
    Cu: np.ndarray,
    Cp: np.ndarray,
    u_ex_fn: Callable[[np.ndarray], np.ndarray],
    grad_u_ex_fn: Callable[[np.ndarray], np.ndarray],
    p_ex_fn: Callable[[np.ndarray], np.ndarray],
    pure_dirichlet: bool = True,
    herrmann_lam: Optional[float] = None,
    nonsym_b0: bool = False,
) -> Dict[str, float]:
    Ar = Cu.T @ sys_dict["A"] @ Cu
    Ar = 0.5 * (Ar + Ar.T)
    Br = Cp.T @ sys_dict["B"] @ Cu
    B0r = Cp.T @ sys_dict["B0"] @ Cu
    Mpr = Cp.T @ sys_dict["Mp"] @ Cp
    Mpr = 0.5 * (Mpr + Mpr.T)
    Cr = Cp.T @ sys_dict["C_comp"] @ Cp
    fur = Cu.T @ sys_dict["f_u"]
    fpr = Cp.T @ sys_dict["f_p"]
    if nonsym_b0:
        fpr = np.zeros_like(fpr)

    evA = linalg.eigvalsh(Ar)
    lminA = float(evA[0])
    condA = float(evA[-1] / max(evA[0], 1e-30)) if evA[0] > 0 else float("inf")

    n_u, n_q = Ar.shape[0], Mpr.shape[0]
    B_cont = B0r if nonsym_b0 else Br

    # Compute inf-sup beta_h (projected onto zero-mean per branch if pure_dirichlet)
    if pure_dirichlet and herrmann_lam is None:
        C_mean = build_branch_mean_constraints(poset, Q) @ Cp
        Q_null = linalg.null_space(C_mean)
        S = Br @ linalg.solve(Ar, Br.T, assume_a="pos")
        S = 0.5 * (S + S.T)
        beta_h = float(np.sqrt(max(0.0, float(linalg.eigvalsh(Q_null.T @ S @ Q_null, Q_null.T @ Mpr @ Q_null)[0]))))
        nn = C_mean.shape[0]
        if nonsym_b0:
            # Exact (b_h, b_0) saddle-point with branch flux multiplier -B0r.T @ 1_m so B0r u == 0 identically!
            # Build branch indicator matrix E_br (n_q, nn) for constant pressure 1 on each branch
            comps = connected_vertex_components(poset)
            gl_loc = poset.levels[-1]
            E_br = np.zeros((Q.n_dof, nn), dtype=float)
            for m_idx, comp in enumerate(comps):
                for vid in comp:
                    iq_v, _ = Q.eval_on_vertex(vid, gl_loc.vertices[vid].quad_pts[:1], max_deriv=0)
                    E_br[iq_v, m_idx] = 1.0
            # Project onto master Q_h^m: since Cp reproduces constants, 1_m in master DOFs is just indicator of branch masters
            E_br_m = np.linalg.lstsq(Cp, E_br, rcond=None)[0]
            C_flux = -(B0r.T @ E_br_m)  # (n_u, nn): enforces int_{Gamma_{D,m}} v.n ds
            K = np.block([
                [Ar, Br.T, C_flux],
                [B0r, np.zeros((n_q, n_q)), np.zeros((n_q, nn))],
                [np.zeros((nn, n_u)), C_mean, np.zeros((nn, nn))],
            ])
        else:
            K = np.block([
                [Ar, Br.T, np.zeros((n_u, nn))],
                [Br, -Cr, C_mean.T],
                [np.zeros((nn, n_u)), C_mean, np.zeros((nn, nn))],
            ])
        rhs = np.concatenate([fur, fpr, np.zeros(nn)])
    else:
        S = Br @ linalg.solve(Ar, Br.T, assume_a="pos")
        S = 0.5 * (S + S.T)
        if pure_dirichlet:
            C_mean = build_branch_mean_constraints(poset, Q) @ Cp
            Q_null = linalg.null_space(C_mean)
            beta_h = float(np.sqrt(max(0.0, float(linalg.eigvalsh(Q_null.T @ S @ Q_null, Q_null.T @ Mpr @ Q_null)[0]))))
        else:
            beta_h = float(np.sqrt(max(0.0, float(linalg.eigvalsh(S, Mpr)[0]))))
        K = np.block([[Ar, Br.T], [B_cont, -Cr]])
        rhs = np.concatenate([fur, fpr])

    sol = linalg.solve(K, rhs)
    u_full = Cu @ sol[:n_u]
    p_full = Cp @ sol[n_u : n_u + n_q]

    # Evaluate L2 velocity error (reconstructed u_tilde), H1 error (G_h), p L2 error, and ||div u_h||_L2
    gl = poset.levels[-1]
    eu2 = ru2 = eg2 = rg2 = ep2 = rp2 = div2 = 0.0
    p_mean_num = p_mean_ex = area_tot = 0.0
    for v in gl.vertices:
        w = v.quad_wts
        iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        ph = Nq @ p_full[iq]
        pe = p_ex_fn(v.quad_pts)
        p_mean_num += float(np.sum(w * ph))
        p_mean_ex += float(np.sum(w * pe))
        area_tot += float(np.sum(w))
    p_shift = (p_mean_num - p_mean_ex) / max(area_tot, 1e-15) if (pure_dirichlet and herrmann_lam is None) else 0.0

    G_mat = wg["G_mat"]
    for v in gl.vertices:
        w = v.quad_wts
        Ux, Uy = eval_lifted_u_2d(wg, v.vid, v.quad_pts)
        uhx = Ux @ u_full
        uhy = Uy @ u_full
        ue = u_ex_fn(v.quad_pts)
        eu2 += float(np.sum(w * ((uhx - ue[:, 0]) ** 2 + (uhy - ue[:, 1]) ** 2)))
        ru2 += float(np.sum(w * (ue[:, 0] ** 2 + ue[:, 1] ** 2)))

        Gh = G_mat[v.vid] @ u_full  # [Gxx, Gxy, Gyx, Gyy]
        ge = grad_u_ex_fn(v.quad_pts)  # (nq, 4)
        eg2 += float(np.sum(w * np.sum((Gh[None, :] - ge) ** 2, axis=1)))
        rg2 += float(np.sum(w * np.sum(ge ** 2, axis=1)))

        iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        ph = Nq @ p_full[iq] - p_shift
        pe = p_ex_fn(v.quad_pts)
        ep2 += float(np.sum(w * ((ph - pe) ** 2)))
        rp2 += float(np.sum(w * (pe ** 2)))

        div_v = float(Gh[0] + Gh[3])
        div2 += float(v.area) * (div_v ** 2)

    return {
        "u_L2": math.sqrt(eu2 / max(ru2, 1e-30)),
        "u_H1": math.sqrt(eg2 / max(rg2, 1e-30)),
        "p_L2": math.sqrt(ep2 / max(rp2, 1e-30)) if rp2 > 1e-20 else math.sqrt(ep2),
        "div_L2": math.sqrt(div2),
        "beta_h": beta_h,
        "lminA": lminA,
        "condA": condA,
        "u_full": u_full,
        "p_full": p_full,
    }


# ---------------------------------------------------------------------------
# TEST 1: Cut-Cell Rigid Rotation & Linear Shear Exactness (2D & 3D)
# ---------------------------------------------------------------------------

def test_1_cut_cell_linear_exactness():
    print("=" * 96)
    print("TEST 1 (R2-6 / FATAL-B1): Cut-Cell Rigid Rotation u=(y,-x) & Shear u=(y,0) Exactness (2D & 3D)")
    print("=" * 96)

    print("\n--- 1A. 2D Straight, Diagonal, and Circular Cuts across eps in {0.5, 1e-2, 1e-6} ---")
    print(f"  {'Geometry':22s} | {'eps':>7s} | {'comm_res':>8s} | {'P1_repro':>8s} | {'||eps_G||_F':>11s} | {'|G-grad|_inf':>12s} | {'s_G(rot)':>9s} | {'|u~-g|_GD':>9s}")

    rot_fn = lambda pts: np.column_stack([pts[:, 1], -pts[:, 0]])
    shear_fn = lambda pts: np.column_stack([pts[:, 1], np.zeros(len(pts))])
    grad_rot = np.array([0.0, 1.0, -1.0, 0.0])
    grad_shear = np.array([0.0, 1.0, 0.0, 0.0])

    cases = []
    # Straight cut: [0, 1] x [0, 0.75 + eps*0.25] on 4x4 grid
    for eps in [0.5, 1e-2, 1e-6]:
        ymax = 0.75 + eps * 0.25
        poly = [(0.0, 0.0), (1.0, 0.0), (1.0, ymax), (0.0, ymax)]
        cases.append(("Straight cut 4x4", eps, poly, 4, 4))
    # Diagonal cut: polygon cut by x + y <= 1.5 + eps*0.25 on 4x4 grid (creates tiny triangle at top-right!)
    for eps in [0.5, 1e-2, 1e-6]:
        c_diag = 1.5 + eps * 0.25
        poly = [(0.0, 0.0), (1.0, 0.0), (1.0, c_diag - 1.0), (c_diag - 1.0, 1.0), (0.0, 1.0)]
        cases.append(("Diagonal cut 4x4", eps, poly, 4, 4))
    # Circular cut: 64-gon circle with radius varied so outer boundary cells hit eps ~ 0.5, 1e-2, 1e-6!
    for eps, rad in [(0.5, 0.43), (1e-2, 0.375 + 0.002), (1e-6, 0.375 + 1e-6)]:
        ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        poly = [(0.5 + rad * math.cos(a), 0.5 + rad * math.sin(a)) for a in ang]
        cases.append(("Circle 64-gon 8x8", eps, poly, 8, 8))

    for label, eps, poly, nx, ny in cases:
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
        poset = build_graph_poset_2d(dom, nx, ny, max_level=0, quad_order=4)
        U0 = [list(range(len(poset.levels[0].vertices)))]
        Vx = build_dthb_aniso_2d(poset, 1, 0, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset, 0, 1, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset, 0, 0, U0, diversified=True)
        ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
        wg = build_p1_weak_gradient_2d(poset, Vx, Vy, ext["roots"], ext["root_of"])

        # Project rigid rotation u = (y, -x) onto master RT_0 DOFs and extend via Cu!
        Pu = ext["Pu_p1"]  # columns: [1, x, y] for Vx, [1, x, y] for Vy
        u_rot_exact = Pu[:, 2] - Pu[:, 4]     # (y, -x)
        u_rot_ext = ext["Cu"] @ u_rot_exact[ext["mu_ids"]]
        u_sh_exact = Pu[:, 2]                 # (y, 0)
        u_sh_ext = ext["Cu"] @ u_sh_exact[ext["mu_ids"]]

        # Check G_h and eps_G across ALL vertices (uncut AND cut!)
        gl = poset.levels[-1]
        max_eps_rot = 0.0
        max_grad_err = 0.0
        for v in gl.vertices:
            G_rot = wg["G_mat"][v.vid] @ u_rot_ext
            eps_rot = np.array([[G_rot[0], 0.5 * (G_rot[1] + G_rot[2])], [0.5 * (G_rot[1] + G_rot[2]), G_rot[3]]])
            max_eps_rot = max(max_eps_rot, float(np.linalg.norm(eps_rot, "fro")))
            max_grad_err = max(max_grad_err, float(np.max(np.abs(G_rot - grad_rot))))
            G_sh = wg["G_mat"][v.vid] @ u_sh_ext
            max_grad_err = max(max_grad_err, float(np.max(np.abs(G_sh - grad_shear))))

        # Check unsquared jump norm s_jump^{1/2} directly via sum-of-squares and Nitsche boundary residual ||u_tilde - g||_{Gamma_D}
        d_segs, _ = extract_polygon_boundary_segments(poset, [poly], rot_fn)
        h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
        sys_h = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, lambda pts: np.zeros((len(pts), 2)), d_segs, h_perp, herrmann=True)
        gp, gw = _gauss_1d(3)
        s_jump_sq = 0.0
        for edge in gl.edges:
            h_e = gl.hx if edge.axis == 0 else gl.hy
            for a, b in edge.intervals:
                L_e = b - a
                if L_e < 1e-13:
                    continue
                t_e = a + gp * L_e
                w_e = gw * L_e
                pts_e = np.column_stack([np.full_like(t_e, edge.coord), t_e]) if edge.axis == 0 else np.column_stack([t_e, np.full_like(t_e, edge.coord)])
                Uxu, Uyu = eval_lifted_u_2d(wg, edge.u, pts_e)
                Uxv, Uyv = eval_lifted_u_2d(wg, edge.v, pts_e)
                jx = (Uxu - Uxv) @ u_rot_ext
                jy = (Uyu - Uyv) @ u_rot_ext
                s_jump_sq += float(np.sum(w_e * (jx ** 2 + jy ** 2))) / h_e
        s_jump_sqrt = math.sqrt(max(0.0, s_jump_sq))
        gd_err2 = 0.0
        for seg in d_segs:
            L = math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1])
            pts = np.column_stack([seg.p0[0] + gp * (seg.p1[0] - seg.p0[0]), seg.p0[1] + gp * (seg.p1[1] - seg.p0[1])])
            wts = gw * L
            Ux, Uy = eval_lifted_u_2d(wg, seg.vid_L, pts)
            gv = rot_fn(pts)
            gd_err2 += float(np.sum(wts * ((Ux @ u_rot_ext - gv[:, 0]) ** 2 + (Uy @ u_rot_ext - gv[:, 1]) ** 2)))

        print(
            f"  {label:22s} | {eps:7.1e} | {ext['comm_res']:8.1e} | {ext['p1_repro_res']:8.1e} | "
            f"{max_eps_rot:11.2e} | {max_grad_err:12.2e} | {s_jump_sqrt:9.2e} | {math.sqrt(gd_err2):9.2e}"
        )

    # 1B. 3D Cut/Baffled Rigid Rotation u = (y, -x, 0) & Linear Shear u = (z, 0, 0)
    print("\n--- 1B. 3D Baffled & Sliver-Cut Rigid Rotation u=(y,-x,0) & Shear u=(z,0,0) ---")
    for eps in [0.5, 1e-2, 1e-6]:
        # 3D baffled box with zero-thickness baffle at z = 0.5 + eps*(1/6) on 3x3x6 grid
        # (so BOTH upper and lower branches have >= 2 uncut root layers in z + a sliver layer!)
        z_baf = 0.5 + eps * (1.0 / 6.0)
        baffles = [(2, z_baf, 0.0, 1.0, 0.0, 1.0)]
        poset3d = build_baffled_box_poset_3d((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), baffles, 3, 3, 6, max_level=0, quad_1d_n=2)
        gl3 = poset3d.levels[0]
        U0 = [list(range(len(gl3.vertices)))]
        Vx = build_dthb_aniso_3d(poset3d, 1, 0, 0, U0, diversified=True)
        Vy = build_dthb_aniso_3d(poset3d, 0, 1, 0, U0, diversified=True)
        Vz = build_dthb_aniso_3d(poset3d, 0, 0, 1, U0, diversified=True)
        Q = build_dthb_aniso_3d(poset3d, 0, 0, 0, U0, diversified=True)
        ext3 = build_p1_commuting_p1exact_3d(Vx, Vy, Vz, Q, eta0=0.99)
        wg3 = build_p1_weak_gradient_3d(poset3d, Vx, Vy, Vz, ext3["roots"], ext3["root_of"])

        Pu3 = ext3["Pu_p1"]  # 12 cols: [1,x,y,z] x 3
        u_rot3 = Pu3[:, 2] - Pu3[:, 5]  # (y, -x, 0)
        u_rot3_ext = ext3["Cu"] @ u_rot3[ext3["mu_ids"]]
        u_sh3 = Pu3[:, 3]  # (z, 0, 0)
        u_sh3_ext = ext3["Cu"] @ u_sh3[ext3["mu_ids"]]

        G_rot_ex = np.array([0, 1, 0, -1, 0, 0, 0, 0, 0], dtype=float)
        G_sh_ex = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float)
        max_eps3 = 0.0
        max_gerr3 = 0.0
        for v in gl3.vertices:
            Gr = (wg3["G_mat"][v.vid] @ u_rot3_ext).reshape(3, 3)
            eps3 = 0.5 * (Gr + Gr.T)
            max_eps3 = max(max_eps3, float(np.linalg.norm(eps3, "fro")))
            max_gerr3 = max(max_gerr3, float(np.max(np.abs(Gr.ravel() - G_rot_ex))))
            Gs = wg3["G_mat"][v.vid] @ u_sh3_ext
            max_gerr3 = max(max_gerr3, float(np.max(np.abs(Gs - G_sh_ex))))
        print(
            f"  3D Baffle+Sliver 3x3x6 | eps={eps:7.1e} | comm_res={ext3['comm_res']:.1e} | "
            f"P1_repro={ext3['p1_repro_res']:.1e} | max||eps_G||_F={max_eps3:.2e} | max|G-grad|={max_gerr3:.2e} | max_path={ext3['max_path']}"
        )

    # 1C. Cut-Cell [P_1]^d PDE Patch Test (verifies interior-face SIP-DG consistency!)
    print("\n--- 1C. Cut-Cell [P_1]^d PDE Patch Test (NonSym (b_h, b_0), g_u = g_p = 0) ---")
    ang_p = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    poly_c_p = [(0.5 + 0.42 * float(np.cos(a)), 0.5 + 0.42 * float(np.sin(a))) for a in ang_p]
    poly_d_p = [(0.0, 0.0), (0.85, 0.0), (0.85, 0.42), (0.42, 0.85), (0.0, 0.85)]
    for label_p, poly_p, nx_p, herr_flag, u_fn, g_fn in [
        ("DiagCut 6x6 Stokes (y,0)", poly_d_p, 6, False,
         lambda pts: np.column_stack([pts[:, 1], np.zeros(len(pts))]),
         lambda pts: np.tile([0.0, 1.0, 0.0, 0.0], (len(pts), 1))),
        ("DiagCut 6x6 Stokes (y,-x)", poly_d_p, 6, False,
         lambda pts: np.column_stack([pts[:, 1], -pts[:, 0]]),
         lambda pts: np.tile([0.0, 1.0, -1.0, 0.0], (len(pts), 1))),
        ("Circle 8x8 Herrmann (y,x)", poly_c_p, 8, True,
         lambda pts: np.column_stack([pts[:, 1], pts[:, 0]]),
         lambda pts: np.tile([0.0, 1.0, 1.0, 0.0], (len(pts), 1))),
    ]:
        dom_p = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly_p])
        pos_p = build_graph_poset_2d(dom_p, nx_p, nx_p, max_level=0, quad_order=4)
        U0_p = [list(range(len(pos_p.levels[0].vertices)))]
        Vx_p = build_dthb_aniso_2d(pos_p, 1, 0, U0_p, diversified=True)
        Vy_p = build_dthb_aniso_2d(pos_p, 0, 1, U0_p, diversified=True)
        Q_p = build_dthb_aniso_2d(pos_p, 0, 0, U0_p, diversified=True)
        ext_p = build_p1_commuting_p1exact_2d(Vx_p, Vy_p, Q_p, eta0=0.99)
        wg_p = build_p1_weak_gradient_2d(pos_p, Vx_p, Vy_p, ext_p["roots"], ext_p["root_of"])
        ds_p, _ = extract_polygon_boundary_segments(pos_p, [poly_p], u_fn)
        hp_p = compute_aggregate_h_perp_2d(pos_p, ext_p["root_of"], ds_p)
        sys_p = assemble_p1_lifted_2d(
            pos_p, Vx_p, Vy_p, Q_p, wg_p, lambda pts: np.zeros((len(pts), 2)),
            ds_p, hp_p, eta=6.0, gamma_n=25.0, herrmann=herr_flag,
        )
        # Solve NonSym (b_h, b_0) with sparse boundary-flux multiplier
        Cu_p, Cp_p = ext_p["Cu"], ext_p["Cp"]
        Ar_p = 0.5 * (Cu_p.T @ sys_p["A"] @ Cu_p + (Cu_p.T @ sys_p["A"] @ Cu_p).T)
        Bh_p = Cp_p.T @ sys_p["B"] @ Cu_p
        B0_p = Cp_p.T @ sys_p["B0"] @ Cu_p
        Mp_p = 0.5 * (Cp_p.T @ sys_p["Mp"] @ Cp_p + (Cp_p.T @ sys_p["Mp"] @ Cp_p).T)
        nu_p, nq_p = Ar_p.shape[0], B0_p.shape[0]
        C_m = build_branch_mean_constraints(pos_p, Q_p) @ Cp_p
        flux_c = (B0_p.T @ np.ones((nq_p, 1)))
        K_ns = np.block([
            [Ar_p, Bh_p.T, flux_c],
            [B0_p, np.zeros((nq_p, nq_p)), np.zeros((nq_p, 1))],
            [np.zeros((1, nu_p)), C_m[:1, :], np.zeros((1, 1))],
        ])
        rhs_ns = np.concatenate([Cu_p.T @ sys_p["f_u"], np.zeros(nq_p + 1)])
        sol_ns = linalg.solve(K_ns, rhs_ns)
        u_ns = Cu_p @ sol_ns[:nu_p]
        p_ns = Cp_p @ sol_ns[nu_p : nu_p + nq_p]
        # Measure momentum residual of exact interpolant AND PDE solution errors
        u_ex_vec = ext_p["Pu_p1"] @ np.array(
            [0, 0, 1, 0, 0, 0] if "(y,0)" in label_p else ([0, 0, 1, 0, -1, 0] if "(y,-x)" in label_p else [0, 0, 1, 0, 1, 0]),
            dtype=float,
        )
        mom_res = float(np.max(np.abs(Ar_p @ u_ex_vec[ext_p["mu_ids"]] - Cu_p.T @ sys_p["f_u"])))
        eu2 = ep2 = 0.0
        for v in pos_p.levels[-1].vertices:
            w = v.quad_wts
            Ux, Uy = eval_lifted_u_2d(wg_p, v.vid, v.quad_pts)
            iq, [Nq] = Q_p.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            ue = u_fn(v.quad_pts)
            eu2 += float(np.sum(w * ((Ux @ u_ns - ue[:, 0]) ** 2 + (Uy @ u_ns - ue[:, 1]) ** 2)))
            ep2 += float(np.sum(w * ((Nq @ p_ns[iq]) ** 2)))
        print(f"  {label_p:26s} | mom_res={mom_res:.2e} | u_L2={math.sqrt(eu2):.2e} | p_L2={math.sqrt(ep2):.2e}")


# ---------------------------------------------------------------------------
# TEST 2: Cut-Cell p=1 Lifted Stokes PDE Solves (Corner Sliver, Diagonal, Circle, Baffle)
# ---------------------------------------------------------------------------

def test_2_cut_cell_stokes_solves():
    print("\n" + "=" * 96)
    print("TEST 2 (R2-6): Actual p=1 Lifted Weak-Gradient Stokes PDE Solves (g_u = g_p = 0, Aggregate h_perp)")
    print("=" * 96)

    # Smooth divergence-free Stokes vortex solution:
    # u_x = sin(pi x) cos(pi y), u_y = -cos(pi x) sin(pi y), p = cos(pi x) cos(pi y)
    # -Delta u + grad p = (2 pi^2 sin(pi x) cos(pi y) - pi sin(pi x) cos(pi y),
    #                     -2 pi^2 cos(pi x) sin(pi y) - pi cos(pi x) sin(pi y))
    pi = math.pi
    def u_vortex(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([np.sin(pi * x) * np.cos(pi * y), -np.cos(pi * x) * np.sin(pi * y)])
    def grad_vortex(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([
            pi * np.cos(pi * x) * np.cos(pi * y),
            -pi * np.sin(pi * x) * np.sin(pi * y),
            pi * np.sin(pi * x) * np.sin(pi * y),
            -pi * np.cos(pi * x) * np.cos(pi * y),
        ])
    def p_vortex(pts):
        x, y = pts[:, 0], pts[:, 1]
        return np.cos(pi * x) * np.cos(pi * y)
    def f_vortex(pts):
        x, y = pts[:, 0], pts[:, 1]
        fx = (2.0 * pi * pi - pi) * np.sin(pi * x) * np.cos(pi * y)
        fy = (-2.0 * pi * pi - pi) * np.cos(pi * x) * np.sin(pi * y)
        return np.column_stack([fx, fy])

    # 2A. Corner-sliver sweep eps in {0.5, 1e-1, 1e-2, 1e-4, 1e-6} on 6x6 grid
    print("\n--- 2A. Corner-Sliver Sweep (Domain (0, 5/6 + eps*h)^2 on 6x6 grid, g_u = g_p = 0) ---")
    print(f"  {'eps':>8s} | {'u_L2':>9s} | {'u_H1(G)':>9s} | {'p_L2':>9s} | {'beta_h':>8s} | {'kappa_2(A)':>10s} | {'||div u||_sym':>13s} | {'||div u||_b0':>12s}")
    for eps in [0.5, 1e-1, 1e-2, 1e-4, 1e-6]:
        h = 1.0 / 6.0
        L_dom = 5.0 * h + eps * h
        poly = [(0.0, 0.0), (L_dom, 0.0), (L_dom, L_dom), (0.0, L_dom)]
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
        poset = build_graph_poset_2d(dom, 6, 6, max_level=0, quad_order=4)
        U0 = [list(range(len(poset.levels[0].vertices)))]
        Vx = build_dthb_aniso_2d(poset, 1, 0, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset, 0, 1, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset, 0, 0, U0, diversified=True)
        ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
        wg = build_p1_weak_gradient_2d(poset, Vx, Vy, ext["roots"], ext["root_of"])
        d_segs, _ = extract_polygon_boundary_segments(poset, [poly], u_vortex)
        h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
        sys_s = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, f_vortex, d_segs, h_perp, eta=6.0, gamma_n=25.0, herrmann=False)
        res_sym = solve_and_eval_p1(poset, Vx, Vy, Q, wg, sys_s, ext["Cu"], ext["Cp"], u_vortex, grad_vortex, p_vortex, pure_dirichlet=True, nonsym_b0=False)
        res_b0 = solve_and_eval_p1(poset, Vx, Vy, Q, wg, sys_s, ext["Cu"], ext["Cp"], u_vortex, grad_vortex, p_vortex, pure_dirichlet=True, nonsym_b0=True)
        print(
            f"  {eps:8.1e} | {res_sym['u_L2']:9.3e} | {res_sym['u_H1']:9.3e} | {res_sym['p_L2']:9.3e} | "
            f"{res_sym['beta_h']:8.4f} | {res_sym['condA']:10.2e} | {res_sym['div_L2']:13.2e} | {res_b0['div_L2']:12.2e}"
        )

    # 2B. h-convergence on Diagonal Cut & Circular Cut (nx = 6, 12, 24)
    print("\n--- 2B. h-Convergence on Diagonal Cut & Circular Cut (p=1 Lifted G_h, g_u = g_p = 0) ---")
    diag_poly = [(0.0, 0.0), (0.91, 0.0), (0.91, 0.55), (0.55, 0.91), (0.0, 0.91)]
    ang = np.linspace(0.0, 2.0 * pi, 64, endpoint=False)
    circ_poly = [(0.5 + 0.42 * math.cos(a), 0.5 + 0.42 * math.sin(a)) for a in ang]

    for geom_name, poly in [("Diagonal-Cut Pentagon", diag_poly), ("Circle (64-gon, R=0.42)", circ_poly)]:
        print(f"\n  Geometry: {geom_name}")
        print(f"  {'nx':>4s} | {'u_L2':>9s} {'ord':>5s} | {'u_H1(G)':>9s} {'ord':>5s} | {'p_L2':>9s} {'ord':>5s} | {'beta_h':>7s} | {'kappa_2':>9s} | {'comm':>7s}")
        prev = None
        for nx in [6, 12, 24]:
            dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
            poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=4)
            U0 = [list(range(len(poset.levels[0].vertices)))]
            Vx = build_dthb_aniso_2d(poset, 1, 0, U0, diversified=True)
            Vy = build_dthb_aniso_2d(poset, 0, 1, U0, diversified=True)
            Q = build_dthb_aniso_2d(poset, 0, 0, U0, diversified=True)
            ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
            wg = build_p1_weak_gradient_2d(poset, Vx, Vy, ext["roots"], ext["root_of"])
            d_segs, _ = extract_polygon_boundary_segments(poset, [poly], u_vortex)
            h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
            sys_s = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, f_vortex, d_segs, h_perp, eta=6.0, gamma_n=25.0, herrmann=False)
            res = solve_and_eval_p1(poset, Vx, Vy, Q, wg, sys_s, ext["Cu"], ext["Cp"], u_vortex, grad_vortex, p_vortex, pure_dirichlet=True)
            if prev is None:
                o_u = o_h = o_p = float("nan")
            else:
                o_u = math.log2(prev["u_L2"] / res["u_L2"])
                o_h = math.log2(prev["u_H1"] / res["u_H1"])
                o_p = math.log2(prev["p_L2"] / res["p_L2"])
            print(
                f"  {nx:4d} | {res['u_L2']:9.3e} {o_u:5.2f} | {res['u_H1']:9.3e} {o_h:5.2f} | "
                f"{res['p_L2']:9.3e} {o_p:5.2f} | {res['beta_h']:7.4f} | {res['condA']:9.2e} | {ext['comm_res']:7.1e}"
            )
            prev = res

    # 2C. Zero-thickness baffle (delta_gap = 0): top branch driven by Poiseuille, bottom branch zero!
    print("\n--- 2C. Zero-Thickness Baffle (delta_gap = 0, slit y=0.503 cutting odd row, p=1 Lifted G_h) ---")
    y_slit = 0.503
    poly_baf = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    slits_baf = [((0.0, y_slit), (1.0, y_slit))]

    def u_baf_ex(pts):
        out = np.zeros((len(pts), 2))
        m = pts[:, 1] > y_slit
        y = pts[m, 1]
        out[m, 0] = 4.0 * (y - y_slit) * (1.0 - y)
        return out
    def grad_baf_ex(pts):
        out = np.zeros((len(pts), 4))
        m = pts[:, 1] > y_slit
        y = pts[m, 1]
        out[m, 1] = 4.0 * (1.0 + y_slit - 2.0 * y)
        return out
    def p_baf_ex(pts):
        out = np.zeros(len(pts))
        m = pts[:, 1] > y_slit
        out[m] = 8.0 * (1.0 - pts[m, 0])
        return out
    zero_f = lambda pts: np.zeros((len(pts), 2))

    for nx in [5, 10, 20]:
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly_baf], slits=slits_baf)
        poset = build_graph_poset_2d(dom, nx, nx, max_level=0, quad_order=4)
        U0 = [list(range(len(poset.levels[0].vertices)))]
        Vx = build_dthb_aniso_2d(poset, 1, 0, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset, 0, 1, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset, 0, 0, U0, diversified=True)
        ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
        wg = build_p1_weak_gradient_2d(poset, Vx, Vy, ext["roots"], ext["root_of"])
        # Right side x=1 is traction-free Neumann!
        d_segs, n_segs = extract_polygon_boundary_segments(
            poset, [poly_baf], u_baf_ex, slits=slits_baf,
            neumann_pred=lambda mx, my, nx_o, ny_o: abs(mx - 1.0) < 1e-8 and nx_o > 0.5,
        )
        h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
        sys_b = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, zero_f, d_segs, h_perp, eta=6.0, gamma_n=25.0, herrmann=False)
        res = solve_and_eval_p1(poset, Vx, Vy, Q, wg, sys_b, ext["Cu"], ext["Cp"], u_baf_ex, grad_baf_ex, p_baf_ex, pure_dirichlet=False)
        # Measure exact cross-slit leakage in bottom branch (y < y_slit)
        gl = poset.levels[-1]
        leak_u = leak_p = 0.0
        for v in gl.vertices:
            if float(np.mean(v.quad_pts[:, 1])) < y_slit:
                Ux, Uy = eval_lifted_u_2d(wg, v.vid, v.quad_pts)
                iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                leak_u = max(leak_u, float(np.max(np.hypot(Ux @ res["u_full"], Uy @ res["u_full"]))))
                leak_p = max(leak_p, float(np.max(np.abs(Nq @ res["p_full"][iq]))))
        print(
            f"  Baffle {nx:2d}x{nx:2d} | u_L2={res['u_L2']:.3e} | u_H1={res['u_H1']:.3e} | p_L2={res['p_L2']:.3e} | "
            f"beta_h={res['beta_h']:.4f} | leak_u={leak_u:.2e} | leak_p={leak_p:.2e}"
        )

    # 2D. Actual 3D Cut-Cell + Zero-Thickness Baffle p=1 Lifted Stokes PDE Solve!
    print("\n--- 2D. Actual 3D Baffled & Sliver-Cut p=1 Lifted Stokes PDE Solve (g_u = g_p = 0) ---")
    # 3D baffled box [0,1]^3 with zero-thickness baffle at z = z_baf = 0.5 + eps*(1/6) (3x3x6 grid).
    # Upper branch (z > z_baf): exact 3D Poiseuille u_x(z) = 4*(z - z_baf)*(1 - z), u_y=u_z=0, p(x) = 8*(1 - x).
    # Lower branch (z < z_baf): zero data -> must produce exact 0.00e+00 cross-baffle leakage!
    g1p, g1w = _gauss_1d(2)
    for eps in [0.5, 1e-2, 1e-6]:
        z_baf = 0.5 + eps * (1.0 / 6.0)
        baffles = [(2, z_baf, 0.0, 1.0, 0.0, 1.0)]
        poset3d = build_baffled_box_poset_3d((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), baffles, 3, 3, 6, max_level=0, quad_1d_n=2)
        gl3 = poset3d.levels[0]
        U0 = [list(range(len(gl3.vertices)))]
        Vx = build_dthb_aniso_3d(poset3d, 1, 0, 0, U0, diversified=True)
        Vy = build_dthb_aniso_3d(poset3d, 0, 1, 0, U0, diversified=True)
        Vz = build_dthb_aniso_3d(poset3d, 0, 0, 1, U0, diversified=True)
        Q = build_dthb_aniso_3d(poset3d, 0, 0, 0, U0, diversified=True)
        ext3 = build_p1_commuting_p1exact_3d(Vx, Vy, Vz, Q, eta0=0.99)
        wg3 = build_p1_weak_gradient_3d(poset3d, Vx, Vy, Vz, ext3["roots"], ext3["root_of"])

        nvx, nvy, nvz = Vx.n_dof, Vy.n_dof, Vz.n_dof
        nu3, nq3 = nvx + nvy + nvz, Q.n_dof
        A3 = np.zeros((nu3, nu3), dtype=float)
        B3 = np.zeros((nq3, nu3), dtype=float)
        fu3 = np.zeros(nu3, dtype=float)
        fp3 = np.zeros(nq3, dtype=float)
        G3 = wg3["G_mat"]
        Uc3 = wg3["Uc"]
        cen3 = wg3["centers"]

        def _eval_u3(vid, pts):
            c = cen3[vid]
            dx = pts[:, 0:1] - c[0]
            dy = pts[:, 1:2] - c[1]
            dz = pts[:, 2:3] - c[2]
            G = G3[vid]
            U0 = Uc3[vid, 0:1, :] + dx * G[0:1, :] + dy * G[1:2, :] + dz * G[2:3, :]
            U1 = Uc3[vid, 1:2, :] + dx * G[3:4, :] + dy * G[4:5, :] + dz * G[5:6, :]
            U2 = Uc3[vid, 2:3, :] + dx * G[6:7, :] + dy * G[7:8, :] + dz * G[8:9, :]
            return U0, U1, U2

        # Volume bulk + divergence
        for v in gl3.vertices:
            A3 += float(v.volume) * (G3[v.vid].T @ G3[v.vid])
            w = v.quad_wts
            iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            ix, [_, Nxx, _, _] = Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
            iy, [_, _, Nyy, _] = Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
            iz, [_, _, _, Nzz] = Vz.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
            if len(iq):
                B3[np.ix_(iq, ix)] += -((Nq.T * w) @ Nxx)
                B3[np.ix_(iq, nvx + iy)] += -((Nq.T * w) @ Nyy)
                B3[np.ix_(iq, nvx + nvy + iz)] += -((Nq.T * w) @ Nzz)

        # Interior E_L face jumps s_G
        seen_e = set()
        h_axes = [gl3.hx, gl3.hy, gl3.hz]
        for u_vid, vu in enumerate(gl3.vertices):
            bu = vu.sub_box
            iu, ju, ku = vu.cell_ijk
            for v_vid in gl3.adj[u_vid]:
                ek = (min(u_vid, v_vid), max(u_vid, v_vid))
                if ek in seen_e:
                    continue
                seen_e.add(ek)
                vv = gl3.vertices[v_vid]
                bv = vv.sub_box
                di, dj, dk = vv.cell_ijk[0] - iu, vv.cell_ijk[1] - ju, vv.cell_ijk[2] - ku
                if abs(di) + abs(dj) + abs(dk) != 1:
                    continue
                axis = 0 if di != 0 else (1 if dj != 0 else 2)
                t_axes = [ax for ax in range(3) if ax != axis]
                fc = vu.box[2 * axis + (1 if (di + dj + dk) > 0 else 0)]
                a1, b1 = max(bu[2 * t_axes[0]], bv[2 * t_axes[0]]), min(bu[2 * t_axes[0] + 1], bv[2 * t_axes[0] + 1])
                a2, b2 = max(bu[2 * t_axes[1]], bv[2 * t_axes[1]]), min(bu[2 * t_axes[1] + 1], bv[2 * t_axes[1] + 1])
                if b1 - a1 <= 1e-12 or b2 - a2 <= 1e-12:
                    continue
                P1, P2 = np.meshgrid(a1 + g1p * (b1 - a1), a2 + g1p * (b2 - a2), indexing="ij")
                W1, W2 = np.meshgrid(g1w * (b1 - a1), g1w * (b2 - a2), indexing="ij")
                fpts = np.zeros((P1.size, 3))
                fpts[:, axis] = fc
                fpts[:, t_axes[0]] = P1.ravel()
                fpts[:, t_axes[1]] = P2.ravel()
                fw = (W1 * W2).ravel()
                u0u, u1u, u2u = _eval_u3(u_vid, fpts)
                u0v, u1v, u2v = _eval_u3(v_vid, fpts)
                J0, J1, J2 = u0u - u0v, u1u - u1v, u2u - u2v
                n_s = 1.0 if (di + dj + dk) > 0 else -1.0
                avg_T0 = np.repeat(0.5 * n_s * (G3[u_vid][axis : axis + 1, :] + G3[v_vid][axis : axis + 1, :]), len(fpts), axis=0)
                avg_T1 = np.repeat(0.5 * n_s * (G3[u_vid][3 + axis : 4 + axis, :] + G3[v_vid][3 + axis : 4 + axis, :]), len(fpts), axis=0)
                avg_T2 = np.repeat(0.5 * n_s * (G3[u_vid][6 + axis : 7 + axis, :] + G3[v_vid][6 + axis : 7 + axis, :]), len(fpts), axis=0)
                A3 += (6.0 / h_axes[axis]) * ((J0.T * fw) @ J0 + (J1.T * fw) @ J1 + (J2.T * fw) @ J2)
                A3 += -((J0.T * fw) @ avg_T0 + (avg_T0.T * fw) @ J0)
                A3 += -((J1.T * fw) @ avg_T1 + (avg_T1.T * fw) @ J1)
                A3 += -((J2.T * fw) @ avg_T2 + (avg_T2.T * fw) @ J2)

        # Dirichlet faces: all box faces EXCEPT right face x=1 (traction-free Neumann!), plus both sides of baffle z=z_baf
        # Aggregate h_{perp, A(r)} in 3D
        dir_faces_3d = []
        v_darea = {v.vid: 0.0 for v in gl3.vertices}
        for v in gl3.vertices:
            sb = v.sub_box
            cz_v = 0.5 * (sb[4] + sb[5])
            is_top = cz_v > z_baf
            # Check 6 sub_box faces
            for axis, side_idx, coord_val, n_sign in [
                (0, 0, 0.0, -1.0),
                (1, 2, 0.0, -1.0), (1, 3, 1.0, 1.0),
                (2, 4, 0.0, -1.0), (2, 5, 1.0, 1.0),
                (2, 4, z_baf, -1.0), (2, 5, z_baf, 1.0),
            ]:
                if abs(sb[side_idx] - coord_val) < 1e-11:
                    t_axes = [ax for ax in range(3) if ax != axis]
                    r1 = (sb[2 * t_axes[0]], sb[2 * t_axes[0] + 1])
                    r2 = (sb[2 * t_axes[1]], sb[2 * t_axes[1] + 1])
                    f_area = (r1[1] - r1[0]) * (r2[1] - r2[0])
                    if f_area > 1e-14:
                        dir_faces_3d.append((v.vid, axis, coord_val, r1, r2, n_sign, is_top))
                        v_darea[v.vid] += f_area

        agg_vol = {}
        agg_da = {}
        for v in gl3.vertices:
            r = ext3["root_of"][v.vid]
            agg_vol[r] = agg_vol.get(r, 0.0) + float(v.volume)
            agg_da[r] = agg_da.get(r, 0.0) + v_darea[v.vid]
        h_min3 = min(gl3.hx, gl3.hy, gl3.hz)
        h_perp3 = {
            v.vid: min(h_min3, agg_vol[ext3["root_of"][v.vid]] / max(agg_da[ext3["root_of"][v.vid]], 1e-14))
            if agg_da[ext3["root_of"][v.vid]] > 1e-14 else h_min3
            for v in gl3.vertices
        }

        for vid, axis, coord_val, r1, r2, n_sign, is_top in dir_faces_3d:
            t_axes = [ax for ax in range(3) if ax != axis]
            P1, P2 = np.meshgrid(r1[0] + g1p * (r1[1] - r1[0]), r2[0] + g1p * (r2[1] - r2[0]), indexing="ij")
            W1, W2 = np.meshgrid(g1w * (r1[1] - r1[0]), g1w * (r2[1] - r2[0]), indexing="ij")
            fpts = np.zeros((P1.size, 3))
            fpts[:, axis] = coord_val
            fpts[:, t_axes[0]] = P1.ravel()
            fpts[:, t_axes[1]] = P2.ravel()
            fw = (W1 * W2).ravel()
            gv = np.zeros((len(fpts), 3))
            if is_top:
                gv[:, 0] = 4.0 * (fpts[:, 2] - z_baf) * (1.0 - fpts[:, 2])
            U0, U1, U2 = _eval_u3(vid, fpts)
            G = G3[vid]
            T0 = np.repeat(n_sign * G[axis : axis + 1, :], len(fpts), axis=0)
            T1 = np.repeat(n_sign * G[3 + axis : 4 + axis, :], len(fpts), axis=0)
            T2 = np.repeat(n_sign * G[6 + axis : 7 + axis, :], len(fpts), axis=0)
            pen3 = 25.0 / h_perp3[vid]
            for Ua, Ta, ga in [(U0, T0, gv[:, 0]), (U1, T1, gv[:, 1]), (U2, T2, gv[:, 2])]:
                A3 += -((Ua.T * fw) @ Ta + (Ta.T * fw) @ Ua) + pen3 * ((Ua.T * fw) @ Ua)
                fu3 += -(Ta.T @ (fw * ga)) + pen3 * (Ua.T @ (fw * ga))
            iq, [Nq] = Q.eval_on_vertex(vid, fpts, max_deriv=0)
            sp_n = [Vx, Vy, Vz][axis]
            off_n = [0, nvx, nvx + nvy][axis]
            in_ids, [Nn] = sp_n.eval_on_vertex(vid, fpts, max_deriv=0)
            if len(iq):
                B3[np.ix_(iq, off_n + in_ids)] += (Nq.T * fw) @ (n_sign * Nn)
                fp3[iq] += Nq.T @ (fw * (n_sign * gv[:, axis]))

        Mp3 = assemble_mass_matrix_3d(Q)
        Cu3, Cp3 = ext3["Cu"], ext3["Cp"]
        Ar3 = 0.5 * ((Cu3.T @ A3 @ Cu3) + (Cu3.T @ A3 @ Cu3).T)
        Br3 = Cp3.T @ B3 @ Cu3
        Mpr3 = 0.5 * ((Cp3.T @ Mp3 @ Cp3) + (Cp3.T @ Mp3 @ Cp3).T)
        evA3 = linalg.eigvalsh(Ar3)
        S3 = 0.5 * (Br3 @ linalg.solve(Ar3, Br3.T, assume_a="pos") + (Br3 @ linalg.solve(Ar3, Br3.T, assume_a="pos")).T)
        beta3 = float(np.sqrt(max(0.0, float(linalg.eigvalsh(S3, Mpr3)[0]))))
        n_u3, n_q3 = Ar3.shape[0], Mpr3.shape[0]
        sol3 = linalg.solve(np.block([[Ar3, Br3.T], [Br3, np.zeros((n_q3, n_q3))]]), np.concatenate([Cu3.T @ fu3, Cp3.T @ fp3]))
        u3 = Cu3 @ sol3[:n_u3]
        p3 = Cp3 @ sol3[n_u3:]
        eu2 = ru2 = ep2 = rp2 = leak_u3 = leak_p3 = 0.0
        for v in gl3.vertices:
            w = v.quad_wts
            U0, U1, U2 = _eval_u3(v.vid, v.quad_pts)
            iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
            uh0, uh1, uh2 = U0 @ u3, U1 @ u3, U2 @ u3
            ph = Nq @ p3[iq]
            if 0.5 * (v.sub_box[4] + v.sub_box[5]) > z_baf:
                ue0 = 4.0 * (v.quad_pts[:, 2] - z_baf) * (1.0 - v.quad_pts[:, 2])
                pe = 8.0 * (1.0 - v.quad_pts[:, 0])
                eu2 += float(np.sum(w * ((uh0 - ue0) ** 2 + uh1 ** 2 + uh2 ** 2)))
                ru2 += float(np.sum(w * (ue0 ** 2)))
                ep2 += float(np.sum(w * ((ph - pe) ** 2)))
                rp2 += float(np.sum(w * (pe ** 2)))
            else:
                leak_u3 = max(leak_u3, float(np.max(np.sqrt(uh0 ** 2 + uh1 ** 2 + uh2 ** 2))))
                leak_p3 = max(leak_p3, float(np.max(np.abs(ph))))
        print(
            f"  3D Baffle 3x3x6 eps={eps:7.1e} | u_L2={math.sqrt(eu2/ru2):.3e} | p_L2={math.sqrt(ep2/rp2):.3e} | "
            f"beta_h={beta3:.4f} | kappa_2={evA3[-1]/evA3[0]:.2e} | leak_u={leak_u3:.2e} | leak_p={leak_p3:.2e}"
        )


# ---------------------------------------------------------------------------
# TEST 3: Incompressible Herrmann Elasticity (Benchmark B5, nu -> 0.49999)
# ---------------------------------------------------------------------------

def test_3_herrmann_elasticity_b5():
    print("\n" + "=" * 96)
    print("TEST 3 (R2-6 / Benchmark B5): Branched Cut Herrmann Elasticity (lambda/mu -> 5e4, nu -> 0.49999)")
    print("=" * 96)

    # 3A. Broken Korn Coercivity Cut-Uniformity Sweep (Corner Sliver, p=1 Herrmann, eps in [1e-6, 0.5])
    print("\n--- 3A. Cut-Uniform Broken Korn Coercivity (Corner Sliver, p=1 Herrmann) ---")
    for eps in [0.5, 1e-1, 1e-2, 1e-4, 1e-6]:
        h = 1.0 / 6.0
        L_dom = 5.0 * h + eps * h
        poly = [(0.0, 0.0), (L_dom, 0.0), (L_dom, L_dom), (0.0, L_dom)]
        dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly])
        poset = build_graph_poset_2d(dom, 6, 6, max_level=0, quad_order=4)
        U0 = [list(range(len(poset.levels[0].vertices)))]
        Vx = build_dthb_aniso_2d(poset, 1, 0, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset, 0, 1, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset, 0, 0, U0, diversified=True)
        ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
        wg = build_p1_weak_gradient_2d(poset, Vx, Vy, ext["roots"], ext["root_of"])
        d_segs, _ = extract_polygon_boundary_segments(poset, [poly], lambda pts: np.zeros((len(pts), 2)))
        h_perp = compute_aggregate_h_perp_2d(poset, ext["root_of"], d_segs)
        sys_h = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, lambda pts: np.zeros((len(pts), 2)), d_segs, h_perp, eta=6.0, gamma_n=25.0, herrmann=True)
        sys_s = assemble_p1_lifted_2d(poset, Vx, Vy, Q, wg, lambda pts: np.zeros((len(pts), 2)), d_segs, h_perp, eta=6.0, gamma_n=25.0, herrmann=False)
        AH = ext["Cu"].T @ sys_h["A"] @ ext["Cu"]
        AS = ext["Cu"].T @ sys_s["A"] @ ext["Cu"]
        MK = ext["Cu"].T @ sys_s["M_korn"] @ ext["Cu"]
        AH = 0.5 * (AH + AH.T)
        AS = 0.5 * (AS + AS.T)
        MK = 0.5 * (MK + MK.T)
        evH = linalg.eigvalsh(AH)
        # Generalized eigenvalue ratio min(A_H / A_S) and direct Eq. (broken_korn) ratio c_K = min(A_H / M_korn)
        c_K = float(linalg.eigvalsh(AH, AS)[0])
        c_K_dir = float(linalg.eigvalsh(AH, MK)[0])
        print(f"  eps={eps:7.1e} | lmin(A_H)={evH[0]:.4e} | kappa_2(A_H)={evH[-1]/evH[0]:.2e} | Korn ratio c_K = min(A_H/A_S) = {c_K:.4f} | direct c_K = {c_K_dir:.4f}")

    # 3B. Branched/Cut Domain Herrmann Elasticity Locking Sweep (lambda/mu in {1, 1e2, 1e4, 5e4})
    # Domain: [0, 0.92] x [0, 0.92] with zero-thickness baffle slit at y = 0.463 (cuts both right/top AND slit!)
    # Upper branch (y > y_slit): exact divergence-free elastic field:
    #   u_x = sin(pi x) sin(pi (y - y_slit) / H), wait: pick exact div u = -p / lam!
    #   Simple exact compressible/incompressible manufactured solution on upper branch:
    #   u_0 = (sin(pi x) cos(pi y), -cos(pi x) sin(pi y)) (div u_0 == 0!),
    #   p_ex = cos(pi x) cos(pi y),
    #   u_ex = u_0 + (1/lam) * (1/(2*pi)) * (sin(pi x) cos(pi y), cos(pi x) sin(pi y)) -> wait:
    #   Better: u_ex = (sin(pi x) cos(pi y), -cos(pi x) sin(pi y)) + (1/lam) * (x*(1-x), 0)? No, let's compute exact div!
    #   Take phi(x,y) = -cos(pi x) cos(pi y) / (2 pi^2): Delta phi = cos(pi x) cos(pi y) = p_ex!
    #   Set u_ex = u_divfree + (1/lam) * grad(phi) = u_divfree + (1/(2 pi lam)) * (sin(pi x) cos(pi y), cos(pi x) sin(pi y))?
    #   Check: div(grad phi) = Delta phi = +cos(pi x) cos(pi y) = +p_ex!
    #   We need div u_ex + (1/lam) p_ex = 0 => u_ex = u_divfree - (1/lam) * grad(phi)!
    #   Let's check:
    #     phi = -cos(pi x) cos(pi y) / (2 pi^2)
    #     grad(phi) = (sin(pi x) cos(pi y) / (2 pi),  cos(pi x) sin(pi y) / (2 pi))
    #     div(-grad(phi)) = -Delta phi = -cos(pi x) cos(pi y) = -p_ex => div(u_ex) + p_ex/lam = 0 EXACTLY!
    #   And check -2*mu*div(eps(u_ex)) + grad(p_ex) = f:
    #     Since 2*div(eps(u)) = Delta u + grad(div u):
    #     For u_divfree: Delta u_divfree = -2 pi^2 u_divfree, grad(div u_divfree) = 0.
    #     For u_c = -(1/lam) grad(phi): Delta u_c = -(1/lam) grad(Delta phi) = -(1/lam) grad(p_ex),
    #                                   grad(div u_c) = -(1/lam) grad(p_ex).
    #     So -mu * (Delta u_ex + grad(div u_ex)) + grad(p_ex)
    #        = 2*mu*pi^2 * u_divfree + (1 + 2*mu/lam) * grad(p_ex) !!
    #   EXACT ANALYTIC SOLUTION FOR EVERY lambda > 0 AND EVERY mu > 0!!
    print("\n--- 3B. Locking Immunity & Zero Cross-Slit Leakage on Branched Cut Domain (L=0.92, slit y=0.463) ---")
    pi = math.pi
    mu = 1.0
    L_dom = 0.92
    y_slit = 0.463
    poly_h = [(0.0, 0.0), (L_dom, 0.0), (L_dom, L_dom), (0.0, L_dom)]
    slits_h = [((0.0, y_slit), (L_dom, y_slit))]
    dom_h = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[poly_h], slits=slits_h)
    poset_h = build_graph_poset_2d(dom_h, 8, 8, max_level=0, quad_order=4)
    U0 = [list(range(len(poset_h.levels[0].vertices)))]
    Vx = build_dthb_aniso_2d(poset_h, 1, 0, U0, diversified=True)
    Vy = build_dthb_aniso_2d(poset_h, 0, 1, U0, diversified=True)
    Q = build_dthb_aniso_2d(poset_h, 0, 0, U0, diversified=True)
    ext = build_p1_commuting_p1exact_2d(Vx, Vy, Q, eta0=0.99)
    wg = build_p1_weak_gradient_2d(poset_h, Vx, Vy, ext["roots"], ext["root_of"])

    print(f"  {'lambda/mu':>10s} | {'nu':>8s} | {'u_L2(top)':>10s} | {'u_H1(top)':>10s} | {'p_L2(top)':>10s} | {'beta_h':>7s} | {'leak_u(bot)':>11s} | {'leak_p(bot)':>11s}")
    for lam in [1.0, 1e2, 1e4, 5e4]:
        nu_p = lam / (2.0 * (lam + mu))
        def _u_top_eval(pts, lam=lam):
            x, y = pts[:, 0], pts[:, 1]
            ux0 = np.sin(pi * x) * np.cos(pi * y)
            uy0 = -np.cos(pi * x) * np.sin(pi * y)
            gx = np.sin(pi * x) * np.cos(pi * y) / (2.0 * pi)
            gy = np.cos(pi * x) * np.sin(pi * y) / (2.0 * pi)
            return np.column_stack([ux0 - gx / lam, uy0 - gy / lam])
        zero_g2 = lambda pts: np.zeros((len(pts), 2))
        def u_ex_h(pts, lam=lam):
            out = np.zeros((len(pts), 2))
            m = pts[:, 1] > y_slit
            if np.any(m):
                out[m] = _u_top_eval(pts[m], lam=lam)
            return out
        def grad_ex_h(pts, lam=lam):
            out = np.zeros((len(pts), 4))
            m = pts[:, 1] > y_slit
            x, y = pts[m, 0], pts[m, 1]
            c = 1.0 / (2.0 * lam)
            out[m, 0] = (pi - c) * np.cos(pi * x) * np.cos(pi * y)
            out[m, 1] = (-pi + c) * np.sin(pi * x) * np.sin(pi * y)
            out[m, 2] = (pi + c) * np.sin(pi * x) * np.sin(pi * y)
            out[m, 3] = (-pi - c) * np.cos(pi * x) * np.cos(pi * y)
            return out
        def p_ex_h(pts):
            out = np.zeros(len(pts))
            m = pts[:, 1] > y_slit
            out[m] = np.cos(pi * pts[m, 0]) * np.cos(pi * pts[m, 1])
            return out
        def f_ex_h(pts, lam=lam):
            out = np.zeros((len(pts), 2))
            m = pts[:, 1] > y_slit
            x, y = pts[m, 0], pts[m, 1]
            fac = 1.0 + 2.0 * mu / lam
            out[m, 0] = 2.0 * mu * pi * pi * np.sin(pi * x) * np.cos(pi * y) - fac * pi * np.sin(pi * x) * np.cos(pi * y)
            out[m, 1] = -2.0 * mu * pi * pi * np.cos(pi * x) * np.sin(pi * y) - fac * pi * np.cos(pi * x) * np.sin(pi * y)
            return out

        # Vertex-aware Dirichlet BCs: top-branch vertices (centroid y > y_slit) get _u_top_eval on ALL their
        # boundary edges including the slit y = y_slit; bottom-branch vertices get zero_g2!
        raw_segs, _ = extract_polygon_boundary_segments(poset_h, [poly_h], zero_g2, slits=slits_h)
        gl_h = poset_h.levels[-1]
        d_segs = []
        for s in raw_segs:
            cy_v = float(np.mean(gl_h.vertices[s.vid_L].quad_pts[:, 1]))
            g_use = _u_top_eval if cy_v > y_slit else zero_g2
            d_segs.append(BoundarySegment2D(s.vid_L, s.p0, s.p1, s.normal, g_use))
        h_perp = compute_aggregate_h_perp_2d(poset_h, ext["root_of"], d_segs)
        sys_h = assemble_p1_lifted_2d(poset_h, Vx, Vy, Q, wg, f_ex_h, d_segs, h_perp, mu=mu, eta=6.0, gamma_n=25.0, herrmann=True, lam=lam)
        res = solve_and_eval_p1(poset_h, Vx, Vy, Q, wg, sys_h, ext["Cu"], ext["Cp"], u_ex_h, grad_ex_h, p_ex_h, pure_dirichlet=True, herrmann_lam=lam)

        gl = poset_h.levels[-1]
        leak_u = leak_p = 0.0
        for v in gl.vertices:
            if float(np.mean(v.quad_pts[:, 1])) < y_slit:
                Ux, Uy = eval_lifted_u_2d(wg, v.vid, v.quad_pts)
                iq, [Nq] = Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
                leak_u = max(leak_u, float(np.max(np.hypot(Ux @ res["u_full"], Uy @ res["u_full"]))))
                leak_p = max(leak_p, float(np.max(np.abs(Nq @ res["p_full"][iq]))))
        print(
            f"  {lam:10.1e} | {nu_p:8.5f} | {res['u_L2']:10.3e} | {res['u_H1']:10.3e} | "
            f"{res['p_L2']:10.3e} | {res['beta_h']:7.4f} | {leak_u:11.2e} | {leak_p:11.2e}"
        )

    # 3C. Refinement check at lambda/mu = 5e4 (nu = 0.49999): p=1 (8x8 vs 16x16) and p=2 (8x8)
    print("\n--- 3C. Benchmark B5 Convergence & p=2 Comparison at lambda/mu = 5e4 (nu = 0.49999) ---")
    lam = 5e4
    for nx in [8, 16]:
        poset_r = build_graph_poset_2d(dom_h, nx, nx, max_level=0, quad_order=4)
        U0 = [list(range(len(poset_r.levels[0].vertices)))]
        Vx_r = build_dthb_aniso_2d(poset_r, 1, 0, U0, diversified=True)
        Vy_r = build_dthb_aniso_2d(poset_r, 0, 1, U0, diversified=True)
        Q_r = build_dthb_aniso_2d(poset_r, 0, 0, U0, diversified=True)
        ext_r = build_p1_commuting_p1exact_2d(Vx_r, Vy_r, Q_r, eta0=0.99)
        wg_r = build_p1_weak_gradient_2d(poset_r, Vx_r, Vy_r, ext_r["roots"], ext_r["root_of"])
        raw_s, _ = extract_polygon_boundary_segments(poset_r, [poly_h], zero_g2, slits=slits_h)
        gl_r = poset_r.levels[-1]
        d_s = [BoundarySegment2D(s.vid_L, s.p0, s.p1, s.normal, _u_top_eval if float(np.mean(gl_r.vertices[s.vid_L].quad_pts[:, 1])) > y_slit else zero_g2) for s in raw_s]
        hp_r = compute_aggregate_h_perp_2d(poset_r, ext_r["root_of"], d_s)
        sys_r = assemble_p1_lifted_2d(poset_r, Vx_r, Vy_r, Q_r, wg_r, f_ex_h, d_s, hp_r, mu=mu, eta=6.0, gamma_n=25.0, herrmann=True, lam=lam)
        res_r = solve_and_eval_p1(poset_r, Vx_r, Vy_r, Q_r, wg_r, sys_r, ext_r["Cu"], ext_r["Cp"], u_ex_h, grad_ex_h, p_ex_h, pure_dirichlet=True, herrmann_lam=lam)
        leak_u = max((float(np.max(np.hypot(eval_lifted_u_2d(wg_r, v.vid, v.quad_pts)[0] @ res_r["u_full"], eval_lifted_u_2d(wg_r, v.vid, v.quad_pts)[1] @ res_r["u_full"]))) for v in gl_r.vertices if float(np.mean(v.quad_pts[:, 1])) < y_slit), default=0.0)
        print(f"  p=1 Lifted {nx:2d}x{nx:2d} (lam=5e4) | u_L2={res_r['u_L2']:.3e} | u_H1={res_r['u_H1']:.3e} | p_L2={res_r['p_L2']:.3e} | beta_h={res_r['beta_h']:.4f} | leak_u={leak_u:.2e}")

    # p=2 Herrmann elasticity on same branched cut domain (8x8, g_u = g_p = 0, local commuting extension!)
    U0_8 = [list(range(len(poset_h.levels[0].vertices)))]
    Vx2 = build_dthb_aniso_2d(poset_h, 2, 1, U0_8, diversified=True)
    Vy2 = build_dthb_aniso_2d(poset_h, 1, 2, U0_8, diversified=True)
    Q2 = build_dthb_aniso_2d(poset_h, 1, 1, U0_8, diversified=True)
    ext2 = build_commuting_2d_local(Vx2, Vy2, Q2, 2, eta0=0.99, local_inverse=True)
    gl_h = poset_h.levels[-1]
    nvx2, nvy2, nq2 = Vx2.n_dof, Vy2.n_dof, Q2.n_dof
    nu2 = nvx2 + nvy2
    A2 = np.zeros((nu2, nu2)); B2 = np.zeros((nq2, nu2)); fu2 = np.zeros(nu2); fp2 = np.zeros(nq2)
    for v in gl_h.vertices:
        w = v.quad_wts
        bf = f_ex_h(v.quad_pts)
        ix, [Nx, Nxx, Nxy] = Vx2.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = Vy2.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iq, [Nq] = Q2.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        # 2*mu * (eps(u) : eps(v)) = 2*mu*(u_x,x v_x,x + u_y,y v_y,y) + mu*(u_x,y + u_y,x)(v_x,y + v_y,x)
        gy = nvx2 + iy
        A2[np.ix_(ix, ix)] += 2.0 * mu * ((Nxx.T * w) @ Nxx) + mu * ((Nxy.T * w) @ Nxy)
        A2[np.ix_(gy, gy)] += 2.0 * mu * ((Nyy.T * w) @ Nyy) + mu * ((Nyx.T * w) @ Nyx)
        A2[np.ix_(ix, gy)] += mu * ((Nxy.T * w) @ Nyx)
        A2[np.ix_(gy, ix)] += mu * ((Nyx.T * w) @ Nxy)
        fu2[ix] += Nx.T @ (w * bf[:, 0]); fu2[gy] += Ny.T @ (w * bf[:, 1])
        B2[np.ix_(iq, ix)] += -((Nq.T * w) @ Nxx); B2[np.ix_(iq, gy)] += -((Nq.T * w) @ Nyy)
    gp2, gw2 = _gauss_1d(5)
    raw_s2, _ = extract_polygon_boundary_segments(poset_h, [poly_h], zero_g2, slits=slits_h)
    d_s2 = [BoundarySegment2D(s.vid_L, s.p0, s.p1, s.normal, _u_top_eval if float(np.mean(gl_h.vertices[s.vid_L].quad_pts[:, 1])) > y_slit else zero_g2) for s in raw_s2]
    hp2 = compute_aggregate_h_perp_2d(poset_h, ext2["root_of"], d_s2)
    for seg in d_s2:
        L = math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1])
        pts = np.column_stack([seg.p0[0] + gp2 * (seg.p1[0] - seg.p0[0]), seg.p0[1] + gp2 * (seg.p1[1] - seg.p0[1])])
        wts = gw2 * L; nx_s, ny_s = seg.normal; gv = seg.g_fn(pts)
        ix, [Nx, Nxx, Nxy] = Vx2.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = Vy2.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        iq, [Nq] = Q2.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        gy = nvx2 + iy
        # 2*mu*eps(u)*n: Tx = 2*mu*nx*u_x,x + mu*ny*(u_x,y + u_y,x); Ty = mu*nx*(u_x,y + u_y,x) + 2*mu*ny*u_y,y
        Tx_x = 2.0 * mu * nx_s * Nxx + mu * ny_s * Nxy
        Tx_y = mu * ny_s * Nyx
        Ty_x = mu * nx_s * Nxy
        Ty_y = mu * nx_s * Nyx + 2.0 * mu * ny_s * Nyy
        pen2 = 20.0 * mu * (2 + 1) ** 2 / hp2[seg.vid_L]
        A2[np.ix_(ix, ix)] += -((Nx.T * wts) @ Tx_x + (Tx_x.T * wts) @ Nx) + pen2 * ((Nx.T * wts) @ Nx)
        A2[np.ix_(ix, gy)] += -((Nx.T * wts) @ Tx_y + (Ty_x.T * wts) @ Ny)
        A2[np.ix_(gy, ix)] += -((Ny.T * wts) @ Ty_x + (Tx_y.T * wts) @ Nx)
        A2[np.ix_(gy, gy)] += -((Ny.T * wts) @ Ty_y + (Ty_y.T * wts) @ Ny) + pen2 * ((Ny.T * wts) @ Ny)
        fu2[ix] += -(Tx_x.T @ (wts * gv[:, 0]) + Ty_x.T @ (wts * gv[:, 1])) + pen2 * (Nx.T @ (wts * gv[:, 0]))
        fu2[gy] += -(Tx_y.T @ (wts * gv[:, 0]) + Ty_y.T @ (wts * gv[:, 1])) + pen2 * (Ny.T @ (wts * gv[:, 1]))
        B2[np.ix_(iq, ix)] += (Nq.T * wts) @ (nx_s * Nx); B2[np.ix_(iq, gy)] += (Nq.T * wts) @ (ny_s * Ny)
        fp2[iq] += Nq.T @ (wts * (nx_s * gv[:, 0] + ny_s * gv[:, 1]))
    Mp2 = assemble_mass_matrix_2d(Q2)
    Cu2, Cp2 = ext2["Cu"], ext2["Cp"]
    Ar2 = 0.5 * ((Cu2.T @ A2 @ Cu2) + (Cu2.T @ A2 @ Cu2).T)
    Br2 = Cp2.T @ B2 @ Cu2; Mpr2 = 0.5 * ((Cp2.T @ Mp2 @ Cp2) + (Cp2.T @ Mp2 @ Cp2).T)
    Cr2 = (1.0 / lam) * Mpr2
    C_m2 = build_branch_mean_constraints(poset_h, Q2) @ Cp2
    Qn2 = linalg.null_space(C_m2)
    S2 = 0.5 * (Br2 @ linalg.solve(Ar2, Br2.T, assume_a="pos") + (Br2 @ linalg.solve(Ar2, Br2.T, assume_a="pos")).T)
    beta2 = float(np.sqrt(max(0.0, float(linalg.eigvalsh(Qn2.T @ S2 @ Qn2, Qn2.T @ Mpr2 @ Qn2)[0]))))
    sol2 = linalg.solve(np.block([[Ar2, Br2.T], [Br2, -Cr2]]), np.concatenate([Cu2.T @ fu2, Cp2.T @ fp2]))
    u2_full = Cu2 @ sol2[: Ar2.shape[0]]; p2_full = Cp2 @ sol2[Ar2.shape[0] :]
    eu2 = ru2 = eg2 = rg2 = ep2 = rp2 = leak2 = 0.0
    for v in gl_h.vertices:
        w = v.quad_wts
        ix, [Nx, Nxx, Nxy] = Vx2.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = Vy2.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        iq, [Nq] = Q2.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        uhx, uhy, ph = Nx @ u2_full[ix], Ny @ u2_full[nvx2 + iy], Nq @ p2_full[iq]
        if float(np.mean(v.quad_pts[:, 1])) > y_slit:
            ue, ge, pe = u_ex_h(v.quad_pts), grad_ex_h(v.quad_pts), p_ex_h(v.quad_pts)
            eu2 += float(np.sum(w * ((uhx - ue[:, 0]) ** 2 + (uhy - ue[:, 1]) ** 2)))
            ru2 += float(np.sum(w * (ue[:, 0] ** 2 + ue[:, 1] ** 2)))
            gh = np.column_stack([Nxx @ u2_full[ix], Nxy @ u2_full[ix], Nyx @ u2_full[nvx2 + iy], Nyy @ u2_full[nvx2 + iy]])
            eg2 += float(np.sum(w * np.sum((gh - ge) ** 2, axis=1))); rg2 += float(np.sum(w * np.sum(ge ** 2, axis=1)))
            ep2 += float(np.sum(w * ((ph - pe) ** 2))); rp2 += float(np.sum(w * (pe ** 2)))
        else:
            leak2 = max(leak2, float(np.max(np.hypot(uhx, uhy))), float(np.max(np.abs(ph))))
    print(f"  p=2 LocalComm 8x8 (lam=5e4) | u_L2={math.sqrt(eu2/ru2):.3e} | u_H1={math.sqrt(eg2/rg2):.3e} | p_L2={math.sqrt(ep2/rp2):.3e} | beta_h={beta2:.4f} | leak={leak2:.2e} | comm={ext2['comm_res']:.1e}")


if __name__ == "__main__":
    test_1_cut_cell_linear_exactness()
    test_2_cut_cell_stokes_solves()
    test_3_herrmann_elasticity_b5()
