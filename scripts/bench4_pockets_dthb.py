"""Round 2 Experiment 4 (R2-8, R2-9 & Carbon §6 items 2, 4):
1. Enclosed-Slave-Pocket Promotion Guard (2D circular hole L_hole=1.30h, 3D spherical hole L_hole=2.70h)
   + 3D Baffled Box with W_u = diag(h_s) and strictly local D_SS^{loc}.
2. Thin Films with Local k-hop R_rel + Bounded K_max + Oracle-Free Aggregate h_{perp, A(r)}
   + Local Cross-Film QR Preconditioning (ZERO t_film_override, ZERO inconsistent p=1 SIP-DG):
   - (i)   Symmetric straddle, 1e-6 asymmetric sliver, and 15-deg tilted thin films (p=2, 3; t/h in [0.01, 2.0])
   - (ii)  Reservoir + thin film (t/h = 0.05): global mu_max collapse vs local k-hop R_rel success
   - (iii) Tapered thin film (t1/t2 = 20): global mu_max collapse vs local k-hop R_rel + Reynolds lubrication Q/Q_ex
3. Localized D-THB Conditions (R2-9):
   - Boundary-local corner refinement (L=1 and L=2, p=1, 2, 3) on diagonal and circular cuts:
     unbuffered vs localized H2-local (transition buffer / hanging-edge reclassification) + (W_u, W_q) weights
     + runtime Cholesky certificate on L_SS + sigma_min(W_q^{1/2} D_SS W_u^{-1/2})
   - Explicit H3 (master THB restriction linear independence on |R|) verification and counterexample check.
"""

from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import linalg, sparse

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS.parent))
sys.path.insert(0, str(_SCRIPTS))

from sim.exact_graph import (
    CellVertex3D,
    Domain2D,
    GraphPoset3D,
    LevelGraph3D,
    _gauss_1d,
    build_graph_poset_2d,
)
from sim.p2_complex import assemble_mass_matrix_2d, build_dthb_aniso_2d
from sim.p2_mixed import DiversifiedMixedPair2D, assemble_mixed_ghost_matrices
from sim.p3_complex_3d import build_baffled_box_poset_3d, build_dthb_aniso_3d
from sim.stabilization import BoundarySegment2D

from commuting_core import (
    assemble_stokes_2d_v2,
    build_commuting_2d_v2,
    build_cross_film_qr_preconditioner,
    build_local_right_inverse,
    build_mixed_div_matrix_2d_sparse,
    build_mixed_div_matrix_3d_sparse,
    compute_aggregate_h_perp_2d,
    compute_marsden_P_3d,
    compute_roots_bfs_2d,
    extract_polygon_boundary_segs,
    promote_enclosed_pockets_3d,
    topological_supports_2d,
    topological_supports_3d,
)


# ===========================================================================
# PART 1: 2D & 3D ENCLOSED-SLAVE-POCKET PROMOTION GUARD + 3D LOCAL D_SS^{loc}
# ===========================================================================

def build_spherical_hole_poset_3d(n: int = 6, radius: float = 1.35) -> GraphPoset3D:
    """Exact 3D GraphPoset3D for [0, n]^3 \\ B((n/2, n/2, n/2), radius) with h = 1."""
    cx, cy, cz = 0.5 * n, 0.5 * n, 0.5 * n
    bbox = (0.0, float(n), 0.0, float(n), 0.0, float(n))
    verts: List[CellVertex3D] = []
    c2v: Dict[Tuple[int, int, int], List[int]] = {}

    # 8-point Gauss tensor grid per cell to detect uncut vs cut and estimate exact cut volume
    g1p, g1w = _gauss_1d(6)
    GX, GY, GZ = np.meshgrid(g1p, g1p, g1p, indexing="ij")
    GW = (g1w[:, None, None] * g1w[None, :, None] * g1w[None, None, :]).ravel()
    GX, GY, GZ = GX.ravel(), GY.ravel(), GZ.ravel()

    for k in range(n):
        for j in range(n):
            for i in range(n):
                # Check if all 8 corners are outside sphere (uncut) or inside (empty)
                corners = [
                    (i + dx, j + dy, k + dz)
                    for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)
                ]
                dists = [math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) for x, y, z in corners]
                # Closest point of cell [i,i+1]^3 to center (cx,cy,cz)
                px = min(max(cx, float(i)), float(i + 1))
                py = min(max(cy, float(j)), float(j + 1))
                pz = min(max(cz, float(k)), float(k + 1))
                dmin = math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)
                dmax = max(dists)
                if dmax <= radius + 1e-12:
                    continue  # completely inside hole -> empty
                if dmin >= radius - 1e-12:
                    vol = 1.0
                else:
                    pts_x = i + GX; pts_y = j + GY; pts_z = k + GZ
                    outside = ((pts_x - cx) ** 2 + (pts_y - cy) ** 2 + (pts_z - cz) ** 2) > radius ** 2
                    vol = float(np.sum(GW[outside]))
                vid = len(verts)
                verts.append(
                    CellVertex3D(
                        vid=vid, level=0, cell_ijk=(i, j, k),
                        box=(float(i), float(i + 1), float(j), float(j + 1), float(k), float(k + 1)),
                        sub_box=(float(i), float(i + 1), float(j), float(j + 1), float(k), float(k + 1)),
                        volume=vol,
                        quad_pts=np.array([[i + 0.5, j + 0.5, k + 0.5]], dtype=float),
                        quad_wts=np.array([vol], dtype=float),
                    )
                )
                c2v[(i, j, k)] = [vid]

    adj: Dict[int, List[int]] = {v.vid: [] for v in verts}
    for (i, j, k), vids in c2v.items():
        u = vids[0]
        for di, dj, dk in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            nb = (i + di, j + dj, k + dk)
            if nb not in c2v:
                continue
            # Check if shared face has non-empty intersection outside sphere
            # Farthest corner of the shared face from (cx,cy,cz)
            if di == 1:
                fc = [(i + 1, j + a, k + b) for a in (0, 1) for b in (0, 1)]
            elif dj == 1:
                fc = [(i + a, j + 1, k + b) for a in (0, 1) for b in (0, 1)]
            else:
                fc = [(i + a, j + b, k + 1) for a in (0, 1) for b in (0, 1)]
            if max(math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) for x, y, z in fc) > radius + 1e-12:
                v = c2v[nb][0]
                adj[u].append(v)
                adj[v].append(u)

    gl0 = LevelGraph3D(0, n, n, n, 1.0, 1.0, 1.0, bbox, verts, c2v, adj)
    return GraphPoset3D(levels=[gl0], pi=[], children_of=[])


def run_3d_commuting_check(poset3d: GraphPoset3D, p: int, eta0: float, pocket_guard: bool, label: str):
    gl = poset3d.levels[-1]
    U0 = [list(range(len(gl.vertices)))]
    cell_vol = gl.hx * gl.hy * gl.hz
    roots: Set[int] = {v.vid for v in gl.vertices if v.volume >= eta0 * cell_vol - 1e-12}
    promoted = 0
    if pocket_guard:
        roots, promoted = promote_enclosed_pockets_3d(gl, roots)

    dist = {r: 0 for r in roots}
    root_of = {r: r for r in roots}
    q = deque(sorted(roots))
    while q:
        cur = q.popleft()
        for nb in gl.adj[cur]:
            if nb not in dist:
                dist[nb] = dist[cur] + 1
                root_of[nb] = root_of[cur]
                q.append(nb)

    Vx = build_dthb_aniso_3d(poset3d, p, p - 1, p - 1, U0, diversified=True)
    Vy = build_dthb_aniso_3d(poset3d, p - 1, p, p - 1, U0, diversified=True)
    Vz = build_dthb_aniso_3d(poset3d, p - 1, p - 1, p, U0, diversified=True)
    Q = build_dthb_aniso_3d(poset3d, p - 1, p - 1, p - 1, U0, diversified=True)
    D, _ = build_mixed_div_matrix_3d_sparse(Vx, Vy, Vz, Q, p)

    def _agfem_3d(space):
        v_dofs, d_verts = topological_supports_3d(space)
        is_m = np.zeros(space.n_dof, dtype=bool)
        for r in roots:
            is_m[v_dofs[r]] = True
        m_ids = np.flatnonzero(is_m)
        s_ids = np.flatnonzero(~is_m)
        m_map = {int(g): k for k, g in enumerate(m_ids)}
        P_mat = compute_marsden_P_3d(space)
        rows = list(m_ids); cols = list(range(len(m_ids))); vals = [1.0] * len(m_ids)
        for s in s_ids:
            best_v = min(d_verts[int(s)], key=lambda vid: (dist[vid], root_of[vid]))
            best_r = root_of[best_v]
            M_r = np.array([g for g in v_dofs[best_r] if is_m[g]], dtype=int)
            w_loc, *_ = np.linalg.lstsq(P_mat[M_r, :].T, P_mat[int(s), :], rcond=None)
            for gm, wval in zip(M_r, w_loc):
                if abs(float(wval)) > 1e-15:
                    rows.append(int(s)); cols.append(m_map[int(gm)]); vals.append(float(wval))
        return sparse.csc_matrix((vals, (rows, cols)), shape=(space.n_dof, len(m_ids))), m_ids, s_ids, P_mat

    Cx0, mx, sx, Px = _agfem_3d(Vx)
    Cy0, my, sy, Py = _agfem_3d(Vy)
    Cz0, mz, sz, Pz = _agfem_3d(Vz)
    Cp, mq, sq, _ = _agfem_3d(Q)

    off_y = Vx.n_dof; off_z = Vx.n_dof + Vy.n_dof
    mu_ids = np.concatenate([mx, off_y + my, off_z + mz])
    su_ids = np.concatenate([sx, off_y + sy, off_z + sz])
    Cu0 = sparse.block_diag([Cx0, Cy0, Cz0], format="csc")

    D_MM = D[mq, :][:, mu_ids].tocsc()
    D_MS = D[mq, :][:, su_ids].tocsc()
    D_SM = D[sq, :][:, mu_ids].tocsc()
    D_SS = D[sq, :][:, su_ids].tocsc()
    d_ms = float(np.max(np.abs(D_MS.data))) if D_MS.nnz else 0.0
    rk = int(np.linalg.matrix_rank(D_SS.toarray())) if (len(sq) > 0 and len(su_ids) > 0) else 0
    coker = len(sq) - rk

    # 3D H^1 weight W_u = diag(h_s^{d-2}) = diag(h_s), W_q = diag(h_k^3)
    h_cell = min(gl.hx, gl.hy, gl.hz)
    w_u = np.full(len(su_ids), h_cell, dtype=float)
    w_q = np.full(len(sq), h_cell ** 3, dtype=float)

    if len(sq) == 0:
        status = "EXACT (S_q=empty, comm=0.0e+00)"
    elif coker == 0:
        D_inv, ii = build_local_right_inverse(D_SS, w_u=w_u, w_q=w_q, mode="dag")
        R_c = Cp[sq, :] @ D_MM - D_SM - D_SS @ Cu0[su_ids, :]
        P_su = sparse.csc_matrix((np.ones(len(su_ids)), (su_ids, np.arange(len(su_ids)))), shape=(Cu0.shape[0], len(su_ids)))
        Cu = (Cu0 + P_su @ (D_inv @ R_c)).tocsc()
        diff = D @ Cu - Cp @ D_MM
        cres = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
        status = f"COMM={cres:.2e} (dag depth={ii['max_depth']}, supp={ii['max_col_support']}, chol={ii['cholesky_ok']})"
    else:
        status = f"RANK-DEFICIENT (rk={rk}/{len(sq)}, coker={coker})"

    print(
        f"{label:28s} | p={p} guard={str(pocket_guard):5s} | roots={len(roots):3d}/{len(gl.vertices):3d} "
        f"(+{promoted:2d}) | |Sq|={len(sq):2d} |Su|={len(su_ids):3d} | D_MS={d_ms:.1e} | {status}",
        flush=True,
    )


def test_part1_pocket_promotion():
    print("=" * 124)
    print("PART 1 (R2-8 / Carbon MAJOR-A1 & MINOR-A1): ENCLOSED-SLAVE-POCKET GUARD (2D & 3D) + 3D LOCAL D_SS^{loc}")
    print("=" * 124)

    # 1a. 2D smooth circular hole: L_hole = 1.30 h > p h (p=1), 4x4 grid on [0,4]^2, radius=0.65 at (2,2)
    # Decompose [0,4]^2 \ disk((2,2), 0.65) into exact convex radial trapezoidal wedges!
    n_sec = 64
    r_hole = 0.65
    # Include the 4 corner angles pi/4, 3pi/4, 5pi/4, 7pi/4 so every sector hits a single outer edge
    base_ang = sorted(set(list(np.linspace(0.0, 2.0 * np.pi, n_sec, endpoint=False)) + [0.25 * math.pi, 0.75 * math.pi, 1.25 * math.pi, 1.75 * math.pi]))
    def _ray_to_square(theta: float) -> Tuple[float, float]:
        ct, st = math.cos(theta), math.sin(theta)
        t_max = min(2.0 / max(abs(ct), 1e-15), 2.0 / max(abs(st), 1e-15))
        return (2.0 + t_max * ct, 2.0 + t_max * st)
    hole_solids = []
    for k in range(len(base_ang)):
        a0 = base_ang[k]
        a1 = base_ang[(k + 1) % len(base_ang)]
        p0 = (2.0 + r_hole * math.cos(a0), 2.0 + r_hole * math.sin(a0))
        p1 = (2.0 + r_hole * math.cos(a1), 2.0 + r_hole * math.sin(a1))
        q0 = _ray_to_square(a0)
        q1 = _ray_to_square(a1)
        hole_solids.append([p0, q0, q1, p1])
    dom_2d = Domain2D(bbox=(0.0, 4.0, 0.0, 4.0), solids=hole_solids)
    poset_2d = build_graph_poset_2d(dom_2d, 4, 4, max_level=0, quad_order=5)
    U0 = [list(range(len(poset_2d.levels[0].vertices)))]
    for p in [1, 2]:
        Vx = build_dthb_aniso_2d(poset_2d, p, p - 1, U0, diversified=True)
        Vy = build_dthb_aniso_2d(poset_2d, p - 1, p, U0, diversified=True)
        Q = build_dthb_aniso_2d(poset_2d, p - 1, p - 1, U0, diversified=True)
        for guard in [False, True]:
            try:
                r = build_commuting_2d_v2(Vx, Vy, Q, p, eta0=0.99, k_max=8, pocket_guard=guard, inv_mode="dag")
                ri = r["root_info"]
                print(
                    f"2D Circle Hole L=1.30h       | p={p} guard={str(guard):5s} | "
                    f"roots={ri['n_roots']:3d}/{ri['n_verts']:3d} (+{ri['pocket_promoted']:2d}) | "
                    f"|Sq|={len(r['sq']):2d} |Su|={len(r['su_ids']):3d} | D_MS={r['D_MS_norm']:.1e} | "
                    f"COMM={r['comm_res']:.2e} (chol={r['inv_info']['cholesky_ok']})",
                    flush=True,
                )
            except ValueError as exc:
                # Report exact rank deficiency when guard=False
                roots, dist, root_of, ri = compute_roots_bfs_2d(poset_2d, eta0=0.99, k_max=8, pocket_guard=False)
                D, _ = build_mixed_div_matrix_2d_sparse(Vx, Vy, Q, p)
                vx_v, _ = topological_supports_2d(Vx); vy_v, _ = topological_supports_2d(Vy); q_v, _ = topological_supports_2d(Q)
                mx = np.zeros(Vx.n_dof, bool); my = np.zeros(Vy.n_dof, bool); mq = np.zeros(Q.n_dof, bool)
                for rt in roots:
                    mx[vx_v[rt]] = True; my[vy_v[rt]] = True; mq[q_v[rt]] = True
                sq = np.flatnonzero(~mq); su = np.concatenate([np.flatnonzero(~mx), Vx.n_dof + np.flatnonzero(~my)])
                D_SS = D[sq, :][:, su].toarray()
                rk = int(np.linalg.matrix_rank(D_SS)) if (len(sq) > 0 and len(su) > 0) else 0
                print(
                    f"2D Circle Hole L=1.30h       | p={p} guard={str(guard):5s} | "
                    f"roots={ri['n_roots']:3d}/{ri['n_verts']:3d} (+ 0) | "
                    f"|Sq|={len(sq):2d} |Su|={len(su):3d} | RANK-DEFICIENT (rk={rk}/{len(sq)}, coker={len(sq)-rk})",
                    flush=True,
                )

    # 1b. 3D smooth spherical hole: L_hole = 2.70 h > p h (p=1, 2), 6x6x6 grid on [0,6]^3, radius=1.35 at (3,3,3)
    poset_3d_hole = build_spherical_hole_poset_3d(n=6, radius=1.35)
    for p in [1, 2]:
        for guard in [False, True]:
            run_3d_commuting_check(poset_3d_hole, p, eta0=0.99, pocket_guard=guard, label="3D Sphere Hole L=2.70h")

    # 1c. 3D baffled box (with W_u = diag(h_s) and strictly local D_SS^loc)
    baffles = [(2, 1.0 / 3.0 + 0.01, 0.0, 1.0, 0.0, 1.0)]
    poset_3d_baf = build_baffled_box_poset_3d((0.0, 1.0, 0.0, 1.0, 0.0, 1.0), baffles, 3, 3, 3, max_level=0, quad_1d_n=3)
    for p in [1, 2]:
        run_3d_commuting_check(poset_3d_baf, p, eta0=0.25, pocket_guard=True, label="3D Baffled Box (W_u=h)")

    # 1d. Degree-p G_q^S incidence-graph pocket guard (closes MAJOR-R2-1 for L_hole < (p+1)*sqrt(d)*h!)
    for hole_label, cx, cy, r_h, p_h in [
        ("2D Hole L=2.90h (p=2)", 3.5, 3.5, 1.45, 2),
        ("2D OffCenter c=(3.3,3.4) (p=2)", 3.3, 3.4, 0.80, 2),
    ]:
        ang_h = sorted(set(list(np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False))))
        def _ray_to_7(theta: float) -> Tuple[float, float]:
            ct, st = math.cos(theta), math.sin(theta)
            tx = (7.0 - cx) / ct if ct > 1e-15 else ((-cx) / ct if ct < -1e-15 else 1e9)
            ty = (7.0 - cy) / st if st > 1e-15 else ((-cy) / st if st < -1e-15 else 1e9)
            tm = min(abs(tx), abs(ty))
            return (cx + tm * ct, cy + tm * st)
        sol_h = [
            [(cx + r_h * math.cos(ang_h[k]), cy + r_h * math.sin(ang_h[k])),
             _ray_to_7(ang_h[k]), _ray_to_7(ang_h[(k + 1) % len(ang_h)]),
             (cx + r_h * math.cos(ang_h[(k + 1) % len(ang_h)]), cy + r_h * math.sin(ang_h[(k + 1) % len(ang_h)]))]
            for k in range(len(ang_h))
        ]
        dom_h = Domain2D(bbox=(0.0, 7.0, 0.0, 7.0), solids=sol_h)
        pos_h = build_graph_poset_2d(dom_h, 7, 7, max_level=0, quad_order=4)
        U0_h = [list(range(len(pos_h.levels[0].vertices)))]
        Vx_h = build_dthb_aniso_2d(pos_h, p_h, p_h - 1, U0_h, diversified=True)
        Vy_h = build_dthb_aniso_2d(pos_h, p_h - 1, p_h, U0_h, diversified=True)
        Q_h = build_dthb_aniso_2d(pos_h, p_h - 1, p_h - 1, U0_h, diversified=True)
        res_h = build_commuting_2d_v2(Vx_h, Vy_h, Q_h, p_h, eta0=0.99, k_max=8, pocket_guard=True, inv_mode="dag")
        ri_h = res_h["root_info"]
        print(
            f"{hole_label:30s} | p={p_h} guard=True  | "
            f"roots={ri_h['n_roots']:3d}/{ri_h['n_verts']:3d} (+{ri_h['pocket_promoted']:2d}) | "
            f"|Sq|={len(res_h['sq']):2d} |Su|={len(res_h['su_ids']):3d} | D_MS={res_h['D_MS_norm']:.1e} | "
            f"COMM={res_h['comm_res']:.2e} (chol={res_h['inv_info']['cholesky_ok']})",
            flush=True,
        )


# ===========================================================================
# PART 2: THIN FILMS (ORACLE-FREE AGGREGATE h_perp + LOCAL k-HOP R_rel + QR)
# ===========================================================================

def solve_thin_film_case(
    poset,
    p: int,
    dir_segs: List[BoundarySegment2D],
    neu_segs: List[BoundarySegment2D],
    inlet_segs: List[BoundarySegment2D],
    Q_exact: float,
    beta_cont_ref: float,
    local_rel_eta: Optional[float] = 0.15,
    local_rel_hops: int = 2,
    k_max: int = 4,
    use_global_rel: bool = False,
    gamma_n: float = 10.0,
) -> Dict[str, float]:
    """Assemble and solve thin-film Stokes with ZERO oracle parameters, aggregate h_{perp, A(r)},
    local k-hop R_rel, and local cross-film QR preconditioning.
    """
    gl = poset.levels[-1]
    U0 = [list(range(len(gl.vertices)))]
    Vx = build_dthb_aniso_2d(poset, p, p - 1, U0, diversified=True)
    Vy = build_dthb_aniso_2d(poset, p - 1, p, U0, diversified=True)
    Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U0, diversified=True)
    pair = DiversifiedMixedPair2D(
        p=p, poset=poset, Vx=Vx, Vy=Vy, Q=Q,
        nvx=Vx.n_dof, nvy=Vy.n_dof, nu=Vx.n_dof + Vy.n_dof, nq=Q.n_dof, diversified=True,
    )

    if use_global_rel:
        # Deliberately test Round 1's global mu_max (for Reservoir+Film & Tapered failure demo!)
        mu_max = max(v.area for v in gl.vertices)
        roots = {v.vid for v in gl.vertices if v.area >= local_rel_eta * mu_max - 1e-15}
        dist = {r: 0 for r in roots}; root_of = {r: r for r in roots}
        dq = deque(sorted(roots))
        while dq:
            cur = dq.popleft()
            for nb, _ in gl.adj[cur]:
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    root_of[nb] = root_of[cur]
                    dq.append(nb)
        # Build extension with these global roots
        from commuting_core import build_aniso_agfem_2d_sparse
        D, _ = build_mixed_div_matrix_2d_sparse(Vx, Vy, Q, p)
        Cx0, mx, sx, _, _, _ = build_aniso_agfem_2d_sparse(Vx, roots, dist, root_of)
        Cy0, my, sy, _, _, _ = build_aniso_agfem_2d_sparse(Vy, roots, dist, root_of)
        Cp, mq, sq, _, _, _ = build_aniso_agfem_2d_sparse(Q, roots, dist, root_of)
        mu_ids = np.concatenate([mx, Vx.n_dof + my])
        su_ids = np.concatenate([sx, Vx.n_dof + sy])
        Cu0 = sparse.block_diag([Cx0, Cy0], format="csc")
        if len(sq) > 0:
            D_MM = D[mq, :][:, mu_ids].tocsc()
            D_SM = D[sq, :][:, mu_ids].tocsc()
            D_SS = D[sq, :][:, su_ids].tocsc()
            D_inv, _ = build_local_right_inverse(D_SS, mode="dag")
            R_c = Cp[sq, :] @ D_MM - D_SM - D_SS @ Cu0[su_ids, :]
            P_su = sparse.csc_matrix((np.ones(len(su_ids)), (su_ids, np.arange(len(su_ids)))), shape=(Cu0.shape[0], len(su_ids)))
            Cu = (Cu0 + P_su @ (D_inv @ R_c)).tocsc()
        else:
            Cu = Cu0
        max_dist = max(dist.values())
        n_roots = len(roots)
        n_sq = len(sq); n_su = len(su_ids)
    else:
        res = build_commuting_2d_v2(
            Vx, Vy, Q, p,
            k_max=k_max, pocket_guard=True,
            local_rel_eta=local_rel_eta, local_rel_hops=local_rel_hops,
            inv_mode="dag",
        )
        Cu, Cp = res["Cu"], res["Cp"]
        mu_ids = res["mu_ids"]
        root_of = res["root_of"]
        max_dist = res["root_info"]["max_dist"]
        n_roots = res["root_info"]["n_roots"]
        n_sq = len(res["sq"]); n_su = len(res["su_ids"])

    # Oracle-free aggregate-wise h_{perp, A(r)}!
    hp_agg = compute_aggregate_h_perp_2d(poset, root_of, dir_segs)
    zero_fn = lambda pts: np.zeros((len(pts), 2), dtype=float)
    sys_v2 = assemble_stokes_2d_v2(
        pair, zero_fn, dir_segs, neumann_segs=neu_segs, mu=1.0, gamma_n=gamma_n, h_perp_map=hp_agg
    )
    Mp = assemble_mass_matrix_2d(Q)

    Ar = (Cu.T @ sys_v2["A"] @ Cu).toarray(); Ar = 0.5 * (Ar + Ar.T)
    Br = (Cp.T @ sys_v2["Bh"] @ Cu).toarray()
    Mpr = (Cp.T @ sparse.csc_matrix(Mp) @ Cp).toarray(); Mpr = 0.5 * (Mpr + Mpr.T)
    fur = Cu.T @ sys_v2["f_u"]
    fpr = Cp.T @ sys_v2["f_p_h"]

    # Raw condition number
    ev_raw = linalg.eigvalsh(Ar)
    cond_raw = float(ev_raw[-1] / max(ev_raw[0], 1e-30)) if ev_raw[0] > 0 else float("inf")

    # Diagonal Jacobi condition number
    dA = np.sqrt(np.maximum(np.diag(Ar), 1e-30))
    Ar_jac = (Ar / dA[:, None]) / dA[None, :]
    ev_jac = linalg.eigvalsh(0.5 * (Ar_jac + Ar_jac.T))
    cond_jac = float(ev_jac[-1] / max(ev_jac[0], 1e-30)) if ev_jac[0] > 0 else float("inf")

    # Local cross-film QR / orthogonal basis preconditioner T (exact change of basis on V_h^m!)
    T = build_cross_film_qr_preconditioner(Ar, Vx, Vy, mu_ids)
    Ar_qr = T.T @ Ar @ T; Ar_qr = 0.5 * (Ar_qr + Ar_qr.T)
    ev_qr = linalg.eigvalsh(Ar_qr)
    cond_qr = float(ev_qr[-1] / max(ev_qr[0], 1e-30)) if ev_qr[0] > 0 else float("inf")

    # Pressure local cross-film orthogonalization for accurate solve & inf-sup down to t/h = 0.01
    # (exact orthogonal basis on Q_h^m — leaves inf-sup invariant!)
    ev_m, V_m = linalg.eigh(Mpr)
    inv_sqrt_m = 1.0 / np.sqrt(np.maximum(ev_m, 1e-28 * max(1.0, float(ev_m[-1]))))
    Tq = V_m * inv_sqrt_m[None, :]

    Br_qr = Tq.T @ Br @ T
    n_u, n_q = Ar_qr.shape[0], Mpr.shape[0]
    K_qr = np.zeros((n_u + n_q, n_u + n_q), dtype=float)
    K_qr[:n_u, :n_u] = Ar_qr
    K_qr[:n_u, n_u:] = Br_qr.T
    K_qr[n_u:, :n_u] = Br_qr
    rhs_qr = np.concatenate([T.T @ fur, Tq.T @ fpr])
    sol_qr = linalg.solve(K_qr, rhs_qr)
    u_full = Cu @ (T @ sol_qr[:n_u])

    # Compute exact volumetric flow rate across inlet_segs: Q = -int_{inlet} u . n ds
    gp1, gw1 = _gauss_1d(p + 3)
    Q_flux = 0.0
    for seg in inlet_segs:
        x0, y0 = seg.p0; x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
        wts = gw1 * L
        ix, [Nx] = Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        iy, [Ny] = Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        ux = Nx @ u_full[ix] if len(ix) else np.zeros(len(pts))
        uy = Ny @ u_full[Vx.n_dof + iy] if len(iy) else np.zeros(len(pts))
        Q_flux += float(np.sum(wts * (-(ux * seg.normal[0] + uy * seg.normal[1]))))

    # Inf-sup in QR-orthonormalized coordinates (Mpr_qr = I identically!)
    if ev_qr[0] > 1e-14:
        S_qr = Br_qr @ linalg.solve(Ar_qr, Br_qr.T, assume_a="pos")
        S_qr = 0.5 * (S_qr + S_qr.T)
        beta = math.sqrt(max(0.0, float(linalg.eigvalsh(S_qr)[0])))
    else:
        beta = 0.0

    return {
        "Q_ratio": Q_flux / Q_exact,
        "beta": beta,
        "beta_over_cont": beta / beta_cont_ref,
        "cond_raw": cond_raw,
        "cond_jac": cond_jac,
        "cond_qr": cond_qr,
        "max_dist": max_dist,
        "n_roots": n_roots,
        "n_verts": len(gl.vertices),
        "n_sq": n_sq,
        "n_su": n_su,
    }


def test_part2_thin_films():
    print("\n" + "=" * 124)
    print("PART 2 (R2-8 / Carbon FATAL-AB1 & MODERATE-AB1): ORACLE-FREE AGGREGATE h_perp + LOCAL R_rel + CROSS-FILM QR")
    print("=" * 124)
    zero_fn = lambda pts: np.zeros((len(pts), 2), dtype=float)
    inlet_t = lambda pts: np.column_stack([np.ones(len(pts)), np.zeros(len(pts))])

    # (i-a) Symmetric straddle & (i-b) 1e-6-asymmetric sliver thin films (p = 2, 3)
    for mode_name, alpha in [("Symmetric straddle (alpha=0.5)", 0.5), ("1e-6 Asymmetric sliver (alpha=1e-6)", 1e-6)]:
        for p in [2, 3]:
            print(f"\n--- {mode_name}, p = {p} (4x4 grid, ZERO t_film_override, g_u = g_p = 0) ---")
            print(
                f"{'t/h':>6} | {'n_sq/su':>7} | {'Kmax':>4} | {'Q/Q_ex':>9} | {'beta/b_cont':>11} | "
                f"{'kappa_raw':>10} | {'kappa_jac':>10} | {'kappa_QR':>9}"
            )
            th_list = [2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.01] if alpha == 0.5 else [1.0, 0.5, 0.25, 0.1, 0.05, 0.01]
            for th in th_list:
                nx = ny = 4; h = 1.0 / ny; t = th * h
                y0, y1 = 0.5 - alpha * t, 0.5 + (1.0 - alpha) * t
                verts = [(0.0, y0), (1.0, y0), (1.0, y1), (0.0, y1)]
                dom = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), boxes=[(0.0, 1.0, y0, y1)])
                poset = build_graph_poset_2d(dom, nx, ny, max_level=0, quad_order=max(5, p + 3))
                dir_s = extract_polygon_boundary_segs(poset, verts, zero_fn, edge_filter=lambda a, b, n: abs(n[1]) > 0.5)
                in_s = extract_polygon_boundary_segs(poset, verts, inlet_t, edge_filter=lambda a, b, n: n[0] < -0.5)
                out_s = extract_polygon_boundary_segs(poset, verts, zero_fn, edge_filter=lambda a, b, n: n[0] > 0.5)
                Q_ex = (t ** 3) / 12.0
                b_cont = (math.pi / (2.0 * math.sqrt(3.0))) * t  # L_x = 1
                r = solve_thin_film_case(poset, p, dir_s, in_s + out_s, in_s, Q_ex, b_cont)
                print(
                    f"{th:6.2f} | {r['n_sq']:3d}/{r['n_su']:<3d} | {r['max_dist']:4d} | {r['Q_ratio']:9.5f} | "
                    f"{r['beta_over_cont']:11.4f} | {r['cond_raw']:10.2e} | {r['cond_jac']:10.2e} | {r['cond_qr']:9.2e}",
                    flush=True,
                )

    # (i-c) Tilted thin film (angle theta = 15 deg, L_ch = 0.8, rotated Poiseuille!)
    theta = math.radians(15.0)
    ct, st = math.cos(theta), math.sin(theta)
    L_ch = 0.8
    xc, yc = 0.5, 0.5
    inlet_rot = lambda pts: np.column_stack([np.full(len(pts), ct), np.full(len(pts), st)])
    for p in [2, 3]:
        print(f"\n--- Tilted thin film (theta=15 deg, L_ch=0.8), p = {p} (6x6 grid, ZERO oracle) ---")
        print(
            f"{'t/h':>6} | {'n_sq/su':>7} | {'Kmax':>4} | {'Q/Q_ex':>9} | {'beta/b_cont':>11} | "
            f"{'kappa_raw':>10} | {'kappa_jac':>10} | {'kappa_QR':>9}"
        )
        for th in [0.5, 0.25, 0.1, 0.05, 0.01]:
            nx = ny = 6; h = 1.0 / ny; t = th * h
            # Rotated rectangle corners
            local_c = [(-0.5 * L_ch, -0.5 * t), (0.5 * L_ch, -0.5 * t), (0.5 * L_ch, 0.5 * t), (-0.5 * L_ch, 0.5 * t)]
            verts = [(xc + x * ct - y * st, yc + x * st + y * ct) for x, y in local_c]
            dom = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[verts])
            poset = build_graph_poset_2d(dom, nx, ny, max_level=0, quad_order=max(5, p + 3))
            # Inlet normal is (-ct, -st), outlet normal is (+ct, +st), walls are (+-st, -+ct)
            dir_s = extract_polygon_boundary_segs(poset, verts, zero_fn, edge_filter=lambda a, b, n: abs(n[0] * ct + n[1] * st) < 0.5)
            in_s = extract_polygon_boundary_segs(poset, verts, inlet_rot, edge_filter=lambda a, b, n: (n[0] * ct + n[1] * st) < -0.5)
            out_s = extract_polygon_boundary_segs(poset, verts, zero_fn, edge_filter=lambda a, b, n: (n[0] * ct + n[1] * st) > 0.5)
            Q_ex = (t ** 3) / (12.0 * L_ch)
            b_cont = (math.pi / (2.0 * math.sqrt(3.0))) * (t / L_ch)
            r = solve_thin_film_case(poset, p, dir_s, in_s + out_s, in_s, Q_ex, b_cont)
            print(
                f"{th:6.2f} | {r['n_sq']:3d}/{r['n_su']:<3d} | {r['max_dist']:4d} | {r['Q_ratio']:9.5f} | "
                f"{r['beta_over_cont']:11.4f} | {r['cond_raw']:10.2e} | {r['cond_jac']:10.2e} | {r['cond_qr']:9.2e}",
                flush=True,
            )

    # (ii) Reservoir + thin film (t/h = 0.05): [0, 0.375]x[0.125, 0.875] reservoir + [0.375, 1.0]x[0.5-t/2, 0.5+t/2] film!
    print("\n--- Reservoir + Thin Film (t/h = 0.05, 8x8 grid, L_film = 0.625): Global mu_max vs Local 2-hop R_rel ---")
    print(
        f"{'p':>2} | {'Rule':>16} | {'roots/V':>7} | {'Kmax':>4} | {'Q/Q_lub':>9} | {'beta/b_cont':>11} | "
        f"{'kappa_raw':>10} | {'kappa_QR':>9}"
    )
    nx = ny = 8; h = 1.0 / ny; t = 0.05 * h; L_film = 0.625
    y0, y1 = 0.5 - 0.5 * t, 0.5 + 0.5 * t
    res_verts = [
        (0.0, 0.125), (0.375, 0.125), (0.375, y0), (1.0, y0),
        (1.0, y1), (0.375, y1), (0.375, 0.875), (0.0, 0.875),
    ]
    dom_res = Domain2D.from_boxes(
        (0.0, 1.0, 0.0, 1.0),
        boxes=[(0.0, 0.375, 0.125, 0.875), (0.375, 1.0, y0, y1)],
    )
    poset_res = build_graph_poset_2d(dom_res, nx, ny, max_level=0, quad_order=6)
    in_res = extract_polygon_boundary_segs(poset_res, res_verts, inlet_t, edge_filter=lambda a, b, n: abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9)
    out_res = extract_polygon_boundary_segs(poset_res, res_verts, zero_fn, edge_filter=lambda a, b, n: abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)
    dir_res = extract_polygon_boundary_segs(
        poset_res, res_verts, zero_fn,
        edge_filter=lambda a, b, n: not ((abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9) or (abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)),
    )
    Q_lub_res = (t ** 3) / (12.0 * L_film)
    b_cont_res = (math.pi / (2.0 * math.sqrt(3.0))) * (t / L_film)
    for p in [2, 3]:
        for rule_name, is_glob in [("Global mu_max", True), ("Local 2-hop Rrel", False)]:
            r = solve_thin_film_case(poset_res, p, dir_res, in_res + out_res, in_res, Q_lub_res, b_cont_res, use_global_rel=is_glob)
            print(
                f"{p:2d} | {rule_name:>16s} | {r['n_roots']:3d}/{r['n_verts']:<3d} | {r['max_dist']:4d} | "
                f"{r['Q_ratio']:9.5f} | {r['beta_over_cont']:11.4f} | {r['cond_raw']:10.2e} | {r['cond_qr']:9.2e}",
                flush=True,
            )

    # (iii) Tapered thin film (t1 / t2 = 20: t1 = 1.0*h at x=0, t2 = 0.05*h at x=1, 8x4 grid)!
    print("\n--- Tapered Thin Film (t1/t2 = 20, t1=1.0h -> t2=0.05h, 8x4 grid): Global mu_max vs Local 2-hop R_rel ---")
    print(
        f"{'p':>2} | {'Rule':>16} | {'roots/V':>7} | {'Kmax':>4} | {'Q/Q_lub':>9} | {'beta/b_cont':>11} | "
        f"{'kappa_raw':>10} | {'kappa_QR':>9}"
    )
    nx_t, ny_t = 8, 4; h_t = 1.0 / ny_t
    t1 = 1.0 * h_t; t2 = 0.05 * h_t
    tap_verts = [(0.0, 0.5 - 0.5 * t1), (1.0, 0.5 - 0.5 * t2), (1.0, 0.5 + 0.5 * t2), (0.0, 0.5 + 0.5 * t1)]
    dom_tap = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=[tap_verts])
    poset_tap = build_graph_poset_2d(dom_tap, nx_t, ny_t, max_level=0, quad_order=6)
    in_tap = extract_polygon_boundary_segs(poset_tap, tap_verts, inlet_t, edge_filter=lambda a, b, n: abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9)
    out_tap = extract_polygon_boundary_segs(poset_tap, tap_verts, zero_fn, edge_filter=lambda a, b, n: abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)
    dir_tap = extract_polygon_boundary_segs(
        poset_tap, tap_verts, zero_fn,
        edge_filter=lambda a, b, n: not ((abs(a[0]) < 1e-9 and abs(b[0]) < 1e-9) or (abs(a[0] - 1.0) < 1e-9 and abs(b[0] - 1.0) < 1e-9)),
    )
    # Exact 1D Reynolds lubrication flow rate for linear taper t(x) from t1 to t2 over L=1:
    # Q_lub = (dP / 12 mu L) * (2 t1^2 t2^2 / (t1 + t2))
    Q_lub_tap = (1.0 / 12.0) * (2.0 * (t1 ** 2) * (t2 ** 2) / (t1 + t2))
    b_cont_tap = (math.pi / (2.0 * math.sqrt(3.0))) * t2
    for p in [2, 3]:
        for rule_name, is_glob in [("Global mu_max", True), ("Local 2-hop Rrel", False)]:
            r = solve_thin_film_case(poset_tap, p, dir_tap, in_tap + out_tap, in_tap, Q_lub_tap, b_cont_tap, use_global_rel=is_glob)
            print(
                f"{p:2d} | {rule_name:>16s} | {r['n_roots']:3d}/{r['n_verts']:<3d} | {r['max_dist']:4d} | "
                f"{r['Q_ratio']:9.5f} | {r['beta_over_cont']:11.4f} | {r['cond_raw']:10.2e} | {r['cond_qr']:9.2e}",
                flush=True,
            )


# ===========================================================================
# PART 3: LOCALIZED D-THB CONDITIONS (R2-9) — BOUNDARY-LOCAL CORNER REFINEMENT
# ===========================================================================

def test_part3_localized_dthb():
    print("\n" + "=" * 124)
    print("PART 3 (R2-9): BOUNDARY-LOCAL CORNER REFINEMENT (L=1, 2; p=1, 2, 3) + LOCALIZED H2 + H3 & CHOLESKY CERT")
    print("=" * 124)

    # Diagonal cut domain: refine ONLY around top-left corner (0, 0.93) where cut meets x=0!
    # This forces a level transition to CROSS the cut boundary partial|R|!
    diag_poly = [[(0.0, 0.0), (0.93, 0.0), (0.0, 0.93)]]
    dom_diag = Domain2D(bbox=(0.0, 1.0, 0.0, 1.0), solids=diag_poly)

    def _run_dthb_case(poset, U_sets, p: int, label: str, reclassify_straddling: bool = False):
        Vx = build_dthb_aniso_2d(poset, p, p - 1, U_sets, diversified=True)
        Vy = build_dthb_aniso_2d(poset, p - 1, p, U_sets, diversified=True)
        Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U_sets, diversified=True)
        D, lres = build_mixed_div_matrix_2d_sparse(Vx, Vy, Q, p)
        gl = poset.levels[-1]
        roots, dist, root_of, ri = compute_roots_bfs_2d(poset, eta0=0.99, k_max=8, pocket_guard=True)

        # Check H3 directly: full row rank of E^{d,L}_{M_q, fine(R)}!
        q_vdofs, q_dverts = topological_supports_2d(Q)
        is_mq = np.zeros(Q.n_dof, dtype=bool)
        for r in roots:
            is_mq[q_vdofs[r]] = True
        mq = np.flatnonzero(is_mq)
        sq = np.flatnonzero(~is_mq)

        # Fine Q DOFs whose support intersects R
        dl_qL = Q.levels[-1]
        fine_R_cols = [gf for gf, vs in enumerate(dl_qL.dof_verts) if any(v in roots for v in vs)]
        E_mq_R = Q.extraction[mq, :][:, fine_R_cols].toarray()
        sv_h3 = np.linalg.svd(E_mq_R, compute_uv=False) if E_mq_R.size else np.array([1.0])
        h3_ratio = float(sv_h3[-1] / max(sv_h3[0], 1e-18))

        # Standard master/slave velocity partition
        vx_vdofs, vx_dverts = topological_supports_2d(Vx)
        vy_vdofs, vy_dverts = topological_supports_2d(Vy)
        is_mx = np.zeros(Vx.n_dof, dtype=bool)
        is_my = np.zeros(Vy.n_dof, dtype=bool)
        for r in roots:
            is_mx[vx_vdofs[r]] = True
            is_my[vy_vdofs[r]] = True

        # Optional H2-local repair: reclassify coarse hanging-edge velocity DOFs that have
        # NO unrefined leaf root cell (or border a fine slave cell strictly via a fine-level T-junction)
        # Wait: if we move a velocity DOF from M to S, check D_MS == 0! Only move if its column in D[mq, :] is 0!
        reclassified = 0
        if reclassify_straddling:
            for g in np.flatnonzero(is_mx):
                if Vx.active_levels[g] < len(poset.levels) - 1:
                    col_m = D[mq, int(g)]
                    if col_m.nnz == 0:
                        is_mx[g] = False
                        reclassified += 1
            for g in np.flatnonzero(is_my):
                if Vy.active_levels[g] < len(poset.levels) - 1:
                    col_m = D[mq, Vx.n_dof + int(g)]
                    if col_m.nnz == 0:
                        is_my[g] = False
                        reclassified += 1

        mx = np.flatnonzero(is_mx); sx = np.flatnonzero(~is_mx)
        my = np.flatnonzero(is_my); sy = np.flatnonzero(~is_my)
        mu_ids = np.concatenate([mx, Vx.n_dof + my])
        su_ids = np.concatenate([sx, Vx.n_dof + sy])

        D_MM = D[mq, :][:, mu_ids].tocsc()
        D_MS = D[mq, :][:, su_ids].tocsc()
        D_SM = D[sq, :][:, mu_ids].tocsc()
        D_SS = D[sq, :][:, su_ids].tocsc()
        d_ms = float(np.max(np.abs(D_MS.data))) if D_MS.nnz else 0.0

        # Level-weighted singular values & Cholesky certificate on L_SS = W_q^{1/2} D_SS W_u^{-1} D_SS^T W_q^{1/2}
        gl0 = poset.levels[0]
        h0 = min(gl0.hx, gl0.hy)
        h_q = np.array([h0 * (0.5 ** int(Q.active_levels[g])) for g in sq], dtype=float)
        w_u = np.ones(len(su_ids), dtype=float)
        w_q = h_q ** 2
        if len(sq) > 0:
            D_sc = (sparse.diags(np.sqrt(w_q)) @ D_SS @ sparse.diags(1.0 / np.sqrt(w_u))).toarray()
            sv = np.linalg.svd(D_sc, compute_uv=False)
            smin_w = float(sv[-1])
            cond_w = float(sv[0] / max(sv[-1], 1e-18))
            L_ss = D_sc @ D_sc.T; L_ss = 0.5 * (L_ss + L_ss.T)
            try:
                linalg.cho_factor(L_ss)
                chol_ok = True
            except linalg.LinAlgError:
                chol_ok = False
        else:
            smin_w, cond_w, chol_ok = 1.0, 1.0, True

        # Try full commuting operator with strictly local D_SS^loc ('dag')
        if chol_ok and d_ms < 1e-11 and len(sq) > 0:
            from commuting_core import compute_marsden_P_2d
            def _ext(space, m_arr, s_arr, vdofs, dverts):
                m_map = {int(g): k for k, g in enumerate(m_arr)}
                is_m_loc = np.zeros(space.n_dof, dtype=bool); is_m_loc[m_arr] = True
                P_m = compute_marsden_P_2d(space)
                rows = list(m_arr); cols = list(range(len(m_arr))); vals = [1.0] * len(m_arr)
                for s in s_arr:
                    bv = min(dverts[int(s)], key=lambda vid: (dist[vid], root_of[vid]))
                    br = root_of[bv]
                    M_r = np.array([g for g in vdofs[br] if is_m_loc[g]], dtype=int)
                    wl, *_ = np.linalg.lstsq(P_m[M_r, :].T, P_m[int(s), :], rcond=None)
                    for gm, wv in zip(M_r, wl):
                        if abs(float(wv)) > 1e-15:
                            rows.append(int(s)); cols.append(m_map[int(gm)]); vals.append(float(wv))
                return sparse.csc_matrix((vals, (rows, cols)), shape=(space.n_dof, len(m_arr)))
            Cx0 = _ext(Vx, mx, sx, vx_vdofs, vx_dverts)
            Cy0 = _ext(Vy, my, sy, vy_vdofs, vy_dverts)
            Cp = _ext(Q, mq, sq, q_vdofs, q_dverts)
            Cu0 = sparse.block_diag([Cx0, Cy0], format="csc")
            D_inv, ii = build_local_right_inverse(D_SS, w_u=w_u, w_q=w_q, mode="dag")
            R_c = Cp[sq, :] @ D_MM - D_SM - D_SS @ Cu0[su_ids, :]
            P_su = sparse.csc_matrix((np.ones(len(su_ids)), (su_ids, np.arange(len(su_ids)))), shape=(Cu0.shape[0], len(su_ids)))
            Cu = (Cu0 + P_su @ (D_inv @ R_c)).tocsc()
            diff = D @ Cu - Cp @ D_MM
            cres = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
            status = f"COMM={cres:.2e} (supp={ii['max_col_support']}, hyp={ii['hyper_cols']})"
        elif len(sq) == 0:
            status = "COMM=0.0e+00 (no slaves)"
        else:
            status = f"CHOL-FAIL (smin={smin_w:.1e})"

        print(
            f"L={len(U_sets)-1} p={p} | {label:32s} | |Sq|/|Su|={len(sq):3d}/{len(su_ids):<3d} | "
            f"H3={h3_ratio:.2e} | D_MS={d_ms:.1e} | smin_W={smin_w:.3f} cond_W={cond_w:5.2f} | "
            f"chol={str(chol_ok):5s} | {status}",
            flush=True,
        )

    # L = 1 on 4x4 -> 8x8 diagonal cut: refine ONLY corner box x < 0.5, y > 0.5 (level transition crosses cut!)
    poset1 = build_graph_poset_2d(dom_diag, 4, 4, max_level=1, quad_order=5)
    gl0, gl1 = poset1.levels[0], poset1.levels[1]
    U0 = list(range(len(gl0.vertices)))
    # (a) Unbuffered corner refinement: refine coarse cells with i <= 1 and j >= 2
    corner0 = {v.vid for v in gl0.vertices if v.cell_ij[0] <= 1 and v.cell_ij[1] >= 2}
    U1_corner = [v.vid for v in gl1.vertices if poset1.pi[0][v.vid] in corner0]
    # (b) Localized H2-local buffer: add 1-ring of coarse cells around the transition where corner0 meets cut collar
    buf1_0 = set(corner0)
    for vid in list(corner0):
        for nb, _ in gl0.adj[vid]:
            buf1_0.add(nb)
    U1_buf = [v.vid for v in gl1.vertices if poset1.pi[0][v.vid] in buf1_0]

    for p in [1, 2, 3]:
        _run_dthb_case(poset1, [U0, U1_corner], p, "Corner-local (unbuffered)")
        _run_dthb_case(poset1, [U0, U1_buf], p, "Corner-local (1-ring H2-loc)")

    # L = 2 on 4x4 -> 8x8 -> 16x16 diagonal cut: 2-level nested boundary-local corner grading!
    poset2 = build_graph_poset_2d(dom_diag, 4, 4, max_level=2, quad_order=5)
    g0, g1, g2 = poset2.levels[0], poset2.levels[1], poset2.levels[2]
    U0_2 = list(range(len(g0.vertices)))
    # Level 1: upper-left quadrant (i <= 2, j >= 1 on 4x4)
    c1_0 = {v.vid for v in g0.vertices if v.cell_ij[0] <= 2 and v.cell_ij[1] >= 1}
    U1_2 = [v.vid for v in g1.vertices if poset2.pi[0][v.vid] in c1_0]
    # Level 2: strict sub-corner (i <= 2, j >= 5 on 8x8, staying strictly inside U1_2 with 2:1 grading!)
    c2_1 = {v.vid for v in g1.vertices if v.vid in set(U1_2) and v.cell_ij[0] <= 2 and v.cell_ij[1] >= 5}
    U2_2 = [v.vid for v in g2.vertices if poset2.pi[1][v.vid] in c2_1]

    for p in [1, 2, 3]:
        _run_dthb_case(poset2, [U0_2, U1_2, U2_2], p, "L=2 Corner-local 2:1 graded")

    # Explicit H3 test: check whether H2 => H3 or if an active coarse Q THB spline can become linearly dependent on |R|!
    print("\n--- Explicit H3 Analysis (Master THB Linear Independence on |R|) ---")
    # Construct a L=1 mesh where two coarse Q splines at p=2 are truncated by U1 such that their
    # ONLY surviving support inside R is a shared single cell/strip, or verify H2-implies-H3!
    # On 4x4 -> 8x8 square [0,1]^2 with a thin L-shaped cut, refine ALL cells EXCEPT two isolated coarse cut cells
    dom_sq = Domain2D.from_boxes((0.0, 1.0, 0.0, 1.0), boxes=[(0.0, 0.96, 0.0, 0.96)])
    pos_h3 = build_graph_poset_2d(dom_sq, 4, 4, max_level=1, quad_order=4)
    g0h, g1h = pos_h3.levels[0], pos_h3.levels[1]
    U0h = list(range(len(g0h.vertices)))
    # Refine interior 2x2 cells (1..2, 1..2) -> coarse splines touching boundary remain active,
    # while roots R = uncut cells (0..2, 0..2). Check E_{mq, fine(R)} rank at p = 2, 3!
    # Also test refining ONLY (0,0)..(2,2) (ALL roots refined!) while cut collar stays COARSE (violating H2!).
    roots0_all = {v.vid for v in g0h.vertices if v.is_uncut}
    U1_only_roots = [v.vid for v in g1h.vertices if pos_h3.pi[0][v.vid] in roots0_all]
    for p in [2, 3]:
        Q_test = build_dthb_aniso_2d(pos_h3, p - 1, p - 1, [U0h, U1_only_roots], diversified=True)
        roots_f, _, _, _ = compute_roots_bfs_2d(pos_h3, eta0=0.99, k_max=8)
        q_vd, _ = topological_supports_2d(Q_test)
        is_mq = np.zeros(Q_test.n_dof, dtype=bool)
        for r in roots_f:
            is_mq[q_vd[r]] = True
        mq = np.flatnonzero(is_mq)
        dl_qL = Q_test.levels[-1]
        fine_R = [gf for gf, vs in enumerate(dl_qL.dof_verts) if any(v in roots_f for v in vs)]
        E_mq_R = Q_test.extraction[mq, :][:, fine_R].toarray()
        sv = np.linalg.svd(E_mq_R, compute_uv=False)
        rk = int(np.sum(sv > 1e-11 * sv[0]))
        print(
            f"H3 test (all roots refined, cut collar coarse -> violates H2) p={p}: "
            f"|M_q|={len(mq)}, rk(E_mq_R)={rk}, smin/smax={sv[-1]/sv[0]:.2e}",
            flush=True,
        )
    # Now check H2-satisfied case (cut collar + 1-cell root buffer refined, interior coarse):
    cut0h = {v.vid for v in g0h.vertices if not v.is_uncut}
    buf0h = set(cut0h) | {nb for vid in cut0h for nb, _ in g0h.adj[vid]}
    U1_h2 = [v.vid for v in g1h.vertices if pos_h3.pi[0][v.vid] in buf0h]
    for p in [2, 3]:
        Q_test = build_dthb_aniso_2d(pos_h3, p - 1, p - 1, [U0h, U1_h2], diversified=True)
        roots_f, _, _, _ = compute_roots_bfs_2d(pos_h3, eta0=0.99, k_max=8)
        q_vd, _ = topological_supports_2d(Q_test)
        is_mq = np.zeros(Q_test.n_dof, dtype=bool)
        for r in roots_f:
            is_mq[q_vd[r]] = True
        mq = np.flatnonzero(is_mq)
        dl_qL = Q_test.levels[-1]
        fine_R = [gf for gf, vs in enumerate(dl_qL.dof_verts) if any(v in roots_f for v in vs)]
        E_mq_R = Q_test.extraction[mq, :][:, fine_R].toarray()
        sv = np.linalg.svd(E_mq_R, compute_uv=False)
        rk = int(np.sum(sv > 1e-11 * sv[0]))
        print(
            f"H3 test (H2 satisfied: cut+buf refined, interior coarse)      p={p}: "
            f"|M_q|={len(mq)}, rk(E_mq_R)={rk}, smin/smax={sv[-1]/sv[0]:.2e}",
            flush=True,
        )


if __name__ == "__main__":
    test_part1_pocket_promotion()
    test_part2_thin_films()
    test_part3_localized_dthb()
