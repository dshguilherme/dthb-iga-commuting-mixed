"""Round 2 Route A Core Module: Strictly Local Commuting Mixed Extensions,
Topological Support Detection, Pocket Promotion, Local Relative Roots,
Aggregate-Wise Thickness Nitsche, and Cross-Film QR Preconditioning.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from sim.exact_graph import Domain2D, GraphPoset2D, GraphPoset3D, _gauss_1d
from sim.p2_complex import (
    DTHBAnisoSpace2D,
    _lift_horizontal_deriv_sparse,
    _trimmed_deriv_matrix_1d,
    assemble_mass_matrix_2d,
)
from sim.p2_mixed import DiversifiedMixedPair2D, _vertex_h, connected_vertex_components
from sim.p3_complex_3d import DTHBAnisoSpace3D, _lift_horizontal_deriv_sparse_3d
from sim.stabilization import BoundarySegment2D


# ---------------------------------------------------------------------------
# 1. Exact Topological Support Detection (replaces v.quad_pts[:1])
# ---------------------------------------------------------------------------

def topological_supports_2d(
    space: DTHBAnisoSpace2D,
) -> Tuple[Dict[int, np.ndarray], List[List[int]]]:
    """Exact topological vertex supports of all active DOFs via extraction matrix."""
    gl = space.poset.levels[-1]
    dl_L = space.levels[-1]
    E = space.extraction.tocsr()
    dof_to_verts: List[List[int]] = []
    vert_sets: Dict[int, Set[int]] = {v.vid: set() for v in gl.vertices}

    for g in range(space.n_dof):
        s, e = E.indptr[g], E.indptr[g + 1]
        cols = E.indices[s:e]
        vals = E.data[s:e]
        vset: Set[int] = set()
        for gf, val in zip(cols, vals):
            if abs(float(val)) > 1e-14:
                for vid in dl_L.dof_verts[int(gf)]:
                    vset.add(int(vid))
        vlist = sorted(vset)
        dof_to_verts.append(vlist)
        for vid in vlist:
            vert_sets[vid].add(g)

    vert_dofs = {vid: np.array(sorted(gset), dtype=int) for vid, gset in vert_sets.items()}
    return vert_dofs, dof_to_verts


def topological_supports_3d(
    space: DTHBAnisoSpace3D,
) -> Tuple[Dict[int, np.ndarray], List[List[int]]]:
    """Exact topological vertex supports of all active DOFs in 3D via extraction matrix."""
    gl = space.poset.levels[-1]
    dl_L = space.levels[-1]
    E = space.extraction.tocsr()
    dof_to_verts: List[List[int]] = []
    vert_sets: Dict[int, Set[int]] = {v.vid: set() for v in gl.vertices}

    for g in range(space.n_dof):
        s, e = E.indptr[g], E.indptr[g + 1]
        cols = E.indices[s:e]
        vals = E.data[s:e]
        vset: Set[int] = set()
        for gf, val in zip(cols, vals):
            if abs(float(val)) > 1e-14:
                for vid in dl_L.dof_verts[int(gf)]:
                    vset.add(int(vid))
        vlist = sorted(vset)
        dof_to_verts.append(vlist)
        for vid in vlist:
            vert_sets[vid].add(g)

    vert_dofs = {vid: np.array(sorted(gset), dtype=int) for vid, gset in vert_sets.items()}
    return vert_dofs, dof_to_verts


# ---------------------------------------------------------------------------
# 2. Exact Marsden Monomial Coordinates (2D & 3D)
# ---------------------------------------------------------------------------

def marsden_monomial_coeffs_1d(knots: np.ndarray, p: int) -> List[np.ndarray]:
    """Exact Marsden identity coefficients psi_{i,a} for x^a = sum_i psi_{i,a} B_i^p(x)."""
    nb = len(knots) - p - 1
    out = []
    for a in range(p + 1):
        c = np.zeros(nb, dtype=float)
        binom_pa = math.comb(p, a)
        for i in range(nb):
            if a == 0:
                c[i] = 1.0
            else:
                ks = knots[i + 1 : i + p + 1]
                s = 0.0
                for comb in itertools.combinations(ks, a):
                    prod = 1.0
                    for val in comb:
                        prod *= float(val)
                    s += prod
                c[i] = s / binom_pa
        out.append(c)
    return out


def compute_marsden_P_2d(space: DTHBAnisoSpace2D) -> np.ndarray:
    """Exact Q_{px,py} monomial coefficient matrix via Marsden's identity."""
    dl_L = space.levels[-1]
    px, py = space.px, space.py
    cx = marsden_monomial_coeffs_1d(dl_L.knots_x, px)
    cy = marsden_monomial_coeffs_1d(dl_L.knots_y, py)
    mon_exps = [(a, b) for b in range(py + 1) for a in range(px + 1)]
    n_fine = space.extraction.shape[1]
    C_fine = np.zeros((n_fine, len(mon_exps)), dtype=float)
    for gf, jt in enumerate(dl_L.dof_tensor):
        ix = jt % dl_L.nbx
        iy = jt // dl_L.nbx
        for m_idx, (a, b) in enumerate(mon_exps):
            C_fine[gf, m_idx] = cx[a][ix] * cy[b][iy]
    E = space.extraction
    P_mat = spsolve((E @ E.T).tocsc(), E @ C_fine)
    if P_mat.ndim == 1:
        P_mat = P_mat.reshape(-1, 1)
    return np.asarray(P_mat, dtype=float)


def compute_marsden_P_3d(space: DTHBAnisoSpace3D) -> np.ndarray:
    """Exact Q_{px,py,pz} monomial coefficient matrix via Marsden's identity."""
    dl_L = space.levels[-1]
    px, py, pz = space.px, space.py, space.pz
    cx = marsden_monomial_coeffs_1d(dl_L.knots_x, px)
    cy = marsden_monomial_coeffs_1d(dl_L.knots_y, py)
    cz = marsden_monomial_coeffs_1d(dl_L.knots_z, pz)
    mon_exps = [(a, b, c) for c in range(pz + 1) for b in range(py + 1) for a in range(px + 1)]
    n_fine = space.extraction.shape[1]
    C_fine = np.zeros((n_fine, len(mon_exps)), dtype=float)
    nxy = dl_L.nbx * dl_L.nby
    for gf, jt in enumerate(dl_L.dof_tensor):
        iz = jt // nxy
        rem = jt % nxy
        iy = rem // dl_L.nbx
        ix = rem % dl_L.nbx
        for m_idx, (a, b, c) in enumerate(mon_exps):
            C_fine[gf, m_idx] = cx[a][ix] * cy[b][iy] * cz[c][iz]
    E = space.extraction
    P_mat = spsolve((E @ E.T).tocsc(), E @ C_fine)
    if P_mat.ndim == 1:
        P_mat = P_mat.reshape(-1, 1)
    return np.asarray(P_mat, dtype=float)


# ---------------------------------------------------------------------------
# 3. Root Selection: Absolute, Local k-Hop Relative, K_max Cap, Pocket Guard
# ---------------------------------------------------------------------------

def has_free_outer_face_2d(gl, vid: int) -> bool:
    """True iff vertex vid in 2D LevelGraph2D lacks at least one of its 4 axis-aligned face neighbors."""
    ci, cj = gl.vertices[vid].cell_ij
    dirs = set()
    for nbr, _ in gl.adj[vid]:
        ni, nj = gl.vertices[nbr].cell_ij
        dirs.add((ni - ci, nj - cj))
    return len(dirs) < 4


def has_free_outer_face_3d(gl, vid: int) -> bool:
    """True iff vertex vid in 3D LevelGraph3D lacks at least one of its 6 axis-aligned face neighbors."""
    ci, cj, ck = gl.vertices[vid].cell_ijk
    dirs = set()
    for nbr in gl.adj[vid]:
        ni, nj, nk = gl.vertices[nbr].cell_ijk
        dirs.add((ni - ci, nj - cj, nk - ck))
    return len(dirs) < 6


def promote_enclosed_pockets_2d(gl, roots: Set[int]) -> Tuple[Set[int], int]:
    """O(|V_L|) guard: promote any enclosed component of V_L \\ R lacking a free outer face."""
    roots = set(roots)
    promoted = 0
    seen: Set[int] = set()
    for v in gl.vertices:
        vid = v.vid
        if vid in roots or vid in seen:
            continue
        comp = []
        dq = deque([vid])
        seen.add(vid)
        touches_outer = False
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            if has_free_outer_face_2d(gl, cur):
                touches_outer = True
            for nbr, _ in gl.adj[cur]:
                if nbr not in roots and nbr not in seen:
                    seen.add(nbr)
                    dq.append(nbr)
        if not touches_outer:
            for c_vid in comp:
                roots.add(c_vid)
            promoted += len(comp)
    return roots, promoted


def promote_enclosed_pockets_3d(gl, roots: Set[int]) -> Tuple[Set[int], int]:
    """O(|V_L|) 3D guard: promote any enclosed component of V_L \\ R lacking a free outer face."""
    roots = set(roots)
    promoted = 0
    seen: Set[int] = set()
    for v in gl.vertices:
        vid = v.vid
        if vid in roots or vid in seen:
            continue
        comp = []
        dq = deque([vid])
        seen.add(vid)
        touches_outer = False
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            if has_free_outer_face_3d(gl, cur):
                touches_outer = True
            for nbr in gl.adj[cur]:
                if nbr not in roots and nbr not in seen:
                    seen.add(nbr)
                    dq.append(nbr)
        if not touches_outer:
            for c_vid in comp:
                roots.add(c_vid)
            promoted += len(comp)
    return roots, promoted


def compute_roots_bfs_2d(
    poset: GraphPoset2D,
    eta0: Optional[float] = 0.99,
    k_max: int = 8,
    pocket_guard: bool = True,
    local_rel_eta: Optional[float] = None,
    local_rel_hops: int = 2,
    forced_slaves: Optional[Set[int]] = None,
) -> Tuple[Set[int], Dict[int, int], Dict[int, int], Dict[str, int]]:
    """Compute root set R, BFS distance, and nearest root on G_L with:
    - absolute threshold |v| >= eta0 * h^2, OR
    - local k-hop relative threshold |v| >= local_rel_eta * max_{w in N_k(v)} |w|;
    - bounded K_max cap (promoting overflow vertices to R);
    - O(|V_L|) enclosed-slave-pocket promotion guard.
    """
    gl = poset.levels[-1]
    cell_area = gl.hx * gl.hy
    n_verts = len(gl.vertices)
    forced_s = set(forced_slaves) if forced_slaves else set()

    if local_rel_eta is not None:
        roots: Set[int] = set()
        for v in gl.vertices:
            if v.vid in forced_s:
                continue
            # k-hop graph neighborhood N_k(v)
            visited = {v.vid}
            frontier = {v.vid}
            max_area = v.area
            for _ in range(local_rel_hops):
                nxt = set()
                for u in frontier:
                    for nbr, _ in gl.adj[u]:
                        if nbr not in visited:
                            visited.add(nbr)
                            nxt.add(nbr)
                            if gl.vertices[nbr].area > max_area:
                                max_area = gl.vertices[nbr].area
                frontier = nxt
                if not frontier:
                    break
            if v.area >= local_rel_eta * max_area - 1e-15:
                roots.add(v.vid)
    else:
        eta_eff = 0.99 if eta0 is None else float(eta0)
        roots = {
            v.vid for v in gl.vertices
            if (v.vid not in forced_s) and (v.area >= eta_eff * cell_area - 1e-13)
        }

    # Ensure every connected component has at least one root
    comps = connected_vertex_components(poset)
    for comp in comps:
        if not any(vid in roots for vid in comp):
            cands = [vid for vid in comp if vid not in forced_s] or comp
            best = max(cands, key=lambda vid: gl.vertices[vid].area)
            roots.add(best)

    # Enforce bounded K_max reachability by promoting largest unreached vertex on overflow
    overflow_promoted = 0
    while True:
        dist: Dict[int, int] = {r: 0 for r in roots}
        root_of: Dict[int, int] = {r: r for r in roots}
        q = deque(sorted(roots))
        while q:
            cur = q.popleft()
            if dist[cur] >= k_max:
                continue
            for nbr, _ in gl.adj[cur]:
                if nbr not in dist:
                    dist[nbr] = dist[cur] + 1
                    root_of[nbr] = root_of[cur]
                    q.append(nbr)
        unreached = [v.vid for v in gl.vertices if v.vid not in dist]
        if not unreached:
            break
        cands_u = [vid for vid in unreached if vid not in forced_s] or unreached
        best_u = max(cands_u, key=lambda vid: gl.vertices[vid].area)
        roots.add(best_u)
        overflow_promoted += 1

    pocket_promoted = 0
    if pocket_guard:
        roots, pocket_promoted = promote_enclosed_pockets_2d(gl, roots)
        # Recompute BFS distances/roots after pocket promotion
        dist = {r: 0 for r in roots}
        root_of = {r: r for r in roots}
        q = deque(sorted(roots))
        while q:
            cur = q.popleft()
            for nbr, _ in gl.adj[cur]:
                if nbr not in dist:
                    dist[nbr] = dist[cur] + 1
                    root_of[nbr] = root_of[cur]
                    q.append(nbr)

    info = {
        "n_verts": n_verts,
        "n_roots": len(roots),
        "max_dist": max(dist.values()) if dist else 0,
        "overflow_promoted": overflow_promoted,
        "pocket_promoted": pocket_promoted,
    }
    return roots, dist, root_of, info


# ---------------------------------------------------------------------------
# 4. Exact Lifted Divergence Matrix (2D & 3D, Sparse)
# ---------------------------------------------------------------------------

def build_mixed_div_matrix_2d_sparse(
    Vx: DTHBAnisoSpace2D,
    Vy: DTHBAnisoSpace2D,
    Q: DTHBAnisoSpace2D,
    p: int,
) -> Tuple[sparse.csc_matrix, float]:
    """Assemble exact sparse lifted discrete divergence matrix D (nq, nvx + nvy)."""
    gl_L = Vx.poset.levels[-1]
    x0, x1, y0, y1 = gl_L.bbox
    Dx_L = _trimmed_deriv_matrix_1d(x0, x1, gl_L.nx, p)
    Dy_L = _trimmed_deriv_matrix_1d(y0, y1, gl_L.ny, p)

    div_x_L = _lift_horizontal_deriv_sparse(
        Vx.levels[-1], Q.levels[-1], Dx_L, axis=0, sign=1.0, diversified=Vx.diversified
    )
    div_y_L = _lift_horizontal_deriv_sparse(
        Vy.levels[-1], Q.levels[-1], Dy_L, axis=1, sign=1.0, diversified=Vy.diversified
    )

    # Single-level fast exact path (extraction == identity!)
    if len(Vx.poset.levels) == 1 and Vx.extraction.shape[0] == Vx.extraction.shape[1] and Q.extraction.shape[0] == Q.extraction.shape[1]:
        # Check if extraction matrices are diagonal/identity
        D_sp = sparse.hstack([div_x_L, div_y_L], format="csc")
        return D_sp, 0.0

    def _project(E_src: sparse.csr_matrix, E_dst: sparse.csr_matrix, D_fine: sparse.csr_matrix):
        if E_src.shape[0] == 0 or E_dst.shape[0] == 0:
            return sparse.csc_matrix((E_dst.shape[0], E_src.shape[0]), dtype=float), 0.0
        target = (D_fine @ E_src.T).toarray()
        gram = (E_dst @ E_dst.T).tocsc()
        rhs = E_dst @ target
        D_act = spsolve(gram, rhs)
        if D_act.ndim == 1:
            D_act = D_act.reshape(E_dst.shape[0], E_src.shape[0])
        res = float(np.max(np.abs(E_dst.T @ D_act - target)))
        D_act[np.abs(D_act) < 1e-14] = 0.0
        return sparse.csc_matrix(D_act), res

    Dx_act, rx = _project(Vx.extraction, Q.extraction, div_x_L)
    Dy_act, ry = _project(Vy.extraction, Q.extraction, div_y_L)
    return sparse.hstack([Dx_act, Dy_act], format="csc"), max(rx, ry)


def build_mixed_div_matrix_3d_sparse(
    Vx: DTHBAnisoSpace3D,
    Vy: DTHBAnisoSpace3D,
    Vz: DTHBAnisoSpace3D,
    Q: DTHBAnisoSpace3D,
    p: int,
) -> Tuple[sparse.csc_matrix, float]:
    """Assemble exact sparse lifted discrete divergence matrix D in 3D."""
    gl_L = Vx.poset.levels[-1]
    x0, x1, y0, y1, z0, z1 = gl_L.bbox
    Dx_L = _trimmed_deriv_matrix_1d(x0, x1, gl_L.nx, p)
    Dy_L = _trimmed_deriv_matrix_1d(y0, y1, gl_L.ny, p)
    Dz_L = _trimmed_deriv_matrix_1d(z0, z1, gl_L.nz, p)
    Dx = _lift_horizontal_deriv_sparse_3d(Vx.levels[-1], Q.levels[-1], Dx_L, axis=0, sign=1.0, diversified=Vx.diversified)
    Dy = _lift_horizontal_deriv_sparse_3d(Vy.levels[-1], Q.levels[-1], Dy_L, axis=1, sign=1.0, diversified=Vy.diversified)
    Dz = _lift_horizontal_deriv_sparse_3d(Vz.levels[-1], Q.levels[-1], Dz_L, axis=2, sign=1.0, diversified=Vz.diversified)
    if len(Vx.poset.levels) == 1:
        return sparse.hstack([Dx, Dy, Dz], format="csc"), 0.0
    def _project(E_src, E_dst, D_fine):
        target = (D_fine @ E_src.T).toarray()
        D_act = spsolve((E_dst @ E_dst.T).tocsc(), E_dst @ target)
        if D_act.ndim == 1:
            D_act = D_act.reshape(E_dst.shape[0], E_src.shape[0])
        res = float(np.max(np.abs(E_dst.T @ D_act - target)))
        D_act[np.abs(D_act) < 1e-14] = 0.0
        return sparse.csc_matrix(D_act), res
    Dxa, rx = _project(Vx.extraction, Q.extraction, Dx)
    Dya, ry = _project(Vy.extraction, Q.extraction, Dy)
    Dza, rz = _project(Vz.extraction, Q.extraction, Dz)
    return sparse.hstack([Dxa, Dya, Dza], format="csc"), max(rx, ry, rz)


# ---------------------------------------------------------------------------
# 5. Strictly Local Exact Right Inverse D_SS^{loc} (All p >= 1, d = 2, 3)
# ---------------------------------------------------------------------------

def build_local_right_inverse(
    D_SS: sparse.spmatrix,
    w_u: Optional[np.ndarray] = None,
    w_q: Optional[np.ndarray] = None,
    mode: str = "dag",
    m_q_int: Optional[np.ndarray] = None,
    w_u_int: Optional[np.ndarray] = None,
) -> Tuple[sparse.csc_matrix, Dict[str, object]]:
    """Construct a strictly local exact right inverse D_SS^{loc} satisfying D_SS @ D_SS^{loc} = I.

    When interior knot scales (m_q_int, w_u_int) are provided (Theorem 3.1, Eqs. 4-5),
    explicitly forms B_inc = diag(m_q_int) @ D_SS @ diag(w_u_int)^{-1} in {-1, 0, +1},
    solves the unit-weight grounded DAG/tree Laplacian on B_inc, and rescales
    D_SS^{loc} = diag(w_u_int)^{-1} @ B_inc^{dag,-R} @ diag(m_q_int).
    """
    D_phys = sparse.csc_matrix(D_SS)
    n_sq, n_su = D_phys.shape
    if n_sq == 0:
        return sparse.csc_matrix((n_su, 0), dtype=float), {
            "mode": mode, "max_depth": 0, "max_col_nnz": 0, "right_inv_res": 0.0,
            "cholesky_ok": True, "max_col_support": 0, "hyper_cols": 0, "b_inc_err": 0.0,
        }

    use_incidence_scaling = (m_q_int is not None) and (w_u_int is not None) and (mode != "global")
    if use_incidence_scaling:
        mq_vec = np.asarray(m_q_int, dtype=float)
        wu_vec = np.asarray(w_u_int, dtype=float)
        D_csc = (sparse.diags(mq_vec) @ D_phys @ sparse.diags(1.0 / wu_vec)).tocsc()
        w_u_solve = np.ones(n_su, dtype=float)
    else:
        D_csc = D_phys
        w_u_solve = np.ones(n_su, dtype=float) if w_u is None else np.asarray(w_u, dtype=float)

    if w_u is None:
        w_u = np.ones(n_su, dtype=float)
    if w_q is None:
        w_q = np.ones(n_sq, dtype=float)

    if mode == "global":
        # Weighted normal equations: W_q^{1/2} D_SS W_u^{-1} D_SS^T W_q^{1/2}
        Wu_inv = sparse.diags(1.0 / w_u)
        Wq_half = sparse.diags(np.sqrt(w_q))
        D_scaled = Wq_half @ D_phys
        L_ss = (D_scaled @ Wu_inv @ D_scaled.T).toarray()
        L_ss = 0.5 * (L_ss + L_ss.T)
        try:
            c_fac, lower = linalg.cho_factor(L_ss)
            cholesky_ok = True
        except linalg.LinAlgError:
            cholesky_ok = False
            raise ValueError("Cholesky certificate FAILED on L_SS: D_SS is rank-deficient!")
        Y = linalg.cho_solve((c_fac, lower), np.diag(np.sqrt(w_q)))
        X = (Wu_inv @ D_scaled.T) @ Y
        res = float(np.max(np.abs(D_phys @ X - np.eye(n_sq))))
        return sparse.csc_matrix(X), {
            "mode": "global", "max_depth": -1, "max_col_nnz": n_su,
            "right_inv_res": res, "cholesky_ok": cholesky_ok,
            "max_col_support": int(np.max(np.sum(np.abs(X) > 1e-13, axis=0))),
            "hyper_cols": 0, "b_inc_err": 0.0,
        }

    # Analyze column incidence structure of D_csc (or B_inc)
    col_rows: List[List[int]] = []
    grounded_cols: Dict[int, List[int]] = {r: [] for r in range(n_sq)}
    adj_edges: List[List[Tuple[int, int]]] = [[] for _ in range(n_sq)]
    hyper_cols: List[int] = []
    b_inc_err = 0.0

    for c in range(n_su):
        s, e = D_csc.indptr[c], D_csc.indptr[c + 1]
        rows_c = [int(D_csc.indices[k]) for k in range(s, e) if abs(float(D_csc.data[k])) > 1e-13]
        if use_incidence_scaling and len(rows_c) in (1, 2):
            for k in range(s, e):
                val = float(D_csc.data[k])
                if abs(val) > 1e-13:
                    b_inc_err = max(b_inc_err, abs(abs(val) - 1.0))
        col_rows.append(rows_c)
        if len(rows_c) == 1:
            grounded_cols[rows_c[0]].append(c)
        elif len(rows_c) == 2:
            r1, r2 = rows_c[0], rows_c[1]
            adj_edges[r1].append((r2, c))
            adj_edges[r2].append((r1, c))
        elif len(rows_c) > 2:
            hyper_cols.append(c)

    # Multi-source BFS from grounded rows (depth 0)
    depth = np.full(n_sq, -1, dtype=int)
    parent_edge: List[Tuple[int, int]] = [(-1, -1)] * n_sq  # (parent_row_or_-1, col_id)
    dq = deque()
    for r in range(n_sq):
        if grounded_cols[r]:
            depth[r] = 0
            parent_edge[r] = (-1, grounded_cols[r][0])
            dq.append(r)

    while dq:
        cur = dq.popleft()
        for nbr, c_id in adj_edges[cur]:
            if depth[nbr] == -1:
                depth[nbr] = depth[cur] + 1
                parent_edge[nbr] = (cur, c_id)
                dq.append(nbr)

    unreached = np.flatnonzero(depth == -1)

    if len(unreached) > 0 and len(hyper_cols) == 0:
        raise ValueError(
            f"D_SS is rank-deficient (H^d != 0): {len(unreached)}/{n_sq} slave pressure DOFs "
            f"cannot reach any grounded outer face."
        )

    # Build sparse local right inverse column-by-column
    out_r, out_c, out_v = [], [], []
    max_col_support = 0

    if mode == "tree" and len(unreached) == 0:
        # Reverse-BFS triangular solve along the spanning forest
        for r0 in range(n_sq):
            # Walk path from r0 down to depth 0
            path_rows = []
            path_cols = []
            cur = r0
            while cur != -1:
                par, cid = parent_edge[cur]
                path_rows.append(cur)
                path_cols.append(cid)
                cur = par
            # Local square triangular system D_SS[path_rows, path_cols] @ x = e_0
            m = len(path_rows)
            D_loc = D_csc[path_rows, :][:, path_cols].toarray()
            rhs = np.zeros(m, dtype=float)
            rhs[0] = 1.0
            x_loc = linalg.solve(D_loc, rhs)
            max_col_support = max(max_col_support, m)
            for cid, val in zip(path_cols, x_loc):
                if abs(val) > 1e-15:
                    out_r.append(cid); out_c.append(r0); out_v.append(float(val))
    else:
        # Shortest-path DAG minimum-norm local right inverse (with hypergraph patch fallback for multilevel)
        # Pre-index hyper-column adjacency if any
        row_to_hyper: Dict[int, List[int]] = {}
        for hc in hyper_cols:
            for r in col_rows[hc]:
                row_to_hyper.setdefault(r, []).append(hc)

        for r0 in range(n_sq):
            if depth[r0] >= 0:
                # Collect descending shortest-path DAG from r0
                V_dag: List[int] = [r0]
                V_set: Set[int] = {r0}
                U_set: Set[int] = set()
                q_dag = deque([r0])
                while q_dag:
                    cur = q_dag.popleft()
                    if depth[cur] == 0:
                        for gc in grounded_cols[cur]:
                            U_set.add(gc)
                    else:
                        for nbr, cid in adj_edges[cur]:
                            if depth[nbr] == depth[cur] - 1:
                                U_set.add(cid)
                                if nbr not in V_set:
                                    V_set.add(nbr)
                                    V_dag.append(nbr)
                                    q_dag.append(nbr)
                U_dag = sorted(U_set)
                D_loc = D_csc[V_dag, :][:, U_dag].toarray()
                wu_loc = w_u_solve[U_dag]
                L_loc = (D_loc / wu_loc[None, :]) @ D_loc.T
                L_loc = 0.5 * (L_loc + L_loc.T)
                rhs = np.zeros(len(V_dag), dtype=float)
                rhs[0] = 1.0
                y_loc = linalg.solve(L_loc, rhs, assume_a="pos")
                x_loc = (D_loc.T @ y_loc) / wu_loc
                max_col_support = max(max_col_support, len(U_dag))
                for cid, val in zip(U_dag, x_loc):
                    if abs(val) > 1e-15:
                        out_r.append(cid); out_c.append(r0); out_v.append(float(val))
            else:
                # Multilevel hyper-column fallback: grow local connected patch until e_{r0} is in range
                V_set = {r0}
                U_set = set()
                solved = False
                for _expand in range(max(12, n_sq)):
                    # Add all columns incident to V_set
                    new_u = set()
                    for r in V_set:
                        for gc in grounded_cols[r]:
                            new_u.add(gc)
                        for _, cid in adj_edges[r]:
                            new_u.add(cid)
                        for hc in row_to_hyper.get(r, []):
                            new_u.add(hc)
                    U_set |= new_u
                    # Closure: include all rows touched by U_set (guarantees zero spillover!)
                    Q_touch = set(V_set)
                    for cid in U_set:
                        for r in col_rows[cid]:
                            Q_touch.add(r)
                    # Also include descending DAGs of any grounded-reachable rows in Q_touch
                    q_extra = deque([r for r in Q_touch if depth[r] >= 0])
                    while q_extra:
                        cur = q_extra.popleft()
                        if depth[cur] == 0:
                            for gc in grounded_cols[cur]:
                                U_set.add(gc)
                        else:
                            for nbr, cid in adj_edges[cur]:
                                if depth[nbr] == depth[cur] - 1:
                                    U_set.add(cid)
                                    if nbr not in Q_touch:
                                        Q_touch.add(nbr)
                                        q_extra.append(nbr)
                    V_list = [r0] + sorted(Q_touch - {r0})
                    U_list = sorted(U_set)
                    D_loc = D_csc[V_list, :][:, U_list].toarray()
                    wu_loc = w_u_solve[U_list]
                    L_loc = (D_loc / wu_loc[None, :]) @ D_loc.T
                    rhs = np.zeros(len(V_list), dtype=float)
                    rhs[0] = 1.0
                    y_loc, *_ = linalg.lstsq(L_loc, rhs)
                    x_loc = (D_loc.T @ y_loc) / wu_loc
                    if np.max(np.abs(D_loc @ x_loc - rhs)) < 1e-11:
                        max_col_support = max(max_col_support, len(U_list))
                        for cid, val in zip(U_list, x_loc):
                            if abs(val) > 1e-15:
                                out_r.append(cid); out_c.append(r0); out_v.append(float(val))
                        solved = True
                        break
                    V_set = Q_touch
                if not solved:
                    raise ValueError(f"Hypergraph local patch failed for slave pressure DOF {r0}")

    X_loc = sparse.csc_matrix((out_v, (out_r, out_c)), shape=(n_su, n_sq), dtype=float)
    if use_incidence_scaling:
        X_loc = (sparse.diags(1.0 / wu_vec) @ X_loc @ sparse.diags(mq_vec)).tocsc()
    res_mat = D_phys @ X_loc - sparse.eye(n_sq, format="csc")
    right_inv_res = float(np.max(np.abs(res_mat.data))) if res_mat.nnz > 0 else 0.0

    # Runtime Cholesky certificate on weighted L_SS (for small/moderate collars)
    cholesky_ok = True
    if n_sq <= 1500:
        Wu_inv = sparse.diags(1.0 / w_u)
        Wq_half = sparse.diags(np.sqrt(w_q))
        D_sc = Wq_half @ D_phys
        L_ss = (D_sc @ Wu_inv @ D_sc.T).toarray()
        L_ss = 0.5 * (L_ss + L_ss.T)
        try:
            linalg.cho_factor(L_ss)
        except linalg.LinAlgError:
            cholesky_ok = False

    return X_loc, {
        "mode": mode,
        "max_depth": int(np.max(depth)) if n_sq > 0 else 0,
        "max_col_support": max_col_support,
        "right_inv_res": right_inv_res,
        "cholesky_ok": cholesky_ok,
        "hyper_cols": len(hyper_cols),
        "b_inc_err": b_inc_err,
    }


# ---------------------------------------------------------------------------
# 6. Full Sparse Commuting AgFEM/CMR Builder (2D, Marsden + Topological + Local D_SS^loc)
# ---------------------------------------------------------------------------

def build_aniso_agfem_2d_sparse(
    space: DTHBAnisoSpace2D,
    roots: Set[int],
    dist: Dict[int, int],
    root_of: Dict[int, int],
) -> Tuple[sparse.csc_matrix, np.ndarray, np.ndarray, np.ndarray, Dict[int, np.ndarray], List[List[int]]]:
    """Sparse Marsden AgFEM extension using exact topological support detection."""
    vert_dofs, dof_to_verts = topological_supports_2d(space)
    is_master = np.zeros(space.n_dof, dtype=bool)
    for r in roots:
        is_master[vert_dofs[r]] = True

    master_ids = np.flatnonzero(is_master)
    slave_ids = np.flatnonzero(~is_master)
    m_map = {int(g): k for k, g in enumerate(master_ids)}

    P_mat = compute_marsden_P_2d(space)
    rows = list(master_ids)
    cols = list(range(len(master_ids)))
    vals = [1.0] * len(master_ids)

    is_single_level = (
        len(space.poset.levels) == 1
        and space.extraction.shape[0] == space.extraction.shape[1]
    )
    gl = space.poset.levels[-1]
    dl_L = space.levels[-1]
    px, py = space.px, space.py
    mon_exps = [(a, b) for b in range(py + 1) for a in range(px + 1)]

    def _local_shifted_marsden_rows(dof_ids: np.ndarray, xc: float, yc: float) -> np.ndarray:
        """Exact Marsden coordinates in locally centered/scaled monomials ((x-xc)/hx)^a ((y-yc)/hy)^b."""
        kx_s = (dl_L.knots_x - xc) / gl.hx
        ky_s = (dl_L.knots_y - yc) / gl.hy
        cx_s = marsden_monomial_coeffs_1d(kx_s, px)
        cy_s = marsden_monomial_coeffs_1d(ky_s, py)
        out = np.zeros((len(dof_ids), len(mon_exps)), dtype=float)
        for idx_r, g in enumerate(dof_ids):
            jt = dl_L.dof_tensor[int(g)]
            ix = jt % dl_L.nbx
            iy = jt // dl_L.nbx
            for m_idx, (a, b) in enumerate(mon_exps):
                out[idx_r, m_idx] = cx_s[a][ix] * cy_s[b][iy]
        return out

    # Cache lstsq factorization per root cell for fast O(N) assembly on fine meshes (nx=96!)
    root_pinv_cache: Dict[int, Tuple[np.ndarray, np.ndarray, float, float]] = {}
    for s in slave_ids:
        best_v = min(dof_to_verts[int(s)], key=lambda vid: (dist[vid], root_of[vid]))
        best_r = root_of[best_v]
        if best_r not in root_pinv_cache:
            M_r = np.array([g for g in vert_dofs[best_r] if is_master[g]], dtype=int)
            ci, cj = gl.vertices[best_r].cell_ij
            xc = gl.bbox[0] + (ci + 0.5) * gl.hx
            yc = gl.bbox[2] + (cj + 0.5) * gl.hy
            if is_single_level:
                A_loc = _local_shifted_marsden_rows(M_r, xc, yc).T
            else:
                A_loc = P_mat[M_r, :].T
            pinv_A = linalg.pinv(A_loc)
            root_pinv_cache[best_r] = (M_r, pinv_A, xc, yc)
        M_r, pinv_A, xc, yc = root_pinv_cache[best_r]
        if is_single_level:
            b_loc = _local_shifted_marsden_rows(np.array([int(s)], dtype=int), xc, yc)[0]
        else:
            b_loc = P_mat[int(s), :]
        w_loc = pinv_A @ b_loc
        for gm, wval in zip(M_r, w_loc):
            if abs(float(wval)) > 1e-15:
                rows.append(int(s))
                cols.append(m_map[int(gm)])
                vals.append(float(wval))

    C = sparse.csc_matrix((vals, (rows, cols)), shape=(space.n_dof, len(master_ids)), dtype=float)
    return C, master_ids, slave_ids, P_mat, vert_dofs, dof_to_verts


def _curry_schoenberg_weights_2d(
    Vx: DTHBAnisoSpace2D,
    Vy: DTHBAnisoSpace2D,
    Q: DTHBAnisoSpace2D,
    sq: np.ndarray,
    su_ids: np.ndarray,
    p: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Curry-Schoenberg interior cell weights m_q^int and transverse face weights w_u^int
    so B_inc = diag(m_q^int) D_CC diag(w_u^int)^{-1} has entries in {-1, 0, +1} (Theorem 3.1, Eqs. 4-5).
    """
    dl_xL = Vx.levels[-1]
    dl_yL = Vy.levels[-1]
    dl_qL = Q.levels[-1]
    kx_p = dl_xL.knots_x
    ky_p = dl_yL.knots_y
    dx_q = np.array([(kx_p[j + p + 1] - kx_p[j + 1]) / float(p) for j in range(dl_qL.nbx)], dtype=float)
    dy_q = np.array([(ky_p[j + p + 1] - ky_p[j + 1]) / float(p) for j in range(dl_qL.nby)], dtype=float)

    gl0 = Vx.poset.levels[0]
    L_max = len(Vx.poset.levels) - 1
    Eq = Q.extraction.tocsr()
    Ex = Vx.extraction.tocsr()
    Ey = Vy.extraction.tocsr()

    m_q_int = np.ones(len(sq), dtype=float)
    for k, g in enumerate(sq):
        g_int = int(g)
        lv = int(Q.active_levels[g_int])
        scale = 2.0 ** (L_max - lv)
        if lv == L_max and Eq.indptr[g_int + 1] > Eq.indptr[g_int]:
            gf = int(Eq.indices[Eq.indptr[g_int]])
            it = dl_qL.dof_tensor[gf]
            jx = it % dl_qL.nbx
            jy = it // dl_qL.nbx
            m_q_int[k] = float(dx_q[jx] * dy_q[jy])
        else:
            m_q_int[k] = float((gl0.hx * (0.5 ** lv)) * (gl0.hy * (0.5 ** lv)))
        _ = scale

    nvx = Vx.n_dof
    w_u_int = np.ones(len(su_ids), dtype=float)
    for k, g in enumerate(su_ids):
        g_int = int(g)
        if g_int < nvx:
            lv = int(Vx.active_levels[g_int])
            if lv == L_max and Ex.indptr[g_int + 1] > Ex.indptr[g_int]:
                gf = int(Ex.indices[Ex.indptr[g_int]])
                it = dl_xL.dof_tensor[gf]
                iy = it // dl_xL.nbx
                w_u_int[k] = float(dy_q[iy])
            else:
                w_u_int[k] = float(gl0.hy * (0.5 ** lv))
        else:
            gy = g_int - nvx
            lv = int(Vy.active_levels[gy])
            if lv == L_max and Ey.indptr[gy + 1] > Ey.indptr[gy]:
                gf = int(Ey.indices[Ey.indptr[gy]])
                it = dl_yL.dof_tensor[gf]
                ix = it % dl_yL.nbx
                w_u_int[k] = float(dx_q[ix])
            else:
                w_u_int[k] = float(gl0.hx * (0.5 ** lv))

    return m_q_int, w_u_int


def build_commuting_2d_v2(
    Vx: DTHBAnisoSpace2D,
    Vy: DTHBAnisoSpace2D,
    Q: DTHBAnisoSpace2D,
    p: int,
    eta0: Optional[float] = 0.99,
    k_max: int = 8,
    pocket_guard: bool = True,
    local_rel_eta: Optional[float] = None,
    local_rel_hops: int = 2,
    inv_mode: str = "dag",
    forced_slaves: Optional[Set[int]] = None,
) -> Dict[str, object]:
    """Complete Round 2 commuting AgFEM/CMR builder in 2D (sparse, topological, strictly local D_SS^loc)."""
    D, lift_res = build_mixed_div_matrix_2d_sparse(Vx, Vy, Q, p)
    roots, dist, root_of, root_info = compute_roots_bfs_2d(
        Vx.poset,
        eta0=eta0,
        k_max=k_max,
        pocket_guard=pocket_guard,
        local_rel_eta=local_rel_eta,
        local_rel_hops=local_rel_hops,
        forced_slaves=forced_slaves,
    )

    Cx0, mx, sx, Px, _, dof_verts_x = build_aniso_agfem_2d_sparse(Vx, roots, dist, root_of)
    Cy0, my, sy, Py, _, dof_verts_y = build_aniso_agfem_2d_sparse(Vy, roots, dist, root_of)
    Cp, mq, sq, Pq, _, dof_verts_q = build_aniso_agfem_2d_sparse(Q, roots, dist, root_of)

    nvx = Vx.n_dof
    gl_last = Vx.poset.levels[-1]

    def _assemble_blocks():
        _Cx0, _mx, _sx, _Px, _, _dvx = build_aniso_agfem_2d_sparse(Vx, roots, dist, root_of)
        _Cy0, _my, _sy, _Py, _, _dvy = build_aniso_agfem_2d_sparse(Vy, roots, dist, root_of)
        _Cp, _mq, _sq, _Pq, _, _dvq = build_aniso_agfem_2d_sparse(Q, roots, dist, root_of)
        _mu = np.concatenate([_mx, nvx + _my])
        _su = np.concatenate([_sx, nvx + _sy])
        _Cu0 = sparse.block_diag([_Cx0, _Cy0], format="csc")
        _DMM = D[_mq, :][:, _mu].tocsc()
        _DMS = D[_mq, :][:, _su].tocsc()
        _DSM = D[_sq, :][:, _mu].tocsc()
        _DSS = D[_sq, :][:, _su].tocsc()
        return _Cx0, _Cy0, _Cp, _Px, _Py, _Pq, _dvx, _dvy, _dvq, _mx, _my, _mq, _sx, _sy, _sq, _mu, _su, _Cu0, _DMM, _DMS, _DSM, _DSS

    Cx0, Cy0, Cp, Px, Py, Pq, dof_verts_x, dof_verts_y, dof_verts_q, mx, my, mq, sx, sy, sq, mu_ids, su_ids, Cu0, D_MM, D_MS, D_SM, D_SS = _assemble_blocks()
    gl0 = Vx.poset.levels[0]
    h0 = min(gl0.hx, gl0.hy)
    h_q_all = np.array([h0 * (0.5 ** int(Q.active_levels[g])) for g in range(Q.n_dof)], dtype=float)
    d_ms_norm = float(np.max(np.abs(D_MS.data))) if D_MS.nnz > 0 else 0.0
    _nd0 = D @ Cu0 - Cp @ D_MM
    naive_res = float(np.max(np.abs(_nd0.data))) if _nd0.nnz > 0 else 0.0
    w_u = np.ones(len(su_ids), dtype=float)
    w_q = (h_q_all[sq] ** 2) if len(sq) > 0 else np.zeros(0, dtype=float)

    # Degree-p slave-pressure incidence graph G_q^S guard (closes MAJOR-R2-1 when empty hole < (p+1)*sqrt(d)*h):
    sq_promoted = 0

    def _promote_for_row(target_row: Optional[int]) -> bool:
        nonlocal roots, dist, root_of, sq_promoted
        nonlocal Cx0, Cy0, Cp, Px, Py, Pq, dof_verts_x, dof_verts_y, dof_verts_q
        nonlocal mx, my, mq, sx, sy, sq, mu_ids, su_ids, Cu0, D_MM, D_MS, D_SM, D_SS
        nonlocal d_ms_norm, naive_res, w_u, w_q
        if target_row is not None and 0 <= target_row < len(sq):
            cand = [vid for vid in dof_verts_q[int(sq[target_row])] if vid not in roots]
        else:
            cand = []
        if not cand:
            for q_gid in sq:
                for vid in dof_verts_q[int(q_gid)]:
                    if vid not in roots:
                        cand.append(vid)
        if not cand:
            return False
        best_vid = max(set(cand), key=lambda vid: float(gl_last.vertices[vid].area))
        roots.add(best_vid)
        sq_promoted += 1
        dist = {r: 0 for r in roots}
        root_of = {r: r for r in roots}
        dq_r = deque(sorted(roots))
        while dq_r:
            cur = dq_r.popleft()
            for nb, _ in gl_last.adj[cur]:
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    root_of[nb] = root_of[cur]
                    dq_r.append(nb)
        Cx0, Cy0, Cp, Px, Py, Pq, dof_verts_x, dof_verts_y, dof_verts_q, mx, my, mq, sx, sy, sq, mu_ids, su_ids, Cu0, D_MM, D_MS, D_SM, D_SS = _assemble_blocks()
        d_ms_norm = float(np.max(np.abs(D_MS.data))) if D_MS.nnz > 0 else 0.0
        nd = D @ Cu0 - Cp @ D_MM
        naive_res = float(np.max(np.abs(nd.data))) if nd.nnz > 0 else 0.0
        w_u = np.ones(len(su_ids), dtype=float)
        w_q = (h_q_all[sq] ** 2) if len(sq) > 0 else np.zeros(0, dtype=float)
        return True

    if pocket_guard and len(sq) > 0:
        max_sink_depth = max(int(k_max), 4)
        for _ in range(len(gl_last.vertices)):
            D_csc = D_SS.tocsc()
            D_csr = D_SS.tocsr()
            depth_q = [-1] * len(sq)
            q_bfs: deque[int] = deque()
            for j in range(D_csc.shape[1]):
                p0, p1 = D_csc.indptr[j], D_csc.indptr[j + 1]
                nz_rows = [int(D_csc.indices[idx]) for idx in range(p0, p1) if abs(D_csc.data[idx]) > 1e-13]
                if len(nz_rows) == 1 and depth_q[nz_rows[0]] == -1:
                    depth_q[nz_rows[0]] = 0
                    q_bfs.append(nz_rows[0])
            while q_bfs:
                r = q_bfs.popleft()
                rp0, rp1 = D_csr.indptr[r], D_csr.indptr[r + 1]
                for idx in range(rp0, rp1):
                    if abs(D_csr.data[idx]) <= 1e-13:
                        continue
                    c = int(D_csr.indices[idx])
                    cp0, cp1 = D_csc.indptr[c], D_csc.indptr[c + 1]
                    for idx2 in range(cp0, cp1):
                        if abs(D_csc.data[idx2]) > 1e-13:
                            rn = int(D_csc.indices[idx2])
                            if depth_q[rn] == -1:
                                depth_q[rn] = depth_q[r] + 1
                                q_bfs.append(rn)
            unreached = [r for r in range(len(sq)) if depth_q[r] == -1]
            if unreached:
                if not _promote_for_row(unreached[0]):
                    break
                continue
            deep_rows = [r for r in range(len(sq)) if depth_q[r] > max_sink_depth]
            if deep_rows:
                deepest = max(deep_rows, key=lambda r: depth_q[r])
                if not _promote_for_row(deepest):
                    break
                continue
            break

    if len(sq) > 0:
        while True:
            Ep = Cp[sq, :].tocsc()
            Eu0 = Cu0[su_ids, :].tocsc()
            R_comm = (Ep @ D_MM - D_SM - D_SS @ Eu0).tocsc()
            try:
                mq_int, wu_int = _curry_schoenberg_weights_2d(Vx, Vy, Q, sq, su_ids, p)
                D_SS_inv, inv_info = build_local_right_inverse(
                    D_SS, w_u=w_u, w_q=w_q, mode=inv_mode, m_q_int=mq_int, w_u_int=wu_int
                )
                break
            except ValueError as exc:
                if not pocket_guard:
                    raise
                import re as _re
                m_row = _re.search(r"DOF (\d+)", str(exc))
                t_row = int(m_row.group(1)) if m_row else None
                if not _promote_for_row(t_row):
                    raise
                if len(sq) == 0:
                    D_SS_inv = sparse.csc_matrix((len(su_ids), 0), dtype=float)
                    inv_info = {"mode": inv_mode, "max_depth": 0, "max_col_support": 0, "right_inv_res": 0.0, "cholesky_ok": True, "hyper_cols": 0}
                    break
        if sq_promoted > 0:
            root_info["pocket_promoted"] = int(root_info.get("pocket_promoted", 0)) + sq_promoted
            root_info["n_roots"] = len(roots)
        if len(sq) > 0:
            dE_u = (D_SS_inv @ R_comm).tocsc()
            # Assemble Cu = Cu0 + P_su @ dE_u
            P_su = sparse.csc_matrix(
                (np.ones(len(su_ids)), (su_ids, np.arange(len(su_ids)))),
                shape=(Cu0.shape[0], len(su_ids)),
            )
            Cu = (Cu0 + P_su @ dE_u).tocsc()
            comm_diff = D @ Cu - Cp @ D_MM
            comm_res = float(np.max(np.abs(comm_diff.data))) if comm_diff.nnz > 0 else 0.0
            dE_max = float(np.max(np.abs(dE_u.data))) if dE_u.nnz > 0 else 0.0
        else:
            dE_u = sparse.csc_matrix((len(su_ids), len(mu_ids)), dtype=float)
            Cu = Cu0.copy()
            comm_res = naive_res
            dE_max = 0.0
    else:
        D_SS_inv = sparse.csc_matrix((len(su_ids), 0), dtype=float)
        dE_u = sparse.csc_matrix((len(su_ids), len(mu_ids)), dtype=float)
        Cu = Cu0.copy()
        comm_res = naive_res
        dE_max = 0.0
        inv_info = {
            "mode": inv_mode, "max_depth": 0, "max_col_support": 0,
            "right_inv_res": 0.0, "cholesky_ok": True, "hyper_cols": 0,
        }

    # Verify polynomial reproduction
    Pu = linalg.block_diag(Px, Py)
    poly_u_comm = float(np.max(np.abs(Cu @ Pu[mu_ids, :] - Pu))) if Pu.size else 0.0
    poly_p = float(np.max(np.abs(Cp @ Pq[mq, :] - Pq))) if Pq.size else 0.0

    # Conditioning of weighted D_SS (skip SVD only if huge)
    cond_ss = float("nan")
    h_smin_ss = float("nan")
    if 0 < len(sq) <= 1500:
        D_sc = (sparse.diags(np.sqrt(w_q)) @ D_SS @ sparse.diags(1.0 / np.sqrt(w_u))).toarray()
        sv = np.linalg.svd(D_sc, compute_uv=False)
        cond_ss = float(sv[0] / max(sv[-1], 1e-16))
        # Also unweighted h * smin on single-level
        sv_raw = np.linalg.svd(D_SS.toarray(), compute_uv=False)
        h_L = min(Vx.poset.levels[-1].hx, Vx.poset.levels[-1].hy)
        h_smin_ss = float(sv_raw[-1] * h_L)

    return {
        "D": D, "D_MM": D_MM, "D_SS": D_SS, "D_SS_inv": D_SS_inv,
        "D_MS_norm": d_ms_norm, "lift_res": lift_res,
        "Cu0": Cu0, "Cu": Cu, "Cp": Cp, "dE_u": dE_u,
        "mx": mx, "my": my, "sx": sx, "sy": sy,
        "mu_ids": mu_ids, "su_ids": su_ids, "mq": mq, "sq": sq,
        "roots": roots, "dist": dist, "root_of": root_of, "root_info": root_info,
        "naive_res": naive_res, "comm_res": comm_res, "dE_max": dE_max,
        "rinv_res": float(inv_info.get("right_inv_res", 0.0)),
        "max_hop_radius": int(inv_info.get("max_depth", 0)),
        "poly_u_comm": poly_u_comm, "poly_p": poly_p,
        "poly_res_u": poly_u_comm, "poly_res_p": poly_p,
        "cond_ss": cond_ss, "h_smin_ss": h_smin_ss, "inv_info": inv_info,
        "dof_verts_u": dof_verts_x + dof_verts_y, "dof_verts_q": dof_verts_q,
        "u_dof_to_verts": dof_verts_x + dof_verts_y, "q_dof_to_verts": dof_verts_q,
    }


# ---------------------------------------------------------------------------
# 7. Exact Point-on-Polygon Boundary Segment Detector (Fixes exp3 Bug!)
# ---------------------------------------------------------------------------

def extract_polygon_boundary_segs(
    poset: GraphPoset2D,
    poly_verts: Sequence[Tuple[float, float]],
    bc_fn: Callable[[np.ndarray], np.ndarray],
    edge_filter: Optional[Callable[[Tuple[float, float], Tuple[float, float], Tuple[float, float]], bool]] = None,
    tol: float = 1e-9,
) -> List[BoundarySegment2D]:
    """Extract exact cut boundary segments lying on a CCW polygon boundary (never uses radial heuristic)."""
    gl = poset.levels[-1]
    n_p = len(poly_verts)
    # Ensure CCW orientation via signed area
    signed_area = 0.5 * sum(
        poly_verts[i][0] * poly_verts[(i + 1) % n_p][1] - poly_verts[(i + 1) % n_p][0] * poly_verts[i][1]
        for i in range(n_p)
    )
    verts = list(poly_verts) if signed_area > 0 else list(reversed(poly_verts))
    edges = [(verts[i], verts[(i + 1) % n_p]) for i in range(n_p)]
    out_normals = []
    for a, b in edges:
        ex, ey = b[0] - a[0], b[1] - a[1]
        el = math.hypot(ex, ey)
        out_normals.append((ey / el, -ex / el))

    segs: List[BoundarySegment2D] = []
    for v in gl.vertices:
        for poly in v.polys:
            m = len(poly)
            for k in range(m):
                a, b = poly[k], poly[(k + 1) % m]
                el = math.hypot(b[0] - a[0], b[1] - a[1])
                if el < 1e-12:
                    continue
                mx, my = 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])
                best_n = None
                for (p0, p1), nrm in zip(edges, out_normals):
                    ex, ey = p1[0] - p0[0], p1[1] - p0[1]
                    L2 = ex * ex + ey * ey
                    t = ((mx - p0[0]) * ex + (my - p0[1]) * ey) / L2
                    if -1e-7 <= t <= 1.0 + 1e-7:
                        px, py = p0[0] + t * ex, p0[1] + t * ey
                        if math.hypot(mx - px, my - py) < tol:
                            cross = abs((b[0] - a[0]) * ey - (b[1] - a[1]) * ex) / (el * math.sqrt(L2))
                            if cross < 1e-7:
                                best_n = nrm
                                break
                if best_n is not None:
                    if edge_filter is None or edge_filter(a, b, best_n):
                        segs.append(BoundarySegment2D(v.vid, a, b, best_n, bc_fn))
    return segs


# ---------------------------------------------------------------------------
# 8. Aggregate-Wise Inverse-Trace Scale h_{perp, A(r)} (Zero Oracle!)
# ---------------------------------------------------------------------------

def compute_aggregate_h_perp_2d(
    poset: GraphPoset2D,
    root_of: Dict[int, int],
    dirichlet_segs: Sequence[BoundarySegment2D],
) -> Dict[int, float]:
    """Compute oracle-free root-aggregate inverse-trace scale:
      h_{perp, A(r)} = min(h_r, sum_{v in A(r)} |v| / sum_{v in A(r)} |Gamma_{D,v}|)
    assigned to every vertex v via its root r(v).
    """
    gl = poset.levels[-1]
    h_cell = min(gl.hx, gl.hy)
    agg_area: Dict[int, float] = {}
    agg_dlen: Dict[int, float] = {}
    for v in gl.vertices:
        r = root_of[v.vid]
        agg_area[r] = agg_area.get(r, 0.0) + float(v.area)
        agg_dlen.setdefault(r, 0.0)
    for seg in dirichlet_segs:
        r = root_of[seg.vid_L]
        agg_dlen[r] = agg_dlen.get(r, 0.0) + math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1])

    h_perp_vert: Dict[int, float] = {}
    for v in gl.vertices:
        r = root_of[v.vid]
        dl = agg_dlen.get(r, 0.0)
        if dl > 1e-14:
            h_perp_vert[v.vid] = min(h_cell, agg_area[r] / dl)
        else:
            h_perp_vert[v.vid] = h_cell
    return h_perp_vert


# ---------------------------------------------------------------------------
# 9. General Sparse Stokes Assembler: Symmetric (b_h, b_h) & Non-Symmetric (b_h, b_0)
# ---------------------------------------------------------------------------

def assemble_stokes_2d_v2(
    pair: DiversifiedMixedPair2D,
    body_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_segs: Sequence[BoundarySegment2D],
    neumann_segs: Sequence[BoundarySegment2D] = (),
    mu: float = 1.0,
    gamma_n: float = 10.0,
    h_perp_map: Optional[Dict[int, float]] = None,
    use_agg_h_penalty: bool = False,
    root_of: Optional[Dict[int, int]] = None,
) -> Dict[str, object]:
    """Assemble sparse Stokes operators separating B_0 (volume div) and B_h (with Nitsche normal trace).

    - Symmetric Nitsche:     momentum uses B_h.T, continuity uses B_h, rhs_p = f_p_h.
    - Non-symmetric Nitsche: momentum uses B_h.T, continuity uses B_0, rhs_p = 0 (exact div u_h = 0!).
    - Penalty scale:
      - If h_perp_map is given: uses h_perp_map[seg.vid_L] (aggregate inverse-trace scale).
      - Else if use_agg_h_penalty and root_of is given: uses aggregate diameter h_A = diam(A(r)).
      - Else: uses cell size h_v.
    """
    gl = pair.poset.levels[-1]
    nvx, nvy, nu, nq = pair.nvx, pair.nvy, pair.nu, pair.nq
    h_cell = min(gl.hx, gl.hy)

    # Optional aggregate diameter map
    agg_diam: Dict[int, float] = {}
    if use_agg_h_penalty and root_of is not None:
        agg_cells: Dict[int, List[Tuple[int, int]]] = {}
        for v in gl.vertices:
            agg_cells.setdefault(root_of[v.vid], []).append(v.cell_ij)
        for r, cjs in agg_cells.items():
            xs = [c[0] for c in cjs]; ys = [c[1] for c in cjs]
            dx = (max(xs) - min(xs) + 1) * gl.hx
            dy = (max(ys) - min(ys) + 1) * gl.hy
            agg_diam[r] = math.hypot(dx, dy)

    a_r, a_c, a_v = [], [], []
    b0_r, b0_c, b0_v = [], [], []
    bn_r, bn_c, bn_v = [], [], []
    f_u = np.zeros(nu, dtype=float)
    f_p_h = np.zeros(nq, dtype=float)

    for v in gl.vertices:
        idx_x, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        idx_y, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        idx_q, [Nq] = pair.Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        w = v.quad_wts
        bf = body_fn(v.quad_pts)

        if len(idx_x):
            Kxx = mu * ((Nxx.T * w) @ Nxx + (Nxy.T * w) @ Nxy)
            Ix, Jx = np.meshgrid(idx_x, idx_x, indexing="ij")
            a_r.append(Ix.ravel()); a_c.append(Jx.ravel()); a_v.append(Kxx.ravel())
            f_u[idx_x] += Nx.T @ (w * bf[:, 0])
            if len(idx_q):
                Bqx = -((Nq.T * w) @ Nxx)
                Iq, Jq = np.meshgrid(idx_q, idx_x, indexing="ij")
                b0_r.append(Iq.ravel()); b0_c.append(Jq.ravel()); b0_v.append(Bqx.ravel())

        if len(idx_y):
            Kyy = mu * ((Nyx.T * w) @ Nyx + (Nyy.T * w) @ Nyy)
            gd_y = nvx + idx_y
            Iy, Jy = np.meshgrid(gd_y, gd_y, indexing="ij")
            a_r.append(Iy.ravel()); a_c.append(Jy.ravel()); a_v.append(Kyy.ravel())
            f_u[gd_y] += Ny.T @ (w * bf[:, 1])
            if len(idx_q):
                Bqy = -((Nq.T * w) @ Nyy)
                Iq, Jq = np.meshgrid(idx_q, gd_y, indexing="ij")
                b0_r.append(Iq.ravel()); b0_c.append(Jq.ravel()); b0_v.append(Bqy.ravel())

    gp1, gw1 = _gauss_1d(pair.p + 3)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0; x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
        wts = gw1 * L
        idx_x, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        idx_y, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        idx_q, [Nq] = pair.Q.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        gval = seg.g_fn(pts)

        if h_perp_map is not None:
            h_eff_x = h_eff_y = h_perp_map[seg.vid_L]
        elif use_agg_h_penalty and root_of is not None:
            h_eff_x = h_eff_y = agg_diam[root_of[seg.vid_L]]
        else:
            h_eff_x = _vertex_h(pair.Vx, idx_x) if len(idx_x) else h_cell
            h_eff_y = _vertex_h(pair.Vy, idx_y) if len(idx_y) else h_cell

        if len(idx_x):
            pen_x = gamma_n * mu * (pair.p + 1) ** 2 / h_eff_x
            dNx = nx * Nxx + ny * Nxy
            Ax = -mu * ((Nx.T * wts) @ dNx + (dNx.T * wts) @ Nx) + pen_x * ((Nx.T * wts) @ Nx)
            Ix, Jx = np.meshgrid(idx_x, idx_x, indexing="ij")
            a_r.append(Ix.ravel()); a_c.append(Jx.ravel()); a_v.append(Ax.ravel())
            f_u[idx_x] += -mu * (dNx.T @ (wts * gval[:, 0])) + pen_x * (Nx.T @ (wts * gval[:, 0]))
            if len(idx_q):
                Bx_n = (Nq.T * wts) @ (nx * Nx)
                Iq, Jq = np.meshgrid(idx_q, idx_x, indexing="ij")
                bn_r.append(Iq.ravel()); bn_c.append(Jq.ravel()); bn_v.append(Bx_n.ravel())
                f_p_h[idx_q] += Nq.T @ (wts * nx * gval[:, 0])

        if len(idx_y):
            pen_y = gamma_n * mu * (pair.p + 1) ** 2 / h_eff_y
            dNy = nx * Nyx + ny * Nyy
            Ay = -mu * ((Ny.T * wts) @ dNy + (dNy.T * wts) @ Ny) + pen_y * ((Ny.T * wts) @ Ny)
            gd_y = nvx + idx_y
            Iy, Jy = np.meshgrid(gd_y, gd_y, indexing="ij")
            a_r.append(Iy.ravel()); a_c.append(Jy.ravel()); a_v.append(Ay.ravel())
            f_u[gd_y] += -mu * (dNy.T @ (wts * gval[:, 1])) + pen_y * (Ny.T @ (wts * gval[:, 1]))
            if len(idx_q):
                By_n = (Nq.T * wts) @ (ny * Ny)
                Iq, Jq = np.meshgrid(idx_q, gd_y, indexing="ij")
                bn_r.append(Iq.ravel()); bn_c.append(Jq.ravel()); bn_v.append(By_n.ravel())
                f_p_h[idx_q] += Nq.T @ (wts * ny * gval[:, 1])

    for seg in neumann_segs:
        x0, y0 = seg.p0; x1, y1 = seg.p1
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-14:
            continue
        pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
        wts = gw1 * L
        idx_x, [Nx, _, _] = pair.Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        idx_y, [Ny, _, _] = pair.Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        tval = seg.g_fn(pts)
        if len(idx_x):
            f_u[idx_x] += Nx.T @ (wts * tval[:, 0])
        if len(idx_y):
            f_u[nvx + idx_y] += Ny.T @ (wts * tval[:, 1])

    A = sparse.csc_matrix((np.concatenate(a_v), (np.concatenate(a_r), np.concatenate(a_c))), shape=(nu, nu))
    B0 = sparse.csc_matrix((np.concatenate(b0_v), (np.concatenate(b0_r), np.concatenate(b0_c))), shape=(nq, nu))
    if bn_v:
        Bn = sparse.csc_matrix((np.concatenate(bn_v), (np.concatenate(bn_r), np.concatenate(bn_c))), shape=(nq, nu))
    else:
        Bn = sparse.csc_matrix((nq, nu), dtype=float)
    Bh = (B0 + Bn).tocsc()

    # Branch zero-mean vector (sparse-friendly)
    comps = connected_vertex_components(pair.poset)
    c_rows = []
    for comp in comps:
        cv = np.zeros(nq, dtype=float)
        for vid in comp:
            v = gl.vertices[vid]
            iq, [Nq] = pair.Q.eval_on_vertex(vid, v.quad_pts, max_deriv=0)
            if len(iq):
                cv[iq] += v.quad_wts @ Nq
        if np.linalg.norm(cv) > 1e-14:
            c_rows.append(cv)
    C_mean = np.vstack(c_rows) if c_rows else np.zeros((0, nq), dtype=float)

    return {
        "A": A, "B0": B0, "Bh": Bh, "Bn": Bn,
        "f_u": f_u, "f_p_h": f_p_h, "f_p_0": np.zeros(nq, dtype=float),
        "C_mean": C_mean,
    }


def evaluate_errors_split_2d(
    pair: DiversifiedMixedPair2D,
    u_full: np.ndarray,
    p_full: np.ndarray,
    roots: Set[int],
    u_ex: Callable[[np.ndarray], np.ndarray],
    grad_u_ex: Callable[[np.ndarray], np.ndarray],
    p_ex: Callable[[np.ndarray], np.ndarray],
) -> Dict[str, float]:
    """Compute u_L2, u_H1, p_L2 (each total, roots, collar) and ||div u_h||_L2."""
    gl = pair.poset.levels[-1]
    ux = u_full[: pair.nvx]
    uy = u_full[pair.nvx :]

    # Pressure mean shift on whole domain
    p_diff_int = 0.0
    area_tot = 0.0
    for v in gl.vertices:
        iq, [Nq] = pair.Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        ph = Nq @ p_full[iq] if len(iq) else np.zeros(len(v.quad_pts))
        p_diff_int += float(np.sum(v.quad_wts * (ph - p_ex(v.quad_pts))))
        area_tot += float(v.area)
    p_shift = p_diff_int / max(area_tot, 1e-30)

    acc = {
        k: 0.0
        for k in [
            "u2_r", "u2_c", "u2_ex_r", "u2_ex_c",
            "g2_r", "g2_c", "g2_ex_r", "g2_ex_c",
            "p2_r", "p2_c", "p2_ex_r", "p2_ex_c",
            "div2",
        ]
    }

    for v in gl.vertices:
        pts = v.quad_pts
        w = v.quad_wts
        ix, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, pts, max_deriv=1)
        iq, [Nq] = pair.Q.eval_on_vertex(v.vid, pts, max_deriv=0)

        uhx = Nx @ ux[ix] if len(ix) else np.zeros(len(pts))
        uhy = Ny @ uy[iy] if len(iy) else np.zeros(len(pts))
        uxx = Nxx @ ux[ix] if len(ix) else np.zeros(len(pts))
        uxy = Nxy @ ux[ix] if len(ix) else np.zeros(len(pts))
        uyx = Nyx @ uy[iy] if len(iy) else np.zeros(len(pts))
        uyy = Nyy @ uy[iy] if len(iy) else np.zeros(len(pts))
        ph = (Nq @ p_full[iq] if len(iq) else np.zeros(len(pts))) - p_shift

        ue = u_ex(pts)
        ge = grad_u_ex(pts)
        pe = p_ex(pts)

        eu2 = float(np.sum(w * ((uhx - ue[:, 0]) ** 2 + (uhy - ue[:, 1]) ** 2)))
        u2e = float(np.sum(w * (ue[:, 0] ** 2 + ue[:, 1] ** 2)))
        eg2 = float(np.sum(w * ((uxx - ge[:, 0]) ** 2 + (uxy - ge[:, 1]) ** 2 + (uyx - ge[:, 2]) ** 2 + (uyy - ge[:, 3]) ** 2)))
        g2e = float(np.sum(w * (ge[:, 0] ** 2 + ge[:, 1] ** 2 + ge[:, 2] ** 2 + ge[:, 3] ** 2)))
        ep2 = float(np.sum(w * ((ph - pe) ** 2)))
        p2e = float(np.sum(w * (pe ** 2)))
        acc["div2"] += float(np.sum(w * ((uxx + uyy) ** 2)))

        tag = "r" if v.vid in roots else "c"
        acc[f"u2_{tag}"] += eu2; acc[f"u2_ex_{tag}"] += u2e
        acc[f"g2_{tag}"] += eg2; acc[f"g2_ex_{tag}"] += g2e
        acc[f"p2_{tag}"] += ep2; acc[f"p2_ex_{tag}"] += p2e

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


# ---------------------------------------------------------------------------
# 10. Local Cross-Film QR / Shifted-Legendre Basis Preconditioning (Thin Films)
# ---------------------------------------------------------------------------

def build_cross_film_qr_preconditioner(
    A_red: np.ndarray,
    Vx: DTHBAnisoSpace2D,
    Vy: DTHBAnisoSpace2D,
    mu_ids: np.ndarray,
) -> np.ndarray:
    """Block-diagonal local cross-film orthogonalization T (n_mu x n_mu) such that
    T^T A_red T has O(1) cross-film conditioning down to t/h = 1e-2 without changing
    the discrete space V_h~ or exact commutation!

    Groups master velocity DOFs by (component, x-tensor index ix) into small cross-film
    columns (size O(p)) and orthonormalizes each local block against the local A_red block
    via pivoted Cholesky / eigendecomposition (exact algebraic analog of shifted-Legendre
    cross-film orthogonalization on an arbitrary tilted/tapered/straddling cut interval).
    """
    n_mu = len(mu_ids)
    nvx = Vx.n_dof
    dl_x = Vx.levels[-1]
    dl_y = Vy.levels[-1]

    # Group master DOFs by (component, x-index ix)
    groups: Dict[Tuple[int, int], List[int]] = {}
    for k, g in enumerate(mu_ids):
        g_int = int(g)
        if g_int < nvx:
            jt = dl_x.dof_tensor[g_int]
            ix = jt % dl_x.nbx
            groups.setdefault((0, ix), []).append(k)
        else:
            jt = dl_y.dof_tensor[g_int - nvx]
            ix = jt % dl_y.nbx
            groups.setdefault((1, ix), []).append(k)

    T = np.zeros((n_mu, n_mu), dtype=float)
    for _, idx_list in groups.items():
        idx = np.array(idx_list, dtype=int)
        A_blk = A_red[np.ix_(idx, idx)]
        A_blk = 0.5 * (A_blk + A_blk.T)
        # First diagonally scale, then orthogonalize via exact symmetric eigendecomposition
        evals, evecs = linalg.eigh(A_blk)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, 1e-30 * max(1.0, float(evals[-1]))))
        T_blk = evecs * inv_sqrt[None, :]
        T[np.ix_(idx, idx)] = T_blk
    return T
