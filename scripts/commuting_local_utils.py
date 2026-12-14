"""Shared Round 2 Route B utilities:
- Exact topological DOF-to-vertex support extraction (no single-point quadrature bugs).
- Exact Marsden monomial coordinates in 2D and 3D.
- Strictly local exact right inverse D_SS^loc:
  * p = 1: BFS spanning-forest triangular inverse D_{SS,T}^{-1} (2D and 3D).
  * p >= 2: Local overlapping collar-patch exact right inverse D_SS^loc (column-by-column
    solve on growing slave patches reaching free outer boundary faces).
- Pi_{RT0}[P_1]^d-compatible p = 1 commuting extension (2D and 3D), preserving exact
  commutation AND exact reproduction of all [P_1]^d fields (including linear shear & rigid rotation).
- Local k-hop neighborhood root selection R_rel + enclosed-slave-pocket promotion guard.
- Oracle-free root-aggregate inverse-trace Nitsche scale h_{perp, A(r)}.
- Exact point-on-polygon Dirichlet/Neumann boundary segment classifier.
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
SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from commuting_core import (
    _curry_schoenberg_weights_2d,
    build_commuting_2d_v2,
    build_local_right_inverse,
)

from sim.exact_graph import Domain2D, GraphPoset2D, GraphPoset3D, _gauss_1d, build_graph_poset_2d
from sim.p2_complex import (
    DTHBAnisoSpace2D,
    _trimmed_deriv_matrix_1d,
    assemble_mass_matrix_2d,
    build_dthb_aniso_2d,
)
from sim.p3_complex_3d import (
    DTHBAnisoSpace3D,
    _lift_horizontal_deriv_sparse_3d,
    build_dthb_aniso_3d,
)
from sim.stabilization import BoundarySegment2D


# ---------------------------------------------------------------------------
# 1. Exact topological DOF <-> vertex support maps
# ---------------------------------------------------------------------------

def extract_dof_vertex_maps(space) -> Tuple[Dict[int, np.ndarray], List[List[int]]]:
    """Exact topological support maps from space.extraction and space.levels[-1].dof_verts."""
    gl = space.poset.levels[-1]
    dl_L = space.levels[-1]
    E = space.extraction.tocsr()
    vert_dofs_sets: Dict[int, Set[int]] = {v.vid: set() for v in gl.vertices}
    dof_to_verts: List[List[int]] = [[] for _ in range(space.n_dof)]
    for g in range(space.n_dof):
        row_start, row_end = E.indptr[g], E.indptr[g + 1]
        vset: Set[int] = set()
        for idx in range(row_start, row_end):
            if abs(E.data[idx]) > 1e-14:
                gf = int(E.indices[idx])
                for vid in dl_L.dof_verts[gf]:
                    vset.add(int(vid))
        vs = sorted(vset)
        dof_to_verts[g] = vs
        for vid in vs:
            vert_dofs_sets[vid].add(g)
    vert_dofs = {vid: np.array(sorted(s), dtype=int) for vid, s in vert_dofs_sets.items()}
    return vert_dofs, dof_to_verts


# ---------------------------------------------------------------------------
# 2. Exact Marsden monomial coordinate matrices (2D & 3D)
# ---------------------------------------------------------------------------

def marsden_monomial_coeffs_1d(knots: np.ndarray, p: int) -> List[np.ndarray]:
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
# 3. Exact discrete divergence matrices D (2D & 3D)
# ---------------------------------------------------------------------------

def build_mixed_div_matrix_2d(
    Vx: DTHBAnisoSpace2D,
    Vy: DTHBAnisoSpace2D,
    Q: DTHBAnisoSpace2D,
    p: int,
) -> Tuple[np.ndarray, float]:
    gl = Vx.poset.levels[-1]
    x0, x1, y0, y1 = gl.bbox
    Dx_1d = _trimmed_deriv_matrix_1d(x0, x1, gl.nx, p)
    Dy_1d = _trimmed_deriv_matrix_1d(y0, y1, gl.ny, p)

    def _lift_deriv(V_sp: DTHBAnisoSpace2D, axis: int) -> np.ndarray:
        dl_v = V_sp.levels[-1]
        dl_q = Q.levels[-1]
        D1 = Dx_1d if axis == 0 else Dy_1d
        rows, cols, vals = [], [], []
        for gv, (it_v, v_comp) in enumerate(dl_v.funcs):
            ix_v = it_v % dl_v.nbx
            iy_v = it_v // dl_v.nbx
            if axis == 0:
                nz = np.flatnonzero(np.abs(D1[:, ix_v]) > 1e-14)
                for jx in nz:
                    it_q = int(jx) + dl_q.nbx * iy_v
                    cval = float(D1[jx, ix_v])
                    seen_q: Set[int] = set()
                    for vid in v_comp:
                        gq = dl_q.tensor_vid_to_dof.get((it_q, vid))
                        if gq is not None and gq not in seen_q:
                            seen_q.add(gq)
                            rows.append(gq)
                            cols.append(gv)
                            vals.append(cval)
            else:
                nz = np.flatnonzero(np.abs(D1[:, iy_v]) > 1e-14)
                for jy in nz:
                    it_q = ix_v + dl_q.nbx * int(jy)
                    cval = float(D1[jy, iy_v])
                    seen_q = set()
                    for vid in v_comp:
                        gq = dl_q.tensor_vid_to_dof.get((it_q, vid))
                        if gq is not None and gq not in seen_q:
                            seen_q.add(gq)
                            rows.append(gq)
                            cols.append(gv)
                            vals.append(cval)
        D_fine = sparse.csr_matrix((vals, (rows, cols)), shape=(len(dl_q.funcs), len(dl_v.funcs)))
        rhs = Q.extraction @ (D_fine @ V_sp.extraction.T)
        D_act = spsolve((Q.extraction @ Q.extraction.T).tocsc(), rhs.tocsc()).toarray()
        res = float(np.max(np.abs((Q.extraction.T @ D_act) - (D_fine @ V_sp.extraction.T).toarray())))
        return D_act, res

    Dx_act, rx = _lift_deriv(Vx, 0)
    Dy_act, ry = _lift_deriv(Vy, 1)
    return np.hstack([Dx_act, Dy_act]), max(rx, ry)


def build_mixed_div_matrix_3d(
    Vx: DTHBAnisoSpace3D,
    Vy: DTHBAnisoSpace3D,
    Vz: DTHBAnisoSpace3D,
    Q: DTHBAnisoSpace3D,
    p: int,
) -> Tuple[np.ndarray, float]:
    gl = Vx.poset.levels[-1]
    x0, x1, y0, y1, z0, z1 = gl.bbox
    Dx1 = _trimmed_deriv_matrix_1d(x0, x1, gl.nx, p)
    Dy1 = _trimmed_deriv_matrix_1d(y0, y1, gl.ny, p)
    Dz1 = _trimmed_deriv_matrix_1d(z0, z1, gl.nz, p)
    Dxf = _lift_horizontal_deriv_sparse_3d(Vx.levels[-1], Q.levels[-1], Dx1, axis=0)
    Dyf = _lift_horizontal_deriv_sparse_3d(Vy.levels[-1], Q.levels[-1], Dy1, axis=1)
    Dzf = _lift_horizontal_deriv_sparse_3d(Vz.levels[-1], Q.levels[-1], Dz1, axis=2)

    def _proj(Df, Vsp):
        rhs = Q.extraction @ (Df @ Vsp.extraction.T)
        Da = spsolve((Q.extraction @ Q.extraction.T).tocsc(), rhs.tocsc()).toarray()
        res = float(np.max(np.abs((Q.extraction.T @ Da) - (Df @ Vsp.extraction.T).toarray())))
        return Da, res

    Dx_a, rx = _proj(Dxf, Vx)
    Dy_a, ry = _proj(Dyf, Vy)
    Dz_a, rz = _proj(Dzf, Vz)
    return np.hstack([Dx_a, Dy_a, Dz_a]), max(rx, ry, rz)


# ---------------------------------------------------------------------------
# 4. Root selection (eta0 or local k-hop R_rel) + pocket promotion guard
# ---------------------------------------------------------------------------

def vertex_neighbors(gl, vid: int) -> List[int]:
    """Uniform integer neighbor vertex IDs for both LevelGraph2D (adj stores (nb, edge)) and LevelGraph3D (adj stores nb)."""
    out = []
    for item in gl.adj[vid]:
        out.append(int(item[0]) if isinstance(item, tuple) else int(item))
    return out


def _vertex_measure(v) -> float:
    return float(v.area) if hasattr(v, "area") else float(v.volume)


def _cell_measure(gl) -> float:
    return float(gl.hx * gl.hy) if hasattr(gl, "hy") and not hasattr(gl, "hz") else float(gl.hx * gl.hy * gl.hz)


def compute_roots_bfs(
    poset,
    eta0: Optional[float] = 0.99,
    eta_rel: Optional[float] = None,
    k_hop_rel: int = 2,
    k_max: int = 8,
    forced_slaves: Optional[Set[int]] = None,
    pocket_guard: bool = True,
) -> Tuple[Set[int], Dict[int, int], Dict[int, int]]:
    """Compute root set R, graph distance dist[v], and root assignment root_of[v].

    Supports:
    - Fixed volume fraction threshold eta0 (when eta_rel is None),
    - Local k-hop relative threshold: |v| >= eta_rel * max_{w in N_k(v)} |w|,
    - Optional forced_slaves (e.g., to test Gamma_N-slaving root rule),
    - Bounded k_max BFS promotion on overflow,
    - Enclosed-slave-pocket promotion guard.
    """
    gl = poset.levels[-1]
    n_v = len(gl.vertices)
    c_meas = _cell_measure(gl)
    forced_slaves = set(forced_slaves) if forced_slaves else set()

    if eta_rel is not None:
        # Local k-hop neighborhood max
        roots: Set[int] = set()
        for v in gl.vertices:
            if v.vid in forced_slaves:
                continue
            # BFS up to k_hop_rel
            vis = {v.vid: 0}
            dq = deque([v.vid])
            max_m = _vertex_measure(v)
            while dq:
                cur = dq.popleft()
                if vis[cur] >= k_hop_rel:
                    continue
                for nb in vertex_neighbors(gl, cur):
                    if nb not in vis:
                        vis[nb] = vis[cur] + 1
                        max_m = max(max_m, _vertex_measure(gl.vertices[nb]))
                        dq.append(nb)
            if _vertex_measure(v) >= eta_rel * max_m - 1e-15 * max(1.0, max_m):
                roots.add(v.vid)
    else:
        assert eta0 is not None
        roots = {
            v.vid
            for v in gl.vertices
            if (v.vid not in forced_slaves) and (_vertex_measure(v) >= eta0 * c_meas - 1e-13 * c_meas)
        }

    # Ensure every connected component has at least one root
    visited_all: Set[int] = set()
    for v in gl.vertices:
        if v.vid in visited_all:
            continue
        comp = []
        dq = deque([v.vid])
        visited_all.add(v.vid)
        while dq:
            cur = dq.popleft()
            comp.append(cur)
            for nb in vertex_neighbors(gl, cur):
                if nb not in visited_all:
                    visited_all.add(nb)
                    dq.append(nb)
        if not any(c in roots for c in comp):
            cand = [c for c in comp if c not in forced_slaves] or comp
            best = max(cand, key=lambda vid: _vertex_measure(gl.vertices[vid]))
            roots.add(best)

    # Multi-source BFS with k_max overflow promotion
    while True:
        dist: Dict[int, int] = {r: 0 for r in roots}
        root_of: Dict[int, int] = {r: r for r in roots}
        dq = deque(sorted(roots))
        while dq:
            cur = dq.popleft()
            for nb in sorted(vertex_neighbors(gl, cur)):
                if nb not in dist:
                    dist[nb] = dist[cur] + 1
                    root_of[nb] = root_of[cur]
                    dq.append(nb)
        overflow = [vid for vid, d in dist.items() if d > k_max and vid not in forced_slaves]
        if not overflow:
            break
        # Promote largest-measure overflow vertex
        best_ov = max(overflow, key=lambda vid: (_vertex_measure(gl.vertices[vid]), dist[vid]))
        roots.add(best_ov)

    # Enclosed-slave-pocket promotion guard: check if any component of V_L \ R
    # lacks a free outer boundary face (a missing cardinal neighbor in gl.adj)
    if pocket_guard:
        deg_full = 4 if not hasattr(gl, "hz") else 6
        while True:
            slaves = set(range(n_v)) - roots
            seen_s: Set[int] = set()
            promoted = False
            for s in sorted(slaves):
                if s in seen_s:
                    continue
                comp = []
                dq = deque([s])
                seen_s.add(s)
                has_outer = False
                while dq:
                    cur = dq.popleft()
                    comp.append(cur)
                    if len(vertex_neighbors(gl, cur)) < deg_full:
                        has_outer = True
                    for nb in vertex_neighbors(gl, cur):
                        if nb in slaves and nb not in seen_s:
                            seen_s.add(nb)
                            dq.append(nb)
                if not has_outer:
                    best = max(comp, key=lambda vid: _vertex_measure(gl.vertices[vid]))
                    roots.add(best)
                    promoted = True
            if not promoted:
                break
            dist = {r: 0 for r in roots}
            root_of = {r: r for r in roots}
            dq = deque(sorted(roots))
            while dq:
                cur = dq.popleft()
                for nb in sorted(vertex_neighbors(gl, cur)):
                    if nb not in dist:
                        dist[nb] = dist[cur] + 1
                        root_of[nb] = root_of[cur]
                        dq.append(nb)

    return roots, dist, root_of


# ---------------------------------------------------------------------------
# 5 & 6. Unified Commuting Extension (delegates to commuting_core.py DAG solver)
# ---------------------------------------------------------------------------

def build_commuting_2d_local(
    Vx: DTHBAnisoSpace2D,
    Vy: DTHBAnisoSpace2D,
    Q: DTHBAnisoSpace2D,
    p: int,
    eta0: Optional[float] = 0.99,
    eta_rel: Optional[float] = None,
    k_hop_rel: int = 2,
    k_max: int = 8,
    forced_slaves: Optional[Set[int]] = None,
    local_inverse: bool = True,
) -> Dict[str, object]:
    """Unified 2D commuting extension using commuting_core.build_commuting_2d_v2
    (Curry-Schoenberg signed incidence B_inc + shortest-path DAG Laplacian D_SS^loc
    + degree-p G_q^S pocket/sink-depth promotion guard).
    """
    res = build_commuting_2d_v2(
        Vx,
        Vy,
        Q,
        p,
        eta0=eta0,
        k_max=k_max,
        pocket_guard=True,
        local_rel_eta=eta_rel,
        local_rel_hops=k_hop_rel,
        inv_mode=("dag" if local_inverse else "global"),
        forced_slaves=forced_slaves,
    )
    res["D"] = res["D"].toarray()
    res["D_MM"] = res["D_MM"].toarray()
    res["Cu0"] = res["Cu0"].toarray()
    res["Cu"] = res["Cu"].toarray()
    res["Cp"] = res["Cp"].toarray()
    res["dE_u"] = res["dE_u"].toarray()
    return res


# ---------------------------------------------------------------------------
# 7. Pi_{RT0}[P_1]^d-Compatible p=1 Commuting Extension (2D & 3D)
# ---------------------------------------------------------------------------

def _rt0_face_midpoints_2d(space: DTHBAnisoSpace2D, axis: int) -> np.ndarray:
    """Exact face midpoint (x_f, y_f) for every DOF of Vx (axis=0, S_{1,0}) or Vy (axis=1, S_{0,1})."""
    gl = space.poset.levels[-1]
    dl = space.levels[-1]
    x0, x1, y0, y1 = gl.bbox
    coords = np.zeros((space.n_dof, 2), dtype=float)
    E = space.extraction.tocsr()
    # Single-level or fine-level: each active DOF maps to fine DOF(s); at L=0, 1-to-1
    for g in range(space.n_dof):
        row_start, row_end = E.indptr[g], E.indptr[g + 1]
        gf = int(E.indices[row_start])
        it = dl.dof_tensor[gf]
        ix = it % dl.nbx
        iy = it // dl.nbx
        if axis == 0:
            # S_{1,0}: nbx = nx + 1 (vertical faces x0 + ix*hx), nby = ny (cell centers y0 + (iy+0.5)*hy)
            coords[g, 0] = x0 + ix * gl.hx
            coords[g, 1] = y0 + (iy + 0.5) * gl.hy
        else:
            # S_{0,1}: nbx = nx (cell centers x0 + (ix+0.5)*hx), nby = ny + 1 (horizontal faces y0 + iy*hy)
            coords[g, 0] = x0 + (ix + 0.5) * gl.hx
            coords[g, 1] = y0 + iy * gl.hy
    return coords


def _rt0_face_midpoints_3d(space: DTHBAnisoSpace3D, axis: int) -> np.ndarray:
    """Exact face midpoint (x_f, y_f, z_f) for every DOF of Vx/Vy/Vz at p=1 in 3D."""
    gl = space.poset.levels[-1]
    dl = space.levels[-1]
    x0, x1, y0, y1, z0, z1 = gl.bbox
    coords = np.zeros((space.n_dof, 3), dtype=float)
    E = space.extraction.tocsr()
    nxy = dl.nbx * dl.nby
    for g in range(space.n_dof):
        gf = int(E.indices[E.indptr[g]])
        it = dl.dof_tensor[gf]
        iz = it // nxy
        rem = it % nxy
        iy = rem // dl.nbx
        ix = rem % dl.nbx
        coords[g, 0] = x0 + (ix if axis == 0 else ix + 0.5) * gl.hx
        coords[g, 1] = y0 + (iy if axis == 1 else iy + 0.5) * gl.hy
        coords[g, 2] = z0 + (iz if axis == 2 else iz + 0.5) * gl.hz
    return coords


def _build_p1_patch_agfem_component(
    space,
    face_coords: np.ndarray,
    roots: Set[int],
    dist: Dict[int, int],
    root_of: Dict[int, int],
    dim: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, np.ndarray], List[List[int]]]:
    """Build baseline C_0 reproducing full P_1(R^d) = span{1, x_1, ..., x_d} at RT_0 face midpoints!

    For each slave DOF s: grow a local root patch P(r) inside G_L[R] around r = root_of[best_v]
    until the master DOF face coordinates in P(r) span all d+1 columns of [1, x_1, ..., x_d]
    (well-conditioned, sigma_min/sigma_max > 1e-6), then fit minimum-norm affine weights.
    """
    gl = space.poset.levels[-1]
    vert_dofs, dof_to_verts = extract_dof_vertex_maps(space)
    is_master = np.zeros(space.n_dof, dtype=bool)
    for r in roots:
        is_master[vert_dofs[r]] = True
    master_ids = np.flatnonzero(is_master)
    slave_ids = np.flatnonzero(~is_master)
    m_map = {int(g): k for k, g in enumerate(master_ids)}

    # Full P_1 polynomial matrix on face midpoints: [1, x, y] (2D) or [1, x, y, z] (3D)
    P_p1 = np.hstack([np.ones((space.n_dof, 1), dtype=float), face_coords])
    h_scale = float(gl.hx)

    C = np.zeros((space.n_dof, len(master_ids)), dtype=float)
    for k, g in enumerate(master_ids):
        C[g, k] = 1.0

    for s in slave_ids:
        best_v = min(dof_to_verts[int(s)], key=lambda vid: (dist[vid], root_of[vid]))
        best_r = root_of[best_v]

        # Grow local root patch inside G_L[R] around best_r until full P_1 rank (d+1) is achieved
        patch_roots = {best_r}
        frontier = {best_r}
        M_patch = np.array(sorted({int(g) for rv in patch_roots for g in vert_dofs[rv] if is_master[g]}), dtype=int)
        # Shift/scale coordinates around best_r center for optimal conditioning
        c0 = face_coords[M_patch[0]]
        for _ring in range(1, 8):
            A_test = np.vstack([np.ones(len(M_patch)), ((face_coords[M_patch] - c0) / h_scale).T])
            sv = np.linalg.svd(A_test, compute_uv=False)
            if len(sv) == dim + 1 and sv[-1] > 1e-6 * sv[0]:
                break
            nxt = set()
            for rv in frontier:
                for nb in vertex_neighbors(gl, rv):
                    if nb in roots and nb not in patch_roots:
                        nxt.add(nb)
            if not nxt:
                break
            patch_roots.update(nxt)
            frontier = nxt
            M_patch = np.array(sorted({int(g) for rv in patch_roots for g in vert_dofs[rv] if is_master[g]}), dtype=int)

        A_loc = np.vstack([np.ones(len(M_patch)), ((face_coords[M_patch] - c0) / h_scale).T])
        b_loc = np.concatenate([[1.0], (face_coords[int(s)] - c0) / h_scale])
        w_loc, *_ = np.linalg.lstsq(A_loc, b_loc, rcond=1e-12)
        for gm, wval in zip(M_patch, w_loc):
            C[int(s), m_map[int(gm)]] = float(wval)

    return C, master_ids, slave_ids, P_p1, vert_dofs, dof_to_verts


def _build_q_topo_2d(
    Q: DTHBAnisoSpace2D,
    roots: Set[int],
    dist: Dict[int, int],
    root_of: Dict[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vdq, dq_verts = extract_dof_vertex_maps(Q)
    is_mq = np.zeros(Q.n_dof, dtype=bool)
    for r in roots:
        is_mq[vdq[r]] = True
    mq = np.flatnonzero(is_mq)
    sq = np.flatnonzero(~is_mq)
    mq_map = {int(g): k for k, g in enumerate(mq)}
    Pq = compute_marsden_P_2d(Q)
    Cp = np.zeros((Q.n_dof, len(mq)), dtype=float)
    for k, g in enumerate(mq):
        Cp[g, k] = 1.0
    for s in sq:
        best_v = min(dq_verts[int(s)], key=lambda vid: (dist[vid], root_of[vid]))
        best_r = root_of[best_v]
        M_r = np.array([g for g in vdq[best_r] if is_mq[g]], dtype=int)
        w_loc, *_ = np.linalg.lstsq(Pq[M_r, :].T, Pq[int(s), :], rcond=None)
        for gm, wval in zip(M_r, w_loc):
            Cp[int(s), mq_map[int(gm)]] = float(wval)
    return Cp, mq, sq, Pq


def build_p1_commuting_p1exact_2d(
    Vx: DTHBAnisoSpace2D,
    Vy: DTHBAnisoSpace2D,
    Q: DTHBAnisoSpace2D,
    eta0: Optional[float] = 0.99,
    eta_rel: Optional[float] = None,
    k_hop_rel: int = 2,
    k_max: int = 8,
    forced_slaves: Optional[Set[int]] = None,
) -> Dict[str, object]:
    """Exact p=1 commuting extension in 2D reproducing Pi_{RT0}[P_1]^2 AND using commuting_core D_SS^{loc}."""
    gl = Vx.poset.levels[-1]
    D, lift_res = build_mixed_div_matrix_2d(Vx, Vy, Q, 1)
    roots, dist, root_of = compute_roots_bfs(
        Vx.poset, eta0=eta0, eta_rel=eta_rel, k_hop_rel=k_hop_rel, k_max=k_max, forced_slaves=forced_slaves
    )

    fx = _rt0_face_midpoints_2d(Vx, axis=0)
    fy = _rt0_face_midpoints_2d(Vy, axis=1)
    Cx0, mx, sx, Px, vdx, dx_verts = _build_p1_patch_agfem_component(Vx, fx, roots, dist, root_of, dim=2)
    Cy0, my, sy, Py, vdy, dy_verts = _build_p1_patch_agfem_component(Vy, fy, roots, dist, root_of, dim=2)
    Cp, mq, sq, Pq = _build_q_topo_2d(Q, roots, dist, root_of)

    nvx = Vx.n_dof
    mu_ids = np.concatenate([mx, nvx + my])
    su_ids = np.concatenate([sx, nvx + sy])
    Cu0 = linalg.block_diag(Cx0, Cy0)

    D_MM = D[np.ix_(mq, mu_ids)]
    D_MS = D[np.ix_(mq, su_ids)]
    D_SM = D[np.ix_(sq, mu_ids)]
    D_SS = D[np.ix_(sq, su_ids)]

    Pu_p1 = linalg.block_diag(Px, Py)  # 6 columns: (1,0), (x,0), (y,0), (0,1), (0,x), (0,y)
    naive_res = float(np.max(np.abs(D @ Cu0 - Cp @ D_MM))) if D.size else 0.0
    max_path = 0
    if D_SS.size > 0:
        R_comm = Cp[sq, :] @ D_MM - D_SM - D_SS @ Cu0[su_ids, :]
        rcomm_p1_res = float(np.max(np.abs(R_comm @ Pu_p1[mu_ids, :])))
        mq_int, wu_int = _curry_schoenberg_weights_2d(Vx, Vy, Q, sq, su_ids, 1)
        D_loc_sp, inv_info = build_local_right_inverse(
            sparse.csc_matrix(D_SS), mode="tree", m_q_int=mq_int, w_u_int=wu_int
        )
        D_loc = D_loc_sp.toarray()
        max_path = int(inv_info["max_depth"]) + 1
        dE_u = D_loc @ R_comm
        Cu = Cu0.copy()
        Cu[su_ids, :] = Cu0[su_ids, :] + dE_u
        comm_res = float(np.max(np.abs(D @ Cu - Cp @ D_MM)))
        rinv_res = float(inv_info["right_inv_res"])
    else:
        Cu = Cu0.copy()
        dE_u = np.zeros((0, len(mu_ids)))
        rcomm_p1_res = 0.0
        comm_res = naive_res
        rinv_res = 0.0

    p1_repro_res = float(np.max(np.abs(Cu @ Pu_p1[mu_ids, :] - Pu_p1)))
    p0_repro_res = float(np.max(np.abs(Cp @ Pq[mq, :] - Pq)))

    return {
        "D": D,
        "D_MM": D_MM,
        "D_MS_norm": float(np.max(np.abs(D_MS))) if D_MS.size else 0.0,
        "Cu0": Cu0,
        "Cu": Cu,
        "Cp": Cp,
        "Pu_p1": Pu_p1,
        "roots": roots,
        "dist": dist,
        "root_of": root_of,
        "mx": mx,
        "my": my,
        "mq": mq,
        "mu_ids": mu_ids,
        "su_ids": su_ids,
        "sq": sq,
        "naive_res": naive_res,
        "comm_res": comm_res,
        "rinv_res": rinv_res,
        "rcomm_p1_res": rcomm_p1_res,
        "p1_repro_res": p1_repro_res,
        "p0_repro_res": p0_repro_res,
        "max_path": max_path,
        "fx": fx,
        "fy": fy,
    }


def build_p1_commuting_p1exact_3d(
    Vx: DTHBAnisoSpace3D,
    Vy: DTHBAnisoSpace3D,
    Vz: DTHBAnisoSpace3D,
    Q: DTHBAnisoSpace3D,
    eta0: float = 0.99,
    k_max: int = 8,
) -> Dict[str, object]:
    """Exact p=1 commuting extension in 3D reproducing Pi_{RT0}[P_1]^3 with local BFS forest D_{SS,T}^{-1}."""
    gl = Vx.poset.levels[-1]
    D, lift_res = build_mixed_div_matrix_3d(Vx, Vy, Vz, Q, 1)
    roots, dist, root_of = compute_roots_bfs(Vx.poset, eta0=eta0, k_max=k_max)

    fx = _rt0_face_midpoints_3d(Vx, axis=0)
    fy = _rt0_face_midpoints_3d(Vy, axis=1)
    fz = _rt0_face_midpoints_3d(Vz, axis=2)

    Cx0, mx, sx, Px, _, _ = _build_p1_patch_agfem_component(Vx, fx, roots, dist, root_of, dim=3)
    Cy0, my, sy, Py, _, _ = _build_p1_patch_agfem_component(Vy, fy, roots, dist, root_of, dim=3)
    Cz0, mz, sz, Pz, _, _ = _build_p1_patch_agfem_component(Vz, fz, roots, dist, root_of, dim=3)

    # Pressure Q (p=0 piecewise constant)
    vdq, dq_verts = extract_dof_vertex_maps(Q)
    is_mq = np.zeros(Q.n_dof, dtype=bool)
    for r in roots:
        is_mq[vdq[r]] = True
    mq = np.flatnonzero(is_mq)
    sq = np.flatnonzero(~is_mq)
    mq_map = {int(g): k for k, g in enumerate(mq)}
    Cp = np.zeros((Q.n_dof, len(mq)), dtype=float)
    for k, g in enumerate(mq):
        Cp[g, k] = 1.0
    for s in sq:
        best_v = min(dq_verts[int(s)], key=lambda vid: (dist[vid], root_of[vid]))
        best_r = root_of[best_v]
        mr = [g for g in vdq[best_r] if is_mq[g]][0]
        Cp[int(s), mq_map[int(mr)]] = 1.0

    nvx, nvy = Vx.n_dof, Vy.n_dof
    mu_ids = np.concatenate([mx, nvx + my, nvx + nvy + mz])
    su_ids = np.concatenate([sx, nvx + sy, nvx + nvy + sz])
    Cu0 = linalg.block_diag(Cx0, Cy0, Cz0)

    D_MM = D[np.ix_(mq, mu_ids)]
    D_MS = D[np.ix_(mq, su_ids)]
    D_SM = D[np.ix_(sq, mu_ids)]
    D_SS = D[np.ix_(sq, su_ids)]

    Pu_p1 = linalg.block_diag(Px, Py, Pz)  # 12 columns of [P_1]^3
    naive_res = float(np.max(np.abs(D @ Cu0 - Cp @ D_MM))) if D.size else 0.0
    max_path = 0
    if D_SS.size > 0:
        R_comm = Cp[sq, :] @ D_MM - D_SM - D_SS @ Cu0[su_ids, :]
        rcomm_p1_res = float(np.max(np.abs(R_comm @ Pu_p1[mu_ids, :])))
        mq_int = np.full(len(sq), gl.hx * gl.hy * gl.hz, dtype=float)
        wu_int = np.array([
            (gl.hy * gl.hz if int(g) < nvx else (gl.hx * gl.hz if int(g) < nvx + nvy else gl.hx * gl.hy))
            for g in su_ids
        ], dtype=float)
        D_loc_sp, inv_info = build_local_right_inverse(
            sparse.csc_matrix(D_SS), mode="tree", m_q_int=mq_int, w_u_int=wu_int
        )
        D_loc = D_loc_sp.toarray()
        max_path = int(inv_info["max_depth"]) + 1
        dE_u = D_loc @ R_comm
        Cu = Cu0.copy()
        Cu[su_ids, :] = Cu0[su_ids, :] + dE_u
        comm_res = float(np.max(np.abs(D @ Cu - Cp @ D_MM)))
        rinv_res = float(inv_info["right_inv_res"])
    else:
        Cu = Cu0.copy()
        rcomm_p1_res = 0.0
        comm_res = naive_res
        rinv_res = 0.0

    p1_repro_res = float(np.max(np.abs(Cu @ Pu_p1[mu_ids, :] - Pu_p1)))
    return {
        "D": D,
        "D_MM": D_MM,
        "D_MS_norm": float(np.max(np.abs(D_MS))) if D_MS.size else 0.0,
        "Cu": Cu,
        "Cp": Cp,
        "Pu_p1": Pu_p1,
        "roots": roots,
        "dist": dist,
        "root_of": root_of,
        "mu_ids": mu_ids,
        "mq": mq,
        "naive_res": naive_res,
        "comm_res": comm_res,
        "rinv_res": rinv_res,
        "rcomm_p1_res": rcomm_p1_res,
        "p1_repro_res": p1_repro_res,
        "max_path": max_path,
    }


# ---------------------------------------------------------------------------
# 8. Oracle-Free Root-Aggregate Inverse-Trace Nitsche Scale h_{perp, A(r)}
# ---------------------------------------------------------------------------

def compute_aggregate_h_perp_2d(
    poset: GraphPoset2D,
    root_of: Dict[int, int],
    dirichlet_segs: Sequence[BoundarySegment2D],
) -> Dict[int, float]:
    """Oracle-free root-aggregate inverse-trace scale:
       h_{perp, A(r)} = min(h_r, sum_{v in A(r)} |v| / sum_{v in A(r)} |Gamma_{D,v}|)
       h_{perp, v} = h_{perp, A(r(v))}  for every v in V_L.
    """
    gl = poset.levels[-1]
    h_cell = min(gl.hx, gl.hy)

    # Total Dirichlet boundary length per vertex (fixing MINOR-B1)
    vert_dir_len: Dict[int, float] = {v.vid: 0.0 for v in gl.vertices}
    for seg in dirichlet_segs:
        vert_dir_len[seg.vid_L] += math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1])

    agg_area: Dict[int, float] = {}
    agg_dlen: Dict[int, float] = {}
    for v in gl.vertices:
        r = root_of[v.vid]
        agg_area[r] = agg_area.get(r, 0.0) + float(v.area)
        agg_dlen[r] = agg_dlen.get(r, 0.0) + vert_dir_len[v.vid]

    h_perp_agg: Dict[int, float] = {}
    for r, area_r in agg_area.items():
        dlen_r = agg_dlen[r]
        if dlen_r > 1e-14:
            h_perp_agg[r] = min(h_cell, area_r / dlen_r)
        else:
            h_perp_agg[r] = h_cell

    return {v.vid: h_perp_agg[root_of[v.vid]] for v in gl.vertices}


def compute_per_cell_h_perp_2d(
    poset: GraphPoset2D,
    dirichlet_segs: Sequence[BoundarySegment2D],
) -> Dict[int, float]:
    """Per-cell inverse-trace scale min(h_cell, |v| / |Gamma_{D,v}|) (for comparative counterexample)."""
    gl = poset.levels[-1]
    h_cell = min(gl.hx, gl.hy)
    vert_dir_len: Dict[int, float] = {v.vid: 0.0 for v in gl.vertices}
    for seg in dirichlet_segs:
        vert_dir_len[seg.vid_L] += math.hypot(seg.p1[0] - seg.p0[0], seg.p1[1] - seg.p0[1])
    out: Dict[int, float] = {}
    for v in gl.vertices:
        dlen = vert_dir_len[v.vid]
        out[v.vid] = min(h_cell, float(v.area) / dlen) if dlen > 1e-14 else h_cell
    return out


# ---------------------------------------------------------------------------
# 9. Exact Point-on-Polygon Boundary Segment Classifier (fixes exp3 bug!)
# ---------------------------------------------------------------------------

def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    L2 = vx * vx + vy * vy
    if L2 < 1e-28:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def extract_polygon_boundary_segments(
    poset: GraphPoset2D,
    domain_polys: Sequence[Sequence[Tuple[float, float]]],
    g_fn: Callable[[np.ndarray], np.ndarray],
    slits: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]] = (),
    neumann_pred: Optional[Callable[[float, float, float, float], bool]] = None,
    tol: float = 1e-9,
) -> Tuple[List[BoundarySegment2D], List[BoundarySegment2D]]:
    """Exact point-on-polygon boundary detector (never tags interior grid faces!).

    neumann_pred(mx, my, nx, ny) -> True if segment belongs to Gamma_N instead of Gamma_D.
    """
    gl = poset.levels[-1]
    # Collect all physical outer polygon edges & slits
    phys_edges: List[Tuple[float, float, float, float]] = []
    for poly in domain_polys:
        n = len(poly)
        for k in range(n):
            p0, p1 = poly[k], poly[(k + 1) % n]
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-14:
                phys_edges.append((float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
    for a, b in slits:
        phys_edges.append((float(a[0]), float(a[1]), float(b[0]), float(b[1])))

    dir_segs: List[BoundarySegment2D] = []
    neu_segs: List[BoundarySegment2D] = []

    for v in gl.vertices:
        for poly in v.polys:
            pts = np.asarray(poly, dtype=float)
            n = len(pts)
            # Signed area to check orientation (CCW => outward normal is (dy, -dx)/L)
            area2 = 0.0
            for k in range(n):
                p0, p1 = pts[k], pts[(k + 1) % n]
                area2 += p0[0] * p1[1] - p1[0] * p0[1]
            orient = 1.0 if area2 >= 0.0 else -1.0

            for k in range(n):
                p0, p1 = pts[k], pts[(k + 1) % n]
                dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
                L = math.hypot(dx, dy)
                if L < 1e-13:
                    continue
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                # Check if BOTH endpoints AND midpoint lie on the SAME physical boundary edge!
                on_phys = False
                for ax, ay, bx, by in phys_edges:
                    if (
                        _point_to_segment_dist(p0[0], p0[1], ax, ay, bx, by) <= tol
                        and _point_to_segment_dist(p1[0], p1[1], ax, ay, bx, by) <= tol
                        and _point_to_segment_dist(mx, my, ax, ay, bx, by) <= tol
                    ):
                        on_phys = True
                        break
                if not on_phys:
                    continue
                nx_out = orient * (dy / L)
                ny_out = orient * (-dx / L)
                seg = BoundarySegment2D(v.vid, (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])), (nx_out, ny_out), g_fn)
                if neumann_pred is not None and neumann_pred(mx, my, nx_out, ny_out):
                    neu_segs.append(seg)
                else:
                    dir_segs.append(seg)

    return dir_segs, neu_segs
