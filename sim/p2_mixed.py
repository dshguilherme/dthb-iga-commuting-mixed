"""Cut- and gap-robust mixed Darcy-Stokes and Herrmann nearly incompressible elasticity (Paper 2).

Implements diversified divergence-conforming D-THB pairs (S_{p,p-1} x S_{p-1,p}, S_{p-1,p-1})
for p >= 2 on (G_l, pi_l), symmetric Nitsche Dirichlet BCs without coordinate-only locates,
full-face E_L-restricted ghost penalties for velocity/displacement (g_u) and pressure (g_p),
discrete inf-sup constants, and standard-immersed / primal-locking baselines.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import spsolve

from .exact_graph import GraphPoset2D, _gauss_1d
from .p2_complex import DTHBAnisoSpace2D, assemble_mass_matrix_2d, build_dthb_aniso_2d
from .stabilization import BoundarySegment2D


@dataclass
class DiversifiedMixedPair2D:
    p: int
    poset: GraphPoset2D
    Vx: DTHBAnisoSpace2D
    Vy: DTHBAnisoSpace2D
    Q: DTHBAnisoSpace2D
    nvx: int
    nvy: int
    nu: int
    nq: int
    diversified: bool


def build_mixed_pair_2d(
    poset: GraphPoset2D,
    p: int,
    U_sets: Sequence[Sequence[int]],
    diversified: bool = True,
) -> DiversifiedMixedPair2D:
    """Construct 2D div-conforming mixed pair (S_{p,p-1} x S_{p-1,p}, S_{p-1,p-1}), p >= 2."""
    if p < 2:
        raise ValueError("H^1-conforming mixed Stokes/Herrmann pair requires p >= 2")
    Vx = build_dthb_aniso_2d(poset, p, p - 1, U_sets, diversified=diversified)
    Vy = build_dthb_aniso_2d(poset, p - 1, p, U_sets, diversified=diversified)
    Q = build_dthb_aniso_2d(poset, p - 1, p - 1, U_sets, diversified=diversified)
    return DiversifiedMixedPair2D(
        p=p,
        poset=poset,
        Vx=Vx,
        Vy=Vy,
        Q=Q,
        nvx=Vx.n_dof,
        nvy=Vy.n_dof,
        nu=Vx.n_dof + Vy.n_dof,
        nq=Q.n_dof,
        diversified=diversified,
    )


def _vertex_h(space: DTHBAnisoSpace2D, act_ids: np.ndarray) -> float:
    gl0 = space.poset.levels[0]
    h0 = min(gl0.hx, gl0.hy)
    if len(act_ids) == 0:
        return min(space.poset.levels[-1].hx, space.poset.levels[-1].hy)
    l_act = max(int(space.active_levels[int(g)]) for g in act_ids)
    return h0 * (0.5 ** l_act)


def connected_vertex_components(poset: GraphPoset2D) -> List[List[int]]:
    """Return connected components of V_L along E_L."""
    gl = poset.levels[-1]
    seen = set()
    comps: List[List[int]] = []
    for v in gl.vertices:
        if v.vid in seen:
            continue
        q = deque([v.vid])
        seen.add(v.vid)
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nbr, _ in gl.adj[cur]:
                if nbr not in seen:
                    seen.add(nbr)
                    q.append(nbr)
        comps.append(sorted(comp))
    return comps


def _active_cut_edges_with_hops(poset: GraphPoset2D, strip_hops: int = 1) -> List[object]:
    """Select E_L edges in the cut band plus (strip_hops - 1) adjacent uncut graph rings."""
    gl = poset.levels[-1]
    flagged = {v.vid for v in gl.vertices if not v.is_uncut}
    frontier = set(flagged)
    for _ in range(max(0, strip_hops - 1)):
        nxt = set()
        for vid in frontier:
            for nbr, _ in gl.adj[vid]:
                if nbr not in flagged:
                    nxt.add(nbr)
        flagged.update(nxt)
        frontier = nxt
        if not frontier:
            break
    return [e for e in gl.edges if (e.u in flagged or e.v in flagged)]


def _assemble_scalar_ghost_aniso(
    space: DTHBAnisoSpace2D,
    gamma: float,
    scale: float,
    min_order: int,
    max_order: int,
    strip_hops: int = 1,
    power_offset: int = -1,
) -> sparse.csr_matrix:
    """Assemble full-face E_L-restricted ghost penalty across orders [min_order, max_order].

    Weight for jump order j is `gamma * scale * h_F^(2*j + power_offset)`:
    - Velocity / displacement (`j = 1..p`, `power_offset = -1`): `h_F^(2j-1)`
    - Pressure (`j = 0..p-1`, `power_offset = +1`): `h_F^(2j+1)`
    """
    n = space.n_dof
    if gamma <= 0.0 or n == 0 or max_order < min_order:
        return sparse.csr_matrix((n, n))
    gl = space.poset.levels[-1]
    edges = _active_cut_edges_with_hops(space.poset, strip_hops=strip_hops)
    if not edges:
        return sparse.csr_matrix((n, n))

    deg_max = max(space.px, space.py, max_order)
    gp, gw = _gauss_1d(max(3, deg_max + 2))
    if max_order > 3:
        raise ValueError(f"Ghost derivatives are implemented up to order 3 (got max_order={max_order}).")
    max_eval = max_order
    rows, cols, vals = [], [], []

    for edge in edges:
        u, v = edge.u, edge.v
        cu = gl.vertices[u].cell_ij
        if edge.axis == 0:
            a0 = gl.bbox[2] + cu[1] * gl.hy
            a1 = a0 + gl.hy
        else:
            a0 = gl.bbox[0] + cu[0] * gl.hx
            a1 = a0 + gl.hx
        L = a1 - a0
        if L < 1e-13:
            continue
        t = a0 + gp * L
        w = gw * L
        if edge.axis == 0:
            pts = np.column_stack([np.full_like(t, edge.coord), t])
        else:
            pts = np.column_stack([t, np.full_like(t, edge.coord)])

        iu, out_u = space.eval_on_vertex(u, pts, max_deriv=max_eval, span_override=True)
        iv, out_v = space.eval_on_vertex(v, pts, max_deriv=max_eval, span_override=True)
        if len(iu) == 0 and len(iv) == 0:
            continue
        h_f = max(_vertex_h(space, iu), _vertex_h(space, iv))

        all_ids = np.unique(np.concatenate([iu, iv]))
        id_map = {int(g): k for k, g in enumerate(all_ids)}
        m = len(all_ids)

        def lift(ids_loc: np.ndarray, arr: np.ndarray) -> np.ndarray:
            out = np.zeros((len(pts), m), dtype=float)
            for k, g in enumerate(ids_loc):
                out[:, id_map[int(g)]] += arr[:, k]
            return out

        Gloc = np.zeros((m, m), dtype=float)
        for j in range(min_order, max_eval + 1):
            if j == 0:
                au, av = out_u[0], out_v[0]
            else:
                # 1D normal derivative index: axis=0 -> 1 + 2*(j-1); axis=1 -> 2 + 2*(j-1)
                idx = (1 if edge.axis == 0 else 2) + 2 * (j - 1)
                au, av = out_u[idx], out_v[idx]
            jump = lift(iu, au) - lift(iv, av)
            Gloc += gamma * scale * (h_f ** (2 * j + power_offset)) * ((jump.T * w) @ jump)

        I_idx, J_idx = np.meshgrid(all_ids, all_ids, indexing="ij")
        rows.append(I_idx.ravel())
        cols.append(J_idx.ravel())
        vals.append(Gloc.ravel())

    if not rows:
        return sparse.csr_matrix((n, n))
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def assemble_mixed_ghost_matrices(
    pair: DiversifiedMixedPair2D,
    mu: float = 1.0,
    gamma_u: float = 0.05,
    gamma_p: float = 0.05,
    strip_hops: int = 1,
) -> Tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Assemble `(G_u, G_p)` for velocity (`nu x nu`) and pressure (`nq x nq`)."""
    p = pair.p
    Gx = _assemble_scalar_ghost_aniso(pair.Vx, gamma=gamma_u, scale=mu, min_order=1, max_order=p, strip_hops=strip_hops, power_offset=-1)
    Gy = _assemble_scalar_ghost_aniso(pair.Vy, gamma=gamma_u, scale=mu, min_order=1, max_order=p, strip_hops=strip_hops, power_offset=-1)
    Gu = sparse.block_diag([Gx, Gy], format="csr")
    Gp = _assemble_scalar_ghost_aniso(pair.Q, gamma=gamma_p, scale=1.0 / mu, min_order=0, max_order=p - 1, strip_hops=strip_hops, power_offset=1)
    return Gu, Gp


def _build_branch_pressure_means(pair: DiversifiedMixedPair2D) -> Tuple[np.ndarray, List[List[int]]]:
    """Assemble matrix `C_mean` `(n_comp, nq)` enforcing zero pressure integral per component."""
    comps = connected_vertex_components(pair.poset)
    gl = pair.poset.levels[-1]
    rows_c: List[np.ndarray] = []
    used_rows: List[np.ndarray] = []
    for comp in comps:
        c_vec = np.zeros(pair.nq, dtype=float)
        for vid in comp:
            v = gl.vertices[vid]
            q_ids, [Nq] = pair.Q.eval_on_vertex(vid, v.quad_pts, max_deriv=0)
            if len(q_ids):
                c_vec[q_ids] += v.quad_wts @ Nq
        if np.linalg.norm(c_vec) > 1e-14:
            rows_c.append(c_vec)
    # Deduplicate linearly dependent constraints when diversified=False merges pressure components
    if not rows_c:
        return np.zeros((0, pair.nq), dtype=float), comps
    C = np.vstack(rows_c)
    _, s, vt = np.linalg.svd(C, full_matrices=False)
    r = int(np.sum(s > 1e-12 * max(1.0, float(s[0]))))
    used_rows = vt[:r, :]
    return used_rows, comps


@dataclass
class MixedSystem2D:
    A: sparse.csr_matrix      # (nu, nu)
    B: sparse.csr_matrix      # (nq, nu)
    Gp: sparse.csr_matrix     # (nq, nq) pressure ghost penalty (positive semi-definite)
    C: sparse.csr_matrix      # (nq, nq) pressure mass compliance (0 for Stokes, 1/lam * Mp for Herrmann)
    Mp: np.ndarray            # (nq, nq) pressure L^2 mass matrix
    C_mean: np.ndarray        # (n_null, nq) branchwise zero-mean constraints
    f_u: np.ndarray           # (nu,)
    f_p: np.ndarray           # (nq,)
    K_full: sparse.csr_matrix # assembled block saddle-point system
    rhs_full: np.ndarray


def assemble_stokes_2d(
    pair: DiversifiedMixedPair2D,
    body_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_segs: Sequence[BoundarySegment2D],
    mu: float = 1.0,
    gamma_n: float = 30.0,
    gamma_u: float = 0.05,
    gamma_p: float = 0.05,
    strip_hops: int = 1,
    neumann_segs: Sequence[BoundarySegment2D] = (),
) -> MixedSystem2D:
    """Assemble symmetric Nitsche Stokes system on `(Vx x Vy, Q)` with E_L-ghost stabilization."""
    gl = pair.poset.levels[-1]
    nvx, nvy, nu, nq = pair.nvx, pair.nvy, pair.nu, pair.nq
    a_r, a_c, a_v = [], [], []
    b_r, b_c, b_v = [], [], []
    f_u = np.zeros(nu, dtype=float)
    f_p = np.zeros(nq, dtype=float)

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
                b_r.append(Iq.ravel()); b_c.append(Jq.ravel()); b_v.append(Bqx.ravel())

        if len(idx_y):
            Kyy = mu * ((Nyx.T * w) @ Nyx + (Nyy.T * w) @ Nyy)
            gd_y = nvx + idx_y
            Iy, Jy = np.meshgrid(gd_y, gd_y, indexing="ij")
            a_r.append(Iy.ravel()); a_c.append(Jy.ravel()); a_v.append(Kyy.ravel())
            f_u[gd_y] += Ny.T @ (w * bf[:, 1])
            if len(idx_q):
                Bqy = -((Nq.T * w) @ Nyy)
                Iq, Jq = np.meshgrid(idx_q, gd_y, indexing="ij")
                b_r.append(Iq.ravel()); b_c.append(Jq.ravel()); b_v.append(Bqy.ravel())

    gp1, gw1 = _gauss_1d(pair.p + 3)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = float(np.hypot(x1 - x0, y1 - y0))
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
        wts = gw1 * L
        idx_x, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        idx_y, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        idx_q, [Nq] = pair.Q.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        gval = seg.g_fn(pts)

        if len(idx_x):
            hx_v = _vertex_h(pair.Vx, idx_x)
            pen_x = gamma_n * mu * (pair.p + 1) ** 2 / hx_v
            dNx = nx * Nxx + ny * Nxy
            Ax = -mu * ((Nx.T * wts) @ dNx + (dNx.T * wts) @ Nx) + pen_x * ((Nx.T * wts) @ Nx)
            Ix, Jx = np.meshgrid(idx_x, idx_x, indexing="ij")
            a_r.append(Ix.ravel()); a_c.append(Jx.ravel()); a_v.append(Ax.ravel())
            f_u[idx_x] += -mu * (dNx.T @ (wts * gval[:, 0])) + pen_x * (Nx.T @ (wts * gval[:, 0]))
            if len(idx_q):
                Bx_n = (Nq.T * wts) @ (nx * Nx)
                Iq, Jq = np.meshgrid(idx_q, idx_x, indexing="ij")
                b_r.append(Iq.ravel()); b_c.append(Jq.ravel()); b_v.append(Bx_n.ravel())
                f_p[idx_q] += Nq.T @ (wts * nx * gval[:, 0])

        if len(idx_y):
            hy_v = _vertex_h(pair.Vy, idx_y)
            pen_y = gamma_n * mu * (pair.p + 1) ** 2 / hy_v
            dNy = nx * Nyx + ny * Nyy
            Ay = -mu * ((Ny.T * wts) @ dNy + (dNy.T * wts) @ Ny) + pen_y * ((Ny.T * wts) @ Ny)
            gd_y = nvx + idx_y
            Iy, Jy = np.meshgrid(gd_y, gd_y, indexing="ij")
            a_r.append(Iy.ravel()); a_c.append(Jy.ravel()); a_v.append(Ay.ravel())
            f_u[gd_y] += -mu * (dNy.T @ (wts * gval[:, 1])) + pen_y * (Ny.T @ (wts * gval[:, 1]))
            if len(idx_q):
                By_n = (Nq.T * wts) @ (ny * Ny)
                Iq, Jq = np.meshgrid(idx_q, gd_y, indexing="ij")
                b_r.append(Iq.ravel()); b_c.append(Jq.ravel()); b_v.append(By_n.ravel())
                f_p[idx_q] += Nq.T @ (wts * ny * gval[:, 1])

    for seg in neumann_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = float(np.hypot(x1 - x0, y1 - y0))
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

    A0 = sparse.csr_matrix((np.concatenate(a_v), (np.concatenate(a_r), np.concatenate(a_c))), shape=(nu, nu))
    B = sparse.csr_matrix((np.concatenate(b_v), (np.concatenate(b_r), np.concatenate(b_c))), shape=(nq, nu))
    Gu, Gp = assemble_mixed_ghost_matrices(pair, mu=mu, gamma_u=gamma_u, gamma_p=gamma_p, strip_hops=strip_hops)
    A = (A0 + Gu).tocsr()
    Mp = assemble_mass_matrix_2d(pair.Q)
    C_mean, _ = _build_branch_pressure_means(pair)
    C_zero = sparse.csr_matrix((nq, nq))
    C_mat = sparse.csr_matrix(C_mean)
    n_null = C_mean.shape[0]
    K_full = sparse.bmat(
        [
            [A, B.T, None],
            [B, -Gp, C_mat.T],
            [None, C_mat, None if n_null == 0 else -1e-14 * sparse.eye(n_null)],
        ],
        format="csr",
    )
    rhs_full = np.concatenate([f_u, f_p, np.zeros(n_null, dtype=float)])
    return MixedSystem2D(A=A, B=B, Gp=Gp, C=C_zero, Mp=Mp, C_mean=C_mean, f_u=f_u, f_p=f_p, K_full=K_full, rhs_full=rhs_full)


def assemble_herrmann_elasticity_2d(
    pair: DiversifiedMixedPair2D,
    body_fn: Callable[[np.ndarray], np.ndarray],
    dirichlet_segs: Sequence[BoundarySegment2D],
    E: float = 1.0,
    nu: float = 0.4999,
    plane_strain: bool = True,
    gamma_n: float = 30.0,
    gamma_u: float = 0.05,
    gamma_p: float = 0.05,
    strip_hops: int = 1,
    neumann_segs: Sequence[BoundarySegment2D] = (),
) -> MixedSystem2D:
    """Assemble Herrmann incompressible linear elasticity (u, p) with p = -lambda div(u)."""
    mu = E / (2.0 * (1.0 + nu))
    if plane_strain:
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    else:
        lam = E * nu / (1.0 - nu * nu)

    gl = pair.poset.levels[-1]
    nvx, _, nu_dof, nq = pair.nvx, pair.nvy, pair.nu, pair.nq
    a_r, a_c, a_v = [], [], []
    b_r, b_c, b_v = [], [], []
    f_u = np.zeros(nu_dof, dtype=float)
    f_p = np.zeros(nq, dtype=float)

    for v in gl.vertices:
        idx_x, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        idx_y, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, v.quad_pts, max_deriv=1)
        idx_q, [Nq] = pair.Q.eval_on_vertex(v.vid, v.quad_pts, max_deriv=0)
        w = v.quad_wts
        bf = body_fn(v.quad_pts)
        gd = np.concatenate([idx_x, nvx + idx_y])
        mx, my = len(idx_x), len(idx_y)
        m = mx + my
        if m == 0:
            continue
        Q_pts = len(w)
        # Symmetric strain components [eps_xx, eps_yy, sqrt(2)*eps_xy] scaled by 2*mu
        E_mat = np.zeros((Q_pts, 3, m), dtype=float)
        if mx:
            E_mat[:, 0, :mx] = Nxx
            E_mat[:, 2, :mx] = Nxy / np.sqrt(2.0)
            f_u[idx_x] += Nx.T @ (w * bf[:, 0])
        if my:
            E_mat[:, 1, mx:] = Nyy
            E_mat[:, 2, mx:] = Nyx / np.sqrt(2.0)
            f_u[nvx + idx_y] += Ny.T @ (w * bf[:, 1])

        Kloc = (2.0 * mu) * np.einsum("q,qia,qib->ab", w, E_mat, E_mat)
        I_idx, J_idx = np.meshgrid(gd, gd, indexing="ij")
        a_r.append(I_idx.ravel()); a_c.append(J_idx.ravel()); a_v.append(Kloc.ravel())

        if len(idx_q):
            Div = np.zeros((Q_pts, m), dtype=float)
            if mx:
                Div[:, :mx] = Nxx
            if my:
                Div[:, mx:] = Nyy
            Bloc = -((Nq.T * w) @ Div)
            Iq, Jq = np.meshgrid(idx_q, gd, indexing="ij")
            b_r.append(Iq.ravel()); b_c.append(Jq.ravel()); b_v.append(Bloc.ravel())

    gp1, gw1 = _gauss_1d(pair.p + 3)
    for seg in dirichlet_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = float(np.hypot(x1 - x0, y1 - y0))
        if L < 1e-14:
            continue
        nx, ny = seg.normal
        pts = np.column_stack([x0 + gp1 * (x1 - x0), y0 + gp1 * (y1 - y0)])
        wts = gw1 * L
        idx_x, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        idx_y, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(seg.vid_L, pts, max_deriv=1)
        idx_q, [Nq] = pair.Q.eval_on_vertex(seg.vid_L, pts, max_deriv=0)
        gd = np.concatenate([idx_x, nvx + idx_y])
        mx, my = len(idx_x), len(idx_y)
        m = mx + my
        if m == 0:
            continue
        Q_pts = len(wts)
        Nmat = np.zeros((Q_pts, 2, m), dtype=float)
        Tmat = np.zeros((Q_pts, 2, m), dtype=float)
        if mx:
            Nmat[:, 0, :mx] = Nx
            Tmat[:, 0, :mx] = 2.0 * mu * nx * Nxx + mu * ny * Nxy
            Tmat[:, 1, :mx] = mu * nx * Nxy
        if my:
            Nmat[:, 1, mx:] = Ny
            Tmat[:, 0, mx:] = mu * ny * Nyx
            Tmat[:, 1, mx:] = 2.0 * mu * ny * Nyy + mu * nx * Nyx

        h_v = min(_vertex_h(pair.Vx, idx_x) if mx else 1e9, _vertex_h(pair.Vy, idx_y) if my else 1e9)
        pen = gamma_n * (2.0 * mu) * (pair.p + 1) ** 2 / h_v
        Aloc = (
            -np.einsum("q,qka,qkb->ab", wts, Nmat, Tmat)
            - np.einsum("q,qka,qkb->ab", wts, Tmat, Nmat)
            + pen * np.einsum("q,qka,qkb->ab", wts, Nmat, Nmat)
        )
        gval = seg.g_fn(pts)
        floc = -np.einsum("q,qka,qk->a", wts, Tmat, gval) + pen * np.einsum("q,qka,qk->a", wts, Nmat, gval)
        f_u[gd] += floc
        I_idx, J_idx = np.meshgrid(gd, gd, indexing="ij")
        a_r.append(I_idx.ravel()); a_c.append(J_idx.ravel()); a_v.append(Aloc.ravel())

        if len(idx_q):
            N_dot_n = np.zeros((Q_pts, m), dtype=float)
            if mx:
                N_dot_n[:, :mx] = nx * Nx
            if my:
                N_dot_n[:, mx:] = ny * Ny
            Bn_loc = (Nq.T * wts) @ N_dot_n
            Iq, Jq = np.meshgrid(idx_q, gd, indexing="ij")
            b_r.append(Iq.ravel()); b_c.append(Jq.ravel()); b_v.append(Bn_loc.ravel())
            gn = nx * gval[:, 0] + ny * gval[:, 1]
            f_p[idx_q] += Nq.T @ (wts * gn)

    for seg in neumann_segs:
        x0, y0 = seg.p0
        x1, y1 = seg.p1
        L = float(np.hypot(x1 - x0, y1 - y0))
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

    A0 = sparse.csr_matrix((np.concatenate(a_v), (np.concatenate(a_r), np.concatenate(a_c))), shape=(nu_dof, nu_dof))
    B = sparse.csr_matrix((np.concatenate(b_v), (np.concatenate(b_r), np.concatenate(b_c))), shape=(nq, nu_dof))
    Gu, Gp = assemble_mixed_ghost_matrices(pair, mu=mu, gamma_u=gamma_u, gamma_p=gamma_p, strip_hops=strip_hops)
    A = (A0 + Gu).tocsr()
    Mp = assemble_mass_matrix_2d(pair.Q)
    C_comp = sparse.csr_matrix((1.0 / lam) * Mp)
    K_full = sparse.bmat([[A, B.T], [B, -(C_comp + Gp)]], format="csr")
    rhs_full = np.concatenate([f_u, f_p])
    return MixedSystem2D(A=A, B=B, Gp=Gp, C=C_comp, Mp=Mp, C_mean=np.zeros((0, nq)), f_u=f_u, f_p=f_p, K_full=K_full, rhs_full=rhs_full)


def solve_mixed_system(pair: DiversifiedMixedPair2D, sys: MixedSystem2D) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve assembled mixed system and return `(ux, uy, p)`."""
    sol = spsolve(sys.K_full, sys.rhs_full)
    ux = sol[: pair.nvx]
    uy = sol[pair.nvx : pair.nu]
    p_coef = sol[pair.nu : pair.nu + pair.nq]
    return ux, uy, p_coef


def compute_discrete_inf_sup(sys: MixedSystem2D, pair: DiversifiedMixedPair2D) -> float:
    """Compute discrete inf-sup constant beta_h = sqrt(lambda_min) on Q / H^0(Omega)."""
    A_dense = sys.A.toarray()
    B_dense = sys.B.toarray()
    Gp_dense = sys.Gp.toarray()
    Mp_sym = 0.5 * (sys.Mp + sys.Mp.T)
    A_sym = 0.5 * (A_dense + A_dense.T)
    try:
        A_inv_Bt = linalg.solve(A_sym, B_dense.T, assume_a="pos")
    except linalg.LinAlgError:
        a_evals, a_vecs = linalg.eigh(A_sym)
        thresh = 1e-14 * max(1.0, float(a_evals[-1]))
        inv_l = np.where(a_evals > thresh, 1.0 / np.maximum(a_evals, thresh), 0.0)
        A_inv_Bt = a_vecs @ (inv_l[:, None] * (a_vecs.T @ B_dense.T))
    S = B_dense @ A_inv_Bt + Gp_dense
    S = 0.5 * (S + S.T)

    if sys.C_mean.shape[0] > 0:
        Z = linalg.null_space(sys.C_mean)
        S0 = Z.T @ S @ Z
        M0 = Z.T @ Mp_sym @ Z
    else:
        S0, M0 = S, Mp_sym
    S0 = 0.5 * (S0 + S0.T)
    M0 = 0.5 * (M0 + M0.T)
    m_evals = linalg.eigvalsh(M0)
    if float(m_evals[0]) <= 1e-14 * max(1.0, float(m_evals[-1])):
        M0 = M0 + 1e-13 * max(1e-15, float(m_evals[-1])) * np.eye(M0.shape[0])
    lam_min = float(linalg.eigvalsh(S0, M0)[0])
    return float(np.sqrt(max(0.0, lam_min)))


def evaluate_mixed_errors_2d(
    pair: DiversifiedMixedPair2D,
    ux: np.ndarray,
    uy: np.ndarray,
    p_coef: np.ndarray,
    u_exact_fn: Callable[[np.ndarray], np.ndarray],
    grad_u_exact_fn: Callable[[np.ndarray], np.ndarray],
    p_exact_fn: Callable[[np.ndarray], np.ndarray],
    vertex_mask: Optional[Sequence[int]] = None,
    remove_mean: bool = True,
) -> Dict[str, float]:
    """Compute relative L^2 velocity, H^1 seminorm, divergence L^2, and pressure L^2 errors."""
    gl = pair.poset.levels[-1]
    verts = gl.vertices if vertex_mask is None else [gl.vertices[v] for v in vertex_mask]

    # Remove per-component constant mean shift only when pressure is defined modulo constants (Stokes)
    comps = connected_vertex_components(pair.poset)
    comp_offset = {v.vid: 0.0 for v in gl.vertices}
    if remove_mean:
        for comp in comps:
            num = 0.0
            den = 0.0
            for vid in comp:
                v = gl.vertices[vid]
                if vertex_mask is not None and vid not in vertex_mask:
                    continue
                q_ids, [Nq] = pair.Q.eval_on_vertex(vid, v.quad_pts, max_deriv=0)
                ph = Nq @ p_coef[q_ids] if len(q_ids) else np.zeros(len(v.quad_pts))
                pe = p_exact_fn(v.quad_pts).reshape(-1)
                num += float(np.sum(v.quad_wts * (ph - pe)))
                den += float(np.sum(v.quad_wts))
            shift = num / den if den > 1e-14 else 0.0
            for vid in comp:
                comp_offset[vid] = shift

    e_l2_sq = 0.0
    u_l2_sq = 0.0
    e_h1_sq = 0.0
    u_h1_sq = 0.0
    div_l2_sq = 0.0
    e_p_sq = 0.0
    p_l2_sq = 0.0
    max_u_mag = 0.0

    for v in verts:
        w = v.quad_wts
        pts = v.quad_pts
        ix, [Nx, Nxx, Nxy] = pair.Vx.eval_on_vertex(v.vid, pts, max_deriv=1)
        iy, [Ny, Nyx, Nyy] = pair.Vy.eval_on_vertex(v.vid, pts, max_deriv=1)
        iq, [Nq] = pair.Q.eval_on_vertex(v.vid, pts, max_deriv=0)

        uh_x = Nx @ ux[ix] if len(ix) else np.zeros(len(pts))
        uh_y = Ny @ uy[iy] if len(iy) else np.zeros(len(pts))
        uxx = Nxx @ ux[ix] if len(ix) else np.zeros(len(pts))
        uxy = Nxy @ ux[ix] if len(ix) else np.zeros(len(pts))
        uyx = Nyx @ uy[iy] if len(iy) else np.zeros(len(pts))
        uyy = Nyy @ uy[iy] if len(iy) else np.zeros(len(pts))
        ph = (Nq @ p_coef[iq] if len(iq) else np.zeros(len(pts))) - comp_offset[v.vid]

        ue = u_exact_fn(pts)
        ge = grad_u_exact_fn(pts)  # (Q, 4): [uxx, uxy, uyx, uyy]
        pe = p_exact_fn(pts).reshape(-1)

        max_u_mag = max(max_u_mag, float(np.max(np.hypot(uh_x, uh_y))))
        e_l2_sq += float(np.sum(w * ((uh_x - ue[:, 0]) ** 2 + (uh_y - ue[:, 1]) ** 2)))
        u_l2_sq += float(np.sum(w * (ue[:, 0] ** 2 + ue[:, 1] ** 2)))
        e_h1_sq += float(np.sum(w * ((uxx - ge[:, 0]) ** 2 + (uxy - ge[:, 1]) ** 2 + (uyx - ge[:, 2]) ** 2 + (uyy - ge[:, 3]) ** 2)))
        u_h1_sq += float(np.sum(w * (ge[:, 0] ** 2 + ge[:, 1] ** 2 + ge[:, 2] ** 2 + ge[:, 3] ** 2)))
        div_l2_sq += float(np.sum(w * ((uxx + uyy) ** 2)))
        e_p_sq += float(np.sum(w * ((ph - pe) ** 2)))
        p_l2_sq += float(np.sum(w * (pe ** 2)))

    return {
        "u_l2_rel": float(np.sqrt(e_l2_sq / max(u_l2_sq, 1e-30))),
        "u_h1_rel": float(np.sqrt(e_h1_sq / max(u_h1_sq, 1e-30))),
        "u_l2_abs": float(np.sqrt(e_l2_sq)),
        "div_l2": float(np.sqrt(div_l2_sq)),
        "p_l2_rel": float(np.sqrt(e_p_sq / max(p_l2_sq, 1e-30))),
        "p_l2_abs": float(np.sqrt(e_p_sq)),
        "max_u_mag": float(max_u_mag),
    }
