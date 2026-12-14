"""Manuscript-exact SymPy verification (ARMA-audit Prong 3) for Paper 9.

Verifies every algebraic/tensor identity from first principles directly as
printed in `main.tex`:
1. Real symbolic B-spline differentiation on clamped non-uniform 2D/3D knot
   vectors (Eq. 3 corrected index form) -> exact signed graph incidence
   B_inc = M_q^{int} D_SS (W_u^{int})^{-1} in {-1, 0, +1} for p in {1, 2, 3}.
2. Exact SPD invertibility of the closed descending shortest-path DAG grounded
   graph Laplacian L_dag = B_dag R^{-1} B_dag^T and right-inverse D_SS D_SS^{loc} = I.
3. Coercivity square completion with explicit overlap multiplicity N_ov and
   c_a = min(1, gamma_N*(p+1)^2) * (1 - sqrt(N_ov)*Lambda_tr / (sqrt(gamma_N)*(p+1))).
4. First-principles derivation of the 1D cross-film C^1 cubic-shear model:
   strong-wall ghost law 1/(1 + 192*gamma_u*(h/t)^3) and exact rational
   weak-Nitsche linear-slip floor 8/(3*(gamma_N*(p+1)^2 - 1)) = 8/1437.
5. p=1 background-center lifted weak gradient G_h and Eq. (13) SIP-DG PDE
   consistency on an actual epsilon-cut polygon stencil for arbitrary affine
   [P_1]^2 velocity fields (including rigid rotation) and constant pressure.
6. Exact staggered-MAC 1D Poiseuille flux ratio 1 + 2/n_y^2 (and centerline ratio
   1 + 1/n_y^2 for odd n_y, 1 for even n_y).
"""

from __future__ import annotations

import sympy as sp


def _bspline_basis_all(knots: list[sp.Rational], p: int, x: sp.Symbol, span: int) -> list[sp.Expr]:
    """Exact Cox-de Boor B-spline basis polynomials on knot interval [knots[span], knots[span+1])."""
    m = len(knots) - 1
    vals = [sp.Integer(0)] * m
    vals[span] = sp.Integer(1)
    for k in range(1, p + 1):
        nxt = [sp.Integer(0)] * (m - k)
        for i in range(m - k):
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            t1 = ((x - knots[i]) / d1) * vals[i] if d1 != 0 else sp.Integer(0)
            t2 = ((knots[i + k + 1] - x) / d2) * vals[i + 1] if d2 != 0 else sp.Integer(0)
            nxt[i] = sp.expand(t1 + t2)
        vals = nxt
    return vals


def _deriv_matrix_from_bsplines(knots_p: list[sp.Rational], p: int) -> tuple[sp.Matrix, list[sp.Rational]]:
    """Differentiate actual symbolic B-splines N_{i,p}(x) and match against N_{j,p-1}(x)."""
    x = sp.Symbol("x")
    knots_pm1 = knots_p[1:-1]
    nb_p = len(knots_p) - p - 1
    nb_pm1 = len(knots_pm1) - (p - 1) - 1

    # Distinct active knot spans
    spans = [s for s in range(len(knots_p) - 1) if knots_p[s + 1] > knots_p[s]]
    # Sample at midpoints (or multiple points per span if p > 1) to uniquely identify linear combination
    pts: list[tuple[int, sp.Rational]] = []
    for s in spans:
        a, b = knots_p[s], knots_p[s + 1]
        for r in range(1, p + 1):
            pts.append((s, a + (b - a) * sp.Rational(r, p + 1)))

    Phi_pm1 = sp.zeros(len(pts), nb_pm1)
    dPhi_p = sp.zeros(len(pts), nb_p)
    for row_idx, (s_p, xv) in enumerate(pts):
        bp = _bspline_basis_all(knots_p, p, x, s_p)
        s_pm1 = s_p - 1
        bpm1 = _bspline_basis_all(knots_pm1, p - 1, x, s_pm1)
        for j in range(nb_pm1):
            Phi_pm1[row_idx, j] = bpm1[j].subs(x, xv)
        for i in range(nb_p):
            dPhi_p[row_idx, i] = sp.diff(bp[i], x).subs(x, xv)

    # Solve Phi_pm1 * D = dPhi_p exactly in Q
    D = (Phi_pm1.T * Phi_pm1).inv() * (Phi_pm1.T * dPhi_p)
    assert Phi_pm1 * D == dPhi_p, "Exact B-spline derivative matching failed!"

    # Pressure-indexed knot spans Delta_j^{(p)} = (xi_{j+p+1} - xi_{j+1}) / p
    deltas = [(knots_p[j + p + 1] - knots_p[j + 1]) / p for j in range(nb_pm1)]

    # Verify Eq. (3) corrected identity: d/dx N_{i,p} = (Delta_{i-1})^{-1} N_{i-1,p-1} - (Delta_i)^{-1} N_{i,p-1}
    for i in range(nb_p):
        for j in range(nb_pm1):
            expected = sp.Integer(0)
            if j == i - 1 and deltas[j] > 0:
                expected += sp.Integer(1) / deltas[j]
            if j == i and deltas[j] > 0:
                expected -= sp.Integer(1) / deltas[j]
            assert sp.simplify(D[j, i] - expected) == 0, f"Eq (3) mismatch at (j={j}, i={i})"
    return D, deltas


def test_eq3_eq4_real_nonuniform_bspline_incidence() -> None:
    # Arbitrary clamped non-uniform knot vectors in 2D (different per axis) at p=2 and p=3
    for p, kx, ky in [
        (2, [sp.Integer(0)] * 3 + [sp.Rational(1, 2), sp.Rational(7, 4), sp.Integer(3)] + [sp.Integer(3)] * 2,
            [sp.Integer(0)] * 3 + [sp.Rational(2, 3), sp.Integer(2)] + [sp.Integer(2)] * 2),
        (3, [sp.Integer(0)] * 4 + [sp.Rational(1, 3), sp.Rational(5, 4), sp.Integer(2)] + [sp.Integer(2)] * 3,
            [sp.Integer(0)] * 4 + [sp.Rational(3, 5), sp.Integer(2)] + [sp.Integer(2)] * 3),
    ]:
        Dx_1d, dx_p = _deriv_matrix_from_bsplines(kx, p)
        Dy_1d, dy_p = _deriv_matrix_from_bsplines(ky, p)

        nx_q, ny_q = len(dx_p), len(dy_p)
        nx_u = Dx_1d.cols
        ny_v = Dy_1d.cols
        Dx_full = sp.kronecker_product(sp.eye(ny_q), Dx_1d)
        Dy_full = sp.kronecker_product(Dy_1d, sp.eye(nx_q))
        D_full = sp.Matrix.hstack(Dx_full, Dy_full)

        # Simulate exterior-grounded slave block: keep first (nx_q - 1) x-indices and all y-indices as slaves
        sq_idx = [iy * nx_q + ix for iy in range(ny_q) for ix in range(nx_q - 1)]
        su_x_idx = [iy * nx_u + ix for iy in range(ny_q) for ix in range(nx_q - 1)]
        su_y_idx = [nx_u * ny_q + iy * nx_q + ix for iy in range(ny_v) for ix in range(nx_q - 1)]
        su_idx = su_x_idx + su_y_idx

        D_SS = D_full[sq_idx, su_idx]
        m_q = [dx_p[ix] * dy_p[iy] for iy in range(ny_q) for ix in range(nx_q - 1)]
        w_u_x = [dy_p[iy] for iy in range(ny_q) for ix in range(nx_q - 1)]
        w_u_y = [dx_p[ix] for iy in range(ny_v) for ix in range(nx_q - 1)]
        w_u = w_u_x + w_u_y

        M_q = sp.diag(*m_q)
        W_u_inv = sp.diag(*[sp.Integer(1) / w for w in w_u])
        B_inc = M_q * D_SS * W_u_inv

        allowed = {sp.Integer(-1), sp.Integer(0), sp.Integer(1)}
        for r in range(B_inc.rows):
            for c in range(B_inc.cols):
                assert sp.simplify(B_inc[r, c]) in allowed
        for c in range(B_inc.cols):
            nnz = sum(1 for r in range(B_inc.rows) if B_inc[r, c] != 0)
            assert nnz in (0, 1, 2)

        # Per-row descending shortest-path DAG grounded Laplacian solve (Theorem 3.1(2))
        from collections import deque
        adj = {r: [] for r in range(B_inc.rows)}
        exit_edges = []
        for c in range(B_inc.cols):
            nz = [r for r in range(B_inc.rows) if B_inc[r, c] != 0]
            if len(nz) == 1:
                exit_edges.append((nz[0], c))
            elif len(nz) == 2:
                adj[nz[0]].append((nz[1], c))
                adj[nz[1]].append((nz[0], c))
        depth = {r: -1 for r in range(B_inc.rows)}
        dq = deque()
        for r0, _ in exit_edges:
            if depth[r0] == -1:
                depth[r0] = 0
                dq.append(r0)
        while dq:
            u = dq.popleft()
            for v, _ in adj[u]:
                if depth[v] == -1:
                    depth[v] = depth[u] + 1
                    dq.append(v)
        assert all(d >= 0 for d in depth.values())

        R_inv_vec = [sp.Rational(k + 2, 3) for k in range(B_inc.cols)]
        B_right_inv = sp.zeros(B_inc.cols, B_inc.rows)
        # Strictly local descending BFS subgraph per row q_row: only nodes reachable
        # downward from q_row along depth[v] == depth[u] - 1 edges and their exit edges.
        desc_adj = {r: [] for r in range(B_inc.rows)}
        for c in range(B_inc.cols):
            nz = [r for r in range(B_inc.rows) if B_inc[r, c] != 0]
            if len(nz) == 2:
                r0, r1 = nz
                if depth[r0] == depth[r1] + 1:
                    desc_adj[r0].append((r1, c))
                elif depth[r1] == depth[r0] + 1:
                    desc_adj[r1].append((r0, c))
        for q_row in range(B_inc.rows):
            seen_v = {q_row}
            seen_u = set()
            bfs_q = deque([q_row])
            while bfs_q:
                u = bfs_q.popleft()
                for v, c in desc_adj[u]:
                    seen_u.add(c)
                    if v not in seen_v:
                        seen_v.add(v)
                        bfs_q.append(v)
            for r_ex, c_ex in exit_edges:
                if r_ex in seen_v:
                    seen_u.add(c_ex)
            v_dag = sorted(seen_v)
            u_dag = sorted(seen_u)
            B_sub = B_inc[v_dag, u_dag]
            R_sub = sp.diag(*[R_inv_vec[c] for c in u_dag])
            L_sub = B_sub * R_sub * B_sub.T
            assert L_sub.is_positive_definite
            e_q = sp.zeros(len(v_dag), 1)
            e_q[v_dag.index(q_row), 0] = 1
            x_sub = R_sub * B_sub.T * L_sub.LUsolve(e_q)
            for idx_u, c in enumerate(u_dag):
                B_right_inv[c, q_row] = x_sub[idx_u, 0]

        D_loc = W_u_inv * B_right_inv * M_q
        assert sp.simplify(D_SS * D_loc - sp.eye(len(sq_idx))) == sp.zeros(len(sq_idx))

    # Also test 3D real clamped non-uniform B-spline divergence (p=1, 2)
    for p3, kx, ky, kz in [
        (1, [sp.Integer(0), sp.Integer(0), sp.Integer(1), sp.Integer(2), sp.Integer(2)],
            [sp.Integer(0), sp.Integer(0), sp.Rational(1, 2), sp.Integer(1), sp.Integer(1)],
            [sp.Integer(0), sp.Integer(0), sp.Rational(1, 3), sp.Integer(1), sp.Integer(1)]),
        (2, [sp.Integer(0)] * 3 + [sp.Rational(2, 5), sp.Integer(1)] + [sp.Integer(1)] * 2,
            [sp.Integer(0)] * 3 + [sp.Integer(1)] * 3,
            [sp.Integer(0)] * 3 + [sp.Integer(1)] * 3),
    ]:
        Dx1, dxp = _deriv_matrix_from_bsplines(kx, p3)
        Dy1, dyp = _deriv_matrix_from_bsplines(ky, p3)
        Dz1, dzp = _deriv_matrix_from_bsplines(kz, p3)
        nxq, nyq, nzq = len(dxp), len(dyp), len(dzp)
        nxu, nyv, nzw = Dx1.cols, Dy1.cols, Dz1.cols
        Dx3 = sp.kronecker_product(sp.eye(nzq * nyq), Dx1)
        Dy3 = sp.kronecker_product(sp.eye(nzq), sp.kronecker_product(Dy1, sp.eye(nxq)))
        Dz3 = sp.kronecker_product(Dz1, sp.eye(nyq * nxq))
        D3 = sp.Matrix.hstack(Dx3, Dy3, Dz3)
        sq3 = [(iz * nyq + iy) * nxq + ix for iz in range(nzq) for iy in range(nyq) for ix in range(nxq - 1)]
        sux3 = [(iz * nyq + iy) * nxu + ix for iz in range(nzq) for iy in range(nyq) for ix in range(nxq - 1)]
        suy3 = [nxu * nyq * nzq + (iz * nyv + iy) * nxq + ix for iz in range(nzq) for iy in range(nyv) for ix in range(nxq - 1)]
        suz3 = [nxu * nyq * nzq + nxq * nyv * nzq + (iz * nyq + iy) * nxq + ix for iz in range(nzw) for iy in range(nyq) for ix in range(nxq - 1)]
        su3 = sux3 + suy3 + suz3
        mq3 = [dxp[ix] * dyp[iy] * dzp[iz] for iz in range(nzq) for iy in range(nyq) for ix in range(nxq - 1)]
        wu3 = (
            [dyp[iy] * dzp[iz] for iz in range(nzq) for iy in range(nyq) for ix in range(nxq - 1)]
            + [dxp[ix] * dzp[iz] for iz in range(nzq) for iy in range(nyv) for ix in range(nxq - 1)]
            + [dxp[ix] * dyp[iy] for iz in range(nzw) for iy in range(nyq) for ix in range(nxq - 1)]
        )
        B_inc3 = sp.diag(*mq3) * D3[sq3, su3] * sp.diag(*[sp.Integer(1) / w for w in wu3])
        for r in range(B_inc3.rows):
            for c in range(B_inc3.cols):
                assert sp.simplify(B_inc3[r, c]) in {sp.Integer(-1), sp.Integer(0), sp.Integer(1)}
        for c in range(B_inc3.cols):
            assert sum(1 for r in range(B_inc3.rows) if B_inc3[r, c] != 0) in (0, 1, 2)

    print("CHECK 1-2 PASS: Real clamped non-uniform 2D & 3D B-spline div (p=1,2,3) -> B_inc in {-1,0,+1} & per-row DAG right inverse.")


def test_coercivity_with_overlap() -> None:
    Lam = sp.Symbol("Lam", positive=True)
    N_ov = sp.Symbol("N_ov", positive=True)
    gam = sp.Symbol("gam", positive=True)
    p = sp.Symbol("p", integer=True, positive=True)
    a, b = sp.symbols("a b", real=True)

    # Purely symbolic completion of squares for ALL (a, b) under gamma_N = 4*N_ov*Lam^2/(p+1)^2 + eps_g
    Lam_eff = sp.sqrt(N_ov) * Lam
    c_a = sp.Min(1, gam * (p + 1) ** 2) * (1 - Lam_eff / (sp.sqrt(gam) * (p + 1)))
    lhs = a**2 - 2 * Lam_eff * a * b + gam * (p + 1) ** 2 * b**2
    # Branch 1: gam*(p+1)^2 >= 1 => c_a = 1 - theta, lhs - c_a*(a^2+b^2) = theta*a^2 - 2*Lam_eff*a*b + (gam*(p+1)^2 - 1 + theta)*b^2 >= theta*a^2 - 2*Lam_eff*a*b + theta*gam*(p+1)^2*b^2 = theta*(a - sqrt(gam)*(p+1)*b)^2 >= 0!
    theta = Lam_eff / (sp.sqrt(gam) * (p + 1))
    diff_hi = sp.simplify(lhs - (1 - theta) * (a**2 + b**2))
    # Since theta*(gam*(p+1)^2 - 1) <= (gam*(p+1)^2 - 1) + theta when gam*(p+1)^2 >= 1:
    sq_hi = theta * (a - sp.sqrt(gam) * (p + 1) * b) ** 2 + (1 - theta) * (gam * (p + 1) ** 2 - 1) * b**2
    assert sp.simplify(diff_hi - sq_hi) == 0
    # Branch 2: gam*(p+1)^2 <= 1 => c_a = gam*(p+1)^2*(1 - theta):
    diff_lo = sp.simplify(lhs - gam * (p + 1) ** 2 * (1 - theta) * (a**2 + b**2))
    sq_lo = theta * (a - sp.sqrt(gam) * (p + 1) * b) ** 2 + (1 - theta) * (1 - gam * (p + 1) ** 2) * a**2
    assert sp.simplify(diff_lo - sq_lo) == 0
    print("CHECK 3 PASS: Symbolic sum-of-squares coercivity c_a with explicit overlap N_ov verified on both branches.")


def test_thinfilm_192_and_8_1437_first_principles() -> None:
    # Exact 1D cross-film C^1 cubic-shear model on xi = 2*y/t in [-1, 1]:
    # phi_1(xi) = xi (linear wall slip, phi_1'' == 0 => zero ghost penalty)
    # phi_2(xi) = xi*(1 - |xi|) (C^1 piecewise quadratic, [[d^2 phi_2 / dy^2]] = 16/t^2)
    # f(xi) = 24*xi/t^2, exact u_ex(xi) = xi*(1 - xi^2), probe at xi = 1/2 (u_ex = 3/8).
    xi, t, h, gamma_u, gamma_n = sp.symbols("xi t h gamma_u gamma_n", positive=True)
    p = sp.Symbol("p", integer=True, positive=True)

    # Integrate on [-1, 0] and [0, 1] with dy = (t/2) dxi, d/dy = (2/t) d/dxi
    phi1 = xi
    phi2_L = xi * (1 + xi)
    phi2_R = xi * (1 - xi)

    def _int_dy(expr_L, expr_R):
        return sp.simplify((t / 2) * (sp.integrate(expr_L, (xi, -1, 0)) + sp.integrate(expr_R, (xi, 0, 1))))

    dphi1 = sp.Rational(2, 1) / t * sp.diff(phi1, xi)
    dphi2_L = sp.Rational(2, 1) / t * sp.diff(phi2_L, xi)
    dphi2_R = sp.Rational(2, 1) / t * sp.diff(phi2_R, xi)

    K11_b = _int_dy(dphi1 * dphi1, dphi1 * dphi1)
    K12_b = _int_dy(dphi1 * dphi2_L, dphi1 * dphi2_R)
    K22_b = _int_dy(dphi2_L * dphi2_L, dphi2_R * dphi2_R)
    assert K11_b == 4 / t and K12_b == 0 and K22_b == sp.Rational(4, 3) / t

    # Second-derivative ghost penalty at xi = 0 with H1-consistent weight gamma_u * h^{2k-1} (k=2 => h^3)
    d2phi2_L = (sp.Rational(2, 1) / t) ** 2 * sp.diff(phi2_L, xi, 2)
    d2phi2_R = (sp.Rational(2, 1) / t) ** 2 * sp.diff(phi2_R, xi, 2)
    jump_d2 = sp.simplify(d2phi2_L - d2phi2_R)
    G22 = gamma_u * h**3 * jump_d2**2
    assert sp.simplify(G22 / K22_b) == 192 * gamma_u * (h / t) ** 3

    # Strong BC: phi_1 suppressed (a1=0), a2 = F2 / (K22_b + G22)
    f = 24 * xi / t**2
    F1 = _int_dy(f * phi1, f * phi1)
    F2 = _int_dy(f * phi2_L, f * phi2_R)
    assert F1 == 8 / t and F2 == 2 / t
    a2_strong = F2 / (K22_b + G22)
    a2_noghost = F2 / K22_b
    ratio_strong = sp.simplify(a2_strong / a2_noghost)
    assert sp.simplify(ratio_strong - 1 / (1 + 192 * gamma_u * (h / t) ** 3)) == 0

    # Weak Nitsche BC with aggregate h_perp = t/2 => pen = gamma_n*(p+1)^2 / (t/2) = 2*gamma_n*(p+1)^2 / t
    pen = 2 * gamma_n * (p + 1) ** 2 / t
    # N11 = -2*(d_n phi_1(+1)*phi_1(+1) + d_n phi_1(-1)*phi_1(-1)) + 2*pen*1
    N11 = -2 * ((2 / t) * 1 + (2 / t) * 1) + 2 * pen
    N12 = -((2 / t) * (-1) * 1 + (-(2 / t)) * (-1) * (-1))  # = +4/t
    K_weak = sp.Matrix([[K11_b + N11, N12], [N12, K22_b + G22]])
    sol_weak = K_weak.LUsolve(sp.Matrix([F1, F2]))
    u_probe_weak = sol_weak[0] * sp.Rational(1, 2) + sol_weak[1] * sp.Rational(1, 4)
    u_ex_probe = sp.Rational(3, 8)
    ratio_weak_limit = sp.simplify(sp.limit(u_probe_weak / u_ex_probe, t, 0, dir="+"))
    assert sp.simplify(ratio_weak_limit - sp.Rational(8, 3) / (gamma_n * (p + 1) ** 2 - 1)) == 0
    assert ratio_weak_limit.subs({gamma_n: 30, p: 3}) == sp.Rational(8, 1437)

    # Also verify exact weak-Nitsche gamma_u = 0 finite-penalty ratio (1427/1428 at gamma_N=30, p=3)
    sol_weak_noghost = K_weak.subs(gamma_u, 0).LUsolve(sp.Matrix([F1, F2]))
    u_probe_noghost = sol_weak_noghost[0] * sp.Rational(1, 2) + sol_weak_noghost[1] * sp.Rational(1, 4)
    ratio_noghost = sp.simplify(u_probe_noghost / u_ex_probe)
    assert sp.simplify(ratio_noghost - (1 - sp.Rational(1, 3) / (gamma_n * (p + 1) ** 2 - 4))) == 0
    assert ratio_noghost.subs({gamma_n: 30, p: 3}) == sp.Rational(1427, 1428)
    print("CHECK 4 PASS: First-principles derivation of 192*gamma_u*(h/t)^3, 8/1437 floor, and 1427/1428 weak-Nitsche no-ghost ratio.")


def test_p1_background_center_lifted_cut_stencil() -> None:
    # Real fat-root neighborhood: K_L = [0,1]x[0,1] (root), K_U = [0,1]x[1,2] (root),
    # K_B = [-1,0]x[0,1] (root), plus cut slave K_R = [1,1+eps]x[0,1] attached to K_L!
    # Under Assumption (A5), WLS shear fit on K_L uses ONLY fat roots {K_U, K_B}, NEVER cut slave K_R.
    eps = sp.Symbol("eps", positive=True)
    x, y = sp.symbols("x y", real=True)
    mu = sp.Symbol("mu", positive=True)

    # Arbitrary affine velocity field u_aff = (c0 + gxx*x + gxy*y, d0 + gyx*x + gyy*y) with div = gxx + gyy
    c0, d0, gxx, gxy, gyx, gyy, p0 = sp.symbols("c0 d0 gxx gxy gyx gyy p0", real=True)
    u_aff = sp.Matrix([c0 + gxx * x + gxy * y, d0 + gyx * x + gyy * y])

    c_L = sp.Matrix([sp.Rational(1, 2), sp.Rational(1, 2)])
    c_U = sp.Matrix([sp.Rational(1, 2), sp.Rational(3, 2)])
    c_B = sp.Matrix([sp.Rational(-1, 2), sp.Rational(1, 2)])
    c_R = sp.Matrix([sp.Rational(3, 2), sp.Rational(1, 2)])

    u_cL = u_aff.subs({x: c_L[0], y: c_L[1]})
    u_cU = u_aff.subs({x: c_U[0], y: c_U[1]})
    u_cB = u_aff.subs({x: c_B[0], y: c_B[1]})
    u_cR = u_aff.subs({x: c_R[0], y: c_R[1]})

    # Exact RT_0 axial derivatives: G_xx = gxx, G_yy = gyy; WLS shear fit on K_L using ONLY fat roots K_U, K_B!
    G_xy_L = (u_cU[0] - u_cL[0] - (c_U[0] - c_L[0]) * gxx) / (c_U[1] - c_L[1])
    G_yx_L = (u_cB[1] - u_cL[1] - (c_B[1] - c_L[1]) * gyy) / (c_B[0] - c_L[0])
    assert sp.simplify(G_xy_L - gxy) == 0 and sp.simplify(G_yx_L - gyx) == 0

    # Slave K_R inherits (G_xy_L, G_yx_L) and retains G_xx = gxx, G_yy = gyy:
    G_L = sp.Matrix([[gxx, G_xy_L], [G_yx_L, gyy]])
    G_R = sp.Matrix([[gxx, G_xy_L], [G_yx_L, gyy]])
    u_tilde_L = u_cL + G_L * (sp.Matrix([x, y]) - c_L)
    u_tilde_R = u_cR + G_R * (sp.Matrix([x, y]) - c_R)
    assert sp.simplify(u_tilde_L - u_aff) == sp.zeros(2, 1)
    assert sp.simplify(u_tilde_R - u_aff) == sp.zeros(2, 1)

    # Verify Eq. (eq:p1_lifted_form) SIP-DG PDE consistency on K_L U K_R for arbitrary cut eps,
    # distinct lifted shear gradients (G_vL != G_vR), and a raw RT_0 test field v_raw
    # satisfying [[v_raw . n]] = 0 at x=1 while having arbitrary tangential jump:
    vxF, vxxL, vxxR, vyL, vyR, vyyL, vyyR, vxyL, vxyR, vyxL, vyxR = sp.symbols(
        "vxF vxxL vxxR vyL vyR vyyL vyyR vxyL vxyR vyxL vyxR", real=True
    )
    # Raw RT_0 test field (normal continuity at x=1, discontinuous tangential trace):
    v_raw_L = sp.Matrix([vxF + vxxL * (x - 1), vyL + vyyL * y])
    v_raw_R = sp.Matrix([vxF + vxxR * (x - 1), vyR + vyyR * y])
    assert sp.simplify(v_raw_L[0].subs(x, 1) - v_raw_R[0].subs(x, 1)) == 0
    # Lifted piecewise-linear test field v_tilde with DISTINCT lifted gradients G_vL != G_vR:
    v_tilde_L = v_raw_L + sp.Matrix([vxyL * (y - sp.Rational(1, 2)), vyxL * (x - sp.Rational(1, 2))])
    v_tilde_R = v_raw_R + sp.Matrix([vxyR * (y - sp.Rational(1, 2)), vyxR * (x - sp.Rational(3, 2))])

    eps_u = sp.Rational(1, 2) * (G_L + G_L.T)
    eps_vL = sp.Rational(1, 2) * (v_tilde_L.jacobian([x, y]) + v_tilde_L.jacobian([x, y]).T)
    eps_vR = sp.Rational(1, 2) * (v_tilde_R.jacobian([x, y]) + v_tilde_R.jacobian([x, y]).T)

    vol_a = 2 * mu * (
        sp.integrate(sp.integrate(sum(eps_u[i, j] * eps_vL[i, j] for i in range(2) for j in range(2)), (x, 0, 1)), (y, 0, 1))
        + sp.integrate(sp.integrate(sum(eps_u[i, j] * eps_vR[i, j] for i in range(2) for j in range(2)), (x, 1, 1 + eps)), (y, 0, 1))
    )
    vol_b = -p0 * (
        sp.integrate(sp.integrate(sp.diff(v_raw_L[0], x) + sp.diff(v_raw_L[1], y), (x, 0, 1)), (y, 0, 1))
        + sp.integrate(sp.integrate(sp.diff(v_raw_R[0], x) + sp.diff(v_raw_R[1], y), (x, 1, 1 + eps)), (y, 0, 1))
    )
    jump_v_tilde = v_tilde_L.subs(x, 1) - v_tilde_R.subs(x, 1)
    n_F = sp.Matrix([1, 0])
    face_cons = -2 * mu * sp.integrate((eps_u * n_F).dot(jump_v_tilde), (y, 0, 1))
    bdry_sig = (
        sp.integrate((2 * mu * eps_u * sp.Matrix([1, 0])).dot(v_tilde_R.subs(x, 1 + eps)) - p0 * (sp.Matrix([1, 0]).dot(v_raw_R.subs(x, 1 + eps))), (y, 0, 1))
        + sp.integrate((2 * mu * eps_u * sp.Matrix([-1, 0])).dot(v_tilde_L.subs(x, 0)) - p0 * (sp.Matrix([-1, 0]).dot(v_raw_L.subs(x, 0))), (y, 0, 1))
        + sp.integrate((2 * mu * eps_u * sp.Matrix([0, 1])).dot(v_tilde_L.subs(y, 1)) - p0 * (sp.Matrix([0, 1]).dot(v_raw_L.subs(y, 1))), (x, 0, 1))
        + sp.integrate((2 * mu * eps_u * sp.Matrix([0, 1])).dot(v_tilde_R.subs(y, 1)) - p0 * (sp.Matrix([0, 1]).dot(v_raw_R.subs(y, 1))), (x, 1, 1 + eps))
        + sp.integrate((2 * mu * eps_u * sp.Matrix([0, -1])).dot(v_tilde_L.subs(y, 0)) - p0 * (sp.Matrix([0, -1]).dot(v_raw_L.subs(y, 0))), (x, 0, 1))
        + sp.integrate((2 * mu * eps_u * sp.Matrix([0, -1])).dot(v_tilde_R.subs(y, 0)) - p0 * (sp.Matrix([0, -1]).dot(v_raw_R.subs(y, 0))), (x, 1, 1 + eps))
    )
    assert sp.simplify(vol_a + vol_b + face_cons - bdry_sig) == 0
    # Verify raw RT_0 pressure coupling b_h(v_raw, p0) annihilates interior face normal jump
    assert sp.simplify(vol_b + p0 * (
        sp.integrate(v_raw_R[0].subs(x, 1 + eps), (y, 0, 1))
        - sp.integrate(v_raw_L[0].subs(x, 0), (y, 0, 1))
        + sp.integrate(v_raw_L[1].subs(y, 1) - v_raw_L[1].subs(y, 0), (x, 0, 1))
        + sp.integrate(v_raw_R[1].subs(y, 1) - v_raw_R[1].subs(y, 0), (x, 1, 1 + eps))
    )) == 0
    print("CHECK 5 PASS: p=1 background-center G_h reproduces [P_1]^2 & satisfies SIP-DG consistency for distinct G_vL != G_vR and raw RT_0 pressure term.")


def test_staggered_mac_poiseuille_ratios() -> None:
    for ny in [4, 5, 6, 7, 8]:
        h = sp.Rational(1, ny)
        u = sp.symbols(f"u0:{ny}")
        # Staggered MAC Poiseuille with ghost reflection u_{-1}=-u_0, u_{ny}=-u_{ny-1}, f = 8 (u_ex = 4*y*(1-y), Q_ex = 2/3)
        eqs = []
        for j in range(ny):
            u_m = -u[0] if j == 0 else u[j - 1]
            u_p = -u[ny - 1] if j == ny - 1 else u[j + 1]
            eqs.append((u_m - 2 * u[j] + u_p) / h**2 + 8)
        sol = sp.solve(eqs, u)
        vals = [sol[uk] for uk in u]
        q_mac = h * sum(vals)
        q_ex = sp.Rational(2, 3)
        assert sp.simplify(q_mac / q_ex - (1 + sp.Rational(2, ny**2))) == 0
        u_mid = vals[ny // 2] if ny % 2 == 1 else sp.Rational(1, 2) * (vals[ny // 2 - 1] + vals[ny // 2])
        expected_center = 1 + sp.Rational(1, ny**2) if ny % 2 == 1 else sp.Integer(1)
        assert sp.simplify(u_mid - expected_center) == 0
    print("CHECK 6 PASS: Staggered MAC flux ratio = 1 + 2/n_y^2 & centerline ratio = 1 + 1/n_y^2 (odd) / 1 (even).")


if __name__ == "__main__":
    test_eq3_eq4_real_nonuniform_bspline_incidence()
    test_coercivity_with_overlap()
    test_thinfilm_192_and_8_1437_first_principles()
    test_p1_background_center_lifted_cut_stencil()
    test_staggered_mac_poiseuille_ratios()
    print("ALL MANUSCRIPT SYMPY CHECKS PASSED.")
