"""SymPy verification for Paper 9 (`S1` Gate, Round 2):
1. 1D p=2 AgFEM closure vs. naive root-mismatch non-commutation.
2. Hierarchical L=1 D-THB two-scale & trimmed Curry-Schoenberg commutation.
3. Exact discrete spline thin-film ghost-stiffening & Nitsche breakdown laws:
   - p=2 straddling hat: g_u / D_phys = 4 * gamma_u * (h / t)
   - p=3 pure parabola: g_u / D_phys = 0
   - p=3 C^1 piecewise-quadratic cubic shear: g_u / D_phys = 192 * gamma_u * (h / t)^3
   - Fixed-1/h Nitsche coercivity zero crossing at t/h = 2 / (gamma_N * (p + 1)^2)
   - Rigid-slip plug runaway Q_plug / Q_ex = 6 / (gamma_N * (p + 1)^2) * (h / t)
4. 2D p=1 corner-cell non-commutation, exact defect repair, & block-diagonal impossibility.
5. 2D p=2 L-shaped cut-cell Marsden + defect-corrected commutation in exact Q-arithmetic.
6. Cut-cell Bassi-Rebay linear-inconsistency (R_xy = (1 + 3*eps)/4) vs. centroid-consistent repair.
"""

from __future__ import annotations

import sympy as sp


def open_uniform_knots_sym(a: sp.Rational, b: sp.Rational, n_el: int, p: int) -> list[sp.Rational]:
    h = (b - a) / n_el
    interior = [a + i * h for i in range(n_el + 1)]
    return [a] * p + interior + [b] * p


def trimmed_deriv_matrix_sym(a: sp.Rational, b: sp.Rational, n_el: int, p: int) -> sp.Matrix:
    k = open_uniform_knots_sym(a, b, n_el, p)
    nb_p = len(k) - p - 1
    nb_pm1 = nb_p - 1
    D = sp.zeros(nb_pm1, nb_p)
    for i in range(nb_p):
        d1 = k[i + p] - k[i]
        d2 = k[i + p + 1] - k[i + 1]
        if i > 0 and d1 != 0:
            D[i - 1, i] += sp.Rational(p) / d1
        if i < nb_pm1 and d2 != 0:
            D[i, i] -= sp.Rational(p) / d2
    return D


def marsden_monomial_coeffs_1d_sym(knots: list[sp.Rational], p: int) -> list[list[sp.Rational]]:
    """Exact rational Marsden coefficients psi_{i,a} for x^a = sum_i psi_{i,a} B_i^p(x)."""
    nb = len(knots) - p - 1
    out: list[list[sp.Rational]] = []
    for a in range(p + 1):
        row = []
        binom_pa = sp.binomial(p, a)
        for i in range(nb):
            # Symmetric polynomial of degree a on knots[i+1 : i+p+1]
            window = knots[i + 1 : i + p + 1]
            # Coefficient of (-t)^a in prod (1 + window_m * s) -> elementary symmetric poly e_a
            poly = sp.Integer(1)
            s = sp.Symbol("_s")
            for w in window:
                poly = sp.expand(poly * (1 + w * s))
            e_a = sp.Poly(poly, s).coeff_monomial(s ** a) if a > 0 else sp.Integer(1)
            row.append(sp.Rational(e_a, binom_pa))
        out.append(row)
    return out


def bspline_1d_basis_sym(knots: list[sp.Rational], p: int, x: sp.Symbol, span: int) -> list[sp.Expr]:
    m = len(knots) - 1
    N = [sp.Integer(0)] * m
    N[p + span] = sp.Integer(1)
    for k in range(1, p + 1):
        nxt = [sp.Integer(0)] * (m - k)
        for i in range(m - k):
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            t1 = ((x - knots[i]) / d1) * N[i] if d1 != 0 else 0
            t2 = ((knots[i + k + 1] - x) / d2) * N[i + 1] if d2 != 0 else 0
            nxt[i] = sp.expand(t1 + t2)
        N = nxt
    return N


def two_scale_1d_sym(a: sp.Rational, b: sp.Rational, n_el_c: int, p: int) -> sp.Matrix:
    kc = open_uniform_knots_sym(a, b, n_el_c, p)
    kf = open_uniform_knots_sym(a, b, 2 * n_el_c, p)
    nc = len(kc) - p - 1
    nf = len(kf) - p - 1
    if p == 0:
        M = sp.zeros(nc, nf)
        for c in range(nc):
            M[c, 2 * c] = 1
            M[c, 2 * c + 1] = 1
        return M

    x = sp.Symbol("x")
    # Distinct interior collocation points per fine span to avoid knot-evaluation ambiguity
    col_pts = [a + (b - a) * sp.Rational(2 * r + 1, 2 * nf) for r in range(nf)]
    Bf = sp.zeros(nf, nf)
    Bc = sp.zeros(nf, nc)
    for r, gx in enumerate(col_pts):
        span_f = min(2 * n_el_c - 1, max(0, int(sp.floor((gx - a) / ((b - a) / (2 * n_el_c))))))
        span_c = span_f // 2
        bf_vals = bspline_1d_basis_sym(kf, p, x, span_f)
        bc_vals = bspline_1d_basis_sym(kc, p, x, span_c)
        for j in range(nf):
            Bf[r, j] = bf_vals[j].subs(x, gx)
        for i in range(nc):
            Bc[r, i] = bc_vals[i].subs(x, gx)
    return sp.simplify(Bc.T * Bf.T.inv())


def check_1d_commuting_extension() -> None:
    print("=== CHECK 1: Exact 1D p=2 AgFEM Closure vs. Root-Mismatch Non-Commutation ===")
    a, b, n_el, p = sp.Integer(0), sp.Integer(3), 3, 2
    D = trimmed_deriv_matrix_sym(a, b, n_el, p)
    x = sp.Symbol("x")
    k2 = open_uniform_knots_sym(a, b, n_el, p)
    k1 = open_uniform_knots_sym(a, b, n_el, p - 1)
    for span in range(n_el):
        b2 = bspline_1d_basis_sym(k2, p, x, span)
        b1 = bspline_1d_basis_sym(k1, p - 1, x, span)
        assert sp.simplify(sp.Matrix([sp.diff(e, x) for e in b2]) - D.T * sp.Matrix(b1)) == sp.zeros(len(b2), 1)

    P2_rows = marsden_monomial_coeffs_1d_sym(k2, p)
    P2 = sp.Matrix([[P2_rows[deg][i] for deg in range(p + 1)] for i in range(5)])
    P1_rows = marsden_monomial_coeffs_1d_sym(k1, p - 1)
    P1 = sp.Matrix([[P1_rows[deg][i] for deg in range(p)] for i in range(4)])

    m_u_k1 = [i for i, e in enumerate(bspline_1d_basis_sym(k2, p, x, 1)) if e != 0]
    m_p_k1 = [i for i, e in enumerate(bspline_1d_basis_sym(k1, p - 1, x, 1)) if e != 0]
    w_u = P2[m_u_k1, :].T.LUsolve(P2[4, :].T)
    w_p = P1[m_p_k1, :].T.LUsolve(P1[3, :].T)

    M_u_all, M_p_all = [0, 1, 2, 3], [0, 1, 2]
    E_u = sp.zeros(5, 4)
    for col, m in enumerate(M_u_all):
        E_u[m, col] = 1
    for col, m in enumerate(m_u_k1):
        E_u[4, m] = w_u[col]

    E_p = sp.zeros(4, 3)
    for col, m in enumerate(M_p_all):
        E_p[m, col] = 1
    for col, m in enumerate(m_p_k1):
        E_p[3, m] = w_p[col]

    D_m = sp.simplify((D * E_u)[M_p_all, :])
    assert sp.simplify(D * E_u - E_p * D_m) == sp.zeros(4, 4)

    # Deliberately mismatched root K0 for Q_3
    m_p_k0 = [i for i, e in enumerate(bspline_1d_basis_sym(k1, p - 1, x, 0)) if e != 0]
    w_p_k0 = P1[m_p_k0, :].T.LUsolve(P1[3, :].T)
    E_p_mis = sp.zeros(4, 3)
    for col, m in enumerate(M_p_all):
        E_p_mis[m, col] = 1
    for col, m in enumerate(m_p_k0):
        E_p_mis[3, m] = w_p_k0[col]
    assert sp.simplify(D * E_u - E_p_mis * D_m) != sp.zeros(4, 4)
    print("PASS: 1D AgFEM closure commutes exactly; mismatched roots fail commutation.\n")


def check_hierarchical_commutation_sym() -> None:
    print("=== CHECK 2: Hierarchical L=1 D-THB Two-Scale + Trimmed Derivative Commutation ===")
    a, b, n_el_c, p = sp.Integer(0), sp.Integer(2), 2, 2
    M_u = two_scale_1d_sym(a, b, n_el_c, p)
    M_p = two_scale_1d_sym(a, b, n_el_c, p - 1)
    D_c = trimmed_deriv_matrix_sym(a, b, n_el_c, p)
    D_f = trimmed_deriv_matrix_sym(a, b, 2 * n_el_c, p)
    assert sp.simplify(D_f * M_u.T - M_p.T * D_c) == sp.zeros(5, 4)

    kc2 = open_uniform_knots_sym(a, b, 2, 2)
    kf2 = open_uniform_knots_sym(a, b, 4, 2)
    kc1 = open_uniform_knots_sym(a, b, 2, 1)
    kf1 = open_uniform_knots_sym(a, b, 4, 1)
    su2_in_U1 = [j for j in range(6) if kf2[j] >= 1 and kf2[j + 3] <= 2]
    su1_in_U1 = [j for j in range(5) if kf1[j] >= 1 and kf1[j + 2] <= 2]
    act_c2 = [i for i in range(4) if not (kc2[i] >= 1 and kc2[i + 3] <= 2)]
    act_c1 = [i for i in range(3) if not (kc1[i] >= 1 and kc1[i + 2] <= 2)]

    Tu = M_u[act_c2, :] * sp.diag(*[0 if j in su2_in_U1 else 1 for j in range(6)])
    Tp = M_p[act_c1, :] * sp.diag(*[0 if j in su1_in_U1 else 1 for j in range(5)])
    E_thb_u = sp.Matrix.vstack(Tu, sp.eye(6)[su2_in_U1, :])
    E_thb_p = sp.Matrix.vstack(Tp, sp.eye(5)[su1_in_U1, :])

    target = D_f * E_thb_u.T
    D_thb = (E_thb_p * E_thb_p.T).LUsolve(E_thb_p * target)
    assert sp.simplify(E_thb_p.T * D_thb - target) == sp.zeros(*target.shape)

    x = sp.Symbol("x")
    uncut_u = {i for sp_i in [0, 1, 2] for i in range(E_thb_u.rows) if (E_thb_u * sp.Matrix(bspline_1d_basis_sym(kf2, 2, x, sp_i)))[i] != 0}
    uncut_p = {i for sp_i in [0, 1, 2] for i in range(E_thb_p.rows) if (E_thb_p * sp.Matrix(bspline_1d_basis_sym(kf1, 1, x, sp_i)))[i] != 0}
    masters_u = sorted(uncut_u)
    slaves_u = [i for i in range(E_thb_u.rows) if i not in uncut_u]
    masters_p = sorted(uncut_p)
    slaves_p = [i for i in range(E_thb_p.rows) if i not in uncut_p]
    assert slaves_u and slaves_p

    Pf2_rows = marsden_monomial_coeffs_1d_sym(kf2, 2)
    Pf2 = sp.Matrix([[Pf2_rows[deg][i] for deg in range(3)] for i in range(6)])
    P_thb_u = (E_thb_u * E_thb_u.T).LUsolve(E_thb_u * Pf2)

    Pf1_rows = marsden_monomial_coeffs_1d_sym(kf1, 1)
    Pf1 = sp.Matrix([[Pf1_rows[deg][i] for deg in range(2)] for i in range(5)])
    P_thb_p = (E_thb_p * E_thb_p.T).LUsolve(E_thb_p * Pf1)

    bu_k2 = E_thb_u * sp.Matrix(bspline_1d_basis_sym(kf2, 2, x, 2))
    bp_k2 = E_thb_p * sp.Matrix(bspline_1d_basis_sym(kf1, 1, x, 2))
    root_u = [i for i in masters_u if bu_k2[i] != 0]
    root_p = [i for i in masters_p if bp_k2[i] != 0]

    C_u = sp.zeros(E_thb_u.rows, len(masters_u))
    for col, m in enumerate(masters_u):
        C_u[m, col] = 1
    for s in slaves_u:
        w = P_thb_u[root_u, :].T.LUsolve(P_thb_u[s, :].T)
        for k_r, mr in enumerate(root_u):
            C_u[s, masters_u.index(mr)] = w[k_r]

    C_p = sp.zeros(E_thb_p.rows, len(masters_p))
    for col, m in enumerate(masters_p):
        C_p[m, col] = 1
    for s in slaves_p:
        w = P_thb_p[root_p, :].T.LUsolve(P_thb_p[s, :].T)
        for k_r, mr in enumerate(root_p):
            C_p[s, masters_p.index(mr)] = w[k_r]

    D_m_thb = sp.simplify((D_thb * C_u)[masters_p, :])
    assert sp.simplify(D_thb * C_u - C_p * D_m_thb) == sp.zeros(E_thb_p.rows, len(masters_u))
    print("PASS: Hierarchical L=1 D-THB exact lifting & commuting extension verified.\n")


def check_poiseuille_ghost_stiffening() -> None:
    print("=== CHECK 3: Exact Discrete-Spline Thin-Film Ghost-Stiffening & Nitsche Laws ===")
    y, t, h, dP, mu, L_ch, gamma_u, gamma_N, u_c, a, u_0, p_deg = sp.symbols(
        "y t h dP mu L_ch gamma_u gamma_N u_c a u_0 p_deg", positive=True
    )

    # 3A. Exact Poiseuille physical dissipation and flow rate on (0, t)
    u_ex = (dP / (2 * mu * L_ch)) * y * (t - y)
    D_ex = sp.simplify(mu * L_ch * sp.integrate(sp.diff(u_ex, y) ** 2, (y, 0, t)))
    Q_ex = sp.simplify(sp.integrate(u_ex, (y, 0, t)))
    assert sp.simplify(D_ex - dP ** 2 * t ** 3 / (12 * mu * L_ch)) == 0
    assert sp.simplify(Q_ex - dP * t ** 3 / (12 * mu * L_ch)) == 0

    # 3B. p=2 (q=1) straddling piecewise-linear hat across y = h:
    # u_hat(y) = u_c * (1 - 2*(h-y)/t) on [h-t/2, h], u_c * (1 - 2*(y-h)/t) on [h, h+t/2]
    u_L_p2 = u_c * (1 - 2 * (h - y) / t)
    u_R_p2 = u_c * (1 - 2 * (y - h) / t)
    D_phys_p2 = sp.simplify(
        mu * L_ch * (sp.integrate(sp.diff(u_L_p2, y) ** 2, (y, h - t / 2, h)) + sp.integrate(sp.diff(u_R_p2, y) ** 2, (y, h, h + t / 2)))
    )
    jump_1_p2 = sp.simplify(sp.diff(u_L_p2, y) - sp.diff(u_R_p2, y))  # +4*u_c/t
    g_u_p2 = sp.simplify(gamma_u * mu * h * L_ch * jump_1_p2 ** 2)
    ratio_p2 = sp.simplify(g_u_p2 / D_phys_p2)
    assert sp.simplify(ratio_p2 - 4 * gamma_u * h / t) == 0
    print("PASS p=2 straddling hat: g_u / D_phys =", ratio_p2)

    # 3C. p=3 (q=2) C^1 across y = h:
    # (i) Exact parabola u_para = A * (y - (h - t/2)) * ((h + t/2) - y) -> [[d^2 u / dy^2]] == 0
    u_para_L = (y - (h - t / 2)) * ((h + t / 2) - y)
    u_para_R = u_para_L
    jump_2_para = sp.simplify(sp.diff(u_para_L, y, 2) - sp.diff(u_para_R, y, 2))
    assert jump_2_para == 0
    print("PASS p=3 pure parabola: [[d^2 u / dy^2]] =", jump_2_para, "-> zero ghost stiffening.")

    # (ii) Odd cubic shear profile approximated by symmetric C^1 piecewise quadratic:
    # xi = 2*(y - h)/t in [-1, 1]; u_L = a * xi * (1 + xi), u_R = a * xi * (1 - xi)
    xi = 2 * (y - h) / t
    u_L_p3 = a * xi * (1 + xi)
    u_R_p3 = a * xi * (1 - xi)
    # Verify C^1 continuity at y = h (xi = 0) and zero boundary values at xi = +-1
    assert sp.simplify((u_L_p3 - u_R_p3).subs(y, h)) == 0
    assert sp.simplify((sp.diff(u_L_p3, y) - sp.diff(u_R_p3, y)).subs(y, h)) == 0
    assert sp.simplify(u_L_p3.subs(y, h - t / 2)) == 0 and sp.simplify(u_R_p3.subs(y, h + t / 2)) == 0
    D_phys_p3 = sp.simplify(
        mu * L_ch * (sp.integrate(sp.diff(u_L_p3, y) ** 2, (y, h - t / 2, h)) + sp.integrate(sp.diff(u_R_p3, y) ** 2, (y, h, h + t / 2)))
    )
    jump_2_p3 = sp.simplify(sp.diff(u_L_p3, y, 2) - sp.diff(u_R_p3, y, 2))
    g_u_p3 = sp.simplify(gamma_u * mu * (h ** 3) * L_ch * jump_2_p3 ** 2)
    ratio_p3 = sp.simplify(g_u_p3 / D_phys_p3)
    assert sp.simplify(ratio_p3 - 192 * gamma_u * (h / t) ** 3) == 0
    print("PASS p=3 C^1 piecewise-quadratic cubic shear: g_u / D_phys =", ratio_p3)

    # 3D. Fixed-1/h Nitsche coercivity breakdown on normal mode u = (0, y - h) in S_{p,p-1} x S_{p-1,p} (all p>=1):
    u_lin = y - h
    a_nit_1h = sp.simplify(
        mu * L_ch * sp.integrate(sp.diff(u_lin, y) ** 2, (y, h - t / 2, h + t / 2))
        - 2 * mu * L_ch * (u_lin.subs(y, h + t / 2) * 1 - u_lin.subs(y, h - t / 2) * 1)
        + (gamma_N * mu * (p_deg + 1) ** 2 / h) * L_ch * (u_lin.subs(y, h + t / 2) ** 2 + u_lin.subs(y, h - t / 2) ** 2)
    )
    crit_ratio = sp.solve(a_nit_1h, t)[0] / h
    assert sp.simplify(crit_ratio - 2 / (gamma_N * (p_deg + 1) ** 2)) == 0
    print("PASS Fixed-1/h Nitsche coercivity zero-crossing: t/h =", crit_ratio)

    # 3E. Rigid-slip plug runaway under fixed-1/h Nitsche: minimize E_plug(u0) = 1/2*(2*pen*L_ch*u0^2) - (dP*t*u0)
    pen_1h = gamma_N * mu * (p_deg + 1) ** 2 / h
    u0_opt = sp.solve(sp.diff(pen_1h * L_ch * u_0 ** 2 - dP * t * u_0, u_0), u_0)[0]
    Q_plug = sp.simplify(u0_opt * t)
    plug_ratio = sp.simplify(Q_plug / Q_ex)
    assert sp.simplify(plug_ratio - 6 * h / (gamma_N * (p_deg + 1) ** 2 * t)) == 0
    print("PASS Fixed-1/h Nitsche rigid-slip plug runaway: Q_plug / Q_ex =", plug_ratio, "\n")


def check_2d_p1_and_notch() -> None:
    print("=== CHECK 4: 2D p=1 Corner-Cell Commutation Repair & Block-Diagonal Impossibility ===")
    a, b, n_el = sp.Integer(0), sp.Integer(2), 2
    Dx_1d = trimmed_deriv_matrix_sym(a, b, n_el, 1)
    Dy_1d = trimmed_deriv_matrix_sym(a, b, n_el, 1)

    Dx_2d = sp.zeros(4, 6)
    for iy in range(2):
        for qx in range(2):
            for vx in range(3):
                Dx_2d[qx + 2 * iy, vx + 3 * iy] = Dx_1d[qx, vx]
    Dy_2d = sp.zeros(4, 6)
    for ix in range(2):
        for qy in range(2):
            for vy in range(3):
                Dy_2d[ix + 2 * qy, ix + 2 * vy] = Dy_1d[qy, vy]
    D_div = sp.Matrix.vstack(Dx_2d.T, Dy_2d.T).T

    # Roots: (0,0)=0, (1,0)=1, (0,1)=2. Slave: (1,1)=3.
    M_u = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
    S_u = [5, 11]
    M_q, S_q = [0, 1, 2], [3]

    D_MM = D_div[M_q, M_u]
    D_MS = D_div[M_q, S_u]
    D_SM = D_div[S_q, M_u]
    D_SS = D_div[S_q, S_u]
    assert D_MS == sp.zeros(3, 2)

    # Naive AgFEM: V_x slave 5 from left row, V_y slave 11 from bottom col, Q slave 3 from left (Q2)
    E_u0 = sp.zeros(2, 10)
    E_u0[0, 3], E_u0[0, 4] = -1, 2
    E_u0[1, 6], E_u0[1, 8] = -1, 2
    E_p = sp.Matrix([[0, 0, 1]])
    C_p = sp.Matrix.vstack(sp.eye(3), E_p)

    R_comm = sp.simplify(E_p * D_MM - D_SM - D_SS * E_u0)
    assert R_comm != sp.zeros(1, 10)  # Naive AgFEM fails commutation!

    # Defect-corrected commuting extension: E_u = E_u0 + D_SS^+ R_comm
    D_SS_pinv = D_SS.T * (D_SS * D_SS.T).inv()
    E_u = sp.simplify(E_u0 + D_SS_pinv * R_comm)
    C_u = sp.zeros(12, 10)
    for col, m in enumerate(M_u):
        C_u[m, col] = 1
    for r, s in enumerate(S_u):
        C_u[s, :] = E_u[r, :]
    assert sp.simplify(D_div * C_u - C_p * D_MM) == sp.zeros(4, 10)

    # Block-diagonal impossibility on 3x3 single-cell notch at top-middle (1, 2):
    # Roots: all 8 cells except (1,2). S_q = [(1,2)].
    # V_x DOFs on (1,2) have x-index 1 or 2 -> both touch root (0,2) or (2,2), so S_x = empty!
    # V_y DOF at top face (ix=1, iy=3) has support only (1,2) -> S_y = [(1,3)].
    # Slit 2D p=1 commuting block check:
    Dx_3 = trimmed_deriv_matrix_sym(sp.Integer(0), sp.Integer(3), 3, 1)  # 3 x 4
    assert len(S_u) == 2 and D_SS.rank() == 1
    # Explicit 3x3 notch check:
    Dx_3_2d = sp.zeros(9, 12)
    for iy in range(3):
        for qx in range(3):
            for vx in range(4):
                Dx_3_2d[qx + 3 * iy, vx + 4 * iy] = Dx_3[qx, vx]
    # Roots are all cells except cell (1,2) -> q_idx = 1 + 3*2 = 7
    S_x_notch = []
    for iy in range(3):
        for ix in range(4):
            # Support cells in x: {ix-1, ix} intersect {0,1,2}
            supp_cells = [(cx, iy) for cx in (ix - 1, ix) if 0 <= cx < 3]
            if supp_cells == [(1, 2)]:
                S_x_notch.append(ix + 4 * iy)
    assert S_x_notch == []  # Zero x-slaves => Dx_SS is 1x0 (rank 0 < |S_q|=1)!
    print("PASS: 2D p=1 exact defect-corrected commutation + 3x3 notch block-diagonal impossibility.\n")


def check_2d_p2_lshape_commutation() -> None:
    print("=== CHECK 5: 2D p=2 L-Shaped Cut Stencil Exact Q-Arithmetic Commutation ===")
    # 3x3 grid on [0,3]^2, p=2: V_x = S_{2,1} (5x4=20), V_y = S_{1,2} (4x5=20), Q = S_{1,1} (4x4=16)
    # Cut corner cell (2, 2) slaved; remaining 8 cells in L-shape are roots!
    # Wait: let's cut TWO cells: (2, 2) and (2, 1) as slaves, leaving 7 cells {(0,0),(1,0),(2,0),(0,1),(1,1),(0,2),(1,2)} as roots!
    # Actually cut (2,2) and (1,2) and (2,1) -> non-rectangular staircase root set!
    a, b, n_el, p = sp.Integer(0), sp.Integer(3), 3, 2
    Dx_1d = trimmed_deriv_matrix_sym(a, b, n_el, p)  # 4 x 5 (d/dx S_2 -> S_1)
    Dy_1d = trimmed_deriv_matrix_sym(a, b, n_el, p)  # 4 x 5 (d/dy S_2 -> S_1)

    D_div = sp.zeros(16, 40)
    for qy in range(4):
        for qx in range(4):
            q_id = qx + 4 * qy
            for vx in range(5):
                D_div[q_id, vx + 5 * qy] = Dx_1d[qx, vx]
            for vy in range(5):
                D_div[q_id, 20 + qx + 4 * vy] = Dy_1d[qy, vy]

    roots = {(i, j) for i in range(3) for j in range(3)} - {(2, 2), (2, 1), (1, 2)}
    kx2 = open_uniform_knots_sym(a, b, n_el, 2)
    ky1 = open_uniform_knots_sym(a, b, n_el, 1)

    def supp_cells_1d(knots, deg, idx):
        # Cell c has [c, c+1]; B_idx^deg nonzero iff knots[idx] < c+1 and knots[idx+deg+1] > c
        return [c for c in range(n_el) if knots[idx] < c + 1 and knots[idx + deg + 1] > c]

    M_u, S_u = [], []
    for iy in range(4):
        cy = supp_cells_1d(ky1, 1, iy)
        for ix in range(5):
            cx = supp_cells_1d(kx2, 2, ix)
            if any((x_c, y_c) in roots for x_c in cx for y_c in cy):
                M_u.append(ix + 5 * iy)
            else:
                S_u.append(ix + 5 * iy)
    for iy in range(5):
        cy = supp_cells_1d(kx2, 2, iy)
        for ix in range(4):
            cx = supp_cells_1d(ky1, 1, ix)
            if any((x_c, y_c) in roots for x_c in cx for y_c in cy):
                M_u.append(20 + ix + 4 * iy)
            else:
                S_u.append(20 + ix + 4 * iy)

    M_q, S_q = [], []
    for iy in range(4):
        cy = supp_cells_1d(ky1, 1, iy)
        for ix in range(4):
            cx = supp_cells_1d(ky1, 1, ix)
            if any((x_c, y_c) in roots for x_c in cx for y_c in cy):
                M_q.append(ix + 4 * iy)
            else:
                S_q.append(ix + 4 * iy)

    D_MM = D_div[M_q, M_u]
    D_MS = D_div[M_q, S_u]
    D_SM = D_div[S_q, M_u]
    D_SS = D_div[S_q, S_u]
    assert D_MS == sp.zeros(len(M_q), len(S_u))
    assert D_SS.rank() == len(S_q)

    # Exact polynomial reproduction from root (1, 1) via Marsden coefficients
    px2 = marsden_monomial_coeffs_1d_sym(kx2, 2)
    py1 = marsden_monomial_coeffs_1d_sym(ky1, 1)
    P_vx = sp.zeros(20, 6)
    P_vy = sp.zeros(20, 6)
    P_q = sp.zeros(16, 4)
    for iy in range(4):
        for ix in range(5):
            for ax in range(3):
                for ay in range(2):
                    P_vx[ix + 5 * iy, ax + 3 * ay] = px2[ax][ix] * py1[ay][iy]
    for iy in range(5):
        for ix in range(4):
            for ax in range(2):
                for ay in range(3):
                    P_vy[ix + 4 * iy, ax + 2 * ay] = py1[ax][ix] * px2[ay][iy]
    for iy in range(4):
        for ix in range(4):
            for ax in range(2):
                for ay in range(2):
                    P_q[ix + 4 * iy, ax + 2 * ay] = py1[ax][ix] * py1[ay][iy]

    # Root (1, 1) local masters
    r_vx = [ix + 5 * iy for iy in supp_cells_1d(ky1, 1, 1) if True for ix in range(5)]
    # Exact DOFs nonzero on cell (1,1):
    r_vx = [ix + 5 * iy for iy in range(4) for ix in range(5) if (1 in supp_cells_1d(kx2, 2, ix) and 1 in supp_cells_1d(ky1, 1, iy))]
    r_vy = [ix + 4 * iy for iy in range(5) for ix in range(4) if (1 in supp_cells_1d(ky1, 1, ix) and 1 in supp_cells_1d(kx2, 2, iy))]
    r_q = [ix + 4 * iy for iy in range(4) for ix in range(4) if (1 in supp_cells_1d(ky1, 1, ix) and 1 in supp_cells_1d(ky1, 1, iy))]

    E_u0 = sp.zeros(len(S_u), len(M_u))
    for r_idx, s in enumerate(S_u):
        if s < 20:
            w = P_vx[r_vx, :].T.LUsolve(P_vx[s, :].T)
            for c_idx, mr in enumerate(r_vx):
                E_u0[r_idx, M_u.index(mr)] = w[c_idx]
        else:
            w = P_vy[r_vy, :].T.LUsolve(P_vy[s - 20, :].T)
            for c_idx, mr in enumerate(r_vy):
                E_u0[r_idx, M_u.index(20 + mr)] = w[c_idx]

    E_p = sp.zeros(len(S_q), len(M_q))
    for r_idx, s in enumerate(S_q):
        w = P_q[r_q, :].T.LUsolve(P_q[s, :].T)
        for c_idx, mr in enumerate(r_q):
            E_p[r_idx, M_q.index(mr)] = w[c_idx]

    R_comm = sp.simplify(E_p * D_MM - D_SM - D_SS * E_u0)
    E_u = sp.simplify(E_u0 + D_SS.T * (D_SS * D_SS.T).inv() * R_comm)
    C_u = sp.zeros(40, len(M_u))
    for col, m in enumerate(M_u):
        C_u[m, col] = 1
    for r_idx, s in enumerate(S_u):
        C_u[s, :] = E_u[r_idx, :]
    C_p = sp.zeros(16, len(M_q))
    for col, m in enumerate(M_q):
        C_p[m, col] = 1
    for r_idx, s in enumerate(S_q):
        C_p[s, :] = E_p[r_idx, :]

    assert sp.simplify(D_div * C_u - C_p * D_MM) == sp.zeros(16, len(M_u))
    # Verify exact polynomial reproduction on full space after defect repair
    P_u_full = sp.Matrix.diag(P_vx, P_vy)
    P_u_M = P_u_full[M_u, :]
    assert sp.simplify(C_u * P_u_M - P_u_full) == sp.zeros(40, 12)
    print(f"PASS: 2D p=2 L-shape (|S_q|={len(S_q)}, |S_u|={len(S_u)}) exact Q-commutation & polynomial reproduction!\n")


def check_cut_cell_bassi_rebay_defect() -> None:
    print("=== CHECK 6: Cut-Cell Bassi-Rebay Lifting Defect vs. Centroid-Consistent Repair ===")
    eps, h = sp.symbols("eps h", positive=True)
    # Cell K = [0, h]^2, physical piece v = [0, h] x [0, eps*h], linear shear u = (y - eps*h, 0)
    # Cell-averaged RT0 x-component on cut cell v: u_0 = -eps*h/2; uncut upper neighbor [0,h]x[h,2h]? No, neighbor below:
    # Cut-cell Bassi-Rebay lifting defect on physical piece v=[0,h]x[0,eps*h] inside K=[0,h]^2:
    # Linear shear u = (y - eps*h, 0):
    #   On K_- = [0,h]x[-h,0]: center y = -h/2 -> u_- = (-1/2 - eps)*h
    #   On K   = [0,h]x[0,h]:  piecewise average on v=[0,h]x[0,eps*h] -> u_0 = -eps*h/2
    #   Dirichlet boundary y = eps*h: g_x = 0.
    u_minus = (-sp.Rational(1, 2) - eps) * h
    u_zero = (-eps / 2) * h
    # Bottom face y=0: v1=K (u_zero), v2=K_- (u_minus), n_e=(0,-1), [[u]] = u_zero - u_minus
    # Top wall Gamma_D y=eps*h: n=(0,+1), u_zero - g_x = u_zero - 0
    int_R_xy = -sp.Rational(1, 2) * h * (u_zero - u_minus) * (-1) - h * (u_zero - 0) * 1
    R_xy_K = sp.simplify(int_R_xy / (h ** 2))
    R_xy_v = sp.simplify(int_R_xy / (eps * h ** 2))
    assert sp.simplify(R_xy_K - (1 + 3 * eps) / 4) == 0
    assert sp.simplify(R_xy_v - (1 + 3 * eps) / (4 * eps)) == 0
    print(f"Verified Bassi-Rebay defect: R_xy^(|K|) = {R_xy_K}, R_xy^(|v|) = {R_xy_v} (diverges as 1/eps).")

    # Centroid-consistent weighted least-squares fit on physical centroids:
    # y_minus = -h/2, y_0 = eps*h/2, y_D = eps*h
    y_m, y_0, y_D = -h / 2, eps * h / 2, eps * h
    g_x = sp.Integer(0)
    slope_from_minus = sp.simplify((u_minus - u_zero) / (y_m - y_0))
    slope_from_D = sp.simplify((g_x - u_zero) / (y_D - y_0))
    assert slope_from_minus == 1 and slope_from_D == 1
    print("PASS: Centroid-consistent gradient fit recovers exact du_x/dy = 1 identically for all eps in (0, 1].\n")


if __name__ == "__main__":
    check_1d_commuting_extension()
    check_hierarchical_commutation_sym()
    check_poiseuille_ghost_stiffening()
    check_2d_p1_and_notch()
    check_2d_p2_lshape_commutation()
    check_cut_cell_bassi_rebay_defect()
    print("ALL 6 SYMPY CHECKS PASSED.")
