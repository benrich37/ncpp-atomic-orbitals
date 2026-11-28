"""Self-consistent pseudo-atom solver for norm-conserving UPF pseudopotentials (SG15 / ONCVPSP).

Non-relativistic radial Kohn-Sham equation, spin-unpolarized, spherical, with the file's potentials:
    [-1/2 d2/dr2 + l(l+1)/(2r^2) + V_loc + V_H + V_xc] u + sum_ij |b_i> D_ij <b_j| u = e u
u = r R(r), b_i = r beta_i (PP_BETA), D in Ha (PP_DIJ/2), V_loc in Ha (PP_LOCAL/2).
V_xc = PBE from libxc (gga_x_pbe + gga_c_pbe), radial GGA form
    v = vrho - (1/r^2) d/dr (r^2 * 2 vsigma rho')
Discretization: uniform grid r_k = k h (the file's linear mesh), unknowns at k = 1..M, 8th-order central
finite differences, u(0) = 0, ghost points by parity u(-r) = (-1)^(l+1) u(r), hard wall beyond r_M.
Hartree: 8th-order FD Poisson for U = r V_H, U(0) = 0, U(R) = Q(R).
Short grids are extended at the same spacing with V_loc = -Z/r (Ha) and b = 0.
Eigenstates: sparse shift-invert during the SCF; dense diagonalization for the final ghost check.
Energies are in Ha unless a name says _ry.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
import pylibxc
from .upf import check_supported

D2 = np.array([-205. / 72, 8. / 5, -1. / 5, 8. / 315, -1. / 560])   # 8th-order 2nd derivative
D1 = np.array([0., 4. / 5, -1. / 5, 4. / 105, -1. / 280])           # 8th-order 1st derivative
RHO_MIN = 1e-10    # below this density (bohr^-3) v_xc is set to 0 (GGA tail noise; contributes < 1e-12 Ha)


def second_derivative_matrix(M, h, parity):
    """d2/dr2 on unknowns at r_k, k = 1..M (index i = k-1); u(0) = 0; u(-r_m) = parity*u(r_m); u = 0 beyond r_M."""
    rows, cols, vals = [], [], []
    for i in range(M):
        k = i + 1
        for j in range(-4, 5):
            c = D2[abs(j)]
            kk = k + j
            if kk == 0 or kk > M:
                continue
            if kk < 0:
                rows.append(i); cols.append(-kk - 1); vals.append(parity * c)
            else:
                rows.append(i); cols.append(kk - 1); vals.append(c)
    return sp.csr_matrix((vals, (rows, cols)), shape=(M, M)) / h ** 2


def first_derivative(f, f0, h, parity):
    """d/dr of f at r_k (k = 1..M) given f0 = f(0) and f(-r) = parity*f(r); f taken as 0 beyond r_M."""
    M = len(f)
    ext = np.zeros(M + 1 + 8)
    # ext index: e = k + 4 for k = -4..M+4
    ext[4] = f0
    ext[5:5 + M] = f
    for m in range(1, 5):
        ext[4 - m] = parity * (f[m - 1] if m - 1 < M else 0.)
    d = np.zeros(M)
    for j in range(1, 5):
        d += D1[j] * (ext[5 + j:5 + j + M] - ext[5 - j:5 - j + M])
    return d / h


class PseudoAtom:
    def __init__(self, upf, rext=40.0, refine=1, states=None):
        """states: list of dicts (index, l, label, occ, e_ry) as in UPF.chi; default upf.chi.
        e_ry only places the shift-invert shift and orders states within an l.
        refine > 1: discretization test only; potentials, projectors and the start density are
        interpolated (cubic spline) onto a grid refine times finer."""
        check_supported(upf)
        self.upf = upf
        self.refine = refine
        hf = float(upf.r[1] - upf.r[0])
        h = hf / refine
        self.h = h
        nfile = (upf.mesh - 1) * refine + 1    # points k = 0..nfile-1 cover the file grid
        nk = max(nfile, int(round(rext / h)) + 1)
        self.nfile = nfile
        self.M = nk - 1                        # unknowns k = 1..M
        self.r = h * np.arange(1, self.M + 1)
        Z = upf.z
        self.Z = Z
        if refine == 1:
            onfile = lambda f: f[1:nfile]
        else:
            from scipy.interpolate import CubicSpline
            rr = h * np.arange(1, nfile)
            onfile = lambda f: CubicSpline(upf.r, f)(rr)
        self._onfile = onfile
        vloc = np.empty(self.M)
        vloc[:nfile - 1] = 0.5 * onfile(upf.vloc_ry)
        vloc[nfile - 1:] = -Z / self.r[nfile - 1:]
        self.vloc = vloc
        # projectors per l
        self.lmax = upf.lmax
        self.proj = {}
        for l in range(self.lmax + 1):
            idx = [i for i, (lb, _) in enumerate(upf.beta) if lb == l]
            if not idx:
                continue
            B = np.zeros((self.M, len(idx)))
            for c, i in enumerate(idx):
                B[:nfile - 1, c] = onfile(upf.beta[i][1])
            D = 0.5 * upf.dij_ry[np.ix_(idx, idx)]
            nz = np.nonzero(np.any(B != 0, axis=1))[0]
            S = int(nz[-1]) + 1 if nz.size else 0
            self.proj[l] = (B[:S], D, S)
        # states from PP_CHI attributes; within each l, ordered by pseudo_energy
        self.states = []
        for c in (upf.chi if states is None else states):
            self.states.append(dict(index=c['index'], l=c['l'], label=c['label'], occ=c['occ'],
                                    target=0.5 * c['e_ry']))
        self.by_l = {}
        for s in self.states:
            self.by_l.setdefault(s['l'], []).append(s)
        for l in self.by_l:
            self.by_l[l].sort(key=lambda s: s['target'])
            for n, s in enumerate(self.by_l[l]):
                s['nodes'] = n                   # n-th eigenstate of this l (0 = lowest)
        self._T = {}
        self.Tpoisson = second_derivative_matrix(self.M, h, -1.0).tocsc()
        self.Tpoisson_lu = spla.splu(self.Tpoisson)
        self.fx = pylibxc.LibXCFunctional('gga_x_pbe', 'unpolarized')
        self.fc = pylibxc.LibXCFunctional('gga_c_pbe', 'unpolarized')

    # ---------- potentials ----------
    def hartree(self, n):
        """V_H from radial density n(r) = 4 pi r^2 rho (integrates to the charge)."""
        h, M = self.h, self.M
        Q = float(np.sum(n) * h)
        rhs = -n / self.r
        # boundary U(r) = Q for r > r_M enters the last four rows
        b = rhs.copy()
        for i in range(M - 4, M):
            k = i + 1
            for j in range(1, 5):
                if k + j > M:
                    b[i] -= D2[j] * Q / h ** 2
        U = self.Tpoisson_lu.solve(b)
        return U / self.r

    def density_rho(self, n):
        rho = n / (4 * np.pi * self.r ** 2)
        # rho(0) by even-polynomial extrapolation through the first 4 points
        r2 = self.r[:4] ** 2
        A = np.vander(r2, 4, increasing=True)
        rho0 = float(np.linalg.solve(A, rho[:4])[0])
        return rho, rho0

    def xc(self, n):
        rho, rho0 = self.density_rho(n)
        rho = np.where(rho > 0, rho, 0.)
        drho = first_derivative(rho, rho0, self.h, +1.0)
        mask = rho > RHO_MIN
        sigma = drho ** 2
        vrho = np.zeros(self.M); vsig = np.zeros(self.M); zk = np.zeros(self.M)
        inp = {'rho': rho[mask], 'sigma': sigma[mask]}
        for f in (self.fx, self.fc):
            o = f.compute(inp, do_exc=True, do_vxc=True)
            vrho[mask] += o['vrho'][:, 0]
            vsig[mask] += o['vsigma'][:, 0]
            zk[mask] += o['zk'][:, 0]
        g = 2 * vsig * drho
        dg = first_derivative(g, 0.0, self.h, -1.0)
        v = vrho - (dg + 2 * g / self.r)
        v[~mask] = 0.
        exc = float(np.sum(zk * n) * self.h)
        return v, exc

    # ---------- Hamiltonian ----------
    def T(self, l):
        if l not in self._T:
            self._T[l] = -0.5 * second_derivative_matrix(self.M, self.h, (-1.0) ** (l + 1))
        return self._T[l]

    def hamiltonian(self, l, veff):
        H = self.T(l) + sp.diags(l * (l + 1) / (2 * self.r ** 2) + veff)
        if l in self.proj:
            B, D, S = self.proj[l]
            Hnl = sp.csr_matrix((B @ D @ B.T) * self.h)
            Hnl.resize((self.M, self.M))                  # zero-pad beyond the projector support
            H = H + Hnl
        return H.tocsc()

    def solve_l(self, l, veff, nstates, sigma):
        H = self.hamiltonian(l, veff)
        k = nstates + 1
        w, v = spla.eigsh(H, k=k, sigma=sigma, which='LM', tol=1e-13, maxiter=5000)
        o = np.argsort(w)
        w, v = w[o], v[:, o]
        v = v / np.sqrt(self.h)                       # sum u^2 h = 1
        return w, v

    def lowest_dense(self, l, veff, nlow=4):
        H = self.hamiltonian(l, veff).toarray()
        return la.eigh(H, eigvals_only=True, subset_by_index=[0, nlow - 1], driver='evr')

    # ---------- SCF ----------
    def initial_density(self):
        n = np.zeros(self.M)
        n[:self.nfile - 1] = self._onfile(self.upf.rho_atom)
        n = np.where(n > 0, n, 0.)
        return n * (self.Z / (np.sum(n) * self.h))

    def output_density(self, n_in):
        vH = self.hartree(n_in)
        vxc, exc = self.xc(n_in)
        veff = self.vloc + vH + vxc
        n_out = np.zeros(self.M)
        eig = {}
        orb = {}
        for l, sts in self.by_l.items():
            sigma = sts[0]['target'] - 0.5
            w, v = self.solve_l(l, veff, len(sts), sigma)
            for s in sts:
                e = w[s['nodes']]
                u = v[:, s['nodes']]
                eig[s['index']] = e
                orb[s['index']] = u
                n_out += s['occ'] * u * u
        return n_out, eig, orb, veff, vH, vxc, exc

    def scf(self, tol_n=1e-10, tol_e=1e-11, maxit=300, alpha=0.5, nhist=8, log=None):
        n_in = self.initial_density()
        hist_n, hist_r = [], []
        e_old = None
        for it in range(1, maxit + 1):
            n_out, eig, orb, veff, vH, vxc, exc = self.output_density(n_in)
            R = n_out - n_in
            res = float(np.sum(np.abs(R)) * self.h)
            de = max(abs(eig[i] - e_old[i]) for i in eig) if e_old else np.inf
            if log:
                log('  it %3d  |dn|=%.3e  max|de|=%.3e' % (it, res, de))
            e_old = eig
            if res < tol_n and de < tol_e:
                break
            hist_n.append(n_in.copy()); hist_r.append(R.copy())
            hist_n, hist_r = hist_n[-nhist:], hist_r[-nhist:]
            m = len(hist_r)
            if m == 1:
                n_new = n_in + alpha * R
            else:
                A = np.array([[np.dot(a, b) for b in hist_r] for a in hist_r])
                A += 1e-14 * np.trace(A) / m * np.eye(m)
                Aa = np.zeros((m + 1, m + 1)); Aa[:m, :m] = A; Aa[m, :m] = 1; Aa[:m, m] = 1
                rhs = np.zeros(m + 1); rhs[m] = 1
                c = np.linalg.solve(Aa, rhs)[:m]
                n_opt = sum(ci * ni for ci, ni in zip(c, hist_n))
                r_opt = sum(ci * ri for ci, ri in zip(c, hist_r))
                n_new = n_opt + alpha * r_opt
            n_in = np.where(n_new > 0, n_new, 0.)
        else:
            raise RuntimeError('SCF not converged: |dn|=%.3e max|de|=%.3e' % (res, de))
        # final quantities from the converged output
        self.n = n_out
        self.eig = eig
        self.orb = orb
        self.veff = veff
        self.iterations = it
        self.res = res
        # total energy E = sum f e - E_H - int vxc n + E_xc  (input density = output at convergence)
        sum_fe = sum(s['occ'] * eig[s['index']] for s in self.states)
        eH = 0.5 * float(np.sum(vH * n_in) * self.h)
        exc_int = float(np.sum(vxc * n_in) * self.h)
        self.etot = sum_fe - eH - exc_int + exc
        return self

    def ghost_check(self, nlow=4):
        """Dense lowest eigenvalues for l = 0..lmax+1 (lmax = max of header l_max and CHI l)."""
        lmx = max([self.lmax] + list(self.by_l)) + 1
        out = {}
        for l in range(lmx + 1):
            out[l] = self.lowest_dense(l, self.veff, nlow)
        return out
