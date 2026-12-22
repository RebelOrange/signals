import os
import unittest

import matplotlib.pyplot as plt
import numpy as np

from core.vitis.ap_fixed_new import ap_fixed
from core.dsp.algorithms.canceller_algorithms.providers.RLS_new_new import RLS, RLSNewNewConfig, RLSNewNewProvider, rls_qmn

FIG_DIR_ENV = ""


def _show_or_save(fig, name):
    """Show the figure interactively, or save it as <name>.png when RLS_TEST_FIG_DIR is set."""
    fig_dir = os.environ.get(FIG_DIR_ENV)
    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=120)
    else:
        plt.show()
    plt.close(fig)


def _compare_panel(ax, x, y_float, y_fixed, ylabel):
    ax.plot(x, y_float, label="float")
    ax.plot(x, y_fixed, "--", label="ap_fixed")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)


def _per_iter_max_abs(arr):
    arr = np.asarray(arr)
    return np.max(np.abs(arr.reshape(-1, arr.shape[-1])), axis=0)


class RLSReciprocalNoWrapTest(unittest.TestCase):
    def test_reciprocal_does_not_wrap_at_mu_type(self):
        """1/(mu + denom) must be computed at full precision, not wrapped into mu's type."""
        mu_t = ap_fixed(18, 2, mode='AP_RND_CONV')
        r_t = ap_fixed(40, 24, mode='AP_RND_CONV')
        mu = ap_fixed(0.99).typedef(mu_t)
        for denom in [0.5, 3.0, 1000.0, 5000.0]:
            r = ap_fixed(1 / (mu + denom)).typedef(r_t)
            expected = 1 / (0.99 + denom)
            self.assertAlmostEqual(float(r.to_numpy()), expected, delta=max(1e-4, expected * 1e-3))

        denoms = np.logspace(-1, np.log10(5000.0), 80)
        r_fx = np.array([float(ap_fixed(1 / (mu + float(d))).typedef(r_t).to_numpy()) for d in denoms])
        r_fl = 1 / (0.99 + denoms)
        fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
        _compare_panel(ax0, denoms, r_fl, r_fx, "r = 1/(mu + denom)")
        ax0.set_xscale("log")
        ax1.loglog(denoms, np.abs(r_fx - r_fl), label="|ap_fixed - float|")
        ax1.set_xlabel("denom = U^H pi")
        ax1.set_ylabel("abs error")
        ax1.grid(True, alpha=0.3)
        fig.suptitle("Reciprocal step: ap_fixed (r_t) vs float")
        fig.tight_layout()
        _show_or_save(fig, "rls_reciprocal_fixed_vs_float")


class RLSNewNewProviderTest(unittest.TestCase):
    def test_fixed_path_tracks_float_path(self):
        rng = np.random.default_rng(0)
        L = 40
        X = (rng.normal(size=(2, L)) + 1j * rng.normal(size=(2, L))) * 2000
        d = (rng.normal(size=L) + 1j * rng.normal(size=L)) * 2000
        p = RLSNewNewProvider(RLSNewNewConfig(mu=0.99, order=2))

        e_f, y_f, W_f = p.run(X / 2 ** 15, d / 2 ** 15, precision='float')
        e_x, y_x, W_x = p.run(X, d, precision='ap_fixed')

        W_x = np.asarray(W_x)
        self.assertTrue(np.all(np.isfinite(e_f)))
        self.assertTrue(np.all(np.isfinite(np.asarray(e_x))))
        self.assertGreater(np.max(np.abs(W_x)), 1e-3)
        self.assertLess(abs(np.max(np.abs(W_x)) - np.max(np.abs(W_f))), 0.5 * np.max(np.abs(W_f)))

        n = np.arange(L)
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(10, 7))
        _compare_panel(axes[0, 0], n, np.abs(e_f), np.abs(e_x), "|e|")
        _compare_panel(axes[0, 1], n, np.abs(y_f), np.abs(y_x), "|y|")
        _compare_panel(axes[1, 0], n, np.real(W_f[0]), np.real(W_x[0]), "Re W[0]")
        _compare_panel(axes[1, 1], n, np.imag(W_f[0]), np.imag(W_x[0]), "Im W[0]")
        axes[1, 0].set_xlabel("iteration")
        axes[1, 1].set_xlabel("iteration")
        fig.suptitle("RLS provider: float vs ap_fixed")
        fig.tight_layout()
        _show_or_save(fig, "rls_provider_fixed_vs_float")


def _wiener_solution(X, d, order, lam):
    """Exponentially weighted Wiener solution R^-1 p from the same data, with the RLS initial regularization."""
    N, L = X.shape
    M = N * order
    U_all = np.zeros((L, M), dtype=np.complex128)
    buf = np.zeros((N, order), dtype=np.complex128)
    for i in range(L):
        buf[:, 1:] = buf[:, :-1]
        buf[:, 0] = X[:, i]
        U_all[i] = buf.flatten(order='F')
    reg = 0.01 * np.mean(np.abs(X) ** 2)
    R = np.zeros((M, M), dtype=np.complex128)
    p = np.zeros(M, dtype=np.complex128)
    for n in range(L):
        w = lam ** (L - 1 - n)
        R += w * np.outer(U_all[n], np.conj(U_all[n]))
        p += w * U_all[n] * np.conj(d[n])
    return np.linalg.solve(R + reg * lam ** L * np.eye(M), p)


def _declared_grid_ok(x, frac_bits, int_bits):
    """True if every real/imag part sits on the 2**-frac_bits grid and inside the signed int_bits range."""
    x = np.asarray(x)
    parts = np.concatenate([np.real(x).ravel(), np.imag(x).ravel()])
    on_grid = np.all(parts * 2.0 ** frac_bits == np.round(parts * 2.0 ** frac_bits))
    in_range = np.all(np.abs(parts) < 2.0 ** (int_bits - 1))
    return bool(on_grid and in_range)


class RLSWienerAccuracyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.order = 2
        self.lam = 0.99
        self.L = 400
        N = 2
        M = N * self.order
        self.X = rng.normal(size=(N, self.L)) + 1j * rng.normal(size=(N, self.L))
        h = rng.normal(size=M) + 1j * rng.normal(size=M)
        U_all = np.zeros((self.L, M), dtype=np.complex128)
        buf = np.zeros((N, self.order), dtype=np.complex128)
        for i in range(self.L):
            buf[:, 1:] = buf[:, :-1]
            buf[:, 0] = self.X[:, i]
            U_all[i] = buf.flatten(order='F')
        self.d = U_all @ np.conj(h) + 0.01 * (rng.normal(size=self.L) + 1j * rng.normal(size=self.L))
        self.w_wiener = _wiener_solution(self.X, self.d, self.order, self.lam)
        self.Qmn = rls_qmn()
        proc = RLS(mu=self.lam, order=self.order, Qmn=self.Qmn)
        _, _, W_float, _ = proc.run(self.X, self.d)
        _, _, W_fx, _ = proc.run_ap_fixed(self.X * 2 ** 12, self.d * 2 ** 12)
        self.W_float = W_float
        self.W_fixed = np.asarray(W_fx)

    def _plot_weights_vs_wiener(self, name):
        n = np.arange(self.L)
        err_fl = np.linalg.norm(self.W_float - self.w_wiener[:, None], axis=0) / np.linalg.norm(self.w_wiener)
        err_fx = np.linalg.norm(self.W_fixed - self.w_wiener[:, None], axis=0) / np.linalg.norm(self.w_wiener)
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.5))
        ax0.plot(self.w_wiener.real, self.w_wiener.imag, "ko", mfc="none", ms=10, label="Wiener")
        ax0.plot(self.W_float[:, -1].real, self.W_float[:, -1].imag, "bx", ms=8, label="float")
        ax0.plot(self.W_fixed[:, -1].real, self.W_fixed[:, -1].imag, "r+", ms=10, label="ap_fixed")
        for t, w in enumerate(self.w_wiener):
            ax0.annotate(f"w{t}", (w.real, w.imag), textcoords="offset points", xytext=(6, 6), fontsize=8)
        ax0.set_xlabel("Re(w)")
        ax0.set_ylabel("Im(w)")
        ax0.set_title("final tap weights")
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=8)
        ax1.semilogy(n, err_fl, label="float")
        ax1.semilogy(n, err_fx, "--", label="ap_fixed")
        ax1.set_xlabel("iteration")
        ax1.set_ylabel("||w_n - w_Wiener|| / ||w_Wiener||")
        ax1.set_title("convergence to Wiener solution")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)
        fig.tight_layout()
        _show_or_save(fig, name)

    def test_float_weights_match_wiener_solution(self):
        rel_err = np.linalg.norm(self.W_float[:, -1] - self.w_wiener) / np.linalg.norm(self.w_wiener)
        self.assertLess(rel_err, 1e-9)
        self._plot_weights_vs_wiener("rls_wiener_float_vs_fixed_float_test")

    def test_fixed_weights_track_wiener_solution(self):
        w_fx = self.W_fixed[:, -1]
        rel_err = np.linalg.norm(w_fx - self.w_wiener) / np.linalg.norm(self.w_wiener)
        self.assertLess(rel_err, 0.02)
        self._plot_weights_vs_wiener("rls_wiener_float_vs_fixed_fixed_test")


class RLSBitDepthTest(unittest.TestCase):
    def _run_both(self, L):
        rng = np.random.default_rng(1)
        X = (rng.normal(size=(2, L)) + 1j * rng.normal(size=(2, L))) * 2000
        d = (rng.normal(size=L) + 1j * rng.normal(size=L)) * 2000
        proc = RLS(mu=0.99, order=2, Qmn=rls_qmn())
        fixed = proc.run_ap_fixed(X, d)
        floating = proc.run(X / 2 ** 15, d / 2 ** 15)
        return fixed, floating, proc.Qmn

    def _plot_fixed_vs_float(self, L, fixed, floating):
        e_x, y_x, W_x, (P_x, pi_x, k_x, r_x) = fixed
        e_f, y_f, W_f, (P_f, pi_f, k_f, r_f) = floating
        n = np.arange(L)
        panels = [
            (np.real(W_f[0]), np.real(W_x[0]), "Re W[0]"),
            (_per_iter_max_abs(W_f), _per_iter_max_abs(W_x), "max |W|"),
            (_per_iter_max_abs(P_f), _per_iter_max_abs(P_x), "max |P|"),
            (_per_iter_max_abs(pi_f), _per_iter_max_abs(pi_x), "max |pi|"),
            (_per_iter_max_abs(k_f), _per_iter_max_abs(k_x), "max |k|"),
            (_per_iter_max_abs(r_f), _per_iter_max_abs(r_x), "|r|"),
            (_per_iter_max_abs(e_f), _per_iter_max_abs(e_x), "|e|"),
            (_per_iter_max_abs(y_f), _per_iter_max_abs(y_x), "|y|"),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        for ax, (y_float, y_fixed, ylabel) in zip(axes.ravel(), panels):
            _compare_panel(ax, n, y_float, y_fixed, ylabel)
        for ax in axes[1]:
            ax.set_xlabel("iteration")
        fig.suptitle(f"RLS state parameters, float vs ap_fixed (L={L})")
        fig.tight_layout()
        _show_or_save(fig, f"rls_bit_depth_fixed_vs_float_L{L}")

    def test_state_snapshots_stay_on_declared_precision(self):
        for L in (8, 300):
            fixed, floating, Qmn = self._run_both(L)
            e, y, W_out, (P_mat, pi_mat, k_mat, r_mat) = fixed
            checks = {
                'W': (W_out, Qmn.weights),
                'P': (P_mat, Qmn.P),
                'pi': (pi_mat, Qmn.pi),
                'k': (k_mat, Qmn.k),
                'r': (r_mat, Qmn.r),
                'e': (e, Qmn.e),
                'y': (y, Qmn.e),
            }
            for name, (arr, (int_bits, frac_bits)) in checks.items():
                for i in range(np.shape(arr)[-1]):
                    snap = arr[..., i] if np.ndim(arr) > 1 else arr[i:i + 1]
                    self.assertTrue(
                        _declared_grid_ok(snap, frac_bits, int_bits),
                        msg=f"{name} at iteration {i} of L={L} exceeds declared Q{int_bits}.{frac_bits}")
            self._plot_fixed_vs_float(L, fixed, floating)


if __name__ == '__main__':
    unittest.main()
