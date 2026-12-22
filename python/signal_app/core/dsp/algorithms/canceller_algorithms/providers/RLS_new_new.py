from dataclasses import dataclass, field

import numpy as np

from core.vitis.ap_fixed_new import ap_fixed, ap_complex
from core.dsp.algorithms.canceller_algorithms.providers.registry import register_provider


def H(A):
    if isinstance(A, ap_complex):
        return A.conj().T
    return np.conj(A.T)


@dataclass
class rls_qmn:
    int16: tuple = (2, 16)
    weights: tuple = (6, 26)
    P: tuple = (16, 24)
    mu: tuple = (2, 16)
    e: tuple = (4, 20)
    k: tuple = (P[0], P[1])
    pi: tuple = (P[0], P[1])
    r: tuple = (P[1], P[0])


@dataclass
class RLS:
    """A multichannel spatial-temporal RLS algorithm
    X: Auxilary channels
    d: Desired Channel
    mu: forgetting factor
    order: FIR filter order
    Qmn: Vitis ap_fixed/ap_complex word and integer lengths per signal"""
    mu: float = 0.01
    order: int = 3
    eps: float = np.finfo(float).eps
    Qmn: rls_qmn = field(default_factory=rls_qmn)

    def run_ap_fixed(self, X_in: np.ndarray, d_in: np.ndarray):

        fir_order = self.order

        ### ap_fixed typing ###
        int16_t = ap_fixed(self.Qmn.int16[0] + self.Qmn.int16[1], self.Qmn.int16[0], mode="AP_RND_CONV", overflow="AP_SAT")
        sc16_t = ap_complex(template=int16_t)

        # weight vector bits
        w_frac_bits = self.Qmn.weights[1]; w_int_bits = self.Qmn.weights[0]
        weight_t = ap_fixed(w_frac_bits + w_int_bits, w_int_bits, mode="AP_RND_CONV")
        weight_cplx = ap_complex(template=weight_t)

        # P inverse covariance matrix
        P_frac_bits = self.Qmn.P[1]; P_int_bits = self.Qmn.P[0]
        P_mat_t = ap_fixed(P_frac_bits + P_int_bits, P_int_bits, mode="AP_RND_CONV")
        P_mat_cplx = ap_complex(template=P_mat_t)

        # forgetting factor mu
        mu_frac_bits = self.Qmn.mu[1]; mu_int_bits = self.Qmn.mu[0]
        mu_t = ap_fixed(mu_frac_bits + mu_int_bits, mu_int_bits, mode="AP_RND_CONV")
        mu = ap_fixed(self.mu).typedef(mu_t)

        # error
        e_frac_bits = self.Qmn.e[1]; e_int_bits = self.Qmn.e[0]
        error_t = ap_fixed(e_frac_bits + e_int_bits, e_int_bits, mode="AP_RND_CONV")
        error_cplx = ap_complex(template=error_t)

        # intermediate terms
        r_frac_bits = self.Qmn.r[1]; r_int_bits = self.Qmn.r[0]
        r_t = ap_fixed(r_frac_bits + r_int_bits, r_int_bits, mode="AP_RND_CONV")
        pi_frac_bits = self.Qmn.pi[1]; pi_int_bits = self.Qmn.pi[0]
        pi_t = ap_fixed(pi_frac_bits + pi_int_bits, pi_int_bits, mode="AP_RND_CONV")
        pi_cplx = ap_complex(template=pi_t)
        k_frac_bits = self.Qmn.k[1]; k_int_bits = self.Qmn.k[0]
        k_t = ap_fixed(k_frac_bits + k_int_bits, k_int_bits, mode="AP_RND_CONV")
        k_cplx = ap_complex(template=k_t)

        # normalize input
        X = ap_complex(X_in / 2 ** 15).typedef(sc16_t)
        d = ap_complex(d_in / 2 ** 15).typedef(sc16_t)

        # input dimensions of X
        N, L = np.shape(X)
        M = N * fir_order

        # initialize matrices
        e = ap_complex(np.zeros(L, dtype=np.complex128)).typedef(error_cplx)
        y = ap_complex(np.zeros(L, dtype=np.complex128)).typedef(error_cplx)

        W = ap_complex(np.zeros((M, 1), dtype=np.complex128)).typedef(weight_cplx)
        W_out = ap_complex(np.zeros((M, L), dtype=np.complex128)).typedef(weight_cplx)

        buffer = ap_complex(np.zeros((N, fir_order), dtype=np.complex128)).typedef(sc16_t)
        U = ap_complex(np.zeros((M, 1), dtype=np.complex128)).typedef(sc16_t)

        # Estimate input signal variance/power across all channels and snapshots
        sigma_x2 = np.mean(np.abs(X.to_complex()) ** 2)

        # Scale reg_param proportional to input power (c = 0.01 for moderate/high SNR)
        c = 0.01
        reg_param = c * sigma_x2 if sigma_x2 > 0 else 0.01

        P = ap_complex(np.zeros((M, M), dtype=np.complex128)).typedef(P_mat_cplx)
        P[:, :] = ap_complex((1 / reg_param) * np.eye(M, dtype=np.complex128)).typedef(P_mat_cplx)

        P_mat = np.zeros((M, M, L), dtype=np.complex128)
        pi_mat = np.zeros((M, 1, L), dtype=np.complex128)
        k_mat = np.zeros((M, 1, L), dtype=np.complex128)
        r_mat = np.zeros((1, L), dtype=np.complex128)

        # For loop
        for i in range(0, L):
            P_mat[:, :, i] = P.to_complex()
            # fifo buffer
            buffer[:, 1:] = buffer[:, :-1]
            buffer[:, 0] = X[:, i]

            # vectorize buffer
            U = buffer.flatten(order="F").reshape(-1, 1)

            # 1. pi = P U, typed as pi_t
            pi = ap_complex(P @ U).typedef(pi_cplx)  # Shape: (M, 1)
            pi_mat[:, :, i] = pi.to_complex()

            # 2. r = 1 / (mu + U^H pi)
            # The denominator stays at full precision (no wrap into mu's type), and only the
            # final reciprocal is quantized into r_t.
            denom = (H(U) @ pi)[0][0].real
            r = ap_fixed(1 / (mu + denom)).typedef(r_t)
            r_mat[:, i] = r.to_numpy()

            # 3. Kalman gain k = pi * r
            k = ap_complex(pi * r).typedef(k_cplx)  # Shape: (M, 1)
            k_mat[:, :, i] = k.to_complex()

            # 4. Filter output and a priori estimation error
            y[i] = (H(W) @ U)[0][0]  # Complex scalar
            e[i] = d[i] - y[i]  # Complex scalar

            # 5. Weight vector update
            W = ap_complex(W + k * np.conj(e[i])).typedef(weight_cplx)

            # 6. Inverse covariance matrix update (Woodbury identity), Hermitian averaged
            guts_tmp = P - k @ H(pi)
            guts = (guts_tmp + H(guts_tmp)) / 2
            P = ap_complex(1 / mu * guts).typedef(P_mat_cplx)

            # 7. Record current updated weights
            W_out[:, i] = W.squeeze()

        return e.to_complex(), y.to_complex(), W_out.to_complex(), (P_mat, pi_mat, k_mat, r_mat)

    def run(self, X: np.ndarray, d: np.ndarray):
        mu = self.mu
        fir_order = self.order

        # input dimensions of X
        N, L = np.shape(X)
        M = N * fir_order

        # initialize matrices
        e = np.zeros(L, dtype=np.complex128)
        y = np.zeros(L, dtype=np.complex128)

        W = np.zeros((M, 1), dtype=np.complex128)
        W_out = np.zeros((M, L), dtype=np.complex128)

        buffer = np.zeros((N, fir_order), dtype=np.complex128)
        U = np.zeros((M, 1), dtype=np.complex128)

        # Estimate input signal variance/power across all channels and snapshots
        sigma_x2 = np.mean(np.abs(X) ** 2)

        # Scale reg_param proportional to input power (c = 0.01 for moderate/high SNR)
        c = 0.01
        reg_param = c * sigma_x2 if sigma_x2 > 0 else 0.01

        P = np.zeros((M, M), dtype=np.complex128)
        P[:, :] = (1 / reg_param) * np.eye(M, dtype=np.complex128)

        P_mat = np.zeros((M, M, L), dtype=np.complex128)
        pi_mat = np.zeros((M, 1, L), dtype=np.complex128)
        k_mat = np.zeros((M, 1, L), dtype=np.complex128)
        r_mat = np.zeros((1, L), dtype=np.complex128)

        for i in range(0, L):
            P_mat[:, :, i] = P
            # fifo buffer
            buffer[:, 1:] = buffer[:, :-1]
            buffer[:, 0] = X[:, i]

            # vectorize buffer
            U = buffer.flatten(order="F").reshape(-1, 1)

            pi = P @ U  # Shape: (M, 1)
            pi_mat[:, :, i] = pi
            r = 1 / (mu + (H(U) @ pi).item().real)  # Complex scalar
            r_mat[:, i] = r
            k = pi * r  # Shape: (M, 1)
            k_mat[:, :, i] = k

            # 4. Filter output and a priori estimation error
            y[i] = (H(W) @ U).item()  # Complex scalar
            e[i] = d[i] - y[i]  # Complex scalar

            # 5. Weight vector update
            W += k * np.conj(e[i])

            # 6. Inverse covariance matrix update (Woodbury identity), Hermitian averaged
            guts_tmp = P - k @ H(pi)
            guts = (guts_tmp + H(guts_tmp)) / 2
            P = guts / mu

            # 7. Record current updated weights
            W_out[:, i] = W.squeeze()

        return e, y, W_out, (P_mat, pi_mat, k_mat, r_mat)


@dataclass
class RLSNewNewConfig:
    mu: float = 0.9
    order: int = 3
    eps: float = 2 ** (-32)
    Qmn: rls_qmn = field(default_factory=rls_qmn)


@register_provider(RLSNewNewConfig)
class RLSNewNewProvider:
    def __init__(self, config: RLSNewNewConfig):
        self._config = config

    def run(self, X: np.ndarray, d: np.ndarray, mu: float = 0.99, order: int = 3, precision: str = "float"):
        proc = RLS(mu=self._config.mu, order=self._config.order, eps=self._config.eps, Qmn=self._config.Qmn)
        if precision == "float":
            e, y, W_out, _ = proc.run(X=X, d=d)
        elif precision == "ap_fixed":
            e, y, W_out, _ = proc.run_ap_fixed(X_in=X, d_in=d)
        else:
            raise ValueError(f"Unsupported precision: {precision}")
        return e, y, W_out
