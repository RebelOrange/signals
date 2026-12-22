from typing import Optional

import numpy as np
from dataclasses import dataclass
from core.vitis.pyap_fixed import ap_fixed, ap_complex

from core.dsp.algorithms.canceller_algorithms.providers.registry import register_provider

def H(A):
    if isinstance(A, ap_complex):
        return np.conj(A.to_complex().T)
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
    """A multichannel spatial-temporal NLMS algorithm
    X: Auxilary channels
    d: Desired Channel
    mu: learning rate
    order: FIR filter order"""
    mu: float = 0.01
    order: int = 3
    eps: float = np.finfo(float).eps
    Qmn: rls_qmn = rls_qmn()

    def run_ap_fixed(self, X_in: np.ndarray, d_in: np.ndarray):

        mu = self.mu
        fir_order = self.order
        eps = self.eps

        ### ap_fixed typing ###
        int16_t = ap_fixed(self.Qmn.int16[0]+self.Qmn.int16[1],self.Qmn.int16[0], mode="AP_RND_CONV", overflow="AP_SAT")
        sc16_t = ap_complex(template=int16_t)

        # weight vector bits
        w_frac_bits = self.Qmn.weights[1]; w_int_bits = self.Qmn.weights[0]
        weight_t = ap_fixed(w_frac_bits+w_int_bits,w_int_bits, mode="AP_RND_CONV")
        weight_cplx = ap_complex(template=weight_t)

        # P inverse covariance matrix
        P_frac_bits = self.Qmn.P[1]; P_int_bits = self.Qmn.P[0]
        P_mat_t = ap_fixed(P_frac_bits+P_int_bits,P_int_bits, mode="AP_RND_CONV")
        P_mat_cplx = ap_complex(template=P_mat_t)

        # forgetting factor mu
        mu_frac_bits = self.Qmn.mu[1]; mu_int_bits = self.Qmn.mu[0]
        mu_t = ap_fixed(mu_frac_bits+mu_int_bits, mu_int_bits, mode="AP_RND_CONV")
        mu = ap_fixed(mu).typedef(mu_t)

        # error
        e_frac_bits = self.Qmn.e[1]; e_int_bits = self.Qmn.e[0]
        error_t = ap_fixed(e_frac_bits+e_int_bits, e_int_bits, mode="AP_RND_CONV")
        error_cplx = ap_complex(template=error_t)

        # intermediate terms
        r_frac_bits = self.Qmn.r[1]; r_int_bits = self.Qmn.r[0]
        r_t = ap_fixed(r_frac_bits+r_int_bits, r_int_bits, mode="AP_RND_CONV")
        r_cplx = ap_complex(template=r_t)
        pi_frac_bits = self.Qmn.pi[1]; pi_int_bits = self.Qmn.pi[0]
        pi_t = ap_fixed(pi_frac_bits+pi_int_bits, pi_int_bits, mode="AP_RND_CONV")
        pi_cplx = ap_complex(template=pi_t)
        k_frac_bits = self.Qmn.k[1]; k_int_bits = self.Qmn.k[0]
        k_t = ap_fixed(k_frac_bits+k_int_bits, k_int_bits, mode="AP_RND_CONV")
        k_cplx = ap_complex(template=k_t)


        # normalize input
        X = ap_complex(X_in).typedef(sc16_t)
        d = ap_complex(d_in).typedef(sc16_t)

        # input dimensions of X
        N, L = np.shape(X)
        M = N*fir_order


        # initialize matrices
        e = ap_complex(np.zeros(L, dtype=np.complex128)).typedef(error_cplx)
        y = ap_complex(np.zeros(L,dtype=np.complex128)).typedef(error_cplx)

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
        P[:,:] = ap_complex((1/reg_param) * np.eye(M, dtype=np.complex128)).typedef(P_mat_cplx)

        P_mat = np.zeros((M,M,L), dtype=np.complex128)
        pi_mat = np.zeros((M,1,L), dtype=np.complex128)
        k_mat = np.zeros((M,1, L), dtype=np.complex128)
        r_mat = np.zeros((1, L), dtype=np.complex128)

        H_TYPE = "herm_avg"

        ########## float debug #########
        e_tmp = np.zeros(L, dtype=np.complex128)
        y_tmp = np.zeros(L, dtype=np.complex128)

        W_tmp = np.zeros((M, 1), dtype=np.complex128)

        buffer_tmp = np.zeros((N, fir_order), dtype=np.complex128)
        U_tmp = np.zeros((M, 1), dtype=np.complex128)

        # Estimate input signal variance/power across all channels and snapshots
        sigma_x2 = np.mean(np.abs(X_in) ** 2)

        # Scale reg_param proportional to input power (c = 0.01 for moderate/high SNR)
        c = 0.01
        reg_param = c * sigma_x2 if sigma_x2 > 0 else 0.01

        P_tmp = np.zeros((M, M), dtype=np.complex128)
        P_tmp[:, :] = (1 / reg_param) * np.eye(M, dtype=np.complex128)

        # For loop
        for i in range(0,L):
            P_mat[:,:,i] = P.to_complex()
            # fifo buffer
            buffer[:, 1:] = buffer[:, :-1]
            buffer[:, 0] = X[:, i]

            # vectorize buffer
            U = buffer.flatten(order="F").reshape(-1,1)

            pi = ap_complex(P @ U).typedef(pi_cplx)  # Shape: (M, 1)
            pi_mat[:,:,i] = pi.to_complex()
            denom = (H(U) @ pi)[0][0]
            r = ap_fixed(1/(mu + (H(U) @ pi)[0][0])).typedef(r_t)
            r_mat[:,i] = r.to_float()
            k = ap_complex(pi * r).typedef(k_cplx)  # Shape: (M, 1)
            k_mat[:,:,i] = k.to_complex()

            # 4. Filter output and a priori estimation error
            y[i] = ap_complex((H(W) @ U)[0][0]).typedef(error_cplx)  # Complex scalar
            e[i] = ap_complex(d[i] - y[i]).typedef(error_cplx) # Complex scalar

            # 5. Weight vector update
            W = ap_complex(W + k * np.conj(e[i])).typedef(weight_cplx)

            P_new = k@H(pi)

            # 6. Inverse covariance matrix update (Woodbury identity)
            #guts = tri(1/mu * (P - kpi^H)
            match H_TYPE:
                case "tri":
                # python lower triangular
                    guts_l = np.tril(P-k@H(pi))
                    idx = np.diag_indices_from(guts_l)
                    guts_u = np.conj(np.transpose(guts_l))
                    guts_u[idx] = 0
                    guts = guts_l + guts_u
                case "herm_avg":
                # python Hermitian averaging (real diagonal)
                    guts_tmp = P-k@H(pi)
                    guts = (guts_tmp + H(guts_tmp))/2

            P = ap_complex(1/mu * guts).typedef(P_mat_cplx)

            # 7. Record current updated weights
            W_out[:, i] = W.squeeze()

            ####### Float DEBUGGING ###########
            # fifo buffer
            buffer_tmp[:, 1:] = buffer_tmp[:, :-1]
            buffer_tmp[:, 0] = X_in[:, i]

            # vectorize buffer
            U_tmp = buffer_tmp.flatten(order="F").reshape(-1,1)

            pi_tmp = P_tmp @ U_tmp  # Shape: (M, 1)
            denom_tmp = self.mu + (H(U) @ pi_tmp)[0][0]
            r_tmp = 1/(denom_tmp)  # Complex scalar
            k_tmp = pi_tmp * r_tmp  # Shape: (M, 1)

            # 4. Filter output and a priori estimation error
            y_tmp[i] = (H(W_tmp) @ U_tmp)[0][0]  # Complex scalar
            e_tmp[i] = d_in[i] - y_tmp[i]  # Complex scalar

            P_new_tmp = k_tmp@H(pi_tmp)
            guts_tmp_tmp = P_tmp - k_tmp @ H(pi_tmp)
            guts_tmp_flt = (guts_tmp_tmp + H(guts_tmp_tmp)) / 2
            P_tmp = guts_tmp_flt / self.mu

            # 5. Weight vector update
            W_tmp += k_tmp * np.conj(e_tmp[i])
            # deltas
            delta_U = U.to_complex() - U_tmp
            delta_pi = pi.to_complex() - pi_tmp
            delta_r = r.to_float() - r_tmp
            delta_k = k.to_complex() - k_tmp
            delta_y = y.to_complex()[i] - y_tmp[i]
            delta_e = e.to_complex()[i] - e_tmp[i]
            delta_P = P.to_complex() - P_tmp
            delta_P_new = P_new.to_complex() - P_new_tmp
            delta_guts_tmp = guts_tmp.to_complex() - guts_tmp_tmp
            delta_guts = guts.to_complex() - guts_tmp_flt
            delta_W = W.to_complex() - W_tmp

        return e.to_complex(), y.to_complex(), W_out.to_complex(), (P_mat, pi_mat, k_mat, r_mat)

    def run(self, X: np.ndarray, d: np.ndarray):
        mu = self.mu
        fir_order = self.order
        eps = self.eps

        # input dimensions of X
        N, L = np.shape(X)
        M = N*fir_order

        # initialize matrices
        e = np.zeros(L, dtype=np.complex128)
        y = np.zeros(L,dtype=np.complex128)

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
        P[:,:] = (1/reg_param) * np.eye(M, dtype=np.complex128)

        P_mat = np.zeros((M,M,L), dtype=np.complex128)
        pi_mat = np.zeros((M,1,L), dtype=np.complex128)
        k_mat = np.zeros((M,1, L), dtype=np.complex128)
        r_mat = np.zeros((1, L), dtype=np.complex128)

        H_TYPE = "herm_avg"

        # For loop
        for i in range(0,L):
            P_mat[:,:,i] = P
            # fifo buffer
            buffer[:, 1:] = buffer[:, :-1]
            buffer[:, 0] = X[:, i]

            # vectorize buffer
            U = buffer.flatten(order="F").reshape(-1,1)

            pi = P @ U  # Shape: (M, 1)
            pi_mat[:,:,i] = pi
            r = 1/(mu + (H(U) @ pi).item().real)  # Complex scalar
            r_mat[:,i] = r
            k = pi * r  # Shape: (M, 1)
            k_mat[:,:,i] = k

            # 4. Filter output and a priori estimation error
            y[i] = (H(W) @ U).item()  # Complex scalar
            e[i] = d[i] - y[i]  # Complex scalar

            # 5. Weight vector update
            W += k * np.conj(e[i])

            # 6. Inverse covariance matrix update (Woodbury identity)
            # python lower triangular
            match H_TYPE:
                case "tri":
                    # python lower triangular
                    guts_l = np.tril(P - k @ H(pi))
                    idx = np.diag_indices_from(guts_l)
                    guts_u = np.conj(np.transpose(guts_l))
                    guts_u[idx] = 0
                    guts = guts_l + guts_u
                case "herm_avg":
                    # python Hermitian averaging (real diagonal)
                    guts_tmp = P - k @ H(pi)
                    guts = (guts_tmp + H(guts_tmp)) / 2
            P = guts / mu

            # 7. Record current updated weights
            W_out[:, i] = W.squeeze()

        return e, y, W_out, (P_mat, pi_mat, k_mat, r_mat)


@dataclass
class RLSConfig:
    mu: float = 0.9
    order: int = 3
    eps: float = 2**(-32)

@register_provider(RLSConfig)
class RLSProvider:
    def __init__(self, config: RLSConfig):
        self._config = config

    def run(self, X: np.ndarray, d: np.ndarray, mu: float = 0.99, order: int = 3, precision: str = "float"):
        proc = RLS(mu=self._config.mu, order=self._config.order, eps=self._config.eps)
        if precision == "float":
            e, y, W_out = proc.run(X=X, d=d, mu=self._config.mu, fir_order=self._config.order)
        elif precision == "ap_fixed":
            e, y, W = proc.run_ap_fixed(X_in=X, d_in=d)
        return e, y, W_out

@dataclass
class rls_debug:
    pos_def: np.ndarray
    del_W: np.ndarray
    herm_sym: np.ndarray
    eig_spread: np.ndarray
    pi_max: np.ndarray
    k_pow: np.ndarray

def is_pos_definite(A):
    if not np.allclose(A, A.T.conj()):
        return False

    # Attempt Cholesky decomposition
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False

def get_rls_debug(W, P_mat, pi_mat, k_mat)->rls_debug:
    # debugging values
    del_W = np.min(np.diff(W, axis=1), axis=0)

    # positive definiteness
    pos_def_flag = np.zeros((1,N))
    for i  in range(N):
        A = P_mat[:,:,i]
        pos_def_flag[:,i] = 1 if is_pos_definite(A) else 0
    print(f"size of pos def: {np.shape(pos_def_flag)}")
    pos_def_flag = pos_def_flag.squeeze()

    # need to fix this, it always evaluates to 0, symmetry is checked in posiitive definiteness
    hermitian_sym = np.max(np.abs(P_mat - P_mat), axis=(0, 1))

    eig_spread = []
    for i in range(N):
        V, D = np.linalg.eig(P_mat[:, :, i])
        eig_spread.append(np.max(V) / np.min(V))

    pi_max = np.max(pi_mat, axis=(0, 1))
    for i in range(N):
        k_pow = np.abs(k_mat[:, :, i])

    ret:rls_debug = rls_debug(pos_def=pos_def_flag, del_W=del_W, herm_sym=hermitian_sym, eig_spread=eig_spread, pi_max=pi_max, k_pow=k_pow)

    return ret

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import sys
    # AP fixed types from vitis
    int16_t_zero = ap_fixed(16, 16, mode="AP_RND_ZERO", overflow="AP_SAT")
    int16_t_conv = ap_fixed(16, 16, mode="AP_RND_CONV", overflow="AP_SAT")

    # random data
    N = 1024
    x = (50.0 * (np.random.normal(size=N) + 1j * np.random.normal(size=N)))[np.newaxis, :]
    x_shift = 3 * np.exp(1j * 0.55 * np.pi) * x + 100*np.random.normal(size=N) + 1j * np.random.normal(size=N)
    x_shift_2 = 6 * np.exp(1j * -0.75 * np.pi) * x +100*np.random.normal(size=N) + 1j * np.random.normal(size=N)
    scale_factor = 2**16
    x = np.round(x)
    x_shift = np.round(x_shift)
    x_shift_2 = np.round(x_shift_2)
    X = np.vstack((x_shift, x_shift_2))
    X_scale = X / scale_factor
    R = X_scale @ X_scale.conj().T / N
    np.linalg.matrix_rank(R)
    print(f"R:")
    print(R)
    print(f"rank: {np.linalg.matrix_rank(R)}")
    print(f"Condition number: {np.linalg.cond(R)}")
    print(np.shape(x))
    print(np.shape(X))
    D, V = np.linalg.eig(R)
    idx = np.argsort(D)[::-1]
    D = D[idx]
    D_inv, V_inv = np.linalg.eig(np.linalg.inv(R))
    D_inv = D_inv[idx]

    fig, ax_in = plt.subplots(2,2)
    ax_in[0,0].plot(20*np.log10(np.abs(np.real(X_scale[0,:]))),"b-")
    ax_in[0,0].plot(20*np.log10(np.abs(np.imag(X_scale[0,:]))),"r-")
    ax_in[0,0].plot(20*np.log10(1/2**16*np.ones_like(x[0, :])), "r--")
    ax_in[0,1].stem(10*np.log10(D), "o")
    ax_in[0,1].set_title("R Eigs")
    ax_in[1,1].stem(10*np.log10(D_inv), "o")
    ax_in[1,1].set_title("P Eigs")


    mu = 0.99999
    qmn_config = rls_qmn(
        int16=(2, 16),
        weights=(64, 64),
        P=(64,64),
        e=(64,64),
        mu=(64,64)
    )
    rls = RLS(mu=mu, order=1, Qmn=qmn_config)

    #e, y, W, P = rls.run_ap_fixed(X_in=X, d_in=x[0, :])
    #e = e*2**15
    e, y, W, (P_mat, pi_mat, k_mat, denom_mat) = rls.run(X=X_scale, d=x[0, :]/scale_factor)
    e = e*scale_factor
    d_flt = get_rls_debug(W, P_mat, pi_mat, k_mat)

    RUN_FX = 1
    if RUN_FX:
        e_fx, y_fx, W_fx, (P_mat_fx, pi_mat_fx, k_mat_fx, denom_mat_fx) = rls.run_ap_fixed(X_in=X_scale, d_in=x[0, :]/scale_factor)
        e_fx = e_fx*scale_factor
        d_fx = get_rls_debug(W_fx, P_mat_fx, pi_mat_fx, k_mat_fx)
    else:
        e_fx = e
        d_fx = d_flt
        W_fx = W
        denom_mat_fx = denom_mat

    fig_size = (10, 12)
    fig_debug, ax_debug = plt.subplots(4,2, constrained_layout=True, figsize=fig_size)
    ax_debug[0,0].plot(d_flt.pos_def)
    ax_debug[0,0].plot(d_fx.pos_def)
    #ax_debug[0,0].set_ylim(-10, 1)
    ax_debug[0,0].set_title("positive definitness")
    ax_debug[1,0].plot(d_flt.herm_sym,"b-")
    ax_debug[1,0].plot(d_fx.herm_sym,"r-")
    ax_debug[1,0].set_title("hermitian_sym: (near zero)")
    ax_debug[0,1].plot(d_flt.eig_spread,"b-")
    ax_debug[0, 1].plot(d_fx.eig_spread, "r-")
    ax_debug[0,1].set_title("eigen value spread (matrix condition number)")
    ax_debug[1,1].plot(d_flt.del_W, "b-")
    ax_debug[1,1].plot(d_fx.del_W, "r-")
    ax_debug[1,1].set_title("Weight stalling")
    ax_debug[2,0].plot(d_flt.pi_max, "b-")
    ax_debug[2,0].plot(d_fx.pi_max, "r-")
    ax_debug[2,0].set_title("Max PI value")
    ax_debug[2,1].plot(d_flt.k_pow, "b-")
    ax_debug[2,1].plot(d_fx.k_pow,"r-")
    ax_debug[2,1].set_title("k power")
    ax_debug[3,0].plot(denom_mat.squeeze(), "b-")
    ax_debug[3,0].plot(denom_mat_fx.squeeze(), "r-")
    ax_debug[3,0].plot(mu*np.ones_like(denom_mat.squeeze()),"r--")
    ax_debug[3,0].set_ylim(-0.1, np.round(3*mu))
    ax_debug[3,0].set_title("denominator value")

    ax_debug[3,1].plot(denom_mat.squeeze()-mu)
    ax_debug[3,1].plot(denom_mat_fx.squeeze()-mu)
    ax_debug[3,1].set_ylim(-0.1, 0.1)
    ax_debug[3,1].set_title("denominator delta")
    for axe in ax_debug.flatten():
        axe.grid(True)
        #axe.autoscale(enable=True, axis='both', tight=True)
    #plt.tight_layout()
    print(f"Minimum denominator value and delta: {np.min(denom_mat)}; {np.min(denom_mat.squeeze()-mu)}")
    print(f"Minimum denominator value and delta: {np.min(denom_mat_fx)}; {np.min(denom_mat_fx.squeeze()-mu)}")



    print(f"error mean: {np.mean(np.real(e))} (real), {np.mean(np.imag(e))} (imag)")
    print(f"error mean: {np.mean(np.real(e_fx))} (real), {np.mean(np.imag(e_fx))} (imag)")

    fig, ax = plt.subplots(2, 1, constrained_layout=True, figsize=fig_size)
    ax[0].plot(np.real(x[0,:]),"b-")
    ax[0].plot(np.imag(x[0,:]),"b--")
    ax[0].set_title("Input")
    ax[1].plot(np.real(e_fx),"r-")
    ax[1].plot(np.imag(e_fx),"r--")
    ax[1].plot(np.real(e),"b-")
    ax[1].plot(np.imag(e),"b--")
    ax[1].set_title("RLS Output")
    ylim = np.max(np.abs(x))
    ax[0].grid(True)
    ax[1].grid(True)
    ax[0].set_ylim((-ylim, ylim))
    ax[1].set_ylim((-ylim, ylim))
    for axe in ax:
        axe.grid(True)
        #axe.autoscale(enable=True, axis='both', tight=True)
    #plt.tight_layout()

    fig, ax_w = plt.subplots(2, 1, constrained_layout=True, figsize=fig_size)
    ax_w[0].set_title("Floating Point Weights")
    ax_w[0].plot(np.real(W[0, :]), "b-")
    ax_w[0].plot(np.imag(W[0, :]), "r-")
    ax_w[0].plot(np.real(W[1, :]), "b--")
    ax_w[0].plot(np.imag(W[1, :]), "r--")
    ax_w[1].set_title("Fixed Point Weights")
    ax_w[1].plot(np.real(W_fx[0, :]), "b-")
    ax_w[1].plot(np.imag(W_fx[0, :]), "r-")
    ax_w[1].plot(np.real(W_fx[1, :]), "b--")
    ax_w[1].plot(np.imag(W_fx[1, :]), "r--")
    for axe in ax_w:
        axe.grid(True)
        #axe.autoscale(enable=True, axis='both', tight=True)
    #plt.tight_layout()

    print(np.mean(np.real(W[0, 200:])))

    plt.show()
    pass





