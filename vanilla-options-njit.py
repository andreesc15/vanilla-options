import os
import math
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import pandas as pd
from scipy.stats import norm


try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


# =========================================================
# 1) Core CRR parameters
# =========================================================
def crr_params(r, sigma, dt, q=0.0):
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not (0.0 <= p <= 1.0):
        raise ValueError(
            f"Risk-neutral probability p={p:.6f} not in [0,1]. "
            "Try smaller dt / larger N, or check inputs."
        )
    return u, d, p, disc


# =========================================================
# 2) O(N) memory Option Pricing (instead of making trees)
# =========================================================
def price_option_binomial_fast(
    S0, K, r, sigma, T, N,
    option="call", exercise="european", q=0.0
):
    option = option.lower()
    exercise = exercise.lower()

    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    if exercise not in ("european", "american"):
        raise ValueError("exercise must be 'european' or 'american'")

    dt = T / N
    u, d, p, disc = crr_params(r=r, sigma=sigma, dt=dt, q=q)

    # Terminal stock prices S(N, j) = S0 * u^j * d^(N-j)
    j = np.arange(N + 1, dtype=np.float64)
    ud = u / d
    S = S0 * (d ** N) * (ud ** j)

    # Terminal payoff
    if option == "call":
        V = np.maximum(S - K, 0.0)
    else:
        V = np.maximum(K - S, 0.0)

    # Backward induction
    is_american = (exercise == "american")
    is_call = (option == "call")

    for i in range(N - 1, -1, -1):
        V = disc * (p * V[1:i+2] + (1.0 - p) * V[0:i+1])

        if is_american:
            # Move stock layer one step backward:
            # S(i, j) = S(i+1, j) / d
            S = S[:-1] / d

            if is_call:
                intrinsic = np.maximum(S - K, 0.0)
            else:
                intrinsic = np.maximum(K - S, 0.0)

            V = np.maximum(V, intrinsic)

    return float(V[0])


# =========================================================
# 3) Option Pricing: optimised with NUMBA JIT
# =========================================================
if HAS_NUMBA:
    @njit(cache=True, fastmath=True, nogil=True)
    def _price_option_binomial_numba_seq(
        S0, K, r, sigma, T, N, is_call, is_american, q
    ):
        dt = T / N
        u = math.exp(sigma * math.sqrt(dt))
        d = 1.0 / u
        disc = math.exp(-r * dt)
        p = (math.exp((r - q) * dt) - d) / (u - d)

        if p < 0.0 or p > 1.0:
            raise ValueError("Risk-neutral probability out of bounds.")

        V = np.empty(N + 1, dtype=np.float64)
        S = np.empty(N + 1, dtype=np.float64)

        ratio = u / d
        S[0] = S0 * (d ** N)
        for j in range(1, N + 1):
            S[j] = S[j - 1] * ratio

        # Terminal payoff
        if is_call:
            for j in range(N + 1):
                payoff = S[j] - K
                V[j] = payoff if payoff > 0.0 else 0.0
        else:
            for j in range(N + 1):
                payoff = K - S[j]
                V[j] = payoff if payoff > 0.0 else 0.0

        # Backward induction
        for i in range(N - 1, -1, -1):
            for j in range(i + 1):
                V[j] = disc * (p * V[j + 1] + (1.0 - p) * V[j])

            if is_american:
                for j in range(i + 1):
                    S[j] = S[j] / d
                    intrinsic = (S[j] - K) if is_call else (K - S[j])
                    if intrinsic > V[j]:
                        V[j] = intrinsic

        return V[0]


    @njit(cache=True, fastmath=True, nogil=True, parallel=True)
    def _price_option_binomial_numba_parallel(
        S0, K, r, sigma, T, N, is_call, is_american, q
    ):
        dt = T / N
        u = math.exp(sigma * math.sqrt(dt))
        d = 1.0 / u
        disc = math.exp(-r * dt)
        p = (math.exp((r - q) * dt) - d) / (u - d)

        if p < 0.0 or p > 1.0:
            raise ValueError("Risk-neutral probability out of bounds.")

        V = np.empty(N + 1, dtype=np.float64)
        S = np.empty(N + 1, dtype=np.float64)

        ratio = u / d
        S[0] = S0 * (d ** N)
        for j in range(1, N + 1):
            S[j] = S[j - 1] * ratio

        # Terminal payoff
        if is_call:
            for j in prange(N + 1):
                payoff = S[j] - K
                V[j] = payoff if payoff > 0.0 else 0.0
        else:
            for j in prange(N + 1):
                payoff = K - S[j]
                V[j] = payoff if payoff > 0.0 else 0.0

        # Backward induction starts here
        for i in range(N - 1, -1, -1):
            V_new = np.empty(i + 1, dtype=np.float64)

            if is_american:
                S_new = np.empty(i + 1, dtype=np.float64)
                for j in prange(i + 1):
                    cont = disc * (p * V[j + 1] + (1.0 - p) * V[j])
                    s = S[j] / d
                    intrinsic = (s - K) if is_call else (K - s)
                    if intrinsic < 0.0:
                        intrinsic = 0.0
                    V_new[j] = cont if cont >= intrinsic else intrinsic
                    S_new[j] = s
                S = S_new
            else:
                for j in prange(i + 1):
                    V_new[j] = disc * (p * V[j + 1] + (1.0 - p) * V[j])

            V = V_new

        return V[0]


def price_option_binomial_optimized(
    S0, K, r, sigma, T, N,
    option="call", exercise="european", q=0.0,
    engine="numba_seq"
):
    is_call = option.lower() == "call"
    is_american = exercise.lower() == "american"

    if engine == "numpy":
        return price_option_binomial_fast(
            S0, K, r, sigma, T, N,
            option=option, exercise=exercise, q=q
        )

    if not HAS_NUMBA:
        return price_option_binomial_fast(
            S0, K, r, sigma, T, N,
            option=option, exercise=exercise, q=q
        )

    if engine == "numba_seq":
        return float(
            _price_option_binomial_numba_seq(
                S0, K, r, sigma, T, N, is_call, is_american, q
            )
        )

    if engine == "numba_parallel":
        return float(
            _price_option_binomial_numba_parallel(
                S0, K, r, sigma, T, N, is_call, is_american, q
            )
        )

    raise ValueError("engine must be 'numpy', 'numba_seq', or 'numba_parallel'")


# =========================================================
# 4) sweep multi-thread N-values
# =========================================================
def price_four_options_for_N(args):
    N, S0, K, r, sigma, T, q, engine = args
    return (
        N,
        price_option_binomial_optimized(S0, K, r, sigma, T, N, "call", "european", q, engine),
        price_option_binomial_optimized(S0, K, r, sigma, T, N, "put",  "european", q, engine),
        price_option_binomial_optimized(S0, K, r, sigma, T, N, "call", "american", q, engine),
        price_option_binomial_optimized(S0, K, r, sigma, T, N, "put",  "american", q, engine),
    )


def chunked_ranges(start, stop, chunk_size):
    ranges = []
    a = start
    while a <= stop:
        b = min(a + chunk_size - 1, stop)
        ranges.append((a, b))
        a = b + 1
    return ranges


def price_four_options_for_range(args):
    n_start, n_end, S0, K, r, sigma, T, q, engine = args
    out = []
    for N in range(n_start, n_end + 1):
        out.append(price_four_options_for_N((N, S0, K, r, sigma, T, q, engine)))
    return out


def sweep_parallel(
    S0, K, r, sigma, T,
    N_min=1, N_max=10000, q=0.0,
    engine="numba_seq",
    backend="process",      # "process" or "thread"
    max_workers=None,
    chunk_size=250
):
    tasks = [
        (a, b, S0, K, r, sigma, T, q, engine)
        for a, b in chunked_ranges(N_min, N_max, chunk_size)
    ]

    Executor = ProcessPoolExecutor if backend == "process" else ThreadPoolExecutor
    max_workers = max_workers or os.cpu_count() or 4

    rows = []
    with Executor(max_workers=max_workers) as ex:
        for chunk in ex.map(price_four_options_for_range, tasks):
            rows.extend(chunk)

    rows.sort(key=lambda x: x[0])

    N_vals = np.array([r[0] for r in rows], dtype=int)
    euro_call = np.array([r[1] for r in rows], dtype=float)
    euro_put  = np.array([r[2] for r in rows], dtype=float)
    amer_call = np.array([r[3] for r in rows], dtype=float)
    amer_put  = np.array([r[4] for r in rows], dtype=float)

    return N_vals, euro_call, euro_put, amer_call, amer_put

# =========================================================
# BENCHMARK: Black-Scholes Models
# =========================================================
def black_scholes_price(S0, K, r, sigma, T, option="call", q=0.0):
    d1 = (np.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option.lower() == "call":
        return S0 * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option.lower() == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * np.exp(-q * T) * norm.cdf(-d1)
    else:
        raise ValueError("option must be 'call' or 'put'")
    
# =========================================================
# RUN MAIN()
# =========================================================
if __name__ == "__main__":
    S0 = 100.0
    K = 100.0
    r = 0.05
    sigma = 0.2
    T = 0.25
    N = 200
    q = 0.0

    call_bs = black_scholes_price(S0, K, r, sigma, T, option="call", q=q)
    put_bs = black_scholes_price(S0, K, r, sigma, T, option="put", q=q)
    print(call_bs, put_bs)

    # Large sweep over N = 1..N_max
    N_vals, euro_call_vals, euro_put_vals, amer_call_vals, amer_put_vals = sweep_parallel(
        S0, K, r, sigma, T,
        N_min=1, N_max=500, q=q,
        engine="numba_parallel",
        backend="thread",
        max_workers=os.cpu_count(),
        chunk_size=250
    )

    results_df = pd.DataFrame({
    "N": N_vals,
    "European_Call": euro_call_vals,
    "European_Put": euro_put_vals,
    "American_Call": amer_call_vals,
    "American_Put": amer_put_vals
    })

    results_df.to_csv("binomial_convergence_results.csv", index=False)
    print("Saved to binomial_convergence_results.csv")

    # Example plot
    plt.figure(figsize=(12, 7))
    plt.plot(N_vals, euro_call_vals, label="European Call")
    plt.plot(N_vals, euro_put_vals,  label="European Put")
    plt.plot(N_vals, amer_call_vals, label="American Call")
    plt.plot(N_vals, amer_put_vals,  label="American Put")
    plt.xlabel("N")
    plt.ylabel("Option Value")
    plt.title("Binomial Prices vs N")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    
